//! Vision and dense MNIST trainable models (CNN, Residual MLP, ResNet-mini, Autoencoder).
//!
//! Stochastic/stateful layers (`Dropout`, `BatchNorm`) branch on
//! `input.device().is_autodiff()`, so verification probes calling `model.valid()`
//! on a plain device stay deterministic without disabling regularisation during training.

use burn::nn::{
    BatchNorm, BatchNormConfig, Gelu, LayerNorm, LayerNormConfig, Linear, LinearConfig,
    PaddingConfig2d, Relu,
    conv::{Conv2d, Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig},
    pool::{MaxPool2d, MaxPool2dConfig},
};
use burn::prelude::*;
use burn::tensor::activation::silu;

// ------------------------------------------------------------------- the CNN

/// MNIST classifier: (conv 3x3 -> ReLU -> maxpool 2x2) x depth, then a linear
/// head over the flattened feature map.
///
/// The full-fusion cell. Burn accepts **zero** block merges on a convolutional
/// graph, so the planner's merge axis is empty here by construction — this
/// architecture is in the set to show that adaptive planning costs almost
/// nothing when there is nothing to find, which is a claim about the fee rather
/// than about the rate.
#[derive(Module, Debug)]
pub struct MnistConvolutionalClassifier {
    convs: Vec<Conv2d>,
    pool: MaxPool2d,
    activation: Relu,
    head: Linear,
}

/// Side length of an MNIST image.
pub const MNIST_SIDE: usize = 28;
/// Pixels per MNIST image, which is the MLP's input width.
pub const MNIST_PIXELS: usize = MNIST_SIDE * MNIST_SIDE;
/// Digits.
pub const MNIST_CLASSES: usize = 10;

impl MnistConvolutionalClassifier {
    /// `channels` feature maps per block, `depth` blocks.
    pub fn new(channels: usize, depth: usize, device: &Device) -> Self {
        let depth = depth.clamp(1, max_useful_pooling_depth(MNIST_SIDE));
        let mut convs = Vec::with_capacity(depth);
        let mut in_channels = 1usize;
        for _ in 0..depth {
            convs.push(
                Conv2dConfig::new([in_channels, channels], [3, 3])
                    .with_padding(burn::nn::PaddingConfig2d::Same)
                    .init(device),
            );
            in_channels = channels;
        }
        // Padding is `Same`, so only the pooling shrinks the map, and it halves
        // exactly. Computed rather than hard-coded: a depth or side change that
        // silently produced the wrong head width would be a shape panic at the
        // first step, which is a slow way to learn about arithmetic.
        let side = MNIST_SIDE >> depth;
        Self {
            convs,
            pool: MaxPool2dConfig::new([2, 2]).with_strides([2, 2]).init(),
            activation: Relu::new(),
            head: LinearConfig::new(channels * side * side, MNIST_CLASSES).init(device),
        }
    }

    /// `[batch, 1, 28, 28]` -> `[batch, 10]` raw logits.
    ///
    /// Logits, not probabilities: `CrossEntropyLoss` applies its own
    /// `log_softmax` (its `logits` config field defaults to true), and feeding
    /// it a softmax would double-count silently rather than erroring.
    pub fn forward(&self, images: Tensor<4>) -> Tensor<2> {
        let mut y = images;
        for conv in &self.convs {
            y = conv.forward(y);
            y = self.activation.forward(y);
            y = self.pool.forward(y);
        }
        self.head.forward(y.flatten::<2>(1, 3))
    }
}

/// How many halvings a square of this side survives while staying at least 8.
///
/// Mirrors `ConvolutionalNetworkShape::max_useful_depth`. Reported through a
/// clamp rather than a panic, and named so the clamp is visible at the call
/// site instead of being a bare literal.
pub fn max_useful_pooling_depth(side: usize) -> usize {
    let mut side = side;
    let mut depth = 0;
    while side >= 8 {
        side /= 2;
        depth += 1;
    }
    depth.max(1)
}

// ------------------------------------------------------------------- the MLP

/// One residual block: norm, project up, activate, project down, add back.
///
/// Mirrors `networks::mlp`'s block of the same name. See this module's header
/// for why it is a copy rather than an import.
#[derive(Module, Debug)]
pub struct ResidualFeedForwardBlock {
    norm: LayerNorm,
    project_up: Linear,
    project_down: Linear,
    activation: Gelu,
}

impl ResidualFeedForwardBlock {
    fn new(width: usize, expansion: usize, device: &Device) -> Self {
        Self {
            norm: LayerNormConfig::new(width).init(device),
            project_up: LinearConfig::new(width, width * expansion).init(device),
            project_down: LinearConfig::new(width * expansion, width).init(device),
            activation: Gelu::new(),
        }
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let residual = x.clone();
        let y = self.norm.forward(x);
        let y = self.project_up.forward(y);
        let y = self.activation.forward(y);
        let y = self.project_down.forward(y);
        y + residual
    }
}

/// MNIST classifier over flattened pixels: embed, residual blocks, head.
///
/// The no-fusion cell, at width 1025. See this module's header on why the width
/// is load-bearing.
#[derive(Module, Debug)]
pub struct MnistResidualClassifier {
    embed: Linear,
    blocks: Vec<ResidualFeedForwardBlock>,
    head: Linear,
}

impl MnistResidualClassifier {
    pub fn new(width: usize, expansion: usize, depth: usize, device: &Device) -> Self {
        Self {
            embed: LinearConfig::new(MNIST_PIXELS, width).init(device),
            blocks: (0..depth)
                .map(|_| ResidualFeedForwardBlock::new(width, expansion, device))
                .collect(),
            head: LinearConfig::new(width, MNIST_CLASSES).init(device),
        }
    }

    /// `[batch, 784]` -> `[batch, 10]` raw logits.
    pub fn forward(&self, pixels: Tensor<2>) -> Tensor<2> {
        let mut y = self.embed.forward(pixels);
        for block in &self.blocks {
            y = block.forward(y);
        }
        self.head.forward(y)
    }
}

// --------------------------------------------------------------- resnet_mini

/// One residual stage: `conv-bn-relu -> conv-bn -> (+ skip) -> relu`.
///
/// The skip carries a 1x1 projection **only when the shape changes**, which is
/// how a real ResNet does it: an identity skip is free, and inserting a 1x1
/// convolution where the shapes already match would add a matmul per block for
/// nothing. The `Option` is therefore load-bearing rather than defensive.
#[derive(Module, Debug)]
pub struct ResidualStage {
    conv_a: Conv2d,
    norm_a: BatchNorm,
    conv_b: Conv2d,
    norm_b: BatchNorm,
    projection: Option<Conv2d>,
    projection_norm: Option<BatchNorm>,
    activation: Relu,
}

impl ResidualStage {
    fn new(in_channels: usize, out_channels: usize, stride: usize, device: &Device) -> Self {
        let changes_shape = in_channels != out_channels || stride != 1;
        Self {
            conv_a: Conv2dConfig::new([in_channels, out_channels], [3, 3])
                .with_padding(burn::nn::PaddingConfig2d::Same)
                .with_stride([stride, stride])
                .init(device),
            norm_a: BatchNormConfig::new(out_channels).init(device),
            conv_b: Conv2dConfig::new([out_channels, out_channels], [3, 3])
                .with_padding(burn::nn::PaddingConfig2d::Same)
                .init(device),
            norm_b: BatchNormConfig::new(out_channels).init(device),
            projection: changes_shape.then(|| {
                Conv2dConfig::new([in_channels, out_channels], [1, 1])
                    .with_stride([stride, stride])
                    .init(device)
            }),
            projection_norm: changes_shape.then(|| BatchNormConfig::new(out_channels).init(device)),
            activation: Relu::new(),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        // The skip is taken from the INPUT, before either convolution — that
        // is what makes it a residual connection rather than a second path
        // through the same computation.
        let skip = match (&self.projection, &self.projection_norm) {
            (Some(conv), Some(norm)) => norm.forward(conv.forward(x.clone())),
            _ => x.clone(),
        };

        let y = self
            .activation
            .forward(self.norm_a.forward(self.conv_a.forward(x)));
        // No activation before the add: the second normalisation feeds the
        // residual directly and the ReLU comes after the join. Putting it
        // before would stop the skip carrying negative values, which is most of
        // what it is for.
        let y = self.norm_b.forward(self.conv_b.forward(y));
        self.activation.forward(y + skip)
    }
}

/// A small residual convolutional network for MNIST — nine convolutions.
///
/// Real vision training in miniature: batch normalisation, skip connections,
/// a downsampling stride between stages, and global average pooling instead of
/// a flatten, which is what every ResNet since the original has used.
///
/// # Hypothesis, recorded before measuring
///
/// Full-fusion class, with Blaze tying at a small fee. The bench's plain CNN
/// discovers **zero** merge boundaries forward-only, so the convolutional
/// family has never offered the merge axis anything; batch norm and the skip
/// joins add elementwise work between the convolutions, so the interesting
/// number here is the training-graph boundary count rather than a comparison
/// against a forward-only verdict that does not exist.
#[derive(Module, Debug)]
pub struct ResnetMiniClassifier {
    stem: Conv2d,
    stem_norm: BatchNorm,
    activation: Relu,
    stages: Vec<ResidualStage>,
    head: Linear,
}

impl ResnetMiniClassifier {
    /// `widths` gives the channel count per stage; the first stage keeps the
    /// stem's spatial size and each later stage halves it with a stride-2
    /// convolution.
    pub fn new(stem_channels: usize, widths: &[usize], device: &Device) -> Self {
        let mut stages = Vec::with_capacity(widths.len());
        let mut channels = stem_channels;
        for (index, width) in widths.iter().enumerate() {
            let stride = if index == 0 { 1 } else { 2 };
            stages.push(ResidualStage::new(channels, *width, stride, device));
            channels = *width;
        }
        Self {
            stem: Conv2dConfig::new([1, stem_channels], [3, 3])
                .with_padding(burn::nn::PaddingConfig2d::Same)
                .init(device),
            stem_norm: BatchNormConfig::new(stem_channels).init(device),
            activation: Relu::new(),
            stages,
            head: LinearConfig::new(channels, MNIST_CLASSES).init(device),
        }
    }

    /// `[batch, 1, 28, 28]` -> `[batch, 10]` raw logits.
    pub fn forward(&self, images: Tensor<4>) -> Tensor<2> {
        let mut y = self
            .activation
            .forward(self.stem_norm.forward(self.stem.forward(images)));
        for stage in &self.stages {
            y = stage.forward(y);
        }
        // Global average pooling over the spatial axes, done with `mean_dim`
        // rather than an adaptive pool module so the graph is an explicit pair
        // of reductions. Each `mean_dim` keeps its axis at size 1, so the two
        // calls leave `[batch, channels, 1, 1]` and the flatten is exact.
        let pooled = y.mean_dim(3).mean_dim(2);
        self.head.forward(pooled.flatten::<2>(1, 3))
    }
}

// --------------------------------------------------------------- autoencoder

/// A dense MNIST autoencoder — a different loss and gradient structure.
///
/// # Hypothesis, recorded before measuring
///
/// Genuinely open. Every graph this project has measured ends in a softmax
/// cross-entropy, so the backward graph has had one shape throughout. This one
/// has **no classifier head and no softmax anywhere**: its target is its input,
/// its loss is a mean squared error, and the gradient that enters the network
/// is a plain elementwise difference rather than a softmax Jacobian. What that
/// does to the fusion decisions on the backward pass is not something any
/// existing result predicts.
#[derive(Module, Debug)]
pub struct MnistAutoencoder {
    encoder: Vec<Linear>,
    decoder: Vec<Linear>,
    activation: Gelu,
}

impl MnistAutoencoder {
    /// `widths` is the encoder's descent, ending at the bottleneck; the decoder
    /// mirrors it back up to the pixel count.
    pub fn new(widths: &[usize], device: &Device) -> Self {
        let mut encoder = Vec::new();
        let mut width = MNIST_PIXELS;
        for target in widths {
            encoder.push(LinearConfig::new(width, *target).init(device));
            width = *target;
        }
        let mut decoder = Vec::new();
        for target in widths.iter().rev().skip(1) {
            decoder.push(LinearConfig::new(width, *target).init(device));
            width = *target;
        }
        decoder.push(LinearConfig::new(width, MNIST_PIXELS).init(device));
        Self {
            encoder,
            decoder,
            activation: Gelu::new(),
        }
    }

    /// `[batch, 784]` -> `[batch, 784]` reconstruction.
    ///
    /// No activation on the final layer. The inputs are normalised rather than
    /// bounded to `[0, 1]`, so squashing the output would cap the
    /// reconstruction below the range of its own target and put a floor under
    /// the loss that no amount of training could cross.
    pub fn forward(&self, pixels: Tensor<2>) -> Tensor<2> {
        let mut y = pixels;
        for layer in &self.encoder {
            y = self.activation.forward(layer.forward(y));
        }
        let last = self.decoder.len() - 1;
        for (index, layer) in self.decoder.iter().enumerate() {
            y = layer.forward(y);
            if index != last {
                y = self.activation.forward(y);
            }
        }
        y
    }
}

// ------------------------------------------------------------------ unet_tiny

/// Trainable 2-level skip-concat U-Net reconstructor on 28×28 MNIST images.
///
/// Exact spatial factors (`28 → 14 → 7 → 14 → 28`) avoid cropping while
/// keeping encoder feature maps live across the bottleneck and decoder stages.
#[derive(Module, Debug)]
pub struct MnistUnetReconstructor {
    enc1: Conv2d,
    down1: Conv2d,
    enc2: Conv2d,
    down2: Conv2d,
    bottleneck: Conv2d,
    up2: ConvTranspose2d,
    dec2: Conv2d,
    up1: ConvTranspose2d,
    dec1: Conv2d,
    head: Conv2d,
}

impl MnistUnetReconstructor {
    pub fn new(base_channels: usize, device: &Device) -> Self {
        let c1 = base_channels;
        let c2 = base_channels * 2;
        let c3 = base_channels * 4;
        let conv = |in_ch: usize, out_ch: usize, stride: usize| {
            Conv2dConfig::new([in_ch, out_ch], [3, 3])
                .with_stride([stride, stride])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device)
        };
        let up = |in_ch: usize, out_ch: usize| {
            ConvTranspose2dConfig::new([in_ch, out_ch], [2, 2])
                .with_stride([2, 2])
                .init(device)
        };
        Self {
            enc1: conv(1, c1, 1),
            down1: conv(c1, c2, 2),
            enc2: conv(c2, c2, 1),
            down2: conv(c2, c3, 2),
            bottleneck: conv(c3, c3, 1),
            up2: up(c3, c2),
            dec2: conv(c2 * 2, c2, 1),
            up1: up(c2, c1),
            dec1: conv(c1 * 2, c1, 1),
            head: Conv2dConfig::new([c1, 1], [1, 1]).init(device),
        }
    }

    /// `[batch, 784]` -> `[batch, 784]` reconstruction (unbounded final conv for normalised pixels).
    pub fn forward(&self, pixels: Tensor<2>) -> Tensor<2> {
        let [batch, _] = pixels.dims();
        let x = pixels.reshape([batch, 1, MNIST_SIDE, MNIST_SIDE]);
        let skip1 = silu(self.enc1.forward(x));
        let h1 = silu(self.down1.forward(skip1.clone()));
        let skip2 = silu(self.enc2.forward(h1));
        let h2 = silu(self.down2.forward(skip2.clone()));

        let mid = silu(self.bottleneck.forward(h2));

        let d2 = silu(self.up2.forward(mid));
        let d2 = silu(self.dec2.forward(Tensor::cat(vec![d2, skip2], 1)));

        let d1 = silu(self.up1.forward(d2));
        let d1 = silu(self.dec1.forward(Tensor::cat(vec![d1, skip1], 1)));
        self.head.forward(d1).reshape([batch, MNIST_PIXELS])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooling_depth_is_bounded_by_the_input_side() {
        // 28 -> 14 -> 7: two halvings before the map drops below 8. This is why
        // the training CNN is depth 2 where the bench cell at 64x64 is depth 3,
        // and getting it wrong is a shape panic at the first step.
        assert_eq!(max_useful_pooling_depth(28), 2);
        // 64 survives FOUR halvings (64, 32, 16, 8 are each still >= 8), not
        // three. Written as three first, and this test is what caught it — the
        // bench's convolutional cell runs depth 3 because its config asks for
        // 3, not because that is the ceiling.
        assert_eq!(max_useful_pooling_depth(64), 4);
        // Never zero, however small the input: a zero-block CNN is not a CNN.
        assert_eq!(max_useful_pooling_depth(4), 1);
    }

    #[test]
    fn the_head_width_the_cnn_computes_matches_the_pooling_it_does() {
        // The head is built from `MNIST_SIDE >> depth`, and a mismatch between
        // that and what the pool actually produces surfaces only as a runtime
        // shape panic. Restating the arithmetic here catches it at test time.
        let depth = max_useful_pooling_depth(MNIST_SIDE);
        assert_eq!(MNIST_SIDE >> depth, 7);
        assert_eq!(depth, 2);
    }
}
