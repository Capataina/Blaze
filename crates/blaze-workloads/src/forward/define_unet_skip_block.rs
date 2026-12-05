//! Tiny U-Net encoder-decoder with long-range skip concatenations.
//!
//! Tests a graph topology absent from linear residual or transformer stacks:
//! spatial downsampling (`Conv2d` stride 2), bottleneck convolutions,
//! transposed-convolution upsampling (`ConvTranspose2d`), and channel-axis
//! skip concatenations (`Tensor::cat([up, skip], 1)`) that keep encoder
//! feature maps live across the entire deeper subgraph.

use burn::nn::PaddingConfig2d;
use burn::nn::conv::{Conv2d, Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig};
use burn::prelude::*;
use burn::tensor::activation::silu;

/// Shape parameters for the forward-only U-Net skip topology.
#[derive(Debug, Clone)]
pub struct UnetSkipShape {
    pub batch: usize,
    /// Spatial side length (`size × size`). Must be divisible by 4 for two 2× stages.
    pub size: usize,
    /// Base channel count at the outermost level (`2×` in level 2, `4×` in bottleneck).
    pub channels: usize,
}

impl Default for UnetSkipShape {
    fn default() -> Self {
        Self {
            batch: 16,
            size: 32,
            channels: 32,
        }
    }
}

impl UnetSkipShape {
    pub fn describe(&self) -> String {
        format!(
            "[{}x{}x{}x{}] -> U-Net(enc {}→{} → bottleneck {} → dec+skip {}→{})",
            self.batch,
            self.channels,
            self.size,
            self.size,
            self.channels,
            self.channels * 2,
            self.channels * 4,
            self.channels * 2,
            self.channels
        )
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.batch == 0 || self.channels == 0 {
            return Err("batch and channels must be non-zero".into());
        }
        if self.size < 4 || !self.size.is_multiple_of(4) {
            return Err(format!(
                "U-Net spatial size ({}) must be a multiple of 4 (>= 4)",
                self.size
            ));
        }
        Ok(())
    }

    pub fn init(&self, device: &Device) -> UnetSkipNet {
        if let Err(why) = self.validate() {
            panic!("invalid unet_tiny shape: {why}");
        }
        let c1 = self.channels;
        let c2 = self.channels * 2;
        let c3 = self.channels * 4;
        UnetSkipNet {
            enc1: conv3(c1, c1, 1, device),
            down1: conv3(c1, c2, 2, device),
            enc2: conv3(c2, c2, 1, device),
            down2: conv3(c2, c3, 2, device),
            bottleneck: conv3(c3, c3, 1, device),
            up2: upconv2(c3, c2, device),
            dec2: conv3(c2 * 2, c2, 1, device),
            up1: upconv2(c2, c1, device),
            dec1: conv3(c1 * 2, c1, 1, device),
        }
    }
}

fn conv3(in_ch: usize, out_ch: usize, stride: usize, device: &Device) -> Conv2d {
    Conv2dConfig::new([in_ch, out_ch], [3, 3])
        .with_stride([stride, stride])
        .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
        .init(device)
}

fn upconv2(in_ch: usize, out_ch: usize, device: &Device) -> ConvTranspose2d {
    ConvTranspose2dConfig::new([in_ch, out_ch], [2, 2])
        .with_stride([2, 2])
        .init(device)
}

pub struct UnetSkipNet {
    enc1: Conv2d,
    down1: Conv2d,
    enc2: Conv2d,
    down2: Conv2d,
    bottleneck: Conv2d,
    up2: ConvTranspose2d,
    dec2: Conv2d,
    up1: ConvTranspose2d,
    dec1: Conv2d,
}

impl UnetSkipNet {
    /// `[batch, channels, H, W]` -> `[batch, channels, H, W]` (for any `H, W` divisible by 4).
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let skip1 = silu(self.enc1.forward(x));
        let h1 = silu(self.down1.forward(skip1.clone()));
        let skip2 = silu(self.enc2.forward(h1));
        let h2 = silu(self.down2.forward(skip2.clone()));

        let mid = silu(self.bottleneck.forward(h2));

        let d2 = silu(self.up2.forward(mid));
        let d2 = silu(self.dec2.forward(Tensor::cat(vec![d2, skip2], 1)));

        let d1 = silu(self.up1.forward(d2));
        silu(self.dec1.forward(Tensor::cat(vec![d1, skip1], 1)))
    }
}
