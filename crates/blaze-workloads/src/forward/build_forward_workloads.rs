//! Turning an architecture choice into something blaze-core can drive.
//!
//! One adapter per architecture, all behind [`BenchWorkload`]. Adding an
//! architecture is a network file, an arm here, and a variant on
//! [`Architecture`] — the measurement protocol, the confirm gate, the
//! equivalence check and the reproduction pass all live in blaze-core and
//! cannot be got wrong by the addition.
//!
//! Every adapter parks its output in a `sink` rather than dropping it, so that
//! nothing between here and the GPU can treat the graph as dead and quietly
//! optimise away the work being measured.

use super::{
    AlignedNormGeluShape, Architecture, AttentionBlockShape, ContrastiveHeadShape,
    ConvolutionalNetworkShape, DepthwiseSeparableShape, ElementwiseChainShape, GemmEpilogueShape,
    GroupNormTowerShape, LayerNormSeamShape, LlamaDecoderShape, MoeGateShape, QkRmsNormBlockShape,
    ResidualStackShape, SharedTrunkShape, SqueezeExcitationShape, UnetSkipShape,
    define_aligned_norm_gelu_stack::AlignedNormGeluStack, define_attention_block::AttentionStack,
    define_contrastive_similarity_head::ContrastiveHead,
    define_convolutional_network::ConvolutionalNetwork,
    define_depthwise_separable_stack::DepthwiseSeparableStack,
    define_elementwise_chain::ElementwiseChain, define_gemm_epilogue_stack::GemmEpilogueStack,
    define_group_norm_tower::GroupNormTower, define_layernorm_seam_stack::LayerNormSeamStack,
    define_llama_decoder_block::LlamaDecoderStack, define_moe_gate_block::MoeGateStack,
    define_qk_rmsnorm_block::QkRmsNormStack, define_residual_mlp_stack::ResidualStack,
    define_shared_trunk_block::SharedTrunkStack,
    define_squeeze_excitation_block::SqueezeExcitationStack, define_unet_skip_block::UnetSkipNet,
};
use burn::prelude::*;
use burn::tensor::Distribution;

/// One forward-only architecture behind a uniform execution and readback seam.
///
/// `forward` keeps outputs on the device (zero readback inside timed loops);
/// `snapshot` reads back flattened logits plus logical row width for numerical
/// equivalence verification.
pub trait ForwardWorkload {
    fn forward(&mut self);
    fn snapshot(&mut self) -> (Vec<f32>, usize);
    fn describe(&self) -> String;
}

/// Shape knobs shared across architectures. Not every architecture reads every
/// field; they are kept in one struct so the CLI surface stays uniform and a
/// sweep can vary them without knowing which architecture consumes which.
#[derive(Debug, Clone)]
pub struct WorkloadConfig {
    pub batch: usize,
    pub width: usize,
    pub depth: usize,
    pub expansion: usize,
    pub seq: usize,
    pub channels: usize,
    /// Squeeze ratio for the SE branch's bottleneck.
    pub se_reduction: usize,
    /// Normalisation groups for the GroupNorm tower.
    pub groups: usize,
    /// Similarity-projection width for the contrastive head.
    ///
    /// Not folded into `width` or `seq`, and the reason is provenance rather
    /// than taste. `seq` is a sequence axis on 3-D tensors and this graph has
    /// no sequence axis — the whole point of it is that the softmax runs over
    /// the batch instead. `expansion` is a *ratio*, so a run would report `e4`
    /// for an embedding of 768. Either reuse makes `describe()` and every
    /// provenance line downstream name a shape that was not the one measured.
    pub embed: usize,
    /// Expert branches in the MoE gate's dense mixture.
    pub experts: usize,
    /// Consumer chains hanging off the shared trunk's fan-out.
    ///
    /// Held separate from `experts` rather than reusing it, even though both
    /// count sibling branches. The two families are a controlled pair — the
    /// shared trunk is the MoE with its gate removed — so a sweep that varies
    /// one fan-out width has to be able to hold the other fixed, and a run's
    /// `describe()` has to name which knob produced the shape it measured.
    /// One shared field would make an `E8` sweep and an `H8` sweep
    /// indistinguishable in every provenance line downstream.
    pub heads: usize,
}

impl Default for WorkloadConfig {
    fn default() -> Self {
        Self {
            batch: 256,
            width: 1024,
            depth: 8,
            expansion: 4,
            seq: 256,
            channels: 32,
            se_reduction: 4,
            groups: 8,
            embed: 768,
            experts: 4,
            heads: 2,
        }
    }
}

/// The seed every workload is built under.
///
/// Fixed so weights are identical across candidates and across processes. Two
/// runs that differ because they are different networks would compare nothing,
/// and the difference would look exactly like a plan effect.
const WEIGHT_SEED: u64 = 0x000B_1A2E_5EED;

pub fn build(
    architecture: Architecture,
    config: &WorkloadConfig,
    device: &Device,
) -> Box<dyn ForwardWorkload> {
    device.seed(WEIGHT_SEED);
    match architecture {
        Architecture::ResidualStack => Box::new(ResidualStackWorkload::new(config, device)),
        Architecture::ElementwiseChain => Box::new(ElementwiseChainWorkload::new(config, device)),
        Architecture::Attention => Box::new(AttentionWorkload::new(config, device)),
        Architecture::Convolutional => Box::new(ConvolutionalWorkload::new(config, device)),
        Architecture::SqueezeExcitation => Box::new(SqueezeExcitationWorkload::new(config, device)),
        Architecture::GroupNormTower => Box::new(GroupNormWorkload::new(config, device)),
        Architecture::GemmEpilogue => Box::new(GemmEpilogueWorkload::new(config, device)),
        Architecture::DepthwiseSeparable => {
            Box::new(DepthwiseSeparableWorkload::new(config, device))
        }
        Architecture::LayerNormSeam => Box::new(LayerNormSeamWorkload::new(config, device)),
        Architecture::QkRmsNorm => Box::new(QkRmsNormWorkload::new(config, device)),
        Architecture::ContrastiveHead => Box::new(ContrastiveHeadWorkload::new(config, device)),
        Architecture::MoeGate => Box::new(MoeGateWorkload::new(config, device)),
        Architecture::AlignedNormGelu => Box::new(AlignedNormGeluWorkload::new(config, device)),
        Architecture::SharedTrunk => Box::new(SharedTrunkWorkload::new(config, device)),
        Architecture::LlamaMini => Box::new(LlamaMiniWorkload::new(config, device)),
        Architecture::UnetTiny => Box::new(UnetTinyWorkload::new(config, device)),
    }
}

// ============================================================ batch 1, 2026-08-24
//
// Five adapters, all mapping the shared config STRAIGHT THROUGH with no clamp.
//
// The 4-D families above clamp (`config.width.min(64)`) because the shared
// defaults are sized for the MLP's 2-D tensors and a spatial side length of
// 1024 would allocate a tensor a thousand times larger than intended. These
// five have the mirror-image hazard and it needs stating, because it fails
// *quietly* where the 4-D one fails loudly: their own `Default` shapes are
// sized to clear the ~50 ms band-quality floor, and `WorkloadConfig::default()`
// is `b256 w1024 d8`, so a bare run is UNDERSIZED rather than oversized. It
// produces a fast, tidy, entirely undecidable measurement.
//
// A clamp cannot fix that — a floor would break the batch-size sweep, whose
// whole job is to vary these fields. So the answer is the folder's existing
// invariant rather than new machinery: shape the classification runs
// explicitly, never accept the defaults, and read the fusion-worth row's
// signal-to-noise before reading any verdict. Each family's `Default` records
// the shape it was sized for, and `describe()` reports what actually ran.

// -------------------------------------------------------------- layernorm seam

struct LayerNormSeamWorkload {
    stack: LayerNormSeamStack,
    input: Tensor<2>,
    shape: LayerNormSeamShape,
    sink: Option<Tensor<2>>,
}

impl LayerNormSeamWorkload {
    fn new(config: &WorkloadConfig, device: &Device) -> Self {
        let shape = LayerNormSeamShape {
            batch: config.batch,
            width: config.width,
            depth: config.depth,
            ..Default::default()
        };
        let stack = shape.init(device);
        let input = Tensor::<2>::random([shape.batch, shape.width], Distribution::Default, device);
        Self {
            stack,
            input,
            shape,
            sink: None,
        }
    }
}

impl ForwardWorkload for LayerNormSeamWorkload {
    fn forward(&mut self) {
        self.sink = Some(self.stack.forward(self.input.clone()));
    }
    fn snapshot(&mut self) -> (Vec<f32>, usize) {
        let out = self.stack.forward(self.input.clone());
        let width = self.shape.width;
        (out.into_data().iter::<f32>().collect(), width)
    }
    fn describe(&self) -> String {
        format!("layernorm seam · {}", self.shape.describe())
    }
}

// ---------------------------------------------------------------- qk-rmsnorm

struct QkRmsNormWorkload {
    stack: QkRmsNormStack,
    input: Tensor<3>,
    shape: QkRmsNormBlockShape,
    sink: Option<Tensor<3>>,
}

impl QkRmsNormWorkload {
    fn new(config: &WorkloadConfig, device: &Device) -> Self {
        // Batch clamped exactly as the attention adapter clamps it, and for the
        // same reason: this carries a [batch, seq, seq] score matrix, so the
        // MLP-shaped default batch of 256 would allocate a score tensor two
        // orders of magnitude past what the shape was sized for.
        let shape = QkRmsNormBlockShape {
            batch: config.batch.min(64),
            seq: config.seq,
            dim: config.width,
            expansion: config.expansion,
            depth: config.depth,
            ..Default::default()
        };
        let stack = shape.init(device);
        let input = Tensor::<3>::random(
            [shape.batch, shape.seq, shape.dim],
            Distribution::Default,
            device,
        );
        Self {
            stack,
            input,
            shape,
            sink: None,
        }
    }
}

impl ForwardWorkload for QkRmsNormWorkload {
    fn forward(&mut self) {
        self.sink = Some(self.stack.forward(self.input.clone()));
    }
    fn snapshot(&mut self) -> (Vec<f32>, usize) {
        let out = self.stack.forward(self.input.clone());
        let dim = self.shape.dim;
        (out.into_data().iter::<f32>().collect(), dim)
    }
    fn describe(&self) -> String {
        format!("qk-rmsnorm block · {}", self.shape.describe())
    }
}

// ----------------------------------------------------------- contrastive head

struct ContrastiveHeadWorkload {
    head: ContrastiveHead,
    input: Tensor<2>,
    shape: ContrastiveHeadShape,
    sink: Option<Tensor<2>>,
}

impl ContrastiveHeadWorkload {
    fn new(config: &WorkloadConfig, device: &Device) -> Self {
        let shape = ContrastiveHeadShape {
            batch: config.batch,
            width: config.width,
            embed: config.embed,
            depth: config.depth,
        };
        let head = shape.init(device);
        let input = Tensor::<2>::random([shape.batch, shape.width], Distribution::Default, device);
        Self {
            head,
            input,
            shape,
            sink: None,
        }
    }
}

impl ForwardWorkload for ContrastiveHeadWorkload {
    fn forward(&mut self) {
        self.sink = Some(self.head.forward(self.input.clone()));
    }
    fn snapshot(&mut self) -> (Vec<f32>, usize) {
        let out = self.head.forward(self.input.clone());
        let width = self.shape.width;
        (out.into_data().iter::<f32>().collect(), width)
    }
    fn describe(&self) -> String {
        format!("contrastive head · {}", self.shape.describe())
    }
}

// ------------------------------------------------------------------- moe gate

struct MoeGateWorkload {
    stack: MoeGateStack,
    input: Tensor<2>,
    shape: MoeGateShape,
    sink: Option<Tensor<2>>,
}

impl MoeGateWorkload {
    fn new(config: &WorkloadConfig, device: &Device) -> Self {
        let shape = MoeGateShape {
            batch: config.batch,
            width: config.width,
            experts: config.experts,
            expansion: config.expansion,
            depth: config.depth,
        };
        let stack = shape.init(device);
        let input = Tensor::<2>::random([shape.batch, shape.width], Distribution::Default, device);
        Self {
            stack,
            input,
            shape,
            sink: None,
        }
    }
}

impl ForwardWorkload for MoeGateWorkload {
    fn forward(&mut self) {
        self.sink = Some(self.stack.forward(self.input.clone()));
    }
    fn snapshot(&mut self) -> (Vec<f32>, usize) {
        let out = self.stack.forward(self.input.clone());
        let width = self.shape.width;
        (out.into_data().iter::<f32>().collect(), width)
    }
    fn describe(&self) -> String {
        format!("moe gate · {}", self.shape.describe())
    }
}

// ------------------------------------------------------------ aligned norm+gelu

struct AlignedNormGeluWorkload {
    stack: AlignedNormGeluStack,
    input: Tensor<2>,
    shape: AlignedNormGeluShape,
    sink: Option<Tensor<2>>,
}

impl AlignedNormGeluWorkload {
    fn new(config: &WorkloadConfig, device: &Device) -> Self {
        let shape = AlignedNormGeluShape {
            batch: config.batch,
            width: config.width,
            depth: config.depth,
            ..Default::default()
        };
        let stack = shape.init(device);
        let input = Tensor::<2>::random([shape.batch, shape.width], Distribution::Default, device);
        Self {
            stack,
            input,
            shape,
            sink: None,
        }
    }
}

impl ForwardWorkload for AlignedNormGeluWorkload {
    fn forward(&mut self) {
        self.sink = Some(self.stack.forward(self.input.clone()));
    }
    fn snapshot(&mut self) -> (Vec<f32>, usize) {
        let out = self.stack.forward(self.input.clone());
        let width = self.shape.width;
        (out.into_data().iter::<f32>().collect(), width)
    }
    fn describe(&self) -> String {
        format!("aligned norm+gelu · {}", self.shape.describe())
    }
}

// ---------------------------------------------------------------- residual MLP

struct ResidualStackWorkload {
    model: ResidualStack,
    input: Tensor<2>,
    shape: ResidualStackShape,
    sink: Option<Tensor<2>>,
}

impl ResidualStackWorkload {
    fn new(config: &WorkloadConfig, device: &Device) -> Self {
        let shape = ResidualStackShape {
            width: config.width,
            depth: config.depth,
            expansion: config.expansion,
            ..Default::default()
        };
        let model = shape.init(device);
        let input = Tensor::<2>::random(
            [config.batch, shape.input_features],
            Distribution::Default,
            device,
        );
        Self {
            model,
            input,
            shape,
            sink: None,
        }
    }
}

impl ForwardWorkload for ResidualStackWorkload {
    fn forward(&mut self) {
        self.sink = Some(self.model.forward(self.input.clone()));
    }
    fn snapshot(&mut self) -> (Vec<f32>, usize) {
        let out = self.model.forward(self.input.clone());
        let classes = self.shape.classes;
        (out.into_data().iter::<f32>().collect(), classes)
    }
    fn describe(&self) -> String {
        format!("residual MLP · {}", self.shape.describe())
    }
}

// ------------------------------------------------------------ elementwise chain

struct ElementwiseChainWorkload {
    chain: ElementwiseChain,
    input: Tensor<2>,
    shape: ElementwiseChainShape,
    sink: Option<Tensor<2>>,
}

impl ElementwiseChainWorkload {
    fn new(config: &WorkloadConfig, device: &Device) -> Self {
        let shape = ElementwiseChainShape {
            batch: config.batch,
            width: config.width,
            depth: config.depth,
        };
        let chain = shape.init(device);
        let input = Tensor::<2>::random([shape.batch, shape.width], Distribution::Default, device);
        Self {
            chain,
            input,
            shape,
            sink: None,
        }
    }
}

impl ForwardWorkload for ElementwiseChainWorkload {
    fn forward(&mut self) {
        self.sink = Some(self.chain.forward(self.input.clone()));
    }
    fn snapshot(&mut self) -> (Vec<f32>, usize) {
        let out = self.chain.forward(self.input.clone());
        let width = self.shape.width;
        (out.into_data().iter::<f32>().collect(), width)
    }
    fn describe(&self) -> String {
        format!("elementwise chain · {}", self.shape.describe())
    }
}

// ---------------------------------------------------------------- attention

struct AttentionWorkload {
    stack: AttentionStack,
    input: Tensor<3>,
    shape: AttentionBlockShape,
    sink: Option<Tensor<3>>,
}

impl AttentionWorkload {
    fn new(config: &WorkloadConfig, device: &Device) -> Self {
        let shape = AttentionBlockShape {
            batch: config.batch.min(64),
            seq: config.seq,
            dim: config.width,
            depth: config.depth,
        };
        let stack = shape.init(device);
        let input = Tensor::<3>::random(
            [shape.batch, shape.seq, shape.dim],
            Distribution::Default,
            device,
        );
        Self {
            stack,
            input,
            shape,
            sink: None,
        }
    }
}

impl ForwardWorkload for AttentionWorkload {
    fn forward(&mut self) {
        self.sink = Some(self.stack.forward(self.input.clone()));
    }
    fn snapshot(&mut self) -> (Vec<f32>, usize) {
        let out = self.stack.forward(self.input.clone());
        let dim = self.shape.dim;
        (out.into_data().iter::<f32>().collect(), dim)
    }
    fn describe(&self) -> String {
        format!("attention · {}", self.shape.describe())
    }
}

// ------------------------------------------------------------- convolutional

struct ConvolutionalWorkload {
    net: ConvolutionalNetwork,
    input: Tensor<4>,
    shape: ConvolutionalNetworkShape,
    sink: Option<Tensor<4>>,
}

impl ConvolutionalWorkload {
    fn new(config: &WorkloadConfig, device: &Device) -> Self {
        let shape = ConvolutionalNetworkShape {
            batch: config.batch.min(128),
            size: config.width.min(256),
            channels: config.channels,
            depth: config.depth.min(4),
        };
        let net = shape.init(device);
        let input = Tensor::<4>::random(
            [shape.batch, 1, shape.size, shape.size],
            Distribution::Default,
            device,
        );
        Self {
            net,
            input,
            shape,
            sink: None,
        }
    }
}

impl ForwardWorkload for ConvolutionalWorkload {
    fn forward(&mut self) {
        self.sink = Some(self.net.forward(self.input.clone()));
    }
    fn snapshot(&mut self) -> (Vec<f32>, usize) {
        let out = self.net.forward(self.input.clone());
        let last = out.dims()[3];
        (out.into_data().iter::<f32>().collect(), last)
    }
    fn describe(&self) -> String {
        format!("convolutional · {}", self.shape.describe())
    }
}

// ------------------------------------------------------- squeeze-and-excitation

struct SqueezeExcitationWorkload {
    stack: SqueezeExcitationStack,
    input: Tensor<4>,
    shape: SqueezeExcitationShape,
    sink: Option<Tensor<4>>,
}

impl SqueezeExcitationWorkload {
    fn new(config: &WorkloadConfig, device: &Device) -> Self {
        // Clamped like the convolutional workload, and for the same reason: the
        // shared config's defaults are sized for the MLP's 2-D tensors, and
        // applying width 1024 as a spatial side length would allocate a
        // four-dimensional tensor a thousand times larger than intended. The
        // clamped values are what `describe` reports, so the shape actually
        // measured is always visible in the output rather than assumed.
        let shape = SqueezeExcitationShape {
            batch: config.batch.min(32),
            size: config.width.min(64),
            channels: config.channels,
            expansion: config.expansion,
            reduction: config.se_reduction,
            depth: config.depth.min(6),
        };
        let stack = shape.init(device);
        let input = Tensor::<4>::random(
            [shape.batch, shape.channels, shape.size, shape.size],
            Distribution::Default,
            device,
        );
        Self {
            stack,
            input,
            shape,
            sink: None,
        }
    }
}

impl ForwardWorkload for SqueezeExcitationWorkload {
    fn forward(&mut self) {
        self.sink = Some(self.stack.forward(self.input.clone()));
    }
    fn snapshot(&mut self) -> (Vec<f32>, usize) {
        let out = self.stack.forward(self.input.clone());
        let row = self.shape.size;
        (out.into_data().iter::<f32>().collect(), row)
    }
    fn describe(&self) -> String {
        format!("squeeze-excitation · {}", self.shape.describe())
    }
}

// --------------------------------------------------------------- group norm

struct GroupNormWorkload {
    tower: GroupNormTower,
    input: Tensor<4>,
    shape: GroupNormTowerShape,
    sink: Option<Tensor<4>>,
}

impl GroupNormWorkload {
    fn new(config: &WorkloadConfig, device: &Device) -> Self {
        let shape = GroupNormTowerShape {
            batch: config.batch.min(32),
            size: config.width.min(64),
            channels: config.channels,
            groups: config.groups,
            depth: config.depth.min(6),
            ..Default::default()
        };
        let tower = shape.init(device);
        let input = Tensor::<4>::random(
            [shape.batch, shape.channels, shape.size, shape.size],
            Distribution::Default,
            device,
        );
        Self {
            tower,
            input,
            shape,
            sink: None,
        }
    }
}

impl ForwardWorkload for GroupNormWorkload {
    fn forward(&mut self) {
        self.sink = Some(self.tower.forward(self.input.clone()));
    }
    fn snapshot(&mut self) -> (Vec<f32>, usize) {
        let out = self.tower.forward(self.input.clone());
        let row = self.shape.size;
        (out.into_data().iter::<f32>().collect(), row)
    }
    fn describe(&self) -> String {
        format!("group-norm tower · {}", self.shape.describe())
    }
}

// --------------------------------------------------------------- gemm epilogue

struct GemmEpilogueWorkload {
    stack: GemmEpilogueStack,
    input: Tensor<2>,
    shape: GemmEpilogueShape,
    sink: Option<Tensor<2>>,
}

impl GemmEpilogueWorkload {
    fn new(config: &WorkloadConfig, device: &Device) -> Self {
        // 2-D, matmul-dominated, like the residual MLP and elementwise chain —
        // no clamp needed. Depth here is deliberately small (the family's
        // whole point is a near-empty plan space), so it is read straight from
        // the shared config rather than remapped the way the 4-D families
        // remap `depth` to a much larger conv-block count.
        let shape = GemmEpilogueShape {
            batch: config.batch,
            width: config.width,
            depth: config.depth,
        };
        let stack = shape.init(device);
        let input = Tensor::<2>::random([shape.batch, shape.width], Distribution::Default, device);
        Self {
            stack,
            input,
            shape,
            sink: None,
        }
    }
}

impl ForwardWorkload for GemmEpilogueWorkload {
    fn forward(&mut self) {
        self.sink = Some(self.stack.forward(self.input.clone()));
    }
    fn snapshot(&mut self) -> (Vec<f32>, usize) {
        let out = self.stack.forward(self.input.clone());
        let width = self.shape.width;
        (out.into_data().iter::<f32>().collect(), width)
    }
    fn describe(&self) -> String {
        format!("gemm epilogue · {}", self.shape.describe())
    }
}

// ---------------------------------------------------------- depthwise separable

struct DepthwiseSeparableWorkload {
    stack: DepthwiseSeparableStack,
    input: Tensor<4>,
    shape: DepthwiseSeparableShape,
    sink: Option<Tensor<4>>,
}

impl DepthwiseSeparableWorkload {
    fn new(config: &WorkloadConfig, device: &Device) -> Self {
        // Clamped like squeeze_excitation/ and group_norm/, and for the same
        // reason: the shared config's defaults are sized for the MLP's 2-D
        // tensors, and applying width 1024 as a spatial side length would
        // allocate a four-dimensional tensor far larger than intended.
        let shape = DepthwiseSeparableShape {
            batch: config.batch.min(32),
            size: config.width.min(64),
            channels: config.channels,
            depth: config.depth.min(6),
        };
        let stack = shape.init(device);
        let input = Tensor::<4>::random(
            [shape.batch, shape.channels, shape.size, shape.size],
            Distribution::Default,
            device,
        );
        Self {
            stack,
            input,
            shape,
            sink: None,
        }
    }
}

impl ForwardWorkload for DepthwiseSeparableWorkload {
    fn forward(&mut self) {
        self.sink = Some(self.stack.forward(self.input.clone()));
    }
    fn snapshot(&mut self) -> (Vec<f32>, usize) {
        let out = self.stack.forward(self.input.clone());
        let row = self.shape.size;
        (out.into_data().iter::<f32>().collect(), row)
    }
    fn describe(&self) -> String {
        format!("depthwise-separable · {}", self.shape.describe())
    }
}

// ============================================================ batch 2, 2026-08-24
//
// --------------------------------------------------------------- shared trunk
//
// Config mapped STRAIGHT THROUGH with no clamp, matching the batch-1 five and
// for the same reason recorded above them: these are 2-D families, so the
// oversizing hazard the 4-D adapters clamp against does not exist here, and
// the mirror hazard — a bare run at `WorkloadConfig::default()` being
// UNDERSIZED — cannot be fixed by a floor without breaking the sweeps whose
// whole job is to vary these fields. Shape the classification runs explicitly.

struct SharedTrunkWorkload {
    stack: SharedTrunkStack,
    input: Tensor<2>,
    shape: SharedTrunkShape,
    sink: Option<Tensor<2>>,
}

impl SharedTrunkWorkload {
    fn new(config: &WorkloadConfig, device: &Device) -> Self {
        let shape = SharedTrunkShape {
            batch: config.batch,
            width: config.width,
            heads: config.heads,
            expansion: config.expansion,
            depth: config.depth,
        };
        let stack = shape.init(device);
        let input = Tensor::<2>::random([shape.batch, shape.width], Distribution::Default, device);
        Self {
            stack,
            input,
            shape,
            sink: None,
        }
    }
}

impl ForwardWorkload for SharedTrunkWorkload {
    fn forward(&mut self) {
        self.sink = Some(self.stack.forward(self.input.clone()));
    }
    fn snapshot(&mut self) -> (Vec<f32>, usize) {
        let out = self.stack.forward(self.input.clone());
        let width = self.shape.width;
        (out.into_data().iter::<f32>().collect(), width)
    }
    fn describe(&self) -> String {
        format!("shared trunk · {}", self.shape.describe())
    }
}

// ----------------------------------------------------------------- llama_mini

struct LlamaMiniWorkload {
    stack: LlamaDecoderStack,
    input: Tensor<3>,
    shape: LlamaDecoderShape,
    sink: Option<Tensor<3>>,
}

impl LlamaMiniWorkload {
    fn new(config: &WorkloadConfig, device: &Device) -> Self {
        let raw_dim = config.width.clamp(16, 512);
        let num_heads = if raw_dim >= 64 {
            8
        } else if raw_dim >= 32 {
            4
        } else {
            2
        };
        let num_kv_heads = (num_heads / 4).max(1);
        // Round up to a multiple of `2 * num_heads` so `dim % num_heads == 0`
        // and `head_dim` is even for RoPE even on prime widths like 127 or 257.
        let align = num_heads * 2;
        let dim = raw_dim.div_ceil(align) * align;
        let hidden_dim = ((dim * 8) / 3).max(16);
        let shape = LlamaDecoderShape {
            batch: config.batch.min(64),
            seq: config.seq,
            dim,
            num_heads,
            num_kv_heads,
            hidden_dim,
            depth: config.depth.min(8),
            ..Default::default()
        };
        let stack = shape.init(device);
        let input = Tensor::<3>::random(
            [shape.batch, shape.seq, shape.dim],
            Distribution::Default,
            device,
        );
        Self {
            stack,
            input,
            shape,
            sink: None,
        }
    }
}

impl ForwardWorkload for LlamaMiniWorkload {
    fn forward(&mut self) {
        self.sink = Some(self.stack.forward(self.input.clone()));
    }
    fn snapshot(&mut self) -> (Vec<f32>, usize) {
        let out = self.stack.forward(self.input.clone());
        let dim = self.shape.dim;
        (out.into_data().iter::<f32>().collect(), dim)
    }
    fn describe(&self) -> String {
        format!("llama mini · {}", self.shape.describe())
    }
}

// ------------------------------------------------------------------ unet_tiny

struct UnetTinyWorkload {
    net: UnetSkipNet,
    input: Tensor<4>,
    shape: UnetSkipShape,
    sink: Option<Tensor<4>>,
}

impl UnetTinyWorkload {
    fn new(config: &WorkloadConfig, device: &Device) -> Self {
        let raw_size = config.width.clamp(8, 64);
        let size = (raw_size / 4) * 4;
        let shape = UnetSkipShape {
            batch: config.batch.min(32),
            size: size.max(8),
            channels: config.channels.max(4),
        };
        let net = shape.init(device);
        let input = Tensor::<4>::random(
            [shape.batch, shape.channels, shape.size, shape.size],
            Distribution::Default,
            device,
        );
        Self {
            net,
            input,
            shape,
            sink: None,
        }
    }
}

impl ForwardWorkload for UnetTinyWorkload {
    fn forward(&mut self) {
        self.sink = Some(self.net.forward(self.input.clone()));
    }
    fn snapshot(&mut self) -> (Vec<f32>, usize) {
        let out = self.net.forward(self.input.clone());
        let row = self.shape.size;
        (out.into_data().iter::<f32>().collect(), row)
    }
    fn describe(&self) -> String {
        format!("unet tiny · {}", self.shape.describe())
    }
}
