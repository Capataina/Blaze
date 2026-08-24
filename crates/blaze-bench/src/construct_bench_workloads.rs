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

use crate::networks::{
    Architecture, AttentionBlockShape, ConvolutionalNetworkShape, DepthwiseSeparableShape,
    ElementwiseChainShape, GemmEpilogueShape, GroupNormTowerShape, ResidualStackShape,
    SqueezeExcitationShape,
};
use crate::run_workload_through_burn::BenchWorkload;
use burn::prelude::*;
use burn::tensor::Distribution;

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
        }
    }
}

/// The seed every workload is built under.
///
/// Fixed so weights are identical across candidates and across processes. Two
/// runs that differ because they are different networks would compare nothing,
/// and the difference would look exactly like a plan effect.
const WEIGHT_SEED: u64 = 0xB1A2E_5EED;

pub fn build(
    architecture: Architecture,
    config: &WorkloadConfig,
    device: &Device,
) -> Box<dyn BenchWorkload> {
    device.seed(WEIGHT_SEED);
    match architecture {
        Architecture::ResidualStack => Box::new(ResidualStackWorkload::new(config, device)),
        Architecture::ElementwiseChain => Box::new(ElementwiseChainWorkload::new(config, device)),
        Architecture::Attention => Box::new(AttentionWorkload::new(config, device)),
        Architecture::Convolutional => Box::new(ConvolutionalWorkload::new(config, device)),
        Architecture::SqueezeExcitation => Box::new(SqueezeExcitationWorkload::new(config, device)),
        Architecture::GroupNormTower => Box::new(GroupNormWorkload::new(config, device)),
        Architecture::GemmEpilogue => Box::new(GemmEpilogueWorkload::new(config, device)),
        Architecture::DepthwiseSeparable => Box::new(DepthwiseSeparableWorkload::new(config, device)),
    }
}

// ---------------------------------------------------------------- residual MLP

struct ResidualStackWorkload {
    model: crate::networks::mlp::ResidualStack,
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

impl BenchWorkload for ResidualStackWorkload {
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
    chain: crate::networks::elementwise::ElementwiseChain,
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
        let input = Tensor::<2>::random(
            [shape.batch, shape.width],
            Distribution::Default,
            device,
        );
        Self {
            chain,
            input,
            shape,
            sink: None,
        }
    }
}

impl BenchWorkload for ElementwiseChainWorkload {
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
    stack: crate::networks::attention::AttentionStack,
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

impl BenchWorkload for AttentionWorkload {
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
    net: crate::networks::convolutional::ConvolutionalNetwork,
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

impl BenchWorkload for ConvolutionalWorkload {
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
    stack: crate::networks::squeeze_excitation::SqueezeExcitationStack,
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

impl BenchWorkload for SqueezeExcitationWorkload {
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
    tower: crate::networks::group_norm::GroupNormTower,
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

impl BenchWorkload for GroupNormWorkload {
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
    stack: crate::networks::gemm_epilogue::GemmEpilogueStack,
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

impl BenchWorkload for GemmEpilogueWorkload {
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
    stack: crate::networks::depthwise_separable::DepthwiseSeparableStack,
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

impl BenchWorkload for DepthwiseSeparableWorkload {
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
