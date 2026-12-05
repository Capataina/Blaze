//! Modern Llama-style decoder block (`RMSNorm + RoPE + GQA + SwiGLU`).
//!
//! Covers the modern open-weights LLM operator mix absent from GPT-2:
//! single-pass RMSNorm (no mean-centring), rotary positional embeddings over
//! even/odd head pairs, Grouped-Query Attention (repeating KV heads across
//! query groups), and SwiGLU gated feed-forward (`down(silu(gate(x)) * up(x))`).

use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::Distribution;
use burn::tensor::activation::{silu, softmax};

/// Shape parameters for the forward-only Llama decoder stack.
#[derive(Debug, Clone)]
pub struct LlamaDecoderShape {
    pub batch: usize,
    pub seq: usize,
    pub dim: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub hidden_dim: usize,
    pub depth: usize,
    pub epsilon: f32,
}

impl Default for LlamaDecoderShape {
    fn default() -> Self {
        Self {
            batch: 8,
            seq: 256,
            dim: 256,
            num_heads: 8,
            num_kv_heads: 2,
            hidden_dim: 688,
            depth: 4,
            epsilon: 1e-5,
        }
    }
}

impl LlamaDecoderShape {
    pub fn describe(&self) -> String {
        format!(
            "[{}x{}x{}] -> (rmsnorm -> GQA({}q/{}kv)+RoPE + res -> rmsnorm -> SwiGLU[{}] + res) x{}",
            self.batch,
            self.seq,
            self.dim,
            self.num_heads,
            self.num_kv_heads,
            self.hidden_dim,
            self.depth
        )
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.batch == 0 || self.seq == 0 || self.dim == 0 || self.depth == 0 {
            return Err("batch, seq, dim, and depth must be non-zero".into());
        }
        if self.num_heads == 0 || self.num_kv_heads == 0 {
            return Err("num_heads and num_kv_heads must be non-zero".into());
        }
        if !self.dim.is_multiple_of(self.num_heads) {
            return Err(format!(
                "dim ({}) must be divisible by num_heads ({})",
                self.dim, self.num_heads
            ));
        }
        if !self.num_heads.is_multiple_of(self.num_kv_heads) {
            return Err(format!(
                "num_heads ({}) must be divisible by num_kv_heads ({})",
                self.num_heads, self.num_kv_heads
            ));
        }
        let head_dim = self.dim / self.num_heads;
        if !head_dim.is_multiple_of(2) {
            return Err(format!("head_dim ({head_dim}) must be even for RoPE"));
        }
        Ok(())
    }

    pub fn init(&self, device: &Device) -> LlamaDecoderStack {
        if let Err(why) = self.validate() {
            panic!("invalid llama_mini shape: {why}");
        }
        let head_dim = self.dim / self.num_heads;
        let kv_dim = self.num_kv_heads * head_dim;
        let blocks = (0..self.depth)
            .map(|_| LlamaForwardBlock {
                attn_gamma: Tensor::<3>::ones([1, 1, self.dim], device),
                ffn_gamma: Tensor::<3>::ones([1, 1, self.dim], device),
                q_proj: LinearConfig::new(self.dim, self.dim)
                    .with_bias(false)
                    .init(device),
                k_proj: LinearConfig::new(self.dim, kv_dim)
                    .with_bias(false)
                    .init(device),
                v_proj: LinearConfig::new(self.dim, kv_dim)
                    .with_bias(false)
                    .init(device),
                o_proj: LinearConfig::new(self.dim, self.dim)
                    .with_bias(false)
                    .init(device),
                gate_proj: LinearConfig::new(self.dim, self.hidden_dim)
                    .with_bias(false)
                    .init(device),
                up_proj: LinearConfig::new(self.dim, self.hidden_dim)
                    .with_bias(false)
                    .init(device),
                down_proj: LinearConfig::new(self.hidden_dim, self.dim)
                    .with_bias(false)
                    .init(device),
            })
            .collect();
        LlamaDecoderStack {
            blocks,
            final_gamma: Tensor::<3>::ones([1, 1, self.dim], device),
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            epsilon: self.epsilon,
        }
    }
}

struct LlamaForwardBlock {
    attn_gamma: Tensor<3>,
    ffn_gamma: Tensor<3>,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

pub struct LlamaDecoderStack {
    blocks: Vec<LlamaForwardBlock>,
    final_gamma: Tensor<3>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    epsilon: f32,
}

impl LlamaDecoderStack {
    /// Forward pass accepting any runtime `[batch, seq, dim]` shape.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [batch, seq, dim] = x.dims();
        let device = x.device();
        let (cos, sin) = build_rope_tables(seq, self.head_dim, &device);
        let mask = build_causal_bias(seq, &device);
        let kv_repeat = self.num_heads / self.num_kv_heads;

        let mut h = x;
        for block in &self.blocks {
            let residual = h.clone();
            let normed = rms_norm_3d(h, &block.attn_gamma, self.epsilon);

            let q = block
                .q_proj
                .forward(normed.clone())
                .reshape([batch, seq, self.num_heads, self.head_dim])
                .swap_dims(1, 2);
            let k = block
                .k_proj
                .forward(normed.clone())
                .reshape([batch, seq, self.num_kv_heads, self.head_dim])
                .swap_dims(1, 2);
            let v = block
                .v_proj
                .forward(normed)
                .reshape([batch, seq, self.num_kv_heads, self.head_dim])
                .swap_dims(1, 2);

            let q = apply_rope_4d(q, &cos, &sin);
            let k = apply_rope_4d(k, &cos, &sin);

            let k = repeat_kv_heads(k, kv_repeat);
            let v = repeat_kv_heads(v, kv_repeat);

            let scores = q.matmul(k.swap_dims(2, 3)) * self.scale + mask.clone();
            let attn = softmax(scores, 3)
                .matmul(v)
                .swap_dims(1, 2)
                .reshape([batch, seq, dim]);

            let h_attn = block.o_proj.forward(attn) + residual;

            let residual = h_attn.clone();
            let normed_ffn = rms_norm_3d(h_attn, &block.ffn_gamma, self.epsilon);
            let gated = silu(block.gate_proj.forward(normed_ffn.clone()))
                * block.up_proj.forward(normed_ffn);
            h = block.down_proj.forward(gated) + residual;
        }
        rms_norm_3d(h, &self.final_gamma, self.epsilon)
    }
}

/// Hand-rolled RMSNorm over axis 2 without extra dtype casts.
pub fn rms_norm_3d(x: Tensor<3>, gamma: &Tensor<3>, epsilon: f32) -> Tensor<3> {
    let rms = (x.clone().square().mean_dim(2) + epsilon).sqrt();
    x / rms * gamma.clone()
}

/// Build `[1, 1, seq, head_dim / 2]` cosine and sine RoPE frequency tables.
pub fn build_rope_tables(seq: usize, head_dim: usize, device: &Device) -> (Tensor<4>, Tensor<4>) {
    let half = head_dim / 2;
    let mut cos_vals = Vec::with_capacity(seq * half);
    let mut sin_vals = Vec::with_capacity(seq * half);
    for pos in 0..seq {
        for i in 0..half {
            let exponent = (2 * i) as f32 / head_dim as f32;
            let theta = (pos as f32) / 10_000.0_f32.powf(exponent);
            cos_vals.push(theta.cos());
            sin_vals.push(theta.sin());
        }
    }
    let cos = Tensor::<4>::from_data(TensorData::new(cos_vals, [1, 1, seq, half]), device);
    let sin = Tensor::<4>::from_data(TensorData::new(sin_vals, [1, 1, seq, half]), device);
    (cos, sin)
}

/// Apply rotary positional embedding to `[batch, heads, seq, head_dim]`.
pub fn apply_rope_4d(x: Tensor<4>, cos: &Tensor<4>, sin: &Tensor<4>) -> Tensor<4> {
    let [batch, heads, seq, head_dim] = x.dims();
    let half = head_dim / 2;
    let x_first = x.clone().slice([0..batch, 0..heads, 0..seq, 0..half]);
    let x_second = x.slice([0..batch, 0..heads, 0..seq, half..head_dim]);
    let rot_first = x_first.clone() * cos.clone() - x_second.clone() * sin.clone();
    let rot_second = x_first * sin.clone() + x_second * cos.clone();
    Tensor::cat(vec![rot_first, rot_second], 3)
}

/// Repeat `[batch, kv_heads, seq, head_dim]` across `repeat` query heads per group.
pub fn repeat_kv_heads(x: Tensor<4>, repeat: usize) -> Tensor<4> {
    if repeat == 1 {
        return x;
    }
    let [batch, kv_heads, seq, head_dim] = x.dims();
    x.unsqueeze_dim::<5>(2)
        .repeat_dim(2, repeat)
        .reshape([batch, kv_heads * repeat, seq, head_dim])
}

/// Additive `[1, 1, seq, seq]` causal mask (`0` on/below diagonal, `-1e9` above).
pub fn build_causal_bias(seq: usize, device: &Device) -> Tensor<4> {
    let mut vals = vec![0.0f32; seq * seq];
    for r in 0..seq {
        for c in (r + 1)..seq {
            vals[r * seq + c] = -1.0e9;
        }
    }
    Tensor::<4>::from_data(TensorData::new(vals, [1, 1, seq, seq]), device)
}

/// Convenience helper for forward tests building random `[batch, seq, dim]` inputs.
pub fn random_decoder_input(shape: &LlamaDecoderShape, device: &Device) -> Tensor<3> {
    Tensor::<3>::random(
        [shape.batch, shape.seq, shape.dim],
        Distribution::Default,
        device,
    )
}
