//! Sequence and language trainable models (Causal Attention LM, GPT-mini, LSTM-char).

use crate::forward::define_llama_decoder_block::{
    apply_rope_4d, build_causal_bias, build_rope_tables, repeat_kv_heads,
};
use burn::nn::{
    Dropout, DropoutConfig, Embedding, EmbeddingConfig, Gelu, LayerNorm, LayerNormConfig, Linear,
    LinearConfig, Lstm, LstmConfig, RmsNorm, RmsNormConfig,
    attention::{MhaInput, MultiHeadAttention, MultiHeadAttentionConfig},
};
use burn::prelude::*;
use burn::tensor::activation::{silu, softmax};

// ----------------------------------------------------- the language model

/// One causal self-attention block. No MLP sub-layer and no normalisation:
/// this mirrors `networks::attention`'s block, which is the shape the
/// intermediate-optimum result was measured on.
#[derive(Module, Debug)]
pub struct CausalAttentionBlock {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
}

impl CausalAttentionBlock {
    fn new(dim: usize, device: &Device) -> Self {
        Self {
            query: LinearConfig::new(dim, dim).init(device),
            key: LinearConfig::new(dim, dim).init(device),
            value: LinearConfig::new(dim, dim).init(device),
            output: LinearConfig::new(dim, dim).init(device),
        }
    }

    /// `mask` is additive: zero where a position may attend, a large negative
    /// number where it may not. Additive rather than a boolean fill because it
    /// keeps the graph a pure arithmetic chain — a `masked_fill` introduces a
    /// select, which is a different operation for the fusion engine to reason
    /// about and would move this graph further from the measured cell than the
    /// single add already does.
    fn forward(&self, x: Tensor<3>, mask: Tensor<3>, scale: f32) -> Tensor<3> {
        let q = self.query.forward(x.clone());
        let k = self.key.forward(x.clone());
        let v = self.value.forward(x);

        // [batch, seq, dim] @ [batch, dim, seq] -> [batch, seq, seq]
        let scores = q.matmul(k.swap_dims(1, 2)) * scale + mask;
        // Reduction over the final axis — the hard fusion boundary, and the
        // reason this architecture is the one with an interior optimum.
        let weights = softmax(scores, 2);
        let attended = weights.matmul(v);
        self.output.forward(attended)
    }
}

/// Character-level next-token language model over a stack of causal attention
/// blocks.
///
/// The intermediate cell. Token and position embeddings are separate lookups
/// summed before the stack, which is the standard shape; the position table is
/// what stops the model being permutation-invariant and therefore what makes
/// "the loss went down" mean it learned character order rather than character
/// frequency.
#[derive(Module, Debug)]
pub struct CharacterLanguageModel {
    token_embedding: Embedding,
    position_embedding: Embedding,
    blocks: Vec<CausalAttentionBlock>,
    head: Linear,
    /// 1/sqrt(dim). A plain `f32` field is a legal module member — burn treats
    /// the primitive types as empty-record constants — so this travels with the
    /// model rather than being recomputed at every call site.
    scale: f32,
}

impl CharacterLanguageModel {
    pub fn new(vocab: usize, dim: usize, seq: usize, depth: usize, device: &Device) -> Self {
        Self {
            token_embedding: EmbeddingConfig::new(vocab, dim).init(device),
            position_embedding: EmbeddingConfig::new(seq, dim).init(device),
            blocks: (0..depth)
                .map(|_| CausalAttentionBlock::new(dim, device))
                .collect(),
            head: LinearConfig::new(dim, vocab).init(device),
            scale: 1.0 / (dim as f32).sqrt(),
        }
    }

    /// `tokens` and `positions` are `[batch, seq]` integer ids; `mask` is the
    /// additive causal mask `[batch, seq, seq]`. Returns `[batch, seq, vocab]`
    /// raw logits — one next-character prediction per position.
    ///
    /// Positions and the mask are arguments rather than fields because a float
    /// tensor cannot be a module member (only the basic kinds are) and because
    /// both are constants of the run: the caller builds them once and hands the
    /// same tensors to every step, which is also what keeps the probe
    /// deterministic.
    pub fn forward(
        &self,
        tokens: Tensor<2, Int>,
        positions: Tensor<2, Int>,
        mask: Tensor<3>,
    ) -> Tensor<3> {
        let mut y =
            self.token_embedding.forward(tokens) + self.position_embedding.forward(positions);
        for block in &self.blocks {
            y = block.forward(y, mask.clone(), self.scale);
        }
        self.head.forward(y)
    }
}

/// The additive causal mask: `0` on and below the diagonal, a large negative
/// number above it.
///
/// Built on the host and uploaded once. `f32::NEG_INFINITY` is deliberately not
/// used: softmax of a row that is entirely `-inf` is `NaN`, and while the
/// causal mask never produces such a row today, `-1e9` costs nothing and cannot.
pub fn build_causal_mask(batch: usize, seq: usize, device: &Device) -> Tensor<3> {
    let mut values = vec![0.0f32; seq * seq];
    for row in 0..seq {
        for column in (row + 1)..seq {
            values[row * seq + column] = -1.0e9;
        }
    }
    // One row per batch member rather than a [1, seq, seq] broadcast: the
    // broadcast would be one more shape for the fusion engine to reason about,
    // and the memory is 2 MB at the shapes used here.
    let mut full = Vec::with_capacity(batch * seq * seq);
    for _ in 0..batch {
        full.extend_from_slice(&values);
    }
    Tensor::<3>::from_data(TensorData::new(full, [batch, seq, seq]), device)
}

/// `[[0, 1, 2, ...], ...]` — the position ids every step reuses.
pub fn build_position_ids(batch: usize, seq: usize, device: &Device) -> Tensor<2, Int> {
    let mut ids = Vec::with_capacity(batch * seq);
    for _ in 0..batch {
        ids.extend((0..seq as i32).collect::<Vec<i32>>());
    }
    Tensor::<2, Int>::from_data(TensorData::new(ids, [batch, seq]), device)
}

// ------------------------------------------------------------------ gpt_mini

/// One full pre-norm transformer block: `LN -> MHA -> residual -> LN -> MLP ->
/// residual`.
///
/// This is the shape the round is about. `networks/attention/` is a bare
/// `QK^T -> softmax -> @V -> proj` core with no normalisation, no MLP sub-layer
/// and no dropout; a real block wraps that core in four more things, and
/// whether the core's fusion behaviour survives the wrapping is the question.
///
/// # Comparability, stated exactly
///
/// This is a **superset** of the measured attention cell, not the same graph.
/// At `dim 256, seq 256, batch 8, 4 blocks` the core matches the v1 gate shape,
/// and the block adds two LayerNorms, a 4x MLP, a causal mask fill and dropout
/// nodes per block. Read a result here as being about a transformer block whose
/// core is the measured cell — never as a re-measurement of that cell.
/// # Burn ships a `TransformerEncoder`, and it was declined
///
/// `TransformerEncoderConfig::new(d_model, d_ff, n_heads, n_layers)` carries
/// `norm_first`, defaults its feed-forward activation to GELU, and takes the
/// same `mask_attn` — so with `norm_first = true` it is the same shape as the
/// block below, and using it would have been less code.
///
/// It was declined because this is a **fusion** study. The graph the engine
/// sees is the measured object, so it has to be one this file states rather
/// than one a framework module composes: the placement of dropout, whether the
/// residual takes the normalised or un-normalised input, and how many nodes sit
/// between the softmax and the projection are all things a measurement here
/// depends on and a library is free to change under a version bump.
///
/// Revival condition: if this project ever wants a result about *Burn's own*
/// transformer rather than about a transformer, the encoder is the right thing
/// to measure and this block is the wrong one.
#[derive(Module, Debug)]
pub struct TransformerBlock {
    norm_attention: LayerNorm,
    attention: MultiHeadAttention,
    norm_feedforward: LayerNorm,
    feedforward_in: Linear,
    feedforward_out: Linear,
    activation: Gelu,
    dropout: Dropout,
}

impl TransformerBlock {
    fn new(dim: usize, heads: usize, expansion: usize, dropout: f64, device: &Device) -> Self {
        Self {
            norm_attention: LayerNormConfig::new(dim).init(device),
            // Dropout is left ON at the configured probability. Burn applies it
            // to the RAW SCORES, before masking and before the softmax, which
            // is an unusual placement — it puts an elementwise multiply
            // immediately upstream of the reduction that this whole project's
            // intermediate results hinge on. Worth knowing when reading a plan.
            attention: MultiHeadAttentionConfig::new(dim, heads)
                .with_dropout(dropout)
                .init(device),
            norm_feedforward: LayerNormConfig::new(dim).init(device),
            feedforward_in: LinearConfig::new(dim, dim * expansion).init(device),
            feedforward_out: LinearConfig::new(dim * expansion, dim).init(device),
            activation: Gelu::new(),
            dropout: DropoutConfig::new(dropout).init(),
        }
    }

    /// `[batch, seq, dim]` -> `[batch, seq, dim]`.
    fn forward(&self, x: Tensor<3>, causal: Tensor<3, Bool>) -> Tensor<3> {
        // Pre-norm, which is what every modern transformer uses: it is what
        // makes a deep stack trainable without a warmup long enough to hide the
        // instability. The residual is added to the UN-normalised input.
        let normed = self.norm_attention.forward(x.clone());
        let attended = self
            .attention
            .forward(MhaInput::self_attn(normed).mask_attn(causal))
            .context;
        let x = x + self.dropout.forward(attended);

        let normed = self.norm_feedforward.forward(x.clone());
        let hidden = self.activation.forward(self.feedforward_in.forward(normed));
        let projected = self.feedforward_out.forward(hidden);
        x + self.dropout.forward(projected)
    }
}

/// A real transformer character language model.
#[derive(Module, Debug)]
pub struct GptMiniLanguageModel {
    token_embedding: Embedding,
    position_embedding: Embedding,
    embedding_dropout: Dropout,
    blocks: Vec<TransformerBlock>,
    norm_final: LayerNorm,
    head: Linear,
}

impl GptMiniLanguageModel {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vocab: usize,
        dim: usize,
        seq: usize,
        depth: usize,
        heads: usize,
        expansion: usize,
        dropout: f64,
        device: &Device,
    ) -> Self {
        Self {
            token_embedding: EmbeddingConfig::new(vocab, dim).init(device),
            position_embedding: EmbeddingConfig::new(seq, dim).init(device),
            embedding_dropout: DropoutConfig::new(dropout).init(),
            blocks: (0..depth)
                .map(|_| TransformerBlock::new(dim, heads, expansion, dropout, device))
                .collect(),
            // The final norm before the head, which every GPT-style model
            // carries and which is easy to leave out — without it the head
            // reads an un-normalised residual stream whose scale grows with
            // depth.
            norm_final: LayerNormConfig::new(dim).init(device),
            head: LinearConfig::new(dim, vocab).init(device),
        }
    }

    /// `[batch, seq]` token ids -> `[batch, seq, vocab]` raw logits.
    ///
    /// `causal` comes from Burn's `generate_autoregressive_mask`, where **true
    /// means masked out**. It is built once by the caller rather than per
    /// forward: it is a constant of the run, and rebuilding it each step would
    /// add an allocation and a graph node per step for no reason.
    pub fn forward(
        &self,
        tokens: Tensor<2, Int>,
        positions: Tensor<2, Int>,
        causal: Tensor<3, Bool>,
    ) -> Tensor<3> {
        let mut y = self.embedding_dropout.forward(
            self.token_embedding.forward(tokens) + self.position_embedding.forward(positions),
        );
        for block in &self.blocks {
            y = block.forward(y, causal.clone());
        }
        self.head.forward(self.norm_final.forward(y))
    }
}

// ----------------------------------------------------------------- lstm_char

/// A recurrent character language model — the genuinely different execution
/// shape in this repertoire.
///
/// # Hypothesis, recorded before measuring
///
/// **The strongest remaining structural hope for a no-fusion winner.** Every
/// other workload here is a wide feed-forward graph whose operations are
/// available to the fuser all at once. A recurrence is the opposite: the
/// timestep loop is a long dependency chain of small kernels, each waiting on
/// the last, so there is little parallel surface to weld and a fuser that
/// bundles aggressively may simply be lengthening the critical path.
///
/// Burn's `Lstm` is `batch_first` by default and returns **all** timesteps
/// alongside the final state, which is what a language model needs — one
/// prediction per position rather than one per sequence.
#[derive(Module, Debug)]
pub struct LstmCharLanguageModel {
    embedding: Embedding,
    layers: Vec<Lstm>,
    dropout: Dropout,
    head: Linear,
}

impl LstmCharLanguageModel {
    pub fn new(
        vocab: usize,
        embed: usize,
        hidden: usize,
        layers: usize,
        dropout: f64,
        device: &Device,
    ) -> Self {
        let mut stack = Vec::with_capacity(layers);
        let mut input_width = embed;
        for _ in 0..layers {
            // `new(d_input, d_hidden, bias)` — all three positional.
            stack.push(LstmConfig::new(input_width, hidden, true).init(device));
            input_width = hidden;
        }
        Self {
            embedding: EmbeddingConfig::new(vocab, embed).init(device),
            layers: stack,
            dropout: DropoutConfig::new(dropout).init(),
            head: LinearConfig::new(hidden, vocab).init(device),
        }
    }

    /// `[batch, seq]` token ids -> `[batch, seq, vocab]` raw logits.
    ///
    /// No positional embedding, deliberately: a recurrence carries order in its
    /// state, which is the whole reason it is a different execution shape.
    pub fn forward(&self, tokens: Tensor<2, Int>) -> Tensor<3> {
        let mut y = self.embedding.forward(tokens);
        for layer in &self.layers {
            // `None` starts from a zero state each batch. Carrying state across
            // batches would be truncated backpropagation through time, which is
            // a different training regime and would make each step depend on
            // the one before — so a step would stop being independent and the
            // arms could not be compared step for step.
            let (output, _final_state) = layer.forward(y, None);
            y = self.dropout.forward(output);
        }
        self.head.forward(y)
    }
}

// ----------------------------------------------------------------- llama_mini

/// One trainable Llama-style decoder block (`RMSNorm + RoPE + GQA + SwiGLU`).
#[derive(Module, Debug)]
pub struct LlamaDecoderBlock {
    norm_attn: RmsNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    norm_ffn: RmsNorm,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl LlamaDecoderBlock {
    fn new(
        dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        hidden_dim: usize,
        device: &Device,
    ) -> Self {
        assert!(dim.is_multiple_of(num_heads), "dim must divide num_heads");
        assert!(
            num_heads.is_multiple_of(num_kv_heads),
            "num_heads must divide num_kv_heads"
        );
        let head_dim = dim / num_heads;
        assert!(head_dim.is_multiple_of(2), "head_dim must be even for RoPE");
        let kv_dim = num_kv_heads * head_dim;
        Self {
            norm_attn: RmsNormConfig::new(dim).init(device),
            q_proj: LinearConfig::new(dim, dim).with_bias(false).init(device),
            k_proj: LinearConfig::new(dim, kv_dim).with_bias(false).init(device),
            v_proj: LinearConfig::new(dim, kv_dim).with_bias(false).init(device),
            o_proj: LinearConfig::new(dim, dim).with_bias(false).init(device),
            norm_ffn: RmsNormConfig::new(dim).init(device),
            gate_proj: LinearConfig::new(dim, hidden_dim)
                .with_bias(false)
                .init(device),
            up_proj: LinearConfig::new(dim, hidden_dim)
                .with_bias(false)
                .init(device),
            down_proj: LinearConfig::new(hidden_dim, dim)
                .with_bias(false)
                .init(device),
            num_heads,
            num_kv_heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
        }
    }

    fn forward(
        &self,
        x: Tensor<3>,
        cos: &Tensor<4>,
        sin: &Tensor<4>,
        causal_bias: &Tensor<4>,
    ) -> Tensor<3> {
        let [batch, seq, dim] = x.dims();
        let kv_repeat = self.num_heads / self.num_kv_heads;

        let residual = x.clone();
        let normed = self.norm_attn.forward(x);
        let q = self
            .q_proj
            .forward(normed.clone())
            .reshape([batch, seq, self.num_heads, self.head_dim])
            .swap_dims(1, 2);
        let k = self
            .k_proj
            .forward(normed.clone())
            .reshape([batch, seq, self.num_kv_heads, self.head_dim])
            .swap_dims(1, 2);
        let v = self
            .v_proj
            .forward(normed)
            .reshape([batch, seq, self.num_kv_heads, self.head_dim])
            .swap_dims(1, 2);

        let q = apply_rope_4d(q, cos, sin);
        let k = apply_rope_4d(k, cos, sin);
        let k = repeat_kv_heads(k, kv_repeat);
        let v = repeat_kv_heads(v, kv_repeat);

        let scores = q.matmul(k.swap_dims(2, 3)) * self.scale + causal_bias.clone();
        let attended = softmax(scores, 3)
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([batch, seq, dim]);

        let h = self.o_proj.forward(attended) + residual;

        let residual = h.clone();
        let normed_ffn = self.norm_ffn.forward(h);
        let gated =
            silu(self.gate_proj.forward(normed_ffn.clone())) * self.up_proj.forward(normed_ffn);
        self.down_proj.forward(gated) + residual
    }
}

/// Trainable modern LLM character decoder (`RMSNorm + RoPE + GQA + SwiGLU`).
///
/// Accepts arbitrary dynamic `[batch, seq]` token shapes because RoPE tables
/// and causal bias are constructed from the incoming sequence length.
#[derive(Module, Debug)]
pub struct LlamaMiniLanguageModel {
    token_embedding: Embedding,
    blocks: Vec<LlamaDecoderBlock>,
    norm_final: RmsNorm,
    head: Linear,
    head_dim: usize,
}

impl LlamaMiniLanguageModel {
    pub fn new(
        vocab: usize,
        dim: usize,
        depth: usize,
        num_heads: usize,
        num_kv_heads: usize,
        hidden_dim: usize,
        device: &Device,
    ) -> Self {
        let head_dim = dim / num_heads;
        Self {
            token_embedding: EmbeddingConfig::new(vocab, dim).init(device),
            blocks: (0..depth)
                .map(|_| LlamaDecoderBlock::new(dim, num_heads, num_kv_heads, hidden_dim, device))
                .collect(),
            norm_final: RmsNormConfig::new(dim).init(device),
            head: LinearConfig::new(dim, vocab).with_bias(false).init(device),
            head_dim,
        }
    }

    pub fn forward(&self, tokens: Tensor<2, Int>) -> Tensor<3> {
        let [_, seq] = tokens.dims();
        let device = tokens.device();
        let (cos, sin) = build_rope_tables(seq, self.head_dim, &device);
        let causal_bias = build_causal_bias(seq, &device);

        let mut h = self.token_embedding.forward(tokens);
        for block in &self.blocks {
            h = block.forward(h, &cos, &sin, &causal_bias);
        }
        self.head.forward(self.norm_final.forward(h))
    }
}
