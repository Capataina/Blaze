//! Per-architecture factory instantiating trainable models, datasets, optimisers, and schedules.

use super::adapt_image_workloads::{AutoencoderWorkload, MnistWorkload};
use super::adapt_text_workloads::{
    CharacterModelInputs, CharacterModelWorkload, LanguageModelWorkload,
};
use super::{
    AUTOENCODER_WIDTHS, CONTRASTIVE_DEPTH, CONTRASTIVE_EMBED, CONTRASTIVE_WIDTH,
    CONVOLUTIONAL_CHANNELS, GEMM_DEPTH, GEMM_WIDTH, GPT_DEPTH, GPT_DIM, GPT_DROPOUT, GPT_EXPANSION,
    GPT_HEADS, GPT_SEQ, LANGUAGE_MODEL_DEPTH, LANGUAGE_MODEL_DIM, LANGUAGE_MODEL_SEQ, LLAMA_DEPTH,
    LLAMA_DIM, LLAMA_HEADS, LLAMA_HIDDEN, LLAMA_KV_HEADS, LLAMA_SEQ, LSTM_DROPOUT, LSTM_EMBED,
    LSTM_HIDDEN, LSTM_LAYERS, LSTM_SEQ, MOE_DEPTH, MOE_EXPANSION, MOE_EXPERTS, MOE_WIDTH,
    RESIDUAL_DEPTH, RESIDUAL_EXPANSION, RESIDUAL_WIDTH, RESNET_STEM_CHANNELS, RESNET_WIDTHS,
    TrainableWorkload, UNET_BASE_CHANNELS, autoencoder_layer_widths, batch_size,
    default_learning_rate, label_smoothing_for, resnet_convolution_count,
};
use crate::training::load_training_datasets::{
    self, DeterministicSampler, MNIST_IMAGES_HELD, TextCorpus,
};
use crate::training::models::{
    CharacterLanguageModel, GptMiniLanguageModel, LlamaMiniLanguageModel, LstmCharLanguageModel,
    MNIST_PIXELS, MnistAutoencoder, MnistContrastiveClassifier, MnistConvolutionalClassifier,
    MnistGemmTowerClassifier, MnistMoeClassifier, MnistResidualClassifier, MnistUnetReconstructor,
    ResnetMiniClassifier, build_causal_mask, build_position_ids, max_useful_pooling_depth,
};
use crate::training::parse_training_cli_args::{TrainingArchitecture, TrainingArguments};
use crate::training::schedule_learning_rate::{LearningRateSchedule, ScheduleKind};
use burn::nn::attention::generate_autoregressive_mask;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::momentum::MomentumConfig;
use burn::optim::{AdamConfig, AdamWConfig, SgdConfig};
use burn::prelude::*;

const PROBE_STREAM_SALT: u64 = 0xA5A5_1234_C0FF_EE01;

/// Build the workload named by the arguments.
///
/// `device` is the plain device the caller already holds; the autodiff device
/// is derived here so no caller can forget to derive it, and so nobody can call
/// `autodiff()` twice on one device, which panics.
pub fn build(
    arguments: &TrainingArguments,
    device: &Device,
) -> Result<(Box<dyn TrainableWorkload>, LearningRateSchedule), String> {
    let training_device = device.clone().autodiff();
    training_device.seed(arguments.seed);
    // The plain device is seeded identically so that anything constructed on it
    // — currently only probe inputs, which are gathered rather than sampled —
    // cannot become a second source of divergence between the arms.
    device.seed(arguments.seed);

    let batch = batch_size(arguments.architecture);
    // Resolved once. `--lr` always wins; this is what it overrides.
    let learning_rate = arguments
        .learning_rate
        .unwrap_or_else(|| default_learning_rate(arguments.architecture));

    match arguments.architecture {
        TrainingArchitecture::Cnn
        | TrainingArchitecture::Mlp
        | TrainingArchitecture::Contrastive
        | TrainingArchitecture::Gemm
        | TrainingArchitecture::Moe
        | TrainingArchitecture::ResnetMini
        | TrainingArchitecture::Autoencoder => {
            let corpus = load_training_datasets::load_mnist_training_images(MNIST_IMAGES_HELD);
            if corpus.count == 0 {
                return Err("MNIST loaded zero images".into());
            }
            // A fixed batch, taken from a separate sampler seeded off the run's
            // seed. Separate so that adding a probe cannot shift the training
            // stream — the two arms must draw the same training batches whether
            // or not verification ever fires.
            let probe_indices = DeterministicSampler::new(arguments.seed ^ PROBE_STREAM_SALT)
                .indices(batch, corpus.count);
            let (probe_pixels, _) = corpus.gather(&probe_indices);
            let probe_pixels = Tensor::<2>::from_data(
                TensorData::new(probe_pixels, [batch, MNIST_PIXELS]),
                device,
            );

            let optimiser = AdamConfig::new().init();
            let sampler = DeterministicSampler::new(arguments.seed);
            // `with_smoothing(None)` is the plain cross-entropy every arm
            // before the production round used; only `resnet_mini` asks for a
            // value. Built here so all five classification arms share one
            // construction rather than five that could drift.
            let classification_loss = CrossEntropyLossConfig::new()
                .with_smoothing(label_smoothing_for(arguments.architecture))
                .init(&training_device);

            // ---------------------------------------- the production round
            //
            // Both of these build their own optimiser and schedule, so neither
            // goes through the macro below: a real vision net trains with SGD
            // and momentum on a step-decayed rate, and an autoencoder has a
            // different loss entirely.
            if arguments.architecture == TrainingArchitecture::Autoencoder {
                let model = MnistAutoencoder::new(&AUTOENCODER_WIDTHS, &training_device);
                let widths = autoencoder_layer_widths(&AUTOENCODER_WIDTHS)
                    .iter()
                    .map(|w| w.to_string())
                    .collect::<Vec<_>>()
                    .join("-");
                return Ok((
                    Box::new(AutoencoderWorkload {
                        model: Some(model),
                        optimiser: AdamWConfig::new().with_weight_decay(0.01).init(),
                        corpus,
                        sampler,
                        batch,
                        device: training_device,
                        probe_pixels,
                        label: format!(
                            "autoencoder on MNIST · [{batch}x{MNIST_PIXELS}] -> {widths}, \
                             MSE reconstruction"
                        ),
                        shape: vec![
                            ("batch".into(), batch.to_string()),
                            ("layer_widths".into(), widths),
                            ("objective".into(), "mse-reconstruction".into()),
                            ("optimiser".into(), "adamw wd=0.01".into()),
                        ],
                    }) as Box<dyn TrainableWorkload>,
                    LearningRateSchedule::fixed(learning_rate),
                ));
            }

            if arguments.architecture == TrainingArchitecture::ResnetMini {
                let model = ResnetMiniClassifier::new(
                    RESNET_STEM_CHANNELS,
                    &RESNET_WIDTHS,
                    &training_device,
                );
                let widths = RESNET_WIDTHS
                    .iter()
                    .map(|w| w.to_string())
                    .collect::<Vec<_>>()
                    .join("-");
                // SGD with momentum, which is what a residual vision net is
                // actually trained with. `with_momentum` takes an Option here,
                // unlike AdamW's bare-f32 weight decay — the two optimiser
                // configs in this framework do not share a shape.
                let optimiser = SgdConfig::new()
                    .with_momentum(Some(MomentumConfig::new()))
                    .init();
                let schedule = LearningRateSchedule {
                    kind: ScheduleKind::StepDecay {
                        every: 400,
                        decay: 0.5,
                    },
                    peak: learning_rate,
                    warmup_steps: 0,
                    horizon: 2_000,
                    floor_fraction: 0.01,
                };
                return Ok((
                    Box::new(MnistWorkload {
                        model: Some(model),
                        optimiser,
                        corpus,
                        sampler,
                        batch,
                        device: training_device,
                        loss: classification_loss,
                        probe_pixels,
                        label: format!(
                            "resnet_mini on MNIST · [{batch}x1x28x28] -> stem{RESNET_STEM_CHANNELS} \
                             -> (conv-bn-relu x2 + skip) stages {widths} -> gap -> 10"
                        ),
                        shape: vec![
                            ("batch".into(), batch.to_string()),
                            ("stem_channels".into(), RESNET_STEM_CHANNELS.to_string()),
                            ("stage_widths".into(), widths),
                            (
                                "convolutions".into(),
                                resnet_convolution_count(RESNET_STEM_CHANNELS, &RESNET_WIDTHS)
                                    .to_string(),
                            ),
                            (
                                "label_smoothing".into(),
                                label_smoothing_for(arguments.architecture)
                                    .map(|v| v.to_string())
                                    .unwrap_or_else(|| "none".into()),
                            ),
                            ("optimiser".into(), "sgd momentum=0.9".into()),
                        ],
                    }) as Box<dyn TrainableWorkload>,
                    schedule,
                ));
            }

            // One local macro rather than three more copies of the struct
            // literal. It serves the three no-fusion-hunt arms below; the cnn
            // and mlp arms further down still write theirs out, deliberately
            // untouched by this change. Every MNIST-shaped body reaches the
            // SAME training step —
            // gather, forward, cross-entropy, backward, Adam — which is what
            // makes these three new architectures comparable with the two that
            // came before rather than five separately-written programs.
            macro_rules! mnist_workload {
                ($model:expr, $label:expr, $shape:expr) => {
                    Ok((
                        Box::new(MnistWorkload {
                            model: Some($model),
                            optimiser,
                            corpus,
                            sampler,
                            batch,
                            device: training_device,
                            loss: classification_loss,
                            probe_pixels,
                            label: $label,
                            shape: $shape,
                        }) as Box<dyn TrainableWorkload>,
                        // Every workload predating the production round trained at
                        // a constant rate, and their numbers must not move because
                        // the schedule module appeared.
                        LearningRateSchedule::fixed(learning_rate),
                    ))
                };
            }

            if arguments.architecture == TrainingArchitecture::Contrastive {
                let model = MnistContrastiveClassifier::new(
                    CONTRASTIVE_WIDTH,
                    CONTRASTIVE_EMBED,
                    CONTRASTIVE_DEPTH,
                    &training_device,
                );
                return mnist_workload!(
                    model,
                    format!(
                        "contrastive on MNIST · [{batch}x{MNIST_PIXELS}] -> trunk{CONTRASTIVE_WIDTH} \
                         -> (proj->{CONTRASTIVE_EMBED}, p@pT [{batch}x{batch}], softmax dim1, @p, \
                         proj->{CONTRASTIVE_WIDTH}, +res) x{CONTRASTIVE_DEPTH} -> 10"
                    ),
                    vec![
                        ("batch".into(), batch.to_string()),
                        ("width".into(), CONTRASTIVE_WIDTH.to_string()),
                        ("embed".into(), CONTRASTIVE_EMBED.to_string()),
                        ("depth".into(), CONTRASTIVE_DEPTH.to_string()),
                    ]
                );
            }
            if arguments.architecture == TrainingArchitecture::Gemm {
                let model = MnistGemmTowerClassifier::new(GEMM_WIDTH, GEMM_DEPTH, &training_device);
                return mnist_workload!(
                    model,
                    format!(
                        "gemm tower on MNIST · [{batch}x{MNIST_PIXELS}] -> \
                         (matmul{GEMM_WIDTH}->relu) x{GEMM_DEPTH} -> matmul -> 10"
                    ),
                    vec![
                        ("batch".into(), batch.to_string()),
                        ("width".into(), GEMM_WIDTH.to_string()),
                        ("depth".into(), GEMM_DEPTH.to_string()),
                    ]
                );
            }
            if arguments.architecture == TrainingArchitecture::Moe {
                // The one swept axis on these three. `None` keeps 4, the
                // measured cell; the bench's E=2/4/8 all classify intermediate
                // with the winning cut set invariant across them.
                let experts = arguments.experts.unwrap_or(MOE_EXPERTS);
                let model = MnistMoeClassifier::new(
                    MOE_WIDTH,
                    experts,
                    MOE_EXPANSION,
                    MOE_DEPTH,
                    &training_device,
                );
                return mnist_workload!(
                    model,
                    format!(
                        "moe on MNIST · [{batch}x{MNIST_PIXELS}] -> (gate->softmax[{experts}] -> \
                         {experts} x(Linear x{MOE_EXPANSION} -> Gelu -> Linear) -> weighted sum \
                         + res) x{MOE_DEPTH} @ {MOE_WIDTH}w -> 10"
                    ),
                    vec![
                        ("batch".into(), batch.to_string()),
                        ("width".into(), MOE_WIDTH.to_string()),
                        ("experts".into(), experts.to_string()),
                        ("expansion".into(), MOE_EXPANSION.to_string()),
                        ("depth".into(), MOE_DEPTH.to_string()),
                    ]
                );
            }

            if arguments.architecture == TrainingArchitecture::Cnn {
                let depth = max_useful_pooling_depth(28);
                let model = MnistConvolutionalClassifier::new(
                    CONVOLUTIONAL_CHANNELS,
                    depth,
                    &training_device,
                );
                Ok((
                    Box::new(MnistWorkload {
                        model: Some(model),
                        optimiser,
                        corpus,
                        sampler,
                        batch,
                        device: training_device,
                        loss: classification_loss,
                        probe_pixels,
                        label: format!(
                            "cnn on MNIST · [{batch}x1x28x28] -> (conv3x3 -> relu -> pool2) x{depth} \
                         @ {CONVOLUTIONAL_CHANNELS}ch -> 10"
                        ),
                        // `depth` is the CLAMPED value, not a requested one — the
                        // whole reason the workload reports its own shape.
                        shape: vec![
                            ("batch".into(), batch.to_string()),
                            ("channels".into(), CONVOLUTIONAL_CHANNELS.to_string()),
                            ("depth".into(), depth.to_string()),
                        ],
                    }),
                    LearningRateSchedule::fixed(learning_rate),
                ))
            } else {
                // The screen axis. `None` keeps 1025, which is the measured
                // cell; the alternative — defaulting to a rounder number —
                // would move the workload into a different fusion class with
                // nothing reporting that it had happened.
                let width = arguments.hidden_width.unwrap_or(RESIDUAL_WIDTH);
                let model = MnistResidualClassifier::new(
                    width,
                    RESIDUAL_EXPANSION,
                    RESIDUAL_DEPTH,
                    &training_device,
                );
                Ok((
                    Box::new(MnistWorkload {
                        model: Some(model),
                        optimiser,
                        corpus,
                        sampler,
                        batch,
                        device: training_device,
                        loss: classification_loss,
                        probe_pixels,
                        label: format!(
                            "mlp on MNIST · [{batch}x{MNIST_PIXELS}] -> [{width} \
                         x{RESIDUAL_EXPANSION} residual block]x{RESIDUAL_DEPTH} -> 10"
                        ),
                        shape: vec![
                            ("batch".into(), batch.to_string()),
                            ("hidden_width".into(), width.to_string()),
                            ("expansion".into(), RESIDUAL_EXPANSION.to_string()),
                            ("depth".into(), RESIDUAL_DEPTH.to_string()),
                        ],
                    }),
                    LearningRateSchedule::fixed(learning_rate),
                ))
            }
        }
        TrainingArchitecture::GptMini | TrainingArchitecture::LstmChar => {
            let is_gpt = arguments.architecture == TrainingArchitecture::GptMini;
            let seq = if is_gpt { GPT_SEQ } else { LSTM_SEQ };
            let corpus = load_character_corpus_checked(arguments, seq)?;
            let vocab = corpus.vocab;

            // The causal mask, from Burn's own helper. TRUE MEANS MASKED OUT —
            // verified in the vendored source rather than assumed, because the
            // opposite convention would train the model to predict the token it
            // was just given and the loss would collapse toward zero while
            // every pass line still read green.
            // Built at full size for the transformer and at minimum size for
            // the recurrence, which reads neither. A `[16, 128, 128]` bool mask
            // and its position ids were previously constructed twice — once for
            // training and once for the probe — and then discarded by
            // `LstmCharLanguageModel::logits`, which takes `_aux`. Two device
            // allocations for nothing.
            let aux_batch = if is_gpt { batch } else { 1 };
            let aux_seq = if is_gpt { seq } else { 1 };
            let inputs = CharacterModelInputs {
                positions: build_position_ids(aux_batch, aux_seq, &training_device),
                causal: generate_autoregressive_mask(aux_batch, aux_seq, &training_device),
            };
            let probe_inputs = CharacterModelInputs {
                positions: build_position_ids(aux_batch, aux_seq, device),
                causal: generate_autoregressive_mask(aux_batch, aux_seq, device),
            };

            let probe_starts = DeterministicSampler::new(arguments.seed ^ PROBE_STREAM_SALT)
                .indices(batch, corpus.len());
            let (probe_ids, _) = corpus.gather(&probe_starts, seq);
            let probe_tokens =
                Tensor::<2, Int>::from_data(TensorData::new(probe_ids, [batch, seq]), device);

            // Label smoothing on the transformer, as a real language model is
            // trained; the recurrent model is left plain so the two differ in
            // architecture rather than in two things at once. Bound to a name
            // so the trace reports the value that was used rather than a
            // literal repeated beside it.
            let smoothing = if is_gpt { Some(0.1f32) } else { None };
            let loss = CrossEntropyLossConfig::new()
                .with_smoothing(smoothing)
                .init(&training_device);
            let smoothing_label = smoothing
                .map(|v| v.to_string())
                .unwrap_or_else(|| "none".into());
            let sampler = DeterministicSampler::new(arguments.seed);

            if is_gpt {
                let model = GptMiniLanguageModel::new(
                    vocab,
                    GPT_DIM,
                    seq,
                    GPT_DEPTH,
                    GPT_HEADS,
                    GPT_EXPANSION,
                    GPT_DROPOUT,
                    &training_device,
                );
                // Cosine with linear warmup, the transformer's schedule. The
                // horizon is fixed here and NOT taken from the run's length —
                // see `schedule_learning_rate` for why that distinction is what
                // keeps the three arms computing the same gradients.
                let schedule = LearningRateSchedule {
                    kind: ScheduleKind::CosineWithWarmup,
                    peak: learning_rate,
                    warmup_steps: 100,
                    horizon: 2_000,
                    floor_fraction: 0.1,
                };
                return Ok((
                    Box::new(CharacterModelWorkload {
                        model: Some(model),
                        optimiser: AdamWConfig::new().with_weight_decay(0.01).init(),
                        loss,
                        sampler,
                        batch,
                        seq,
                        vocab,
                        device: training_device,
                        inputs,
                        probe_tokens,
                        probe_inputs,
                        label: format!(
                            "gpt_mini on tiny-Shakespeare · [{batch}x{seq}] -> (LN -> MHA{GPT_HEADS}h \
                             -> res -> LN -> MLP x{GPT_EXPANSION} -> res) x{GPT_DEPTH} @ {GPT_DIM}d \
                             -> {vocab} chars"
                        ),
                        shape: vec![
                            ("batch".into(), batch.to_string()),
                            ("seq".into(), seq.to_string()),
                            ("model_dim".into(), GPT_DIM.to_string()),
                            ("heads".into(), GPT_HEADS.to_string()),
                            ("depth".into(), GPT_DEPTH.to_string()),
                            ("dropout".into(), GPT_DROPOUT.to_string()),
                            ("label_smoothing".into(), smoothing_label),
                            ("optimiser".into(), "adamw wd=0.01".into()),
                            ("vocab".into(), vocab.to_string()),
                        ],
                        corpus,
                    }) as Box<dyn TrainableWorkload>,
                    schedule,
                ));
            }

            let model = LstmCharLanguageModel::new(
                vocab,
                LSTM_EMBED,
                LSTM_HIDDEN,
                LSTM_LAYERS,
                LSTM_DROPOUT,
                &training_device,
            );
            Ok((
                Box::new(CharacterModelWorkload {
                    model: Some(model),
                    optimiser: AdamWConfig::new().with_weight_decay(0.01).init(),
                    loss,
                    sampler,
                    batch,
                    seq,
                    vocab,
                    device: training_device,
                    inputs,
                    probe_tokens,
                    probe_inputs,
                    label: format!(
                        "lstm_char on tiny-Shakespeare · [{batch}x{seq}] -> embed{LSTM_EMBED} -> \
                         LSTM x{LSTM_LAYERS} @ {LSTM_HIDDEN}h -> {vocab} chars"
                    ),
                    shape: vec![
                        ("batch".into(), batch.to_string()),
                        ("seq".into(), seq.to_string()),
                        ("embed".into(), LSTM_EMBED.to_string()),
                        ("hidden".into(), LSTM_HIDDEN.to_string()),
                        ("layers".into(), LSTM_LAYERS.to_string()),
                        ("dropout".into(), LSTM_DROPOUT.to_string()),
                        ("optimiser".into(), "adamw wd=0.01".into()),
                        ("vocab".into(), vocab.to_string()),
                    ],
                    corpus,
                }) as Box<dyn TrainableWorkload>,
                LearningRateSchedule::fixed(learning_rate),
            ))
        }
        TrainingArchitecture::Attention => {
            let corpus = load_character_corpus_checked(arguments, LANGUAGE_MODEL_SEQ)?;
            let seq = LANGUAGE_MODEL_SEQ;
            let vocab = corpus.vocab;

            // The screen axis. 256 is the measured cell; 257 and 384 are the
            // candidates. 384 is divisible by 128 and still refused fusion
            // forward-only, which is why this is a separate axis from the
            // MLP's alignment one rather than the same finding twice.
            let dim = arguments.model_dim.unwrap_or(LANGUAGE_MODEL_DIM);
            let model = CharacterLanguageModel::new(
                vocab,
                dim,
                seq,
                LANGUAGE_MODEL_DEPTH,
                &training_device,
            );

            let positions = build_position_ids(batch, seq, &training_device);
            let mask = build_causal_mask(batch, seq, &training_device);

            let probe_starts = DeterministicSampler::new(arguments.seed ^ PROBE_STREAM_SALT)
                .indices(batch, corpus.len());
            let (probe_inputs, _) = corpus.gather(&probe_starts, seq);
            let probe_tokens =
                Tensor::<2, Int>::from_data(TensorData::new(probe_inputs, [batch, seq]), device);

            Ok((
                Box::new(LanguageModelWorkload {
                    model: Some(model),
                    optimiser: AdamConfig::new().init(),
                    sampler: DeterministicSampler::new(arguments.seed),
                    batch,
                    seq,
                    vocab,
                    device: training_device,
                    positions,
                    mask,
                    probe_tokens,
                    probe_positions: build_position_ids(batch, seq, device),
                    probe_mask: build_causal_mask(batch, seq, device),
                    label: format!(
                        "attention LM on tiny-Shakespeare · [{batch}x{seq}] -> \
                     (causal QK^T, scale, softmax, @V, proj) x{LANGUAGE_MODEL_DEPTH} \
                     @ {dim}d -> {vocab} chars"
                    ),
                    shape: vec![
                        ("batch".into(), batch.to_string()),
                        ("seq".into(), seq.to_string()),
                        ("model_dim".into(), dim.to_string()),
                        ("depth".into(), LANGUAGE_MODEL_DEPTH.to_string()),
                        ("vocab".into(), vocab.to_string()),
                    ],
                    corpus,
                }),
                LearningRateSchedule::fixed(learning_rate),
            ))
        }
        TrainingArchitecture::LlamaMini => {
            let corpus = load_character_corpus_checked(arguments, LLAMA_SEQ)?;
            let seq = LLAMA_SEQ;
            let vocab = corpus.vocab;
            let model = LlamaMiniLanguageModel::new(
                vocab,
                LLAMA_DIM,
                LLAMA_DEPTH,
                LLAMA_HEADS,
                LLAMA_KV_HEADS,
                LLAMA_HIDDEN,
                &training_device,
            );
            let probe_starts = DeterministicSampler::new(arguments.seed ^ PROBE_STREAM_SALT)
                .indices(batch, corpus.len());
            let (probe_inputs, _) = corpus.gather(&probe_starts, seq);
            let probe_tokens =
                Tensor::<2, Int>::from_data(TensorData::new(probe_inputs, [batch, seq]), device);

            Ok((
                Box::new(CharacterModelWorkload {
                    model: Some(model),
                    optimiser: AdamWConfig::new().with_weight_decay(0.01).init(),
                    loss: CrossEntropyLossConfig::new().init(&training_device),
                    sampler: DeterministicSampler::new(arguments.seed),
                    batch,
                    seq,
                    vocab,
                    device: training_device.clone(),
                    inputs: CharacterModelInputs {
                        positions: build_position_ids(batch, seq, &training_device),
                        causal: generate_autoregressive_mask(batch, seq, &training_device),
                    },
                    probe_tokens,
                    probe_inputs: CharacterModelInputs {
                        positions: build_position_ids(batch, seq, device),
                        causal: generate_autoregressive_mask(batch, seq, device),
                    },
                    label: format!(
                        "llama_mini on tiny-Shakespeare · [{batch}x{seq}] -> \
                         (RMSNorm + RoPE + GQA {LLAMA_HEADS}q/{LLAMA_KV_HEADS}kv + SwiGLU[{LLAMA_HIDDEN}]) \
                         x{LLAMA_DEPTH} @ {LLAMA_DIM}d -> {vocab} chars · AdamW"
                    ),
                    shape: vec![
                        ("batch".into(), batch.to_string()),
                        ("seq".into(), seq.to_string()),
                        ("model_dim".into(), LLAMA_DIM.to_string()),
                        ("depth".into(), LLAMA_DEPTH.to_string()),
                        ("heads".into(), LLAMA_HEADS.to_string()),
                        ("kv_heads".into(), LLAMA_KV_HEADS.to_string()),
                        ("hidden_dim".into(), LLAMA_HIDDEN.to_string()),
                        ("optimiser".into(), "adamw wd=0.01".into()),
                        ("vocab".into(), vocab.to_string()),
                    ],
                    corpus,
                }) as Box<dyn TrainableWorkload>,
                LearningRateSchedule {
                    kind: ScheduleKind::CosineWithWarmup,
                    peak: learning_rate,
                    warmup_steps: 100,
                    horizon: 2_000,
                    floor_fraction: 0.1,
                },
            ))
        }
        TrainingArchitecture::UnetTiny => {
            let corpus = load_training_datasets::load_mnist_training_images(MNIST_IMAGES_HELD);
            let model = MnistUnetReconstructor::new(UNET_BASE_CHANNELS, &training_device);
            let probe_indices = DeterministicSampler::new(arguments.seed ^ PROBE_STREAM_SALT)
                .indices(batch, corpus.count);
            let (probe_pixels, _) = corpus.gather(&probe_indices);
            let probe_pixels = Tensor::<2>::from_data(
                TensorData::new(probe_pixels, [batch, MNIST_PIXELS]),
                device,
            );
            Ok((
                Box::new(AutoencoderWorkload {
                    model: Some(model),
                    optimiser: AdamWConfig::new().with_weight_decay(1e-4).init(),
                    corpus,
                    sampler: DeterministicSampler::new(arguments.seed),
                    batch,
                    device: training_device,
                    probe_pixels,
                    label: format!(
                        "unet_tiny on MNIST · [{batch}x1x28x28] -> skip-concat U-Net \
                         ({UNET_BASE_CHANNELS}→{}→{}) -> MSE · AdamW",
                        UNET_BASE_CHANNELS * 2,
                        UNET_BASE_CHANNELS * 4
                    ),
                    shape: vec![
                        ("batch".into(), batch.to_string()),
                        ("base_channels".into(), UNET_BASE_CHANNELS.to_string()),
                        ("loss".into(), "mse".into()),
                        ("optimiser".into(), "adamw wd=1e-4".into()),
                    ],
                }) as Box<dyn TrainableWorkload>,
                LearningRateSchedule::fixed(learning_rate),
            ))
        }
    }
}

/// Load the character corpus and refuse one too short to draw a window from.
///
/// A corpus shorter than `seq + 1` makes every batch element the same clamped
/// window, which trains perfectly happily on one sentence and reports a
/// beautifully falling loss. Caught here rather than discovered in the numbers.
fn load_character_corpus_checked(
    arguments: &TrainingArguments,
    seq: usize,
) -> Result<TextCorpus, String> {
    let corpus = load_training_datasets::load_character_corpus(&arguments.data_dir)?;
    let needed = seq * 16;
    if corpus.len() < needed {
        return Err(format!(
            "the character corpus is {} characters, which is fewer than the {needed} a \
             {seq}-character window needs to sample from meaningfully — \
             the download is probably truncated",
            corpus.len()
        ));
    }
    Ok(corpus)
}
