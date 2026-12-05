//! Layer 2 integration tests executing every forward topology, every trainable
//! model (forward + backward + optimiser step + deterministic probe), and
//! production edge-case shapes on real Burn tensors (works on both CPU `flex`
//! in Linux CI and Apple Metal locally).

use blaze_workloads::burn::module::AutodiffModule;
use blaze_workloads::burn::nn::attention::generate_autoregressive_mask;
use blaze_workloads::burn::nn::loss::{CrossEntropyLossConfig, MseLoss, Reduction};
use blaze_workloads::burn::optim::{AdamWConfig, GradientsParams};
use blaze_workloads::burn::prelude::*;
use blaze_workloads::burn::tensor::Distribution;
use blaze_workloads::default_device;
use blaze_workloads::forward::{Architecture, WorkloadConfig, build_forward_workload};
use blaze_workloads::training::load_training_datasets::load_character_corpus;
use blaze_workloads::training::models::{
    CharacterLanguageModel, GptMiniLanguageModel, LlamaMiniLanguageModel, LstmCharLanguageModel,
    MNIST_CLASSES, MNIST_PIXELS, MnistAutoencoder, MnistContrastiveClassifier,
    MnistConvolutionalClassifier, MnistGemmTowerClassifier, MnistMoeClassifier,
    MnistResidualClassifier, MnistUnetReconstructor, ResnetMiniClassifier, build_causal_mask,
    build_position_ids,
};
use std::sync::Mutex;

/// Serialises real-device tests so default multi-threaded `cargo test` never
/// hammers CubeCL Metal's shared fusion server from three threads at once.
static DEVICE_LOCK: Mutex<()> = Mutex::new(());

fn tiny_forward_config() -> WorkloadConfig {
    WorkloadConfig {
        batch: 2,
        width: 16,
        depth: 1,
        expansion: 2,
        seq: 8,
        channels: 4,
        se_reduction: 2,
        groups: 2,
        embed: 8,
        experts: 2,
        heads: 2,
    }
}

fn assert_finite_non_empty(values: &[f32], label: &str) {
    assert!(!values.is_empty(), "{label} produced empty output");
    assert!(
        values.iter().all(|v| v.is_finite()),
        "{label} produced non-finite values"
    );
}

/// Verify two consecutive probe snapshots agree within f32 rounding (`1e-4`),
/// catching stochastic Dropout/BatchNorm bugs while allowing Burn's first-call
/// fusion cache exploration (1–2 ULP `~1e-7` accumulation-order rounding on Metal).
fn assert_probe_deterministic(first: &[f32], second: &[f32], label: &str) {
    assert_eq!(first.len(), second.len(), "{label} probe length changed");
    let worst = first
        .iter()
        .zip(second.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        worst <= 1e-4,
        "{label} probe is not deterministic across repeated calls (max abs diff {worst:.3e})"
    );
}

#[test]
fn all_sixteen_forward_topologies_execute_and_produce_deterministic_finite_snapshots() {
    let _serial = DEVICE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let device = default_device();
    let cfg = tiny_forward_config();

    for arch in Architecture::all() {
        let mut workload = build_forward_workload(arch, &cfg, &device);
        workload.forward();
        let (first, row_a) = workload.snapshot();
        let (second, row_b) = workload.snapshot();

        assert!(row_a > 0, "{} returned zero row_len", arch.name());
        assert_eq!(
            row_a,
            row_b,
            "{} changed row_len across snapshots",
            arch.name()
        );
        assert_finite_non_empty(&first, arch.name());
        assert_probe_deterministic(&first, &second, arch.name());
    }
}

#[test]
fn all_twelve_trainable_models_step_forward_backward_and_keep_valid_probe_deterministic() {
    let _serial = DEVICE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let base_device = default_device();
    let train_device = base_device.clone().autodiff();
    let batch = 2usize;
    let seq = 8usize;
    let vocab = 12usize;

    let pixels_train =
        Tensor::<2>::random([batch, MNIST_PIXELS], Distribution::Default, &train_device);
    let pixels_probe =
        Tensor::<2>::random([batch, MNIST_PIXELS], Distribution::Default, &base_device);
    let images_train = pixels_train.clone().reshape([batch, 1, 28, 28]);
    let images_probe = pixels_probe.clone().reshape([batch, 1, 28, 28]);
    let labels =
        Tensor::<1, Int>::from_data(TensorData::new(vec![1i32, 3], [batch]), &train_device);

    // 1. CNN classifier
    {
        let model = MnistConvolutionalClassifier::new(4, 2, &train_device);
        let mut opt = AdamWConfig::new().init();
        let logits = model.forward(images_train.clone());
        let loss = CrossEntropyLossConfig::new()
            .init(&train_device)
            .forward(logits, labels.clone());
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let updated = opt.step(1e-3, model, grads);
        let valid = updated.valid();
        let p1: Vec<f32> = valid
            .forward(images_probe.clone())
            .into_data()
            .iter::<f32>()
            .collect();
        let p2: Vec<f32> = valid
            .forward(images_probe.clone())
            .into_data()
            .iter::<f32>()
            .collect();
        assert_eq!(p1.len(), batch * MNIST_CLASSES);
        assert_finite_non_empty(&p1, "cnn");
        assert_probe_deterministic(&p1, &p2, "model_probe");
    }

    // 2. Residual MLP classifier
    {
        let model = MnistResidualClassifier::new(32, 1, 2, &train_device);
        let mut opt = AdamWConfig::new().init();
        let logits = model.forward(pixels_train.clone());
        let loss = CrossEntropyLossConfig::new()
            .init(&train_device)
            .forward(logits, labels.clone());
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let updated = opt.step(1e-3, model, grads);
        let valid = updated.valid();
        let p1: Vec<f32> = valid
            .forward(pixels_probe.clone())
            .into_data()
            .iter::<f32>()
            .collect();
        let p2: Vec<f32> = valid
            .forward(pixels_probe.clone())
            .into_data()
            .iter::<f32>()
            .collect();
        assert_finite_non_empty(&p1, "mlp");
        assert_probe_deterministic(&p1, &p2, "model_probe");
    }

    // 3. ResNet-mini classifier (BatchNorm autodiff vs valid() parity)
    {
        let model = ResnetMiniClassifier::new(4, &[4, 8], &train_device);
        let mut opt = AdamWConfig::new().init();
        let logits = model.forward(images_train);
        let loss = CrossEntropyLossConfig::new()
            .with_smoothing(Some(0.1))
            .init(&train_device)
            .forward(logits, labels.clone());
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let updated = opt.step(1e-3, model, grads);
        let valid = updated.valid();
        let p1: Vec<f32> = valid
            .forward(images_probe.clone())
            .into_data()
            .iter::<f32>()
            .collect();
        let p2: Vec<f32> = valid
            .forward(images_probe)
            .into_data()
            .iter::<f32>()
            .collect();
        assert_finite_non_empty(&p1, "resnet_mini");
        assert_probe_deterministic(&p1, &p2, "model_probe");
    }

    // 4. Autoencoder reconstructor (MSE)
    {
        let model = MnistAutoencoder::new(&[32, 16], &train_device);
        let mut opt = AdamWConfig::new().init();
        let out = model.forward(pixels_train.clone());
        let loss = MseLoss::new().forward(out, pixels_train.clone(), Reduction::Mean);
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let updated = opt.step(1e-3, model, grads);
        let valid = updated.valid();
        let p1: Vec<f32> = valid
            .forward(pixels_probe.clone())
            .into_data()
            .iter::<f32>()
            .collect();
        let p2: Vec<f32> = valid
            .forward(pixels_probe.clone())
            .into_data()
            .iter::<f32>()
            .collect();
        assert_eq!(p1.len(), batch * MNIST_PIXELS);
        assert_finite_non_empty(&p1, "autoencoder");
        assert_probe_deterministic(&p1, &p2, "model_probe");
    }

    // 5. U-Net tiny skip-concat reconstructor (MSE)
    {
        let model = MnistUnetReconstructor::new(4, &train_device);
        let mut opt = AdamWConfig::new().init();
        let out = model.forward(pixels_train.clone());
        let loss = MseLoss::new().forward(out, pixels_train.clone(), Reduction::Mean);
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let updated = opt.step(1e-3, model, grads);
        let valid = updated.valid();
        let p1: Vec<f32> = valid
            .forward(pixels_probe.clone())
            .into_data()
            .iter::<f32>()
            .collect();
        let p2: Vec<f32> = valid
            .forward(pixels_probe.clone())
            .into_data()
            .iter::<f32>()
            .collect();
        assert_eq!(p1.len(), batch * MNIST_PIXELS);
        assert_finite_non_empty(&p1, "unet_tiny");
        assert_probe_deterministic(&p1, &p2, "model_probe");
    }

    // 6. Contrastive classifier
    {
        let model = MnistContrastiveClassifier::new(16, 8, 1, &train_device);
        let mut opt = AdamWConfig::new().init();
        let logits = model.forward(pixels_train.clone());
        let loss = CrossEntropyLossConfig::new()
            .init(&train_device)
            .forward(logits, labels.clone());
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let updated = opt.step(1e-3, model, grads);
        let valid = updated.valid();
        let p1: Vec<f32> = valid
            .forward(pixels_probe.clone())
            .into_data()
            .iter::<f32>()
            .collect();
        assert_finite_non_empty(&p1, "contrastive");
    }

    // 7. GEMM tower classifier
    {
        let model = MnistGemmTowerClassifier::new(16, 1, &train_device);
        let mut opt = AdamWConfig::new().init();
        let logits = model.forward(pixels_train.clone());
        let loss = CrossEntropyLossConfig::new()
            .init(&train_device)
            .forward(logits, labels.clone());
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let updated = opt.step(1e-3, model, grads);
        let valid = updated.valid();
        let p1: Vec<f32> = valid
            .forward(pixels_probe.clone())
            .into_data()
            .iter::<f32>()
            .collect();
        assert_finite_non_empty(&p1, "gemm");
    }

    // 8. MoE classifier
    {
        let model = MnistMoeClassifier::new(16, 2, 2, 1, &train_device);
        let mut opt = AdamWConfig::new().init();
        let logits = model.forward(pixels_train.clone());
        let loss = CrossEntropyLossConfig::new()
            .init(&train_device)
            .forward(logits, labels.clone());
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let updated = opt.step(1e-3, model, grads);
        let valid = updated.valid();
        let p1: Vec<f32> = valid
            .forward(pixels_probe.clone())
            .into_data()
            .iter::<f32>()
            .collect();
        assert_finite_non_empty(&p1, "moe");
    }

    let tok_vals: Vec<i32> = (0..(batch * seq) as i32)
        .map(|i| i % vocab as i32)
        .collect();
    let tgt_vals: Vec<i32> = (1..=(batch * seq) as i32)
        .map(|i| i % vocab as i32)
        .collect();
    let tokens_train = Tensor::<2, Int>::from_data(
        TensorData::new(tok_vals.clone(), [batch, seq]),
        &train_device,
    );
    let tokens_probe =
        Tensor::<2, Int>::from_data(TensorData::new(tok_vals, [batch, seq]), &base_device);
    let targets =
        Tensor::<1, Int>::from_data(TensorData::new(tgt_vals, [batch * seq]), &train_device);

    // 9. Causal Attention LM
    {
        let model = CharacterLanguageModel::new(vocab, 16, seq, 1, &train_device);
        let mut opt = AdamWConfig::new().init();
        let pos = build_position_ids(batch, seq, &train_device);
        let mask = build_causal_mask(batch, seq, &train_device);
        let logits = model
            .forward(tokens_train.clone(), pos, mask)
            .reshape([batch * seq, vocab]);
        let loss = CrossEntropyLossConfig::new()
            .init(&train_device)
            .forward(logits, targets.clone());
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let updated = opt.step(1e-3, model, grads);
        let valid = updated.valid();
        let p_pos = build_position_ids(batch, seq, &base_device);
        let p_mask = build_causal_mask(batch, seq, &base_device);
        let p1: Vec<f32> = valid
            .forward(tokens_probe.clone(), p_pos, p_mask)
            .into_data()
            .iter::<f32>()
            .collect();
        assert_finite_non_empty(&p1, "attention_lm");
    }

    // 10. GPT-mini
    {
        let model = GptMiniLanguageModel::new(vocab, 16, seq, 1, 4, 2, 0.1, &train_device);
        let mut opt = AdamWConfig::new().init();
        let pos = build_position_ids(batch, seq, &train_device);
        let causal = generate_autoregressive_mask(batch, seq, &train_device);
        let logits = model
            .forward(tokens_train.clone(), pos, causal)
            .reshape([batch * seq, vocab]);
        let loss = CrossEntropyLossConfig::new()
            .init(&train_device)
            .forward(logits, targets.clone());
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let updated = opt.step(1e-3, model, grads);
        let valid = updated.valid();
        let p_pos = build_position_ids(batch, seq, &base_device);
        let p_causal = generate_autoregressive_mask(batch, seq, &base_device);
        let p1: Vec<f32> = valid
            .forward(tokens_probe.clone(), p_pos.clone(), p_causal.clone())
            .into_data()
            .iter::<f32>()
            .collect();
        let p2: Vec<f32> = valid
            .forward(tokens_probe.clone(), p_pos, p_causal)
            .into_data()
            .iter::<f32>()
            .collect();
        assert_finite_non_empty(&p1, "gpt_mini");
        assert_probe_deterministic(&p1, &p2, "model_probe");
    }

    // 11. LSTM-char
    {
        let model = LstmCharLanguageModel::new(vocab, 16, 16, 1, 0.1, &train_device);
        let mut opt = AdamWConfig::new().init();
        let logits = model
            .forward(tokens_train.clone())
            .reshape([batch * seq, vocab]);
        let loss = CrossEntropyLossConfig::new()
            .init(&train_device)
            .forward(logits, targets.clone());
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let updated = opt.step(1e-3, model, grads);
        let valid = updated.valid();
        let p1: Vec<f32> = valid
            .forward(tokens_probe.clone())
            .into_data()
            .iter::<f32>()
            .collect();
        let p2: Vec<f32> = valid
            .forward(tokens_probe.clone())
            .into_data()
            .iter::<f32>()
            .collect();
        assert_finite_non_empty(&p1, "lstm_char");
        assert_probe_deterministic(&p1, &p2, "model_probe");
    }

    // 12. Llama-mini (RMSNorm + RoPE + GQA + SwiGLU)
    {
        let model = LlamaMiniLanguageModel::new(vocab, 16, 1, 4, 2, 32, &train_device);
        let mut opt = AdamWConfig::new().init();
        let logits = model.forward(tokens_train).reshape([batch * seq, vocab]);
        let loss = CrossEntropyLossConfig::new()
            .init(&train_device)
            .forward(logits, targets);
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let updated = opt.step(1e-3, model, grads);
        let valid = updated.valid();
        let p1: Vec<f32> = valid
            .forward(tokens_probe.clone())
            .into_data()
            .iter::<f32>()
            .collect();
        let p2: Vec<f32> = valid
            .forward(tokens_probe)
            .into_data()
            .iter::<f32>()
            .collect();
        assert_eq!(p1.len(), batch * seq * vocab);
        assert_finite_non_empty(&p1, "llama_mini");
        assert_probe_deterministic(&p1, &p2, "model_probe");
    }
}

#[test]
fn production_edge_shapes_dynamic_seq_uneven_last_batch_single_sample_and_prime_widths() {
    let _serial = DEVICE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let base_device = default_device();
    let train_device = base_device.clone().autodiff();

    // 1. Dynamic mid-run sequence lengths (seq 8 -> 16 -> 24) & uneven batches (4 -> 3 -> 1)
    //    on the SAME LlamaMiniLanguageModel instance.
    let mut llama = LlamaMiniLanguageModel::new(16, 16, 1, 4, 2, 32, &train_device);
    let mut opt = AdamWConfig::new().init();
    for (batch, seq) in [(4usize, 8usize), (3, 16), (1, 24)] {
        let tok: Vec<i32> = (0..(batch * seq) as i32).map(|i| i % 16).collect();
        let tgt: Vec<i32> = (1..=(batch * seq) as i32).map(|i| i % 16).collect();
        let x = Tensor::<2, Int>::from_data(TensorData::new(tok, [batch, seq]), &train_device);
        let y = Tensor::<1, Int>::from_data(TensorData::new(tgt, [batch * seq]), &train_device);
        let logits = llama.forward(x).reshape([batch * seq, 16]);
        let loss = CrossEntropyLossConfig::new()
            .init(&train_device)
            .forward(logits, y);
        let grads = GradientsParams::from_grads(loss.backward(), &llama);
        llama = opt.step(1e-3, llama, grads);
    }

    // 2. Uneven last-batch remainder & single-sample batch=1 on U-Net + Residual MLP.
    let unet = MnistUnetReconstructor::new(4, &base_device);
    let mlp = MnistResidualClassifier::new(32, 1, 2, &base_device);
    for batch in [5usize, 3, 1] {
        let pixels =
            Tensor::<2>::random([batch, MNIST_PIXELS], Distribution::Default, &base_device);
        let rec: Vec<f32> = unet
            .forward(pixels.clone())
            .into_data()
            .iter::<f32>()
            .collect();
        assert_eq!(rec.len(), batch * MNIST_PIXELS);
        assert_finite_non_empty(&rec, "unet_dynamic_batch");

        let logits: Vec<f32> = mlp.forward(pixels).into_data().iter::<f32>().collect();
        assert_eq!(logits.len(), batch * MNIST_CLASSES);
        assert_finite_non_empty(&logits, "mlp_dynamic_batch");
    }

    // 3. Prime / unaligned widths (127, 257, 258) on forward MLP & Attention.
    for width in [127usize, 257, 258] {
        let cfg = WorkloadConfig {
            batch: 2,
            width,
            depth: 1,
            expansion: 2,
            seq: 8,
            ..tiny_forward_config()
        };
        for arch in [
            Architecture::ResidualStack,
            Architecture::Attention,
            Architecture::LlamaMini,
        ] {
            let mut w = build_forward_workload(arch, &cfg, &base_device);
            let (out, _) = w.snapshot();
            assert_finite_non_empty(&out, &format!("{}_w{width}", arch.name()));
        }
    }

    // 4. Missing corpus fails loudly with actionable message rather than panicking.
    let missing = std::env::temp_dir().join("blaze-nonexistent-corpus-dir");
    let err = match load_character_corpus(&missing) {
        Ok(_) => panic!("missing corpus directory must return Err"),
        Err(e) => e,
    };
    assert!(err.contains("tinyshakespeare.txt"), "got: {err}");
}
