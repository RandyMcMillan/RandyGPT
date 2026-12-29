/* ------------------------------------------------------------------ */
/* HuggingFace Hub model inference via candle-transformers            */
/* ------------------------------------------------------------------ */

use std::fs;
use std::io::Write as _;
use std::path::PathBuf;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::{gemma2, llama, mistral, phi3, qwen2, qwen3};
use hf_hub::{api::sync::Api, Repo, RepoType};
use tokenizers::Tokenizer as HfTokenizer;

use log::{debug, info, warn};

use crate::rng::Rng;

/// Architectures we can build from a Hub repo's config.json.
const SUPPORTED_ARCHES: &[&str] = &[
    "Qwen3ForCausalLM",
    "Qwen2ForCausalLM",
    "LlamaForCausalLM",
    "MistralForCausalLM",
    "Gemma2ForCausalLM",
    "Phi3ForCausalLM",
];

/// Common end-of-generation markers across model families, tried in order.
const EOS_CANDIDATES: &[&str] = &[
    "<|endoftext|>",
    "<|end_of_text|>",
    "<|eot_id|>",
    "<|im_end|>",
    "</s>",
    "<eos>",
];

enum HfModel {
    Qwen3(qwen3::ModelForCausalLM),
    Qwen2(qwen2::ModelForCausalLM),
    Llama { model: llama::Llama, cache: llama::Cache },
    Mistral(mistral::Model),
    Gemma2(gemma2::Model),
    Phi3(phi3::Model),
}

impl HfModel {
    /// Run one forward window and return last-position logits.
    /// `pos` is the absolute position of the first token in `input`.
    fn forward(&mut self, input: &Tensor, pos: usize) -> candle_core::Result<Tensor> {
        match self {
            HfModel::Qwen3(m) => m.forward(input, pos),
            HfModel::Qwen2(m) => m.forward(input, pos),
            HfModel::Llama { model, cache } => model.forward(input, pos, cache),
            HfModel::Mistral(m) => m.forward(input, pos),
            HfModel::Gemma2(m) => m.forward(input, pos),
            HfModel::Phi3(m) => m.forward(input, pos),
        }
    }
}

/// Pick the fastest usable device: Metal on macOS (independent of the
/// USE_METAL training gate), CPU everywhere else.
fn inference_device() -> Device {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        Device::metal_if_available(0)
    }));
    match result {
        Ok(Ok(device)) => device,
        Ok(Err(e)) => {
            warn!("Metal unavailable, using CPU: {}", e);
            Device::Cpu
        }
        Err(_) => {
            warn!("Metal initialization panicked, using CPU.");
            Device::Cpu
        }
    }
}

/// Resolve the safetensors weight files for a repo: single-file repos use
/// model.safetensors; large repos use an index that maps tensors to shards.
fn fetch_weight_files(repo: &hf_hub::api::sync::ApiRepo) -> anyhow::Result<Vec<PathBuf>> {
    if let Ok(path) = repo.get("model.safetensors") {
        return Ok(vec![path]);
    }
    let index_path = repo.get("model.safetensors.index.json")?;
    let index: serde_json::Value = serde_json::from_str(&fs::read_to_string(&index_path)?)?;
    let mut files: Vec<String> = index["weight_map"]
        .as_object()
        .map(|m| {
            m.values()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    files.dedup();
    Ok(files.iter().map(|f| repo.get(f)).collect::<Result<_, _>>()?)
}

/// Build a model from downloaded Hub files, dispatching on the repo's
/// `architectures[0]` field.
fn load_hf_model(
    config_str: &str,
    weights: &[PathBuf],
    dtype: DType,
    device: &Device,
) -> anyhow::Result<(HfModel, String)> {
    let arch = serde_json::from_str::<serde_json::Value>(config_str)?["architectures"][0]
        .as_str()
        .unwrap_or("")
        .to_string();
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(weights, dtype, device)? };

    let model = match arch.as_str() {
        "Qwen3ForCausalLM" => {
            let cfg: qwen3::Config = serde_json::from_str(config_str)?;
            HfModel::Qwen3(qwen3::ModelForCausalLM::new(&cfg, vb)?)
        }
        "Qwen2ForCausalLM" => {
            let cfg: qwen2::Config = serde_json::from_str(config_str)?;
            HfModel::Qwen2(qwen2::ModelForCausalLM::new(&cfg, vb)?)
        }
        "LlamaForCausalLM" => {
            let llama_cfg: llama::LlamaConfig = serde_json::from_str(config_str)?;
            let cfg = llama_cfg.into_config(false);
            let cache = llama::Cache::new(true, dtype, &cfg, device)?;
            HfModel::Llama {
                model: llama::Llama::load(vb, &cfg)?,
                cache,
            }
        }
        "MistralForCausalLM" => {
            let cfg: mistral::Config = serde_json::from_str(config_str)?;
            HfModel::Mistral(mistral::Model::new(&cfg, vb)?)
        }
        "Gemma2ForCausalLM" => {
            let cfg: gemma2::Config = serde_json::from_str(config_str)?;
            HfModel::Gemma2(gemma2::Model::new(false, &cfg, vb)?)
        }
        "Phi3ForCausalLM" => {
            let cfg: phi3::Config = serde_json::from_str(config_str)?;
            HfModel::Phi3(phi3::Model::new(&cfg, vb)?)
        }
        other => anyhow::bail!(
            "unsupported architecture '{}'. Supported: {}",
            other,
            SUPPORTED_ARCHES.join(", ")
        ),
    };
    Ok((model, arch))
}

/// Sample one token from last-position logits using temperature + top-p
/// (nucleus) sampling, mirroring the semantics of the built-in randyGPT
/// generator (`--top-k` is treated as a cumulative probability cutoff).
fn sample_token(
    logits: &Tensor,
    temperature: f32,
    top_p: f32,
    rng: &mut Rng,
) -> candle_core::Result<u32> {
    let logits_v: Vec<f32> = logits.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let n = logits_v.len();

    if temperature <= 0.0 {
        let mut argmax = 0usize;
        for (i, &v) in logits_v.iter().enumerate().skip(1) {
            if v > logits_v[argmax] {
                argmax = i;
            }
        }
        return Ok(argmax as u32);
    }

    let mut probs = vec![0.0f32; n];
    let mut max = f32::NEG_INFINITY;
    for &v in &logits_v {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for i in 0..n {
        probs[i] = ((logits_v[i] - max) / temperature).exp();
        sum += probs[i];
    }
    for p in probs.iter_mut() {
        *p /= sum;
    }

    let mut sorted: Vec<usize> = (0..n).collect();
    sorted.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
    let mut cumulative = 0.0f32;
    let mut cutoff = n;
    for (i, &idx) in sorted.iter().enumerate() {
        cumulative += probs[idx];
        if cumulative >= top_p {
            cutoff = i + 1;
            break;
        }
    }
    let top_sum: f32 = sorted[..cutoff].iter().map(|&i| probs[i]).sum();
    let mut r = rng.uniform() as f32 * top_sum;
    let mut next = sorted[0];
    for &idx in sorted[..cutoff].iter() {
        r -= probs[idx];
        if r <= 0.0 {
            next = idx;
            break;
        }
    }
    Ok(next as u32)
}

/// Box any error into a std::io::Error for main's return type.
fn io_err<E: std::fmt::Display>(e: E) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::Other, e.to_string())
}

/// Generate text from a HuggingFace Hub repo for each prompt.
pub fn generate(
    repo_id: &str,
    prompts: &[&str],
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    rng: &mut Rng,
) -> std::io::Result<()> {
    let device = inference_device();
    let dtype = if device.is_metal() { DType::BF16 } else { DType::F32 };
    println!(
        "Device: {:?}{}",
        device,
        if device.is_metal() { " (bf16)" } else { " (f32)" }
    );
    debug!("HF inference device: {:?}, dtype: {:?}", device, dtype);

    println!("Fetching model files from Hugging Face Hub: {}", repo_id);
    let api = Api::new().map_err(io_err)?;
    let repo = api.repo(Repo::new(repo_id.to_string(), RepoType::Model));
    let config_path = repo.get("config.json").map_err(io_err)?;
    let tokenizer_path = repo.get("tokenizer.json").map_err(io_err)?;
    let weights = fetch_weight_files(&repo).map_err(io_err)?;
    info!(
        "Downloaded {} weight file(s), config, tokenizer for {}",
        weights.len(),
        repo_id
    );

    let tokenizer = HfTokenizer::from_file(&tokenizer_path)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
    let eos_id = EOS_CANDIDATES
        .iter()
        .find_map(|s| tokenizer.token_to_id(s));
    debug!("EOS token id: {:?}", eos_id);

    let config_str = fs::read_to_string(&config_path)?;
    let (mut model, arch) = load_hf_model(&config_str, &weights, dtype, &device).map_err(io_err)?;
    println!("Loaded {} ({})", repo_id, arch);

    let stdout = std::io::stdout();
    for prompt in prompts {
        println!("────────────────────────────────────");
        println!("Prompt: \"{}\"", prompt);
        println!("────────────────────────────────────");

        let encoding = tokenizer
            .encode(*prompt, true)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
        let mut tokens: Vec<u32> = encoding.get_ids().to_vec();
        if tokens.is_empty() {
            tokens.push(eos_id.unwrap_or(0));
        }
        let mut generated: Vec<u32> = Vec::new();

        // Prefill the full prompt, then decode one token at a time.
        let input = Tensor::new(&tokens[..], &device)
            .and_then(|t| t.unsqueeze(0))
            .map_err(io_err)?;
        let mut logits = model.forward(&input, 0).map_err(io_err)?;

        while generated.len() < max_tokens {
            let next = sample_token(&logits, temperature, top_p, rng).map_err(io_err)?;
            if Some(next) == eos_id {
                println!();
                info!("EOS token reached at {} tokens.", generated.len());
                break;
            }
            let text = tokenizer
                .decode(&[next], true)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
            print!("{}", text);
            let _ = stdout.lock().flush();

            generated.push(next);
            tokens.push(next);

            let input = Tensor::new(&tokens[tokens.len() - 1..], &device)
                .and_then(|t| t.unsqueeze(0))
                .map_err(io_err)?;
            logits = model.forward(&input, tokens.len() - 1).map_err(io_err)?;
        }
        println!();
        println!();
    }

    Ok(())
}
