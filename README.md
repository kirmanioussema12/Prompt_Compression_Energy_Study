# pcbench — Prompt Compression & Energy Study

Reproducible benchmark measuring whether **input prompt compression** genuinely reduces LLM inference energy, latency and cost once **compressor overhead** is included.

> Research question: *Does prompt compression actually save energy/latency end-to-end, or does the compressor overhead cancel out the savings?*

## Hardware & scope (Tier 1)

- **Machine:** Windows laptop, NVIDIA **RTX 2050 (4 GB VRAM)**, Python 3.10.11
- **Target LLM:** `Qwen/Qwen2.5-0.5B-Instruct` (fp16, ~1 GB VRAM)
- **Design:** all comparisons are **within-machine against the uncompressed baseline** (same GPU, model, decoding settings and examples). Absolute numbers are not compared against paper-reported V100 numbers; percentage savings are reported for this hardware class.
- **Documented deviations from the papers:**
  - target LLM is 0.5B (papers use 7B–13B; does not fit in 4 GB)
  - LLMLingua / LongLLMLingua compressor uses a small causal LM (papers use 7B)
  - LLMLingua-2 uses the BERT-base / XLM-R-large classifier (as published)
  - CPU energy may be unavailable on Windows; recorded honestly with `cpu_energy_measured = false`

## Repository layout

```
Prompt_Compression_Energy_Study/
├── configs/                 # YAML experiment configs
├── data/raw, data/processed # HuggingFace datasets, canonical pilot JSONL
├── src/pcbench/
│   ├── datasets/            # PromptSample + loaders (hotpotqa, gsm8k, mbpp, govreport)
│   ├── compressors/         # identity, head_tail, bm25, selective_context, llmlingua*
│   ├── models/              # TargetModel interface + HF runner
│   ├── energy/              # NVML GPU + CPU energy meter, phase snapshots
│   ├── evaluation/          # EM/F1, GSM8K accuracy, MBPP pass@1, ROUGE
│   ├── runner/              # pipeline, resumable runner, condition grid
│   └── analysis/            # aggregation, statistics, plots
├── scripts/                 # download_datasets, build_pilot_sets, smoke_test
├── experiments/runs         # raw JSONL results
├── experiments/results      # summary CSV, figures, tables
├── notebooks/               # inspection / analysis notebooks
└── tests/
```

## Setup

```powershell
cd "C:\Users\MSI\Desktop\Experiments\Prompt_Compression_Energy_Study"
.\.venv\Scripts\Activate.ps1
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
pip install -r requirements.txt
pip install -e .
```

> PyTorch must be installed from the CUDA wheel index:
> `pip install torch==2.9.1+cu128 --index-url https://download.pytorch.org/whl/cu128`
> (torch 2.11.0+cu128 was tried first; both versions showed the same slow CPU-side dispatch on this machine, which is why decode uses CUDA graphs — see Step 2.)
> `setuptools` must be pinned `<82` (81.0.0) when needed by the torch wheel.

## Key formulas

- `Baseline Energy = E_target(original prompt)`
- `Compressed Energy = Compression Energy + E_target(compressed prompt)`
- `Energy Saving (%) = [(Baseline − Compressed) / Baseline] × 100`
- `Compressed E2E Latency = Compression Time + Prefill Time + Decode Time`
- `Latency Improvement (%) = [(Baseline Latency − Compressed E2E Latency) / Baseline Latency] × 100`
- `Quality Retention (%) = (compressed_score / baseline_score) × 100`

A method counts as beneficial only if total measured energy or latency drops while quality retention stays acceptable.

## Roadmap

- [x] **Step 0** — folder, venv, dependencies, `torch.cuda.is_available()`, git + GitHub remote
- [x] **Step 1** — `energy/` module + dummy 2 s GPU workload energy test (NVML)
- [x] **Step 2** — `models/hf_runner.py` with Qwen2.5-0.5B-Instruct, prefill/decode timing
- [x] **Step 3** - download 4 datasets, build `data/processed/*_pilot30.jsonl`
- [x] **Step 4** - `evaluation/` metrics + unit tests
- [x] **Step 5** - `identity` baseline pipeline on 5 samples/dataset
- [x] **Step 6** - `head_tail` and `bm25` compressors
- [x] **Step 7** — `llmlingua2` compressor
- [x] **Step 8** — `selective_context` compressor
- [x] **Step 9** — `llmlingua` and `longllmlingua` with small compressor LM
- [ ] **Step 10** — run pilot (30 × 4 datasets × 19 conditions × 3 repeats)
- [ ] **Step 11** — analyze pilot (aggregation, quality retention, energy savings, plots)
- [ ] **Step 12** — scale to main run (100–200 examples), resumable execution
- [ ] **Step 13** — thesis tables/figures (+ optional second target model robustness check)

## Step 1 — energy meter validation (done)

`src/pcbench/energy/`:
- `base.py` — `EnergySnapshot`, `PhaseEnergy` (energy of a phase = difference of two cumulative snapshots; `None` when not measured, never fabricated).
- `nvml.py` — `NvmlBackend` with two GPU backends:
  - **`power_sampler` (project default)** — background thread samples `nvmlDeviceGetPowerUsage` at ~50 Hz *during* the measured phase and integrates with the trapezoidal rule. Implausible readings (`None`, negative, or `> 1.5 × enforced power limit`) are rejected, which also filters a startup glitch observed on this GPU (748 W reported for the first ~0.2 s after initialisation on a 45 W limited GPU).
  - **`counter`** — cumulative `nvmlDeviceGetTotalEnergyConsumption` (mJ) difference. **Deviation from the original design:** on this RTX 2050 laptop the counter proved unreliable (the same 5 s 2048×2048 fp16 matmul workload returned 102–194 J across runs; one 3 s run returned 1640 J ≈ 545 W, far above the 45 W enforced limit), while 50 Hz sampled power was consistent and plausible. The sampler is therefore the default; the counter remains available via `backend="counter"`.
- `cpu.py` — `CpuEnergyBackend`: Intel RAPL sysfs / `pyRAPL` on Linux; on Windows no backend is available yet, so `cpu_energy_measured = false` and CPU energy is left as `None` (CPU time/utilisation can still be logged).
- `meter.py` — `EnergyMeter` (`start()`, `snapshot()`, `stop()`; usable as context manager; phase energy = `snap_end.delta(snap_start)`). Snapshot timestamps are taken around the cumulative energy read; auxiliary power/temperature/clock reads happen afterwards so they cannot distort phase durations.

Validation command (dummy 3 s fp16 2048×2048 matmul loop; idle 2 s):
```powershell
.\.venv\Scripts\python scripts\smoke_test.py --seconds 3 --idle-seconds 2
.\.venv\Scripts\python -m pytest -q
```

Observed on the RTX 2050 (3 consecutive runs):
- GPU backend `power_sampler`, enforced power limit 45 W, `cpu_energy_measured = false`
- idle GPU power ≈ 2.75–2.89 W
- 3 s workload: measured 69.0–78.0 J, mean sampled power 22.9–26.1 W, ratio measured/(power×time) 0.994–1.005 (≤ 0.6 % error)
- GPU temperature 57–58 °C → 69 °C
- the raw JSON report is written to `experiments/results/step1_energy_smoke.json` (git-ignored)
- 11 unit tests pass (fake backends; no GPU required)

## Step 2 — target-model runner (done)

`src/pcbench/models/`:
- `base.py` — `TargetModel` interface and `GenerationResult` (text, prompt/output tokens, prefill/decode/e2e latency, prefill/decode/target GPU & CPU energy, peak GPU memory, temperatures, backend, finish reason, `decode_mode`).
- `gpu_utils.py` — synchronisation, peak-memory and cleanup helpers.
- `hf_runner.py` — `HuggingFaceCausalLM`: manual prefill (one forward with `logits_to_keep=1`) + manual decode loop, with energy-meter snapshots around each phase when an active `EnergyMeter` is passed. Greedy by default, optional temperature/top-p sampling. Prompt = chat template with context first and the query always last. `count_tokens()` uses the target tokenizer so keep ratios are always measured, never assumed.

**Decode acceleration (important finding):** on this laptop each PyTorch CPU-side op costs ~40–50 µs (measured with tiny tensor ops; numpy takes ~3 µs), so an eager 0.5B decode step (~700 ops) spends ~300–400 ms in CPU dispatch while the GPU kernels need only ~10 ms → ~2.6 tok/s. The runner therefore keeps a persistent HuggingFace `StaticCache` and captures the decode step in a CUDA graph (`decode_mode = "cuda_graph_static_cache"`): one graph replay per token, ~40–68 tok/s, and **token-for-token identical to eager dynamic-cache decoding** (verified on 3 prompts of different lengths). Prefill stays eager. `use_cuda_graph=False` forces the eager dynamic-cache path; prompts longer than `max_cache_len` (4096) fall back to it automatically. Graph set-up happens once in the constructor, outside measured phases.

Validation: `.\.venv\Scripts\python scripts\smoke_test_model.py --max-new-tokens 64`
- Qwen2.5-0.5B-Instruct fp16: 494,032,768 parameters; VRAM after load 1025.8 MB
- sample 165-token Eiffel Tower prompt, greedy, 24 output tokens (EOS), answer: *"The Eiffel Tower is located in Paris, France, and it was completed in 1889."*
- prefill 0.478 s (5.25 J), decode 0.568 s (6.61 J, 40.5 tok/s), e2e 1.047 s, target GPU energy 11.86 J
- peak allocated GPU memory 1033.3 MB (well below the 3500 MB WDDM-spill warning line)
- report: `experiments/results/step2_model_smoke.json` (git-ignored)
- unit tests: 19 passed total (8 new fake-model tests for the manual prefill/decode loop, EOS/length stopping, chat-template fallback, result serialisation)

Notes:
- NVML / `nvidia-smi` on this laptop unit intermittently reports 748 W as instantaneous GPU power (`nvidia-smi` itself shows "748W / 45W"); `NvmlBackend` rejects readings above 1.5 × the enforced limit.
- Because GPU power is sampled at 50 Hz and may be driver-smoothed, the prefill/decode split of energy on very short phases is approximate; total target energy (prefill + decode) is the robust quantity. Runs use greedy decoding, batch size 1, and repeated measurements summarised with median + IQR.

## Step 3 — datasets and canonical pilot sets (done)

`src/pcbench/datasets/` (`base.py` `PromptSample` + `save/load_samples_jsonl`, `hotpotqa.py`, `gsm8k.py`, `mbpp.py`, `govreport.py`) and scripts:

```powershell
.\.venv\Scripts\python scripts\download_datasets.py      # -> data/raw/*.parquet (git-ignored, ~60 MB)
.\.venv\Scripts\python scripts\build_pilot_sets.py --samples 30 --seed 42   # -> data/processed/*_pilot30.jsonl
```

Dataset notes / real-Hub fixes recorded in `configs/datasets.yaml`:
- HotpotQA Hub id is `hotpotqa/hotpot_qa` (`datasets>=5` rejects the bare `hotpot_qa`), config `distractor`, split `validation`; 10 paragraphs formatted as `Title: sentence ...` blocks; question preserved as query.
- GSM8K `openai/gsm8k` `main` test, with 8 fixed `train` exemplars (shuffled seed 42) as compressible context; gold = number after `####`.
- MBPP `google-research-datasets/mbpp` `sanitized` test, with 3 fixed `train` exemplars as context; sanitized schema has `test_list` + `test_imports` (no challenge tests); gold = reference function. **Update:** sanitized MBPP prompts do not state the required function name, while the hidden assertions call it by name; with bare prompts Qwen2.5-0.5B produced semantically correct functions under guessed names and scored 0/5 Pass@1. The query now exposes only the reference function's signature (extracted with `ast`; e.g. `def maximum(a, b):`) as an API requirement, never the function body — baseline Pass@1 on the first 5 samples became 4/5.
- GovReport `ccdv/govreport-summarization` config `document` (not `default`), test split, documents filtered to **1,000–3,000 target tokens** (seed-42 shuffle; 30 kept after scanning 498 of 973 rows); query is exactly `Summarize the following report:`.

Pilot set sizes and Qwen2.5 tokenizer counts (recorded in `experiments/results/step3_dataset_stats.json`, samples are in `data/processed/`, both git-ignored; re-build with the fixed seeds):

| dataset | n | context tokens (median, range) | query tokens (median) | full prompt tokens (median, range) |
|---|---|---|---|---|
| hotpotqa | 30 | 1292.5 (975–2479) | 26.5 | 1347.5 (1038–2558) |
| gsm8k | 30 | 1661 (fixed 8-shot) | 64 | 1755 (1721–1819) |
| mbpp | 30 | 183 (fixed 3-shot) | 62 | 275 (265–301) |
| govreport | 30 | 2602.5 (1244–2968) | 7 | 2638.5 (1280–3004) |

All 120 samples have non-empty context/query/gold, unique ids and valid UTF-8; every prompt fits the 4096-token static cache with `max_new_tokens=512`. Total unit tests: 24 passing (5 new dataset-builder tests).

## Step 4 — evaluation metrics (done)

`src/pcbench/evaluation/`:
- `qa.py` — SQuAD-style normalization + Exact Match + token F1 (HotpotQA reports F1 as the scalar quality score, EM kept in details).
- `math.py` — GSM8K answer extraction (`####` marker, `\boxed{}`, "answer is X", fallback last number), comma/`.0` normalisation and numeric equality.
- `code.py` — MBPP code extraction (longest fenced block / opening fence / first `def|class|import` line) and isolated subprocess test execution (`python -I`, temporary dir, 5 s timeout, test imports supported).
- `summarization.py` — ROUGE-1/2/L F-measure with `rouge_score` (`use_stemmer=True`); scalar score is ROUGE-L.
- `__init__.py` — `evaluate_prediction(prediction, sample)` dispatcher returning `quality_metric`, `quality_score`, `quality_details`.

Unit tests cover known EM/F1 examples, GSM8K extraction forms, code extraction, MBPP pass/fail/syntax error/timeout/import cases, ROUGE identical/disjoint summaries, and dispatcher routing. **31 unit tests passed at Step 4.**

## Step 5 — identity baseline pipeline (done)

`src/pcbench/` additions:
- `config.py` — YAML loader + `seed_everything`.
- `compressors/base.py` + `compressors/identity.py` — `BaseCompressor.compress(context, query, keep_ratio) -> str` (caller always preserves the query verbatim) and the identity baseline.
- `runner/conditions.py` — condition grid: identity once + each compressor × 3 keep ratios = **19 conditions**.
- `runner/pipeline.py` — one trial: snapshots around compression and target prefill/decode, measures actual token counts with the target tokenizer, computes `keep_ratio_actual` from actual context tokens, evaluates quality with `evaluate_prediction`, and records errors per row (`status`, `error`) rather than aborting a batch. CSV-able JSONL row fields: dataset/sample/method/ratio/repeat, original & compressed context/prompt tokens, compression/prefill/decode latency and GPU (and optional CPU) energy, target energy, total end-to-end energy/latency, output tokens, quality metric/score/details, peak VRAM, temperatures, decode mode, backend, status, error, output text.
- `runner/runner.py` — method blocks (one compressor loaded at a time; target stays loaded), target and compressor warm-ups (unmeasured), repeats, resumable JSONL (skips existing `status=="ok"` keys; `--no-resume` truncates the output file), per-trial progress log.
- `cli.py` — `python -m pcbench.cli run --config ... --out ...` with `--methods/--datasets/--keep-ratios/--samples-per-dataset/--repeats/--warmups/--dry-run` overrides.

Validation run:
```powershell
.\.venv\Scripts\python -m pcbench.cli run --config configs/experiment_pilot.yaml `
  --experiment-id step5_identity --methods identity --samples-per-dataset 5 --no-resume `
  --out experiments/runs/step5_identity_5perdataset.jsonl
```
Result: **60/60 rows `status=ok`** (5 samples × 4 datasets × 3 repeats), 0 errors, 264.7 s, `gpu_backend=power_sampler`, CPU energy unavailable (`total_energy_cpu_j=null`), all target energies measured. First-repeat baseline quality (mean): HotpotQA F1 0.395, GSM8K accuracy 0.400, MBPP Pass@1 0.800, GovReport ROUGE-L 0.203. Median target GPU energy: 22.0 J (HotpotQA), 223.0 J (GSM8K, 256 output tokens), 16.5 J (MBPP, short code), 166.5 J (GovReport); peak allocated VRAM 1.04–2.18 GB. Raw JSONL/summary are git-ignored under `experiments/runs/`.

Unit tests: **49 passing** (new tests for condition grid, identity compression, trial energy/quality row, error capture, resumable runner, and MBPP signature extraction).

## Step 6 — `head_tail` and `bm25` compressors (done)

`src/pcbench/compressors/`:
- `_token_utils.py` — `TokenizerAdapter` (target-model token counting/truncation) and deterministic regex sentence splitting shared by selection methods.
- `_selection_utils.py` — shared sentence-budget selection: rank sentences by score, greedily add those that fit the target-model token budget, then fill any remaining gap with a truncated next-best sentence. A query-preservation test asserts the runner always sends the **original** query separately from compressed context.
- `head_tail.py` — keeps the first/last `keep_ratio/2` share of context tokens (documented baseline).
- `bm25.py` — BM25 sentence selection using `rank_bm25` (`query` as search query); selected sentences are restored to original order to preserve coherence.
- **BM25/fragment selection optimization:** tokenizer calls are kept O(number of sentences) by precomputing sentence token counts, using additive budget estimates in the greedy pass, and shrinking truncated fragments by the observed token overshoot instead of one token at a time. On GovReport this brought BM25 compression latency down from ~1.4–2.1 s to ~0.05–0.54 s, with actual ratios matching within 0.007.

Validation helpers:
- `scripts/check_compressor_ratios.py --methods head_tail,bm25 --ratios 0.75,0.5,0.25 --samples 5` — tokenizer-only ratio/latency/empty-output check over 5 samples per dataset.
- Tokenizer-only validation: max absolute ratio error ≤ 0.004 (`head_tail`) and ≤ 0.007 (`bm25`), zero empty outputs.

Integration run (5 samples/dataset, ratio 0.5, repeats 1, 1 warmup, GPU target model):
```powershell
.\.venv\Scripts\python -m pcbench.cli run --config configs/experiment_pilot.yaml `
  --experiment-id step6_headtail_bm25 --methods head_tail,bm25 `
  --keep-ratios 0.5 --samples-per-dataset 5 --repeats 1 --warmups 1 --no-resume `
  --out experiments/runs/step6_headtail_bm25_5perdataset_r50.jsonl
```
Result: **40/40 rows `status=ok`**, 0 errors, 258.6 s; `gpu_backend=power_sampler`; all phases energy-measured. Mean compression latency / compression GPU energy and mean quality score at ratio 0.5:

| method | dataset | compression latency (s) | compression GPU energy (J) | quality score (mean) |
|---|---|---:|---:|---:|
| head_tail | hotpotqa | 0.025 | 0.26 | 0.257 |
| head_tail | gsm8k | 0.089 | 2.35 | 0.400 |
| head_tail | mbpp | 0.004 | 0.10 | 0.800 |
| head_tail | govreport | 0.045 | 1.25 | 0.180 |
| bm25 | hotpotqa | 0.051 | 1.44 | 0.380 |
| bm25 | gsm8k | 0.191 | 6.01 | 0.400 |
| bm25 | mbpp | 0.016 | 0.40 | 0.800 |
| bm25 | govreport | 0.536 | 4.42 | 0.198 |

Note these are single-repeat step-validation numbers; the pilot uses 3 repeats and reports medians/IQR. Raw JSONL is git-ignored under `experiments/runs/`. Unit tests: **50 passing** (new query-preservation test for compression).

## Step 7 — `llmlingua2` compressor (done)

`src/pcbench/compressors/llmlingua2.py` wraps `llmlingua.PromptCompressor(use_llmlingua2=True)` with the configured token-classification model `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank` (BERT-base, ~0.7 GB VRAM in fp16) and token-level filtering (`rate=keep_ratio`, `use_context_level_filter=False`, `use_token_level_filter=True`). The compressed context is returned separately; the runner always re-appends the original query.

Validation on the RTX 2050 with the target tokenizer:
```powershell
.\.venv\Scripts\python scripts\check_compressor_ratios.py --methods llmlingua2 --samples 5 `
  --ratios 0.75,0.5,0.25 --json-out experiments/runs/step7_llmlingua2_ratio_check.json
```
- Loaded in 34.0 s, zero empty outputs across 60 compressions (5 samples × 4 datasets × 3 ratios).
- Actual ratios at target 0.75/0.50/0.25 (mean, max abs error): HotpotQA 0.739/0.490/0.249 (≤0.038), MBPP 0.743/0.503/0.240 (≤0.010), GovReport 0.747/0.502/0.263 (≤0.052), GSM8K 0.880/0.586/0.284 (≤0.130). The library's word-probability quantile threshold is computed with its own tokenizer and has a systematic offset on the repetitive fixed 8-shot GSM8K context; the benchmark therefore records the target-tokenizer `keep_ratio_actual` rather than assuming the requested ratio.
- Mean compression latency ≈0.12–0.74 s/sample.

End-to-end GPU mini-run (target + LLMLingua-2 loaded simultaneously, 1 sample/dataset, ratio 0.5):
```powershell
.\.venv\Scripts\python -m pcbench.cli run --config configs/experiment_pilot.yaml `
  --experiment-id step7_llmlingua2 --methods llmlingua2 --keep-ratios 0.5 `
  --samples-per-dataset 1 --repeats 1 --warmups 1 --no-resume `
  --out experiments/runs/step7_llmlingua2_1perdataset_r50.jsonl
```
- **4/4 rows `status=ok`**, 0 errors, 30.3 s (trial loop 19.6 s after 49.3 s target load and 34 s compressor load).
- Peak allocated VRAM 1.71–2.00 GB (both models resident), below the 3.5 GB limit.
- Trial examples: HotpotQA 1283→644 context tokens (0.502), compression 0.449 s/1.20 J, total 11.23 J, 1.59 s e2e; GSM8K 1661→973 (0.586), 0.343 s/6.33 J, total 194.91 J, 7.44 s e2e; MBPP 183→92 (0.503), 0.141 s/3.64 J, total 24.94 J, 1.22 s e2e, Pass@1=1.0; GovReport 2933→1425 (0.486), 0.818 s/13.36 J, total 166.57 J, 6.31 s e2e, ROUGE-L 0.133. Answer quality on these single examples is not a reliable estimate; the pilot aggregates 30 samples × 3 repeats.

## Step 8 — `selective_context` compressor (done)

`src/pcbench/compressors/selective_context.py` implements the self-information principle of Selective Context (Li et al., EMNLP 2023) at sentence granularity: a small causal LM (`gpt2`, fp16, ~0.3 GB VRAM) scores each token's negative log-likelihood, sentence scores are the mean token self-information, and the highest-scoring sentences are packed to the target token budget (shared `_selection_utils` selection). Contexts longer than GPT-2's 1024-position limit are scored in 512-token chunks with a 512-token prefix window, so no context is truncated before scoring. Scoring is inside the measured `compress()` phase.

Validation with the target tokenizer:
```powershell
.\.venv\Scripts\python scripts\check_compressor_ratios.py --methods selective_context --samples 5 `
  --ratios 0.75,0.5,0.25 --json-out experiments/runs/step8_selective_context_ratio_check.json
```
- Loaded in 15.8 s, zero empty outputs across 60 compressions.
- Ratios are exact because selection uses the target tokenizer directly: HotpotQA/GSM8K/GovReport actual ratios 0.750/0.500/0.250 (max error 0.000); MBPP actual 0.743/0.503/0.251 (max error ≤0.007) on the 5-sample check.
- Mean compression latency 0.16–1.49 s/sample.

End-to-end GPU mini-run (target + GPT-2 resident, 1 sample/dataset, ratio 0.5):
```powershell
.\.venv\Scripts\python -m pcbench.cli run --config configs/experiment_pilot.yaml `
  --experiment-id step8_selective_context --methods selective_context --keep-ratios 0.5 `
  --samples-per-dataset 1 --repeats 1 --warmups 1 --no-resume `
  --out experiments/runs/step8_selective_context_1perdataset_r50.jsonl
```
- **4/4 rows `status=ok`**, 0 errors, 30.5 s (trial loop 23.9 s).
- Peak allocated VRAM 1.28–1.58 GB (target + GPT-2 + scoring activations), below the 3.5 GB limit.
- Trial examples: HotpotQA 1283→642 (0.500), compression 0.619 s/1.54 J, total 4.78 J; GSM8K 1661→830 (0.500), 0.574 s/4.62 J, total 168.31 J; MBPP 183→92 (0.503), 0.947 s/15.15 J, total 24.84 J; GovReport 2933→1466 (0.500), 1.235 s/14.27 J, total 236.56 J. Compression energy on short MBPP is noisy because the 0.95 s scoring phase sits mostly at idle/boost transitions on the 45 W laptop GPU.

## Step 9 — `llmlingua` and `longllmlingua` with a 0.5B compressor (done)

**Deviation from papers:** the compressor LM is `Qwen/Qwen2.5-0.5B-Instruct` fp16 (same family as the target, loaded in addition to it) instead of a 7B compressor, because a 7B model does not fit in 4 GB VRAM. Total peak allocated VRAM with target + compressor stays below 2.3 GB. LongLLMLingua is question-aware (context passed as sentence chunks, question conditioned `after`, `condition_compare=True`, `context_budget="+100"`, `reorder_context="sort"`), but the query is still re-appended verbatim by the runner.

**Transformers 5 compatibility fix (`src/pcbench/compressors/_llmlingua_compat.py`):** `llmlingua` 0.2.2 assumes the pre-4.x legacy KV-cache format (`past_key_values[0][0]`, `for k, v in past_key_values`). Under transformers 5.20 the model returns a `DynamicCache` whose iterator yields `(k, v, sliding_window)` triples, so stock LLMLingua failed once iterative compression ran (`ValueError: too many values to unpack`). The fix is a small `CompatPromptCompressor` subclass:
- `PairIterDynamicCache(DynamicCache)` yields `(keys, values)` per layer when iterated, so LLMLingua's cache slicing works, while remaining a native cache for the model forward.
- `CompatPromptCompressor.get_ppl` overrides the cache handling: it coerces legacy lists or caches into `PairIterDynamicCache`, gets `past_length` via `get_seq_length()`, and calls the model with only the new token slice and full mask (`attention_mask[:, :end]`).
No files in site-packages were edited; the shim is local to the project and only loaded when LLMLingua/LongLLMLingua is instantiated.

**Short-prompt fix:** LLMLingua's iterative loop does nothing when the context is shorter than `iterative_size` (default 200); the MBPP context (~183 tokens) was returned nearly unchanged (actual ratio 0.995). The wrapper now uses the paper default 200 for normal prompts and `max(16, context_tokens // 2)` when the context is shorter than 200 (or an explicit `iterative_size` from `configs/models.yaml`), so compression actually runs on MBPP.

Validation on the RTX 2050:
```powershell
# short probe: one sample at ratio 0.5 for MBPP + GovReport
.\.venv\Scripts\python scripts\check_compressor_ratios.py --methods llmlingua --samples 1 `
  --ratios 0.5 --datasets mbpp,govreport
.\.venv\Scripts\python scripts\check_compressor_ratios.py --methods longllmlingua --samples 1 `
  --ratios 0.5 --datasets mbpp,hotpotqa

# end-to-end mini-run: target + compressor loaded together, 1 sample/dataset, ratio 0.5
.\.venv\Scripts\python -m pcbench.cli run --config configs/experiment_pilot.yaml `
  --experiment-id step9_llmlingua --methods llmlingua,longllmlingua --keep-ratios 0.5 `
  --samples-per-dataset 1 --repeats 1 --warmups 1 --no-resume `
  --out experiments/runs/step9_llmlingua_longllmlingua_1perdataset_r50.jsonl
```
- **8/8 rows `status=ok`**, 0 errors, 343.7 s total (llmlingua method block 78.3 s, longllmlingua 232.9 s); peak allocated VRAM 1.98–2.26 GB.
- Actual target-tokenizer ratios at requested 0.5: `llmlingua` 0.426–0.448 (slightly more compression than requested); `longllmlingua` 0.475–0.552 except MBPP 0.344 (question-aware filters compress short code context more aggressively). The pipeline records actual ratios rather than assuming requested ones.
- Compression cost is large and dominates total energy for these methods (single repeat, target included):

| method | dataset | context tokens | actual ratio | compression time (s) | compression GPU energy (J) | total GPU energy (J) | e2e (s) |
|---|---|---|---:|---:|---:|---:|---:|
| llmlingua | hotpotqa | 1283 | 0.426 | 5.55 | 41.67 | 43.54 | 6.07 |
| llmlingua | gsm8k | 1661 | 0.441 | 10.73 | 61.29 | 225.85 | 18.42 |
| llmlingua | mbpp | 183 | 0.448 | 1.35 | 26.73 | 36.15 | 2.36 |
| llmlingua | govreport | 2933 | 0.434 | 32.95 | 263.48 | 377.32 | 38.87 |
| longllmlingua | hotpotqa | 1283 | 0.552 | 34.18 | 111.26 | 113.36 | 34.85 |
| longllmlingua | gsm8k | 1661 | 0.515 | 62.23 | 201.57 | 375.97 | 69.28 |
| longllmlingua | mbpp | 183 | 0.344 | 17.06 | 78.91 | 83.19 | 18.27 |
| longllmlingua | govreport | 2933 | 0.475 | 82.66 | 526.04 | 684.82 | 91.93 |

- Practical implication: LongLLMLingua costs ~17–83 s per compression on this laptop, so a full 30-sample × 3-ratio × 3-repeat pilot would take many hours just for this condition; the plotting/analysis pipeline and resumable runner support any subset and the full grid can be resumed later.
- Unit tests: **52 passing** (new tests for adaptive `iterative_size` on short contexts and LongLLMLingua forwarding it).
