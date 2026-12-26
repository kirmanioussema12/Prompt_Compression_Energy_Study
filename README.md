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
├── scripts/                 # download_datasets, build_pilot_sets, smoke_test, analyze_results
├── experiments/runs         # raw JSONL results
├── experiments/results      # summary CSV, figures, tables
├── docs/figures             # committed overview + per-method matplotlib figures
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
- [x] **Step 10** — reduced pilot run (2 samples/dataset × 4 datasets × 19 conditions × 1 repeat = 152 trials); full 30-sample × 3-repeat grid is documented and resumable (pending)
- [x] **Step 11** — analyze reduced pilot (aggregation, quality retention, energy savings, matplotlib plots) + hyperparameter table
- [ ] **Step 12** — staged scaling run completed on RTX 2050 (640 fast-method rows + 24 reduced LongLLMLingua rows = 664 trials analysed); full 100–200-example main-scale run pending on Narval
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

## Step 10 — reduced pilot run on RTX 2050 (done; full 30-sample grid resumable)

The full configured pilot grid is 30 samples/dataset × 4 datasets × 19 conditions × 3 repeats = **6,840 trials**. On this laptop the model-based compressors make that impractical in one sitting (LongLLMLingua alone is ~17–83 s per compression, i.e. >15 h for its 1,080 trials). A **reduced pilot covering the complete hyperparameter grid** was run instead: 2 samples/dataset × 4 datasets × 19 conditions × 1 repeat = **152 trials** (all 7 methods including identity, all 3 keep ratios `0.75, 0.50, 0.25`, 1 warmup per compressor/target). The model order was chosen so the expensive `longllmlingua` block runs last and partial results are usable on interruption.

```powershell
.\.venv\Scripts\python -m pcbench.cli run --config configs/experiment_pilot.yaml `
  --experiment-id step10_pilot_reduced `
  --methods identity,head_tail,bm25,selective_context,llmlingua2,llmlingua,longllmlingua `
  --samples-per-dataset 2 --repeats 1 --warmups 1 --no-resume `
  --out experiments/runs/step10_pilot_reduced_2perdataset.jsonl
```

Result (runner summary `experiments/runs/step10_pilot_reduced_2perdataset.jsonl.summary.json`):
- **152/152 rows `status=ok`, 0 errors**, elapsed **1656.01 s (27.6 min)**
- `gpu_backend=power_sampler`, enforced power limit 45 W, 50 Hz trapezoidal sampling; `cpu_energy_measured=false` (Windows)
- all 152 trials used `decode_mode=cuda_graph_static_cache`; peak allocated VRAM **2542.5 MB** (below the 3.5 GB spill warning line)
- raw JSONL is git-ignored under `experiments/runs/` (can be resumed; rerun the same command with `--config configs/experiment_pilot.yaml` default 30 samples/3 repeats without `--no-resume` and the same experiment id to fill missing samples/repeats—existing `status=ok` keys are skipped).

### Reduced-pilot overall medians (n = 8 samples per condition: 2 samples × 4 datasets)

Percent columns are medians of per-sample baseline-relative values; negative energy saving or latency improvement means **worse than the uncompressed baseline**. Raw quality scores and energies have different scales across datasets, so use the per-dataset CSVs/plots for absolute values. With only 2 samples/dataset this is a pipeline/methodology demonstration, not a stable quality estimate.

| method | compression ratio | n | quality retention % | total-energy saving % | target-energy saving % | e2e latency improvement % | compression latency s | compression GPU energy J | compression share % | actual compression ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| identity | n/a | 8 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| head_tail | 0.75 | 8 | 100.00 | -9.91 | -8.67 | -39.35 | 0.08 | 1.54 | 1.51 | 0.75 |
| head_tail | 0.50 | 8 | 100.00 | -6.79 | -6.45 | -26.83 | 0.04 | 0.50 | 1.08 | 0.50 |
| head_tail | 0.25 | 8 | 100.00 | -9.58 | -8.26 | -51.60 | 0.07 | 1.43 | 1.32 | 0.25 |
| bm25 | 0.75 | 8 | 100.00 | -38.33 | -32.06 | -161.57 | 0.26 | 4.69 | 4.11 | 0.75 |
| bm25 | 0.50 | 8 | 100.00 | -24.85 | -20.42 | -117.19 | 0.32 | 2.69 | 4.03 | 0.50 |
| bm25 | 0.25 | 8 | 100.00 | -13.32 | -7.06 | -47.55 | 0.30 | 5.17 | 6.94 | 0.25 |
| selective_context | 0.75 | 8 | 88.88 | -32.00 | -18.33 | -57.21 | 1.10 | 19.02 | 10.13 | 0.75 |
| selective_context | 0.50 | 8 | 100.00 | -1.91 | 5.76 | 1.18 | 0.59 | 12.28 | 8.08 | 0.50 |
| selective_context | 0.25 | 8 | 88.09 | 13.02 | 17.11 | 24.66 | 0.25 | 6.33 | 7.77 | 0.25 |
| llmlingua2 | 0.75 | 8 | 100.00 | 5.96 | 10.20 | 21.09 | 0.28 | 5.17 | 6.93 | 0.74 |
| llmlingua2 | 0.50 | 8 | 99.14 | 16.05 | 20.48 | 20.30 | 0.36 | 8.03 | 8.32 | 0.50 |
| llmlingua2 | 0.25 | 8 | 90.06 | 19.65 | 25.02 | 2.59 | 0.35 | 7.97 | 9.01 | 0.25 |
| llmlingua | 0.75 | 8 | 68.20 | -69.98 | 18.61 | -40.23 | 2.66 | 57.12 | 44.06 | 0.68 |
| llmlingua | 0.50 | 8 | 66.89 | -20.16 | 32.82 | -53.87 | 2.55 | 54.96 | 40.02 | 0.44 |
| llmlingua | 0.25 | 8 | 71.42 | -17.10 | 31.73 | -41.07 | 3.36 | 64.21 | 52.80 | 0.23 |
| longllmlingua | 0.75 | 8 | 71.43 | -170.48 | 25.92 | -354.98 | 19.67 | 200.61 | 79.31 | 0.71 |
| longllmlingua | 0.50 | 8 | 79.78 | -151.32 | 37.76 | -500.30 | 22.82 | 163.00 | 81.81 | 0.49 |
| longllmlingua | 0.25 | 8 | 93.12 | -133.61 | 7.31 | -558.13 | 29.16 | 135.41 | 66.12 | 0.26 |

What this small pilot already shows:
- **`llmlingua2`** is the only method with positive median end-to-end GPU energy saving at every ratio (+6% / +16% / +20%) while keeping ~90–100% median quality retention; its BERT classifier overhead is modest (5–8 J compression energy, 7–9% of trial energy; 0.28–0.36 s latency).
- **`selective_context`** is near break-even at 0.50 (quality retention 100%, total energy -1.9%, latency +1.2%) and positive at 0.25 (+13% total energy, +24.7% latency, 88% retention), but overhead dominates at 0.75 (-32%).
- **`llmlingua` / `longllmlingua`** do reduce target-model energy substantially (target saving +19% to +38% median), exactly the paper's premise, but compressor cost is far larger on this 0.5B/45 W laptop: compression is 40–82% of total GPU energy and 2.6–29 s median latency, producing negative end-to-end savings (-17% to -170%) and much worse latency. LongLLMLingua's question-aware scoring is especially costly.
- **`head_tail` / `bm25`** have very low overhead but show negative median total/target savings here; with only 2 samples/dataset, answer-length variation dominates target decode energy. These numbers need the full 30-sample × 3-repeat pilot before drawing quality/energy conclusions.
- Full-grid continuation command (resumable, skips existing keys; expects `configs/experiment_pilot.yaml` defaults: 30 samples/dataset, 3 repeats, 2 warmups):

```powershell
.\.venv\Scripts\python -m pcbench.cli run --config configs/experiment_pilot.yaml `
  --experiment-id step10_pilot_reduced `
  --out experiments/runs/step10_pilot_reduced_2perdataset.jsonl
```

## Step 11 — analysis, statistics and matplotlib plotting (done on reduced pilot)

`src/pcbench/analysis/` + `scripts/analyze_results.py`:
- `aggregate.py` — keeps `status=="ok"` rows; per sample × condition takes the **median across repeats**; joins each sample to its own dataset identity baseline; computes quality retention, quality delta, end-to-end/target energy savings, latency improvement, compression energy share and compression energy over baseline; summarizes per dataset and overall with median, mean, IQR and n. A wide-format bug found on real data (when a metric is all-NaN for one condition, `groupby.apply` produced a ragged stacked table instead of one row per condition) was fixed by building explicit records and emitting consistent NaN keys; a regression test covers it.
- `plots.py` — matplotlib (`Agg`) figures for **12 metrics**: 12 overview figures (one panel per dataset, one line per method across compression ratios) + 84 per-method figures (`by_method/<metric>/<method>.png`, panels for each dataset plus `ALL`), with n annotations, IQR whiskers, dashed identity baseline and exact requested-vs-actual compression-ratio diagonal on the ratio metric.
- `report.py` — builds the hyperparameter table from configs + raw rows, writes CSV/markdown/PNG, generates all plots, writes `analysis_manifest.json`, and copies the public figure set to `docs/figures/`.
- `scripts/analyze_results.py` — CLI entry point.

```powershell
.\.venv\Scripts\python scripts\analyze_results.py `
  --runs experiments/runs/step10_pilot_reduced_2perdataset.jsonl `
  --out-dir experiments/results/pilot_reduced `
  --public-figures-dir docs/figures `
  --experiment-id step10_pilot_reduced --warmups 1
```

Outputs (git-ignored run artifacts under `experiments/results/pilot_reduced/`):
- `sample_level.csv` (152 rows), `summary_by_dataset.csv` (76 condition×dataset rows), `summary_overall.csv` (19 condition rows)
- `hyperparameters.csv`, `hyperparameters.md`, `hyperparameters_table.png`
- `figures/overview_*.png` (12 files) and `figures/by_method/<metric>/<method>.png` (84 files) — committed copies under `docs/figures/`
- `analysis_manifest.json`
- Unit tests: **57 passing** (5 new analysis tests: repeat medians + derived metrics, wide summary with an all-NaN metric, plot PNG generation, hyperparameter table, and end-to-end report smoke test). The real reduced-pilot analysis ran successfully on 152/152 rows.

## Step 12 — staged scaling run on RTX 2050 (done; full main-scale run pending on Narval)

To get more than the 2-sample reduced pilot without making the 4 GB laptop run LongLLMLingua for hours, the scaling run was staged:
- **Fast methods** (`identity`, `head_tail`, `bm25`, `selective_context`, `llmlingua2`, `llmlingua`): 5 samples/dataset × 4 datasets × 16 conditions × 2 repeats = **640 trials**.
- **`longllmlingua`**: **24 trials** (2 samples/dataset × 4 datasets × 3 ratios × 1 repeat) extracted from the Step 10 reduced pilot, keeping their original provenance in `experiments/runs/step12_long_reduced_from_step10.jsonl`.
- **Combined staged analysis set:** **664 successful rows** (`status=ok`, 0 errors).

```powershell
.\.venv\Scripts\python -m pcbench.cli run --config configs/experiment_pilot.yaml `
  --experiment-id step12_staged_fast `
  --methods identity,head_tail,bm25,selective_context,llmlingua2,llmlingua `
  --samples-per-dataset 5 --repeats 2 --warmups 2 `
  --out experiments/runs/step12_staged_fast_5samples_2repeats.jsonl
```

Run facts:
- The fast run was paused cleanly at 436/640 rows during the first session; after a Windows reboot cleared a CUDA TDR/bus-reset state, the final **204 rows completed in 1628.19 s (27.1 min)**, with **0 errors**, 436 existing rows skipped, and all 640 rows `status=ok`.
- `gpu_backend=power_sampler` (50 Hz trapezoidal integration, enforced 45 W limit); `cpu_energy_measured=false` on Windows.
- All 640 fast rows used `decode_mode=cuda_graph_static_cache`; peak allocated VRAM was **2531.3 MB** (below the 3.5 GB spill warning line).
- Mixed sampling is explicit: fast methods have 5 samples/dataset × 2 repeats; LongLLMLingua has 2 samples/dataset × 1 repeat. The hyperparameter table and figure annotations show this per-method sampling.

### Staged overall medians

Values are medians of per-sample baseline-relative values; negative energy saving or latency improvement means worse than the uncompressed baseline. `n = 20` samples per condition for fast methods (2 repeats are first collapsed to a per-sample median; 5 samples × 4 datasets), and `n = 8` for LongLLMLingua (2 samples × 4 datasets). **Quality retention** is defined only where the baseline quality score is non-zero, so its ALL-datasets `n` is **15** for fast methods and **5** for LongLLMLingua (raw quality scores are still available for all 20/8 samples).

| method | compression ratio | n | quality retention % | total-energy saving % | target-energy saving % | e2e latency improvement % | compression latency s | compression GPU energy J | compression share % | actual compression ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| identity | n/a | 20 | 100.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| head_tail | 0.75 | 20 | 100.00 | -6.25 | -4.94 | 3.33 | 0.03 | 0.76 | 0.70 | 0.75 |
| head_tail | 0.50 | 20 | 100.00 | 16.73 | 18.38 | 1.53 | 0.02 | 0.55 | 0.65 | 0.50 |
| head_tail | 0.25 | 20 | 100.00 | 30.31 | 30.55 | 12.78 | 0.02 | 0.47 | 0.49 | 0.25 |
| bm25 | 0.75 | 20 | 100.00 | 22.80 | 23.75 | -12.70 | 0.08 | 1.65 | 1.94 | 0.75 |
| bm25 | 0.50 | 20 | 100.00 | 14.27 | 17.03 | -27.36 | 0.08 | 1.59 | 1.60 | 0.50 |
| bm25 | 0.25 | 20 | 100.00 | 11.66 | 14.59 | -52.78 | 0.10 | 1.95 | 4.35 | 0.25 |
| selective_context | 0.75 | 20 | 96.75 | -33.14 | -7.01 | -81.35 | 0.77 | 18.26 | 17.11 | 0.75 |
| selective_context | 0.50 | 20 | 100.00 | 15.44 | 27.54 | -22.63 | 0.32 | 6.49 | 9.77 | 0.50 |
| selective_context | 0.25 | 20 | 100.00 | 19.69 | 27.83 | -27.00 | 0.54 | 10.03 | 8.23 | 0.25 |
| llmlingua2 | 0.75 | 20 | 97.25 | 3.21 | 12.64 | -38.85 | 0.23 | 4.74 | 6.10 | 0.74 |
| llmlingua2 | 0.50 | 20 | 87.41 | -26.09 | -11.46 | -34.22 | 0.24 | 6.95 | 10.08 | 0.50 |
| llmlingua2 | 0.25 | 20 | 90.06 | 0.48 | 4.94 | -16.07 | 0.32 | 8.13 | 7.67 | 0.26 |
| llmlingua | 0.75 | 20 | 91.04 | -69.46 | 21.27 | -163.90 | 2.63 | 55.34 | 44.34 | 0.69 |
| llmlingua | 0.50 | 20 | 72.88 | -73.69 | 25.48 | -217.58 | 3.84 | 73.05 | 55.66 | 0.44 |
| llmlingua | 0.25 | 20 | 74.55 | -66.97 | 26.64 | -213.80 | 4.33 | 71.36 | 57.96 | 0.23 |
| longllmlingua | 0.75 | 8 | 71.43 | -257.51 | 13.04 | -895.04 | 19.67 | 200.61 | 79.31 | 0.71 |
| longllmlingua | 0.50 | 8 | 79.78 | -193.41 | 35.36 | -896.87 | 22.82 | 163.00 | 81.81 | 0.49 |
| longllmlingua | 0.25 | 8 | 93.12 | -155.85 | 8.04 | -1241.40 | 29.16 | 135.41 | 66.12 | 0.26 |

What the larger staged run shows:
- **Small-pilot ranking is not stable.** With 2 samples/dataset, `llmlingua2` was the only method positive at all ratios; with 5 samples/dataset it is +3.2% at 0.75, -26.1% at 0.50, and +0.5% at 0.25, with macro-quality retention 87–97% and negative median latency improvement (-16% to -39%). Output-length variation still dominates a 5-sample median; a full 100–200-example run on Narval is needed for stable estimates.
- **`head_tail` and `bm25` look much more favorable at 5 samples/dataset.** Their overhead is tiny (0.02–0.10 s, 0.5–2.0 J), median total-energy savings are positive at most ratios (head_tail 0.25 +30.3%, bm25 0.75 +22.8%), and macro-quality retention is 100%; however bm25 latency is often worse (-12.7% to -52.8%), and these quality medians are based on 15 baseline-nonzero samples.
- **`selective_context`** saves target energy at 0.50/0.25 (+27.5%/+27.8%) and total energy (+15.4%/+19.7%) with 100% median retention, but compressor latency makes end-to-end latency worse (-22.6%/-27.0%) and overhead dominates at 0.75 (-33.1% total energy).
- **`llmlingua` / `longllmlingua`** confirm the central cost finding: target-model energy falls (llmlingua +21% to +27%, longllmlingua +8% to +35% median), but the compressor consumes **44–58%** and **66–82%** of total trial GPU energy respectively, producing **-67% to -74%** and **-156% to -258%** median total-energy saving and 2.6–29.2 s compressor latency (end-to-end latency improvement -164% to -1241%). LongLLMLingua's question-aware scoring remains especially expensive.
- Because LongLLMLingua uses the smaller reused set, fast-vs-long comparisons are descriptive only. All 664 rows, per-dataset summaries (`summary_by_dataset.csv`), sample-level tables, and 96 figures are in `experiments/results/staged_pilot/` and `docs/figures/`.

## Pre-Narval hardening and main-run readiness (2026-12-26)

The completed RTX 2050 staged state is preserved on branch
`experiment/rtx2050-staged-pilot-v1` (commit `dcd1590`) before this hardening
work on `main`. The staged raw rows were **not** rerun: the default runner
policy remains backwards-compatible (`sample_selection: first`,
`task_order: sequential`, pilot max-new-token settings and 4096 cache), and the
664-row analysis was regenerated with the enhanced reporting layer without a
GPU job.

### Runner and dataset changes

- **Seeded common sample subsets:** `--sample-selection {first,random}` (and
  `sample_selection` in configs) selects either the legacy prefix or a fixed
  seeded subset shared by every method. The summary JSON now records the
  effective config, policy, seed, and selected sample IDs. Random selection
  draws from the largest available processed pool rather than a tiny exact
  prefix file.
- **Randomized within-method trial order:** `--task-order {sequential,randomized}`
  (and `task_order` in configs) deterministically shuffles each method's full
  task list using the run seed *before* filtering completed resume keys.
  Method blocks remain outermost because only one compressor is loaded at a
  time; this avoids confounding condition/dataset with time/thermal drift
  within each method. Resuming reproduces the same order.
- **Truncation tracking:** every new row records
  `hit_max_new_tokens` (`finish_reason == "length"`); run summaries count
  `written_truncated`; logs mark truncated trials; analysis derives the flag
  for legacy rows from `finish_reason`.
- **Target cache override:** `target_max_cache_len` in an experiment config
  (or `--max-cache-len`) sets the CUDA-graph `StaticCache` capacity. Staged
  runs used 4096; `configs/experiment_main.yaml` uses 6144 for the longer
  pilot100 GovReport prompts (about +25 MB KV cache on the 0.5B target).
- **Pilot100 processed sets built:** `data/processed/*_pilot100.jsonl`
  contain 100 samples for every dataset. HotpotQA, GSM8K and MBPP are the
  deterministic prefix of the pilot30 files. The original GovReport
  1000–3000 report-token filter yields only 58 documents, so pilot100 uses
  `scripts/build_pilot_sets.py --samples 100 --govreport-max-tokens 4000`
  (1000–4000 range; prompt tokens 1280–4033, median 3188.5). The main CLI dry
  run now reports 19 conditions × 4 datasets × 100 samples × 3 repeats =
  **22,800 planned trials**. `target_max_cache_len=6144` covers the longest
  pilot100 prompt (4033) + 1024 new tokens (5057).
- **Main generation budgets raised after finding truncation:** staged
  diagnostics showed **140/664 trials (21.1%) hit `max_new_tokens`** — GSM8K
  105/166 (63.3%, cap 256) and GovReport 35/166 (21.1%, cap 512); HotpotQA and
  MBPP had 0%. Because truncation can bias quality, latency and energy
  comparisons, `configs/experiment_main.yaml` raises GSM8K to **768** and
  GovReport to **1024** new tokens (HotpotQA 256 and MBPP 512 unchanged).
- **Main run / analysis SLURM scripts added:**
  `deploy/narval/run_main.sh` (resumable 12 h job for the 22,800-trial grid;
  resubmit if the walltime limit interrupts a method block) and
  `deploy/narval/analyze_main.sh` (writes `experiments/results/main_pilot100/`
  and refreshes public figures). `configs/experiment_main.yaml` uses
  `task_order: randomized` and seed 42.

### Analysis changes

- `aggregate.py` now also writes `included_samples.csv` (exact sample coverage
  per method/condition/trial), `truncation_diagnostics.csv` (per
  dataset/method/condition truncation %, output-token stats, finish-reason
  counts), and `summary_macro.csv` (equal-dataset-weight mean/median of the
  four per-dataset medians; `summary_overall.csv` remains pooled-sample).
- `stats.py` adds deterministic non-parametric **bootstrap 95% CIs for
  medians** (`bootstrap_ci.csv`, 500 resamples, seed 42; configurable with
  `--bootstrap-samples/--bootstrap-seed`) and **paired two-sided Wilcoxon
  signed-rank tests** against baseline zero saving/improvement/quality change
  (`paired_wilcoxon.csv`, BH FDR within each dataset × metric family). These
  are exploratory with the small staged n.
- `analysis_manifest.json` now records truncation summaries, sample manifest
  counts, sample selection, task order, and analysis settings; the
  hyperparameter table includes selection/order, cache capacity, truncation,
  and paired-test/bootstrap notes.
- **Staged diagnostics finding:** 140/664 truncated rows; e.g. ALL pooled
  paired tests are significant after BH FDR for the large `llmlingua` and
  `longllmlingua` total-energy penalties, while several small 5-sample/dataset
  positive savings are not significant. GovReport/GSM8K truncation means
  staged quality-retention numbers should be read as pilot evidence only; do
  not pool them with main-run results (which use larger generation budgets and
  100 prompts/dataset).
- Full test suite: **62 passing**. A short local GPU smoke trial with the main
  config validated `max_cache_len=6144`, randomized order and truncation flags
  (`experiments/runs/smoke_enhanced_main_20261226.jsonl`).

## Plots and hyperparameters (matplotlib)

The analysis/plotting layer is `src/pcbench/analysis/` + `scripts/analyze_results.py`. The committed public figures under `docs/figures/` are regenerated from the staged 664-trial analysis (Step 12); the earlier reduced-pilot command from Step 11 remains valid for the historical 152-row outputs.

```powershell
.\.venv\Scripts\python scripts\analyze_results.py `
  --runs experiments/runs/step12_staged_fast_5samples_2repeats.jsonl `
         experiments/runs/step12_long_reduced_from_step10.jsonl `
  --out-dir experiments/results/staged_pilot `
  --public-figures-dir docs/figures `
  --experiment-id step12_staged_pilot --warmups 2
```

It writes:
- `summary_by_dataset.csv`, `summary_overall.csv`, `sample_level.csv` — medians, means, IQRs, and per-sample baseline-relative metrics;
- `summary_macro.csv` — equal-dataset-weight macro summaries of the per-dataset medians;
- `truncation_diagnostics.csv` and `included_samples.csv` — output truncation/output-length diagnostics and exact sample coverage;
- `bootstrap_ci.csv` and `paired_wilcoxon.csv` — bootstrap median 95% CIs and paired Wilcoxon tests vs baseline (BH FDR);
- `hyperparameters.csv` / `hyperparameters.md` / `hyperparameters_table.png` — the exact benchmark and method hyperparameters;
- `figures/overview_<metric>.png` — **one figure per metric**, one panel per dataset, lines for **every method** against the compression ratio (dashed reference = identity baseline);
- `figures/by_method/<metric>/<method>.png` — **one figure per metric and per method**, panels for HotpotQA, GSM8K, MBPP, GovReport plus an ALL-datasets panel, with per-point `n` annotations;
- copies of all public figures under `docs/figures/` (including `docs/figures/by_method/`).

Metrics plotted (all are defined in `src/pcbench/analysis/plots.py`):

| metric key | meaning |
|---|---|
| `quality_retention_pct` | compressed quality ÷ per-sample identity baseline quality × 100 |
| `quality_score` | raw dataset metric (HotpotQA F1, GSM8K accuracy, MBPP Pass@1, GovReport ROUGE-L) |
| `energy_saving_pct` | (baseline total GPU energy − compressed total GPU energy) ÷ baseline total GPU energy × 100; positive is better |
| `target_energy_saving_pct` | target-model-only GPU energy saving (excludes compressor energy) |
| `latency_improvement_pct` | (baseline e2e latency − compressed e2e latency) ÷ baseline e2e latency × 100 |
| `compression_latency_s` | measured compressor latency |
| `compression_energy_gpu_j` | measured compressor GPU energy |
| `compression_energy_share_pct` | compressor GPU energy ÷ total trial GPU energy × 100 |
| `total_energy_gpu_j` | compressor + target-model GPU energy |
| `target_energy_gpu_j` | target-model prefill + decode GPU energy |
| `e2e_latency_s` | compressor + prefill + decode latency |
| `keep_ratio_actual` | actual compression ratio (fraction of context tokens kept, measured with the target tokenizer; stored under the backwards-compatible column name) |

Hyperparameter grid configured in `configs/experiment_pilot.yaml` / `configs/models.yaml` / `configs/methods.yaml` (staged pilot values shown; the main config raises GSM8K to 768 and GovReport to 1024 new tokens and uses a 6144-token static cache):
- target `Qwen/Qwen2.5-0.5B-Instruct` fp16, CUDA graph `StaticCache` decode (4096 staged / 6144 main), greedy, max new tokens `hotpotqa=256, gsm8k=256, mbpp=512, govreport=512` (staged); main `hotpotqa=256, gsm8k=768, mbpp=512, govreport=1024`;
- compression ratio grid `[0.75, 0.50, 0.25]` (fraction of original context tokens kept; lower = stronger compression; query always preserved verbatim; config/CSV field names retain `keep_ratios` / `keep_ratio_target`);
- `head_tail`: first/last `ratio/2`; `bm25`: BM25 sentence selection restored to original order;
- `selective_context`: GPT-2 self-information sentence scoring (fp16, CUDA), 512-token chunks with 512-token prefix;
- `llmlingua`: Qwen2.5-0.5B compressor, `rank_method=llmlingua`, `concate_question=false`;
- `longllmlingua`: same compressor, question-aware sentence chunks, `condition_in_question=after_condition`, `reorder_context=sort`, `dynamic_context_compression_ratio=0.3`, `condition_compare=true`, `context_budget=+100`;
- `llmlingua2`: `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank`, token-level filter only (`use_context_level_filter=false`), `rate=keep_ratio`;
- energy: GPU `power_sampler` at 50 Hz trapezoidal integration, implausible samples rejected, 45 W enforced limit; CPU energy unavailable on Windows.

### Figure gallery (staged run: 640 fast-method trials + 24 LongLLMLingua trials = 664)

Committed PNGs under `docs/figures/` are generated from the staged 664-trial analysis (Step 12); rerun the command above to refresh them. “Compression ratio” in the plots means the **fraction of original context tokens kept** (0.25 = strongest compression, 1.0 = uncompressed identity baseline); internal CSV/config columns keep their original `keep_ratio_*` names. In every chart the black star at ratio 1.0 is the identity baseline, the dashed line is its reference level, points are medians across samples, and whiskers are IQR. Per-dataset points use **n = 5** for fast methods and **n = 2** for LongLLMLingua (ALL panels: n = 20 and n = 8); quality-retention panels only include samples with a non-zero baseline quality score (ALL: n = 15 fast / n = 5 LongLLMLingua). The hyperparameter table below shows the per-method sampling explicitly.

**Hyperparameters set**

![Hyperparameter table](docs/figures/hyperparameters_table.png)

Full machine-readable table: [`docs/figures/hyperparameters.md`](docs/figures/hyperparameters.md).

**Quality metrics**

![Quality retention by method](docs/figures/overview_quality_retention_pct.png)

![Raw quality score by method](docs/figures/overview_quality_score.png)

**Energy metrics**

![End-to-end GPU energy saving](docs/figures/overview_energy_saving_pct.png)

![Target-model GPU energy saving](docs/figures/overview_target_energy_saving_pct.png)

![Compression GPU energy](docs/figures/overview_compression_energy_gpu_j.png)

![Compression share of total GPU energy](docs/figures/overview_compression_energy_share_pct.png)

![Total GPU energy](docs/figures/overview_total_energy_gpu_j.png)

![Target-model GPU energy](docs/figures/overview_target_energy_gpu_j.png)

**Latency metrics**

![End-to-end latency improvement](docs/figures/overview_latency_improvement_pct.png)

![Compression latency](docs/figures/overview_compression_latency_s.png)

![End-to-end latency](docs/figures/overview_e2e_latency_s.png)

**Compression-ratio adherence**

![Actual compression ratio (fraction kept)](docs/figures/overview_keep_ratio_actual.png)

### Per-method figures (12 metrics × 7 methods)

Every metric also has one dedicated figure per method at `docs/figures/by_method/<metric>/<method>.png` (84 files). Available method columns: `identity`, `head_tail`, `bm25`, `selective_context`, `llmlingua2`, `llmlingua`, `longllmlingua`; metric directories match the 12 keys in the table above. Each figure shows the four dataset panels plus an `ALL`-datasets panel, median ± IQR, per-point `n`, and the identity baseline.

Example — end-to-end GPU energy saving for `llmlingua2`:

![llmlingua2 energy saving per method figure](docs/figures/by_method/energy_saving_pct/llmlingua2.png)

## Narval (Digital Research Alliance) deployment

Narval is currently in the Alliance-mandated **external network shutdown
(2026-12-23 to 2027-01-05)**, so the cluster cannot be reached yet. The local
migration prep is complete and lives in [`deploy/narval/`](deploy/narval/):

- `README.md` — step-by-step runbook for after Narval reopens (SSH/Duo,
  bundle transfer, SLURM account/GPU check, login-node environment setup,
  smoke test, verification/analysis, copying results back);
- `env_setup.sh` + `requirements-narval.txt` + `download_models.py` — create
  a Linux `.venv` on a login node and cache the three HuggingFace models onto
  scratch (A100 compute nodes have no internet);
- `smoke_test.sh` — short 1-sample/dataset A100 GPU smoke job (`identity`,
  `head_tail`, `llmlingua2`) to validate CUDA/NVML/offline caches;
- `resume_step12.sh` — resumable verification/continuation of the now-complete
  640-row staged fast run (`step12_staged_fast_5samples_2repeats.jsonl`); on
  the finished bundle all 640 rows are skipped, and if a run is ever
  incomplete it fills the missing rows;
- `analyze_staged.sh` — CPU SLURM job that combines the 640 fast rows with the
  24 reduced LongLLMLingua rows (664 total) into
  `experiments/results/staged_pilot/` and `docs/figures/`;
- `run_main.sh` — resumable 12 h A100 job for the full 22,800-trial main grid
  using `data/processed/*_pilot100.jsonl`, `configs/experiment_main.yaml`
  (randomized within-method order, larger GSM8K/GovReport generation budgets,
  6144-token static cache), and the new truncation/summary logging. Resubmit
  the script after a walltime interruption; completed `status=ok` rows are
  skipped;
- `analyze_main.sh` — CPU SLURM job that writes
  `experiments/results/main_pilot100/` (including macro, truncation, bootstrap
  CI and paired-test tables) and copies public figures;
- `build_bundle.py` — builds the portable transfer archive including the
  completed raw experiment JSONLs, `experiments/results/` (both reduced and
  staged analyses), pilot100 processed sets, and `docs/figures/`, while
  excluding the Windows `.venv`, `.git`, and raw dataset downloads. The
  archive is outside the repo at
  `C:\Users\MSI\Desktop\Experiments\pcbench_narval_bundle_20261226.tar.gz`.

The local staged run is **complete and analysed** (640/640 fast rows ok,
0 errors; 664-row combined analysis; regenerated figures and enhanced tables).
The main grid is also prepared locally: pilot100 processed sets exist for all
four datasets and `run_main.sh`/`analyze_main.sh` are ready. The remaining use
of Narval is to validate the environment/GPU with the smoke test and then run
the full main-scale Step 12 (22,800 trials) and Step 13 experiments.

After 2027-01-05, test `ssh computecanada` from PowerShell and follow
[`deploy/narval/README.md`](deploy/narval/README.md). The SLURM scripts have an
`--account=def-XXXX` placeholder; confirm the real allocation account with
`sacctmgr -nP show assoc user $USER format=account` on the login node and pass
`--account=<account>` to `sbatch` (or edit the script).
