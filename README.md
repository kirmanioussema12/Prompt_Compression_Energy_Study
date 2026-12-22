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
> `pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128`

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
- [ ] **Step 1** — `energy/` module + dummy 2 s GPU workload energy test (NVML)
- [ ] **Step 2** — `models/hf_runner.py` with Qwen2.5-0.5B-Instruct, prefill/decode timing
- [ ] **Step 3** — download 4 datasets, build `data/processed/*_pilot30.jsonl`
- [ ] **Step 4** — `evaluation/` metrics + unit tests
- [ ] **Step 5** — `identity` baseline pipeline on 5 samples/dataset
- [ ] **Step 6** — `head_tail` and `bm25` compressors
- [ ] **Step 7** — `llmlingua2` compressor
- [ ] **Step 8** — `selective_context` compressor
- [ ] **Step 9** — `llmlingua` and `longllmlingua` with small compressor LM
- [ ] **Step 10** — run pilot (30 × 4 datasets × 19 conditions × 3 repeats)
- [ ] **Step 11** — analyze pilot (aggregation, quality retention, energy savings, plots)
- [ ] **Step 12** — scale to main run (100–200 examples), resumable execution
- [ ] **Step 13** — thesis tables/figures (+ optional second target model robustness check)
