# Benchmark and method hyperparameters

| component | parameter | value | notes |
|---|---|---|---|
| Target model | model | Qwen/Qwen2.5-0.5B-Instruct | fp16 causal LM; fits in 4 GB RTX 2050 |
| Target model | dtype / device | float16 / cuda |  |
| Target model | decoding | greedy (do_sample=false, temperature=1.0, top_p=1.0) | batch size 1, flash/sdpa default attention |
| Target model | max_new_tokens by dataset | hotpotqa=256, gsm8k=256, mbpp=512, govreport=512 |  |
| Target model | decode mode | cuda_graph_static_cache | persistent StaticCache + CUDA graph replay |
| Energy meter | backend | GPU: power_sampler @ 50 Hz trapezoid integration; power_limit=enforced GPU limit (45 W) W; implausible samples rejected; CPU energy unavailable on Windows |  |
| Benchmark grid | datasets | hotpotqa, gsm8k, mbpp, govreport |  |
| Benchmark grid | samples per dataset (actual) | govreport=2, gsm8k=2, hotpotqa=2, mbpp=2 | unique samples present across all rows; see 'sampling by method' for staged counts |
| Benchmark grid | compression ratio grid | 0.75, 0.5, 0.25 | fraction of original context tokens kept (lower = stronger compression); query always preserved verbatim |
| Benchmark grid | repeats (actual max + 1) | 1 | per sample × dataset × condition |
| Benchmark grid | sampling by method (actual) | identity: 2 samples/dataset × 1 repeat(s); head_tail: 2 samples/dataset × 1 repeat(s); bm25: 2 samples/dataset × 1 repeat(s); selective_context: 2 samples/dataset × 1 repeat(s); llmlingua2: 2 samples/dataset × 1 repeat(s); llmlingua: 2 samples/dataset × 1 repeat(s); longllmlingua: 2 samples/dataset × 1 repeat(s) | mixed counts indicate a staged run with expensive methods kept at a reduced sample count |
| Benchmark grid | warmups | 1 | unmeasured target and per-compressor warm-up calls |
| Benchmark grid | seed | 42 |  |
| Benchmark grid | experiment id | step10_pilot_reduced |  |
| Benchmark grid | successful trial rows analysed | 152 |  |
| Benchmark grid | failed rows | excluded from analysis | status != 'ok' rows stay in raw JSONL but are dropped by load_results |
| Method: identity | hyperparameters | none — uncompressed baseline at compression ratio = 1.0 | reference for retention/savings/improvement |
| Method: head_tail | hyperparameters | keep first and last compression_ratio/2 of target-tokenizer context tokens | rule baseline; middle dropped; query preserved; compression_ratio = fraction of context kept |
| Method: bm25 | hyperparameters | BM25 sentence ranking (rank_bm25, query as search query) selected to target-token budget; original sentence order restored | sentence counts precomputed; truncated fragment fills residual budget |
| Method: selective_context | hyperparameters | scorer=gpt2, device=cuda, sentence mean self-information, chunk=512, prefix=512 | GPT-2 fp16; contexts >1024 positions scored in overlapping windows |
| Method: llmlingua | hyperparameters | compressor=Qwen/Qwen2.5-0.5B-Instruct fp16; rank_method=llmlingua; target_token=round(context_tokens×compression_ratio); concate_question=false; iterative_size=200 (short prompts <200 use max(16, tokens//2)) | small 0.5B compressor instead of paper's 7B; transformers 5 cache compatibility shim |
| Method: longllmlingua | hyperparameters | compressor=Qwen/Qwen2.5-0.5B-Instruct fp16; rank_method=longllmlingua; question-aware sentence chunks; condition_in_question=after_condition; reorder_context=sort; dynamic_context_compression_ratio=0.3; condition_compare=true; context_budget=+100; iterative_size=200 (short prompts adaptive) | query used for conditioning but re-appended separately by runner; small 0.5B compressor |
| Method: llmlingua2 | hyperparameters | classifier=microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank; use_llmlingua2=true; token-level filter only; rate=compression_ratio; target_token=-1; max_batch_size=50; max_force_token=100 | BERT-base token classifier; actual target-token ratio can differ from requested rate |
| Benchmark grid | methods present in report | bm25, head_tail, identity, llmlingua, llmlingua2, longllmlingua, selective_context |  |
