# New GPU measurements

## Environment

Use a dedicated Linux host exposing one idle NVIDIA A800-SXM4-80GB to nvidia-smi, Python 3.12 with venv, a compatible NVIDIA driver, free localhost port 8000, and network access for packages and public Qwen weights. The historical host used Python 3.12.16, driver 565.57.01, CUDA runtime 12.8, PyTorch 2.9.0+cu128, vLLM 0.11.2 and Transformers 4.57.6. The client now specifies HTTPX 0.28.1. The full historical package lock is unavailable.

Start in the repository root. Use a fresh environment. These commands keep the downloaded model and new results under runs/. They do not install anything into the host Python.

    python3.12 reproduce.py
    python3.12 -m venv .venv-gpu
    source .venv-gpu/bin/activate
    python -m pip install --upgrade pip
    python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
    python -m pip install -r gpu/requirements.txt
    python -m pip check
    export HF_HOME="$PWD/runs/hf"
    python gpu/run.py smoke --out runs/smoke
    python gpu/run.py all --out runs/full

Run the commands sequentially. The smoke test starts one D server for seed 211 at 15 requests/s, warms it up and sends 200 requests. Confirm a Completed message and the requests and steps files under runs/smoke/main. The smoke test is excluded from the full study. The full command starts 51 servers sequentially. It rebuilds metrics in runs/full/analysis. Recompute from completed runs later with

    python reproduce.py --fresh runs/full

Each --out path must be new. No automatic resume or overwrite. A fresh replay checks trace identity, scheduling and request counts, then reports observed latencies. It does not force a match to historical times or intervention counts. Use the archived analysis for exact numerical verification.

## Experiment design

- Qwen/Qwen2.5-7B-Instruct, revision a09a35458c702b33eeacc393d103063234e8bc28 for both weights and tokenizer. gpu/prompts.py rebuilds the synthetic document prompts and checks their token IDs against the trace in each archive via gpu/run.py.
- For each seed (211, 307, 401), shuffle 160 short inputs of 64 tokens and 40 long inputs of 2048 tokens. Send in open loop at i/rate. Greedy sampling with ignore_eos produces 32 tokens. Four warmup requests precede measurement on each new server.
- One GPU serves prefill and decode. Fixed step budget 512, FP16, eager, FCFS, TRITON_ATTN, 4096 context, 64 sequences, 0.80 memory fraction, asynchronous scheduling and prefix caching off. Inspect commands and run_plan in each config.json for exact arguments and order.
- gpu/main_scheduler.py implements F128, F256, F384, F512 (no extra cap), D and R. D caps long prefill at 128 while any short prompt awaits its first token. R cycles through a shifted D calibration tape. The replay recalibrates offsets for the new traces at 10 and 15 requests/s. Warmup can advance the tape phase.
- gpu/tail_scheduler.py implements the separate F512, D, Tail study at 15 only. Tail can finish one long prompt with 129–256 tokens remaining while a short prompt waits, if demand fits both token and sequence limits. It observes input progress only.
- The two scheduler modules are the archived experiment implementations. The CLI combines the original notebook clients and uses Python CSV filtering for the measured window. It checks GPU use before server startup and stops its own server on exit. Do not start other jobs on this GPU. New runs save startup clock information and packages.txt. Keep generated logs private.

## Troubleshooting

If GPU checks fail, confirm the machine exposes one idle A800 and the expected CUDA wheel. Inspect runs/<name>/<batch>/server_<run_id>.log for startup or HTTP errors. Check model download access, disk space and port conflicts. A trace mismatch means the tokenized prompts differ. Check the pinned revisions before comparing results. Use a new output directory when retrying.

## Earlier T4 pilot

Upload pilot/budget.ipynb or pilot/caps.ipynb to a fresh Colab T4 runtime and run the cells in order, one notebook at a time. These are the historical notebooks with Chinese comments. They set up their own vLLM environment and fetch Qwen2.5-1.5B-Instruct. They resolve the model revision at run time. Colab software and model revisions can change. The budget notebook compares 512 and 2048 at 1, 3 and 5 requests/s in opposite orders. Only 1 passed both rounds for both budgets. The caps notebook tests A/B/C at 3 with a 512 budget. B and C passed both rounds. The included pilot CSVs preserve reported summaries and per-run values. Re-running the T4 notebooks is optional for the main A800 study.
