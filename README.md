# When to Chunk and When to Finish

Adaptive prefill scheduling on a single GPU · CUHK-Shenzhen NLP F2

Dayu Wang, Zhiyan Li and Zhuoling Cai

## For graders — start here

Download the repository ZIP and extract it. Open a terminal in the folder containing this README. With Python 3.12, run

    python reproduce.py

On systems where Python is named python3, substitute that executable. No GPU, model download, credentials, network connection or pip packages are needed. A successful run starts its report with **PASS** and **45 runs | 9000 observations**. A failed integrity or numerical check exits with an error. See [GPU instructions](GPU.md) to run new measurements instead.

For Chinese instructions see [助教复现速查](README.zh-CN.md).

## Expected findings

| Study | Combined arrivals/s | Comparison | Recorded result |
|---|---:|---|---|
| Main | 10 | Short TTFT p95, F128 / D / R | 56.6 / 61.9 / 109.3 ms |
| Main | 15 | Short TTFT p95, F512 / F128 / D | 263.0 / 116.4 / 71.6 ms |
| Main | 15 | E2E p95 under D, short / long | 1178.8 / 1371.2 ms |
| Main | 15 | D completes earlier than F512, short / long | 78.3% / 45.0% |
| Separate Tail study | 15 | Short E2E p95, D / D + Tail | 1196.7 / 1162.4 ms |
| Separate Tail study | 15 | Long E2E p95, D / D + Tail | 1422.5 / 1378.1 ms |

All six main policies passed the 500 ms short TTFT p95 target in all three runs at both rates. All three Tail-study policies also passed at 15. A lower p95 can coexist with fewer than half of long requests finishing earlier. Compare each policy to the baseline **inside its own study**.

## How to audit the paper

The script reads the original measured request JSON and scheduler CSV files inside data/main.zip and data/tail.zip. The archives omit server logs and replace machine-specific vLLM executable paths in config.json with vllm. Each includes its own run plan and exact tokenized traces. SHA256SUMS covers the inputs. The CSVs under reference/ are comparison targets. The analysis computes A800 metrics before reading these targets.

| Report location | Files under results/data/ | What to check |
|---|---|---|
| Table 1, T4 | t4.csv, t4_caps.csv | Historical summaries. The pilot has no raw token timestamps. We check counts and pass flags against both runs. |
| Tables 2 and 3 | summary.csv | Filter batch by main or tail. Tail denotes D + Tail. Each row is one request class. |
| Figure 1 | summary_per_run.csv | Select main, short and F128 or D. Pair by rate and seed. |
| Timing ablation | timing_check.csv | Filter main. Sum mixed and pending across D seeds. Expect 118/480 at 10 and 235/480 at 15. |
| Figure 2a | main_pairs.csv | D minus F512, paired by seed, rate and request ID. Negative means faster. |
| Figure 2b and failure | events.csv | Tail minus D. Filter long tail for ten interventions. Seed 401, request 176 has TTFT -7.90 ms, post-first +13.55 ms and E2E +5.64 ms. |
| Run variation | before_tail.csv | Seed 401. Both runs finished 135 short and 30 long requests before dispatch of the first protected short prompt at the first trigger. |

TTFT runs from dispatch to first token. E2E is 1000 times (end_s minus send_s). ITL pools observed output gaps. Quantiles use linear interpolation over pooled samples, not the mean of per-run percentiles. Each class uses the same denominator for throughput, the sum of the last end_s across runs. The 500 ms flag tests every run separately. Idle time at the end of generation affects measured throughput. These are fixed arrival experiments, not peak capacity tests.

## Optional plots and tests

    python -m unittest -v
    python -m venv .venv-plot

Activate the environment with source .venv-plot/bin/activate on Linux or .venv-plot\Scripts\Activate.ps1 in Windows PowerShell. Then run

    python -m pip install -r requirements-plot.txt
    python plot.py

This rebuilds the archived analysis and writes results/seeds.pdf, results/paired.pdf, results/t4.tex and results/summary.tex. The third paper table is available as the tail rows in summary.csv. The two offline tests exercise the full launch plan using recorded responses and reject a truncated stream. The included GitHub Actions workflow runs these CPU checks on push or pull request and saves generated files.

## Scope

A800 data are 36 main runs plus nine independent Tail runs. The six extra calibrations contribute decision tapes only. Reusing a prompt across policies does not produce independent samples. The historical environment did not record GPU clock state or freeze every transitive dependency. The ten Tail triggers and pre-trigger drift do not support a causal estimate of a 3% speedup. All workloads are synthetic. No production data or model weights are included.
