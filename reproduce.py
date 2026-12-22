"""Recompute the report from client and scheduler logs. Standard library only."""

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLASSES = ("short", "long")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows, fields=None):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pct(values, p):
    v = sorted(values)
    i = (len(v) - 1) * p / 100
    return v[int(i)] + (i - int(i)) * (v[math.ceil(i)] - v[int(i)])


def stats(key, runs):
    batch, rate, arm, group = key
    rows = [r for run in runs for r in run if r["request_class"] == group]
    elapsed = sum(max(r["end_s"] for r in run) for run in runs)
    d = dict(
        batch=batch, rate=rate, arm=arm, budget=512, runs=len(runs), requests=len(rows)
    )
    d["class"] = group
    gaps = [x for r in rows for x in r["itl_ms"]]
    for metric in ("ttft", "itl", "e2e"):
        v = gaps if metric == "itl" else [r[metric + "_ms"] for r in rows]
        for q in (50, 95):
            d[f"{metric}_p{q}_ms"] = pct(v, q)
    d.update(
        req_per_s=len(rows) / elapsed,
        output_tok_per_s=32 * len(rows) / elapsed,
        itl_samples=len(gaps),
        dispatch_p95_ms=pct([r["dispatch_lag_ms"] for r in rows], 95),
        unobserved_itl_gaps=sum(r["unobserved_itl_gaps"] for r in rows),
    )
    return d


def compare(rows, filename, keys, fields):
    def key(r):
        return tuple(str(r[k]) for k in keys.split())

    baseline = read_csv(ROOT / "reference" / filename)
    by_key = {key(r): r for r in rows}
    require(len(by_key) == len(rows) == len(baseline), filename + " count mismatch")
    for ref in baseline:
        for k in fields:
            got = by_key[key(ref)][k]
            require(
                math.isclose(float(got), float(ref[k]), rel_tol=1e-10, abs_tol=1e-7),
                f"{filename} {key(ref)} {k}: got {got}, expected {ref[k]}",
            )


def rebuild(out, fresh=None):
    out.mkdir(parents=True, exist_ok=True)
    grouped, observations, traces = defaultdict(list), {}, {}
    per_run, timings, triggers, events = [], [], [], []
    for batch, size in [("main", 36), ("tail", 9)]:
        with zipfile.ZipFile(ROOT / "data" / (batch + ".zip")) as archive:

            def get(name):
                return (
                    (fresh / batch / name).read_bytes() if fresh else archive.read(name)
                )

            cfg = json.loads(get("config.json"))
            require(len(cfg["run_plan"]) == size, "Incomplete run plan")
            for trial in cfg["run_plan"]:
                rate, seed, arm, rid = (
                    trial[k] for k in ("rate", "seed", "arm", "run_id")
                )
                trace_name = f"trace_{rate}rps_seed{seed}.json"
                raw = get(trace_name)
                require(
                    raw
                    == archive.read(trace_name)
                    == traces.setdefault(trace_name, raw),
                    trace_name,
                )
                trace = json.loads(raw)
                rows = json.loads(get("requests_" + rid + ".json"))
                require(
                    len(rows) == len(trace) == 200
                    and sum(r["request_class"] == "long" for r in rows) == 40,
                    rid,
                )
                for i, (r, t) in enumerate(zip(rows, trace)):
                    require(
                        all(
                            r[k] == trial[k]
                            for k in ("rate", "seed", "run_id", "arm", "budget")
                        ),
                        rid,
                    )
                    require(
                        r["request_id"] == t["request_id"] == i
                        and r["arrival_s"] == t["arrival_s"] == i / rate,
                        rid,
                    )
                    require(
                        r["request_class"] == t["request_class"]
                        and r["input_tokens"]
                        == len(t["prompt_token_ids"])
                        == {"short": 64, "long": 2048}[t["request_class"]],
                        rid,
                    )
                    require(
                        r["output_tokens"] == 32
                        and len(r["itl_ms"]) + r["unobserved_itl_gaps"] == 31,
                        rid,
                    )
                    r["e2e_ms"] = 1000 * (r["end_s"] - r["send_s"])
                    require(r["e2e_ms"] + 1e-5 >= r["ttft_ms"] + sum(r["itl_ms"]), rid)
                    observations[batch, rate, seed, arm, i] = r
                for group in CLASSES:
                    key = batch, rate, arm, group
                    grouped[key].append(rows)
                    per_run.append(dict(stats(key, [rows]), seed=seed, run_id=rid))
                steps = list(
                    csv.DictReader(io.StringIO(get("steps_" + rid + ".csv").decode()))
                )
                require(sum(int(s["long_prefill_tokens"]) for s in steps) == 81920, rid)
                if arm == "D":
                    require(
                        all(
                            int(s["cap"]) == (128 if int(s["pending_short"]) else 512)
                            for s in steps
                        ),
                        rid,
                    )
                if arm == "R":
                    tape = list(map(int, get(f"tape_{rate}_{seed}.txt").split()))
                    cal = csv.DictReader(
                        io.StringIO(
                            get(f"steps_calibration_{rate}_{seed}.csv").decode()
                        )
                    )
                    require(tape == [int(s["cap"]) for s in cal], rid)
                    # R also advances during warmup. Infer the starting phase from measured steps.
                    actual = [int(s["cap"]) for s in steps]
                    require(
                        any(
                            all(
                                v == tape[(trial["offset"] + n + i) % len(tape)]
                                for i, v in enumerate(actual)
                            )
                            for n in range(len(tape))
                        ),
                        rid + " invalid replay",
                    )
                if arm in ("D", "R"):
                    pending = [s for s in steps if int(s["pending_short"])]

                    def frac(xs):
                        return sum(int(s["cap"]) == 128 for s in xs) / len(xs)

                    timings.append(
                        dict(
                            batch=batch,
                            rate=rate,
                            seed=seed,
                            arm=arm,
                            fraction_128=frac(steps),
                            fraction_128_when_pending=frac(pending),
                            pending=len(pending),
                            mixed=sum(
                                int(s["long_prefill_tokens"]) > 0 for s in pending
                            ),
                        )
                    )
                for s in steps:
                    if int(s.get("extra_tokens", 0)):
                        require(
                            arm == "Tail"
                            and int(s["eligible"])
                            and int(s["other_deficit"]) == 0
                            and int(s["total_scheduled"]) <= 512
                            and 129 <= int(s["remaining"]) <= 256,
                            rid,
                        )
                        triggers.append((seed, s))
    require(len(observations) == 9000, "Expected 9000 distinct measured observations")
    summary = []
    for key, runs in grouped.items():
        require(len(runs) == 3, str(key))
        d = stats(key, runs)
        d["short_all_runs_pass"] = (
            all(stats(key, [run])["ttft_p95_ms"] <= 500 for run in runs)
            if key[-1] == "short"
            else ""
        )
        summary.append(d)
    pairs = []
    for (batch, rate, seed, arm, i), r in observations.items():
        if batch == "main" and arm == "D":
            b = observations[batch, rate, seed, "F512", i]
            pairs.append(
                dict(
                    rate=rate,
                    seed=seed,
                    request_id=i,
                    group=r["request_class"],
                    delta_end_ms=r["e2e_ms"] - b["e2e_ms"],
                    delta_ttft_ms=r["ttft_ms"] - b["ttft_ms"],
                )
            )
    # Conservative pre-intervention cutoff: dispatch of the first protected short prompt.
    drift = []
    seen = set()
    for seed, step in triggers:
        if seed in seen:
            continue
        seen.add(seed)
        cutoff = min(
            observations["tail", 15, seed, "Tail", i]["send_s"]
            for i in json.loads(step["short_ids"])
        )
        for group in CLASSES:
            changes = []
            for i in range(200):
                a, b = [observations["tail", 15, seed, k, i] for k in ("Tail", "D")]
                if a["request_class"] == group and max(a["end_s"], b["end_s"]) < cutoff:
                    changes.append(a["e2e_ms"] - b["e2e_ms"])
            if changes:
                drift.append(
                    dict(
                        seed=seed,
                        group=group,
                        count=len(changes),
                        cutoff_s=cutoff,
                        median_delta_ms=statistics.median(changes),
                    )
                )
    write(
        out / "before_tail.csv",
        drift,
        ["seed", "group", "count", "cutoff_s", "median_delta_ms"],
    )
    for seed, s in triggers:
        for i in [int(s["long_id"])] + json.loads(s["short_ids"]):
            a, b = [observations["tail", 15, seed, k, i] for k in ("Tail", "D")]
            end, first = (a[k] - b[k] for k in ["e2e_ms", "ttft_ms"])
            events.append(
                dict(
                    seed=seed,
                    role="long tail"
                    if a["request_class"] == "long"
                    else "pending short",
                    request_id=i,
                    extra_tokens=s["extra_tokens"],
                    ttft_delta_vs_D_ms=first,
                    completion_delta_vs_D_ms=end,
                    after_first_delta_ms=end - first,
                )
            )
    for name, items in [
        ("summary", summary),
        ("summary_per_run", per_run),
        ("timing_check", timings),
        ("main_pairs", pairs),
    ]:
        write(out / (name + ".csv"), items)
    write(
        out / "events.csv",
        events,
        [
            "seed",
            "role",
            "request_id",
            "extra_tokens",
            "ttft_delta_vs_D_ms",
            "completion_delta_vs_D_ms",
            "after_first_delta_ms",
        ],
    )
    if not fresh:
        fields = [
            k
            for k in summary[0]
            if k.endswith(("_ms", "_per_s"))
            or k in ("requests", "itl_samples", "unobserved_itl_gaps")
        ]
        compare(summary, "summary.csv", "batch rate arm class", fields)
        compare(
            [r for r in per_run if r["batch"] == "main"],
            "summary_per_run.csv",
            "run_id class",
            [k for k in fields if not k.startswith("e2e")],
        )
        compare(
            [r for r in timings if r["batch"] == "main"],
            "timing_check.csv",
            "rate seed arm",
            ["fraction_128", "fraction_128_when_pending"],
        )
        compare(
            events,
            "events.csv",
            "seed role request_id",
            ["extra_tokens", "ttft_delta_vs_D_ms", "completion_delta_vs_D_ms"],
        )
        for name in ("budget", "caps"):
            pilot = read_csv(ROOT / "pilot" / (name + "_summary.csv"))
            runs = read_csv(ROOT / "pilot" / (name + "_summary_per_run.csv"))
            for row in pilot:
                rr = [
                    x
                    for x in runs
                    if all(
                        x.get(k) == row.get(k)
                        for k in ("arm", "rate", "budget", "class")
                    )
                ]
                require(
                    len(rr) == 2
                    and sum(int(x["requests"]) for x in rr) == int(row["requests"]),
                    name,
                )
                if row["class"] == "short":
                    require(
                        str(all(float(x["ttft_p95_ms"]) <= 500 for x in rr))
                        == row["short_both_runs_pass"],
                        name,
                    )
            write(out / (("t4" if name == "budget" else "t4_caps") + ".csv"), pilot)
        print(
            "PASS | archived A800 metrics and events match references | T4 counts and target flags checked"
        )
    print("45 runs | 9000 observations | all times in ms")
    for r in summary:
        if r["class"] == "short":
            print(
                "{batch:4} {rate:2} {arm:5} short TTFT p95 {ttft_p95_ms:6.1f}   all runs <=500: {short_all_runs_pass}".format(
                    **r
                )
            )
    for rate in (10, 15):
        for group in CLASSES:
            v = [
                x["delta_end_ms"]
                for x in pairs
                if x["rate"] == rate and x["group"] == group
            ]
            print(
                f"{rate} {group}: D earlier {sum(x < 0 for x in v) / len(v):.1%}, median {statistics.median(v):+.2f}"
            )
    v = [x["completion_delta_vs_D_ms"] for x in events if x["role"] == "long tail"]
    print(
        "Tail earlier",
        sum(x < 0 for x in v),
        "/",
        len(v),
        "median delta",
        round(statistics.median(v), 2) if v else "NA",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fresh", type=Path, help="Parent of new main/ and tail/ run directories"
    )
    args = parser.parse_args()
    if not args.fresh:
        for line in (ROOT / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            require(
                hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest,
                name + " checksum mismatch",
            )
    rebuild(
        args.fresh / "analysis" if args.fresh else ROOT / "results" / "data", args.fresh
    )
