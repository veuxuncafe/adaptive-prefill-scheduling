import csv
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from reproduce import ROOT, rebuild

rebuild(ROOT / "results" / "data")
os.chdir(ROOT / "results")


def rows(f):
    return list(csv.DictReader(open("data/" + f + ".csv")))


plt.rcParams.update(
    {
        "font.size": 8,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#abb3bd",
        "xtick.color": "#323b43",
        "ytick.color": "#323b43",
        "ytick.major.size": 0,
    }
)
blue, red = "#00659b", "#ad4903"


def save(fig, name):
    fig.savefig(name + ".pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


for f in ["t4", "summary"]:
    out = []
    for r in sorted(
        rows(f),
        key=lambda r: (
            int(r["rate"]),
            ["F128", "F256", "F384", "F512", "D", "R", "Tail"].index(r["arm"])
            if f == "summary"
            else int(r["budget"]),
        ),
    ):
        if r["class"] != "short":
            continue
        l = next(
            a
            for a in rows(f)
            if a["class"] == "long"
            and all(a.get(k) == r.get(k) for k in ["batch", "rate", "arm", "budget"])
        )

        def vals(x):
            z = [
                f"{float(x[k + '_p50_ms']):.1f}/{float(x[k + '_p95_ms']):.1f}"
                for k in ["ttft", "itl"]
            ]
            if f == "summary":
                z.append(f"{float(x['e2e_p95_ms']):.0f}")
            return z + [f"{float(x['output_tok_per_s']):.1f}"]

        if f == "summary" and r["batch"] == "tail":
            continue
        if r["rate"] == "15" and r["arm"] == "F128":
            out.append(r"\midrule")
        out.append(
            " & ".join([r["rate"], r.get("arm", r["budget"])] + vals(r) + vals(l))
            + r" \\"
        )
    Path(f + ".tex").write_text("\n".join(out))
fig, ax = plt.subplots(1, 2, figsize=(5.6, 1.57), gridspec_kw={"wspace": 0.37})
for a, rate in zip(ax, ["10", "15"]):
    a.set_title(rate + " requests/s", weight="bold", loc="left", fontsize=9)
    for i, s in enumerate(["211", "307", "401"]):
        z = {
            r["arm"]: float(r["ttft_p95_ms"])
            for r in rows("summary_per_run")
            if r["class"] == "short" and r["rate"] == rate and r["seed"] == s
        }
        a.plot([z["F128"], z["D"]], [i, i], color="#67737c", lw=1)
        for k, m, c in [("F128", "s", red), ("D", "o", blue)]:
            a.plot(z[k], i, m, color=c, ms=5)
    a.set_yticks([0, 1, 2], ["211", "307", "401"])
    a.set_ylim(2.6, -0.55)
    a.set_xlim(40, 190)
    a.set_xticks([50, 100, 150])
    a.grid(axis="x", alpha=0.25)
    a.set_xlabel("Short TTFT p95 (ms)")
save(fig, "seeds")
fig, ax = plt.subplots(
    1, 2, figsize=(5.65, 1.95), gridspec_kw={"wspace": 0.38, "width_ratios": [1.25, 1]}
)
a, b = ax
a.set_title("(a)  D relative to F512", loc="left", fontsize=9, weight="bold")
for g, c, ls in [("short", blue, "-"), ("long", red, "--")]:
    v = np.sort(
        [
            float(x["delta_end_ms"])
            for x in rows("main_pairs")
            if x["group"] == g and x["rate"] == "15"
        ]
    )
    print(g, len(v), np.median(v), min(v), max(v))
    a.step(
        v,
        np.arange(1, len(v) + 1) / len(v),
        where="post",
        color=c,
        ls=ls,
        label=g.capitalize(),
    )
a.axvline(0, color="gray", lw=0.7)
a.legend(frameon=False, loc="lower right", fontsize=7)
a.set_ylabel("Cumulative share")
a.set_xlabel("Change in E2E (ms)")
a.grid(axis="y", alpha=0.25)
z = sorted(
    (float(x["completion_delta_vs_D_ms"]), x["seed"] + "/" + x["request_id"])
    for x in rows("events")
    if x["role"] == "long tail"
)
b.set_title("(b)  D + Tail relative to D", loc="left", fontsize=9, weight="bold")
for i, (v, k) in enumerate(z):
    b.barh(i, v, color=blue if v < 0 else red, height=0.62)
b.set_yticks(range(len(z)), [k for v, k in z], fontsize=6.8)
b.invert_yaxis()
b.axvline(0, color="gray", lw=0.7)
b.set_xlim(-108, 16)
b.set_xlabel("Change in E2E (ms)")
save(fig, "paired")
