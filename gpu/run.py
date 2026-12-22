"""Sequential replay of the paper's A800 experiments on a dedicated Linux host."""

import argparse
import asyncio
import csv
import json
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import time
import zipfile
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen2.5-7B-Instruct"
OUTPUT_TOKENS = 32
INPUT_LENGTHS = {"short": 64, "long": 2048}
PORT = 8000
RUN_DIR = None
warmup = []
commands = {}


def server_command(arm):
    return [str(Path(sys.executable).with_name("vllm")), *commands[arm][1:]]


def preflight():
    if (
        sys.platform != "linux"
        or sys.version_info[:2] != (3, 12)
        or sys.prefix == sys.base_prefix
    ):
        raise RuntimeError(
            "Use the isolated Linux Python 3.12 environment in README.md"
        )
    if not Path(sys.executable).with_name("vllm").is_file():
        raise RuntimeError("vllm is missing in this environment")
    for package, expected in [
        ("vllm", "0.11.2"),
        ("transformers", "4.57.6"),
        ("torch", "2.9.0+cu128"),
    ]:
        if version(package) != expected:
            raise RuntimeError(
                f"{package} must be {expected}, found {version(package)}"
            )
    info = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,clocks.sm",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    if len(info.splitlines()) != 1 or "A800" not in info or "81920" not in info:
        raise RuntimeError("Expected a dedicated A800 80GB machine, got " + info)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", PORT))
    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    )
    if active.strip():
        raise RuntimeError("GPU busy. Stop or wait for the other job before replay.")
    return info


def prepare(config, archive):
    """Build the original prompts and compare every token and arrival against the archive."""
    import prompts

    sequences, warm = prompts.make(
        config["model"], config["model_and_tokenizer_revision"]
    )
    for rate in config["request_rates"]:
        for seed in config["seeds"]:
            name = f"trace_{rate}rps_seed{seed}.json"
            data = archive.read(name)
            labels = ["short"] * 160 + ["long"] * 40
            random.Random(seed).shuffle(labels)
            expected = [sequences(i, label, i / rate) for i, label in enumerate(labels)]
            if json.loads(data) != expected:
                raise ValueError("Trace mismatch: " + name)
            (RUN_DIR / name).write_bytes(data)
    return warm


async def wait_ready(client, process):
    deadline = time.perf_counter() + 900
    while process.poll() is None and time.perf_counter() < deadline:
        try:
            if (await client.get("/health", timeout=2.0)).status_code == 200:
                return
        except httpx.TransportError:
            pass
        await asyncio.sleep(2)
    raise RuntimeError(f"vLLM 启动失败或超时。退出码 {process.poll()}")


def stop_server(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


async def send_request(client, row, origin, arm):
    prompt = row["prompt_token_ids"]
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "add_special_tokens": False,
        "max_tokens": OUTPUT_TOKENS,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "return_token_ids": True,
    }
    scheduled = origin + row["arrival_s"]
    await asyncio.sleep(max(0, scheduled - time.perf_counter()))
    sent = time.perf_counter()
    token_events = []
    done = False
    async with client.stream("POST", "/v1/completions", json=payload) as response:
        if response.is_error:
            body = (await response.aread()).decode(errors="replace")
            raise RuntimeError(f"HTTP {response.status_code}: {body}")
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            received = time.perf_counter()
            data = line.removeprefix("data:").strip()
            if data == "[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(event["error"])
            for choice in event.get("choices", []):
                token_ids = choice.get("token_ids") or []
                if token_ids:
                    token_events.append((received, len(token_ids)))

    output_tokens = sum(count for _, count in token_events)
    if not done or output_tokens != OUTPUT_TOKENS:
        raise RuntimeError(
            f"Request {row['request_id']}: [DONE]={done}, "
            f"expected {OUTPUT_TOKENS} output token IDs, got {output_tokens}"
        )
    event_times = [received for received, _ in token_events]
    return {
        "request_id": row["request_id"],
        "request_class": row["request_class"],
        "input_tokens": row["input_tokens"],
        "output_tokens": output_tokens,
        "arrival_s": row["arrival_s"],
        "send_s": sent - origin,
        "dispatch_lag_ms": (sent - scheduled) * 1000,
        "end_s": time.perf_counter() - origin,
        "ttft_ms": (event_times[0] - sent) * 1000,
        "itl_ms": [(b - a) * 1000 for a, b in zip(event_times, event_times[1:])],
        "unobserved_itl_gaps": output_tokens - len(token_events),
    }


async def replay(client, rows, arm):
    origin = time.perf_counter()
    # TaskGroup cancels and waits for in-flight requests if one fails.
    async with asyncio.TaskGroup() as group:
        tasks = [
            group.create_task(send_request(client, row, origin, arm)) for row in rows
        ]
    return [task.result() for task in tasks]


async def run_trial(trial, trace_path):
    arm = trial["arm"]
    run_id = trial["run_id"]
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    log_path = RUN_DIR / f"server_{run_id}.log"
    env = dict(os.environ, VLLM_USE_V1="1", VLLM_ATTENTION_BACKEND="TRITON_ATTN")
    steps_path = RUN_DIR / f"steps_{run_id}.csv"
    env.update(
        F2_ARM=arm,
        F2_SHORT_LEN=str(INPUT_LENGTHS["short"]),
        F2_STEPS=str(steps_path),
        PYTHONPATH=os.pathsep.join(filter(None, [str(RUN_DIR), env.get("PYTHONPATH")])),
    )
    env["F2_TRACE"] = str(trace_path)
    if arm == "R":
        env.update(
            F2_TAPE=str(RUN_DIR / f"tape_{trial['rate']}_{trial['seed']}.txt"),
            F2_OFFSET=str(trial["offset"]),
        )
    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip()
    if active:
        raise RuntimeError(f"GPU 已有任务：{active}。本轮未启动。")
    with log_path.open("w") as log:
        process = subprocess.Popen(
            server_command(arm),
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        try:
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{PORT}",
                trust_env=False,
                timeout=120.0,
                limits=httpx.Limits(max_connections=None, max_keepalive_connections=64),
            ) as client:
                await wait_ready(client, process)
                print(f"{run_id}: 服务已启动，执行预热", flush=True)
                await replay(client, warmup, arm)
                print(f"{run_id}: 回放 {len(trace)} 条请求", flush=True)
                measured_from = time.perf_counter()
                results = await replay(client, trace, arm)
                measured_to = time.perf_counter()
        except Exception:
            print(f"服务日志 {log_path}")
            print(log_path.read_text(errors="replace")[-4000:])
            raise
        finally:
            stop_server(process)
    with steps_path.open() as f:
        steps = [
            s
            for s in csv.DictReader(f)
            if measured_from <= float(s["time"]) <= measured_to
        ]
    expected = sum(r["input_tokens"] for r in trace if r["request_class"] == "long")
    if sum(int(s["long_prefill_tokens"]) for s in steps) != expected:
        raise RuntimeError(
            f"{run_id}: 调度记录的长输入 token 数与 trace 不符，请检查抢占或工作量记录。"
        )
    with steps_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(steps[0]))
        writer.writeheader()
        writer.writerows(steps)
    for row in results:
        row.update(trial)
    return results


async def run_batch(batch, folder, info, smoke=False):
    global RUN_DIR, warmup, commands
    RUN_DIR = folder / batch
    RUN_DIR.mkdir()
    with zipfile.ZipFile(ROOT / "data" / (batch + ".zip")) as z:
        cfg = json.loads(z.read("config.json"))
        commands = cfg["commands"]
        warmup = prepare(cfg, z)
    shutil.copyfile(
        ROOT / "gpu" / (batch + "_scheduler.py"), RUN_DIR / "f2_scheduler.py"
    )
    cfg["gpu"] = info
    cfg["gpu_fields"] = "name, memory.total, driver_version, clocks.sm at startup"
    cfg["runtime_versions"] = {
        name: version(name) for name in ["vllm", "torch", "transformers", "httpx"]
    }
    cfg["runtime_versions"]["python"] = sys.version.split()[0]
    plan = cfg["run_plan"]

    def trace(rate, seed):
        return RUN_DIR / f"trace_{rate}rps_seed{seed}.json"

    if smoke:
        plan = cfg["run_plan"] = [
            next(t for t in plan if t["arm"] == "D" and t["rate"] == 15)
        ]
    elif batch == "main":
        for rate in cfg["request_rates"]:
            for seed in cfg["seeds"]:
                rid = f"calibration_{rate}_{seed}"
                await run_trial(
                    dict(rate=rate, seed=seed, arm="D", run_id=rid), trace(rate, seed)
                )
                with (RUN_DIR / f"steps_{rid}.csv").open() as f:
                    caps = [r["cap"] for r in csv.DictReader(f)]
                (RUN_DIR / f"tape_{rate}_{seed}.txt").write_text(" ".join(caps))
                for t in plan:
                    if (t["rate"], t["seed"], t["arm"]) == (rate, seed, "R"):
                        t["offset"] = random.Random(seed + rate).randint(
                            len(caps) // 3, 2 * len(caps) // 3
                        )
    (RUN_DIR / "config.json").write_text(json.dumps(cfg, indent=2))
    for t in plan:
        rid = t["run_id"]
        rows = await run_trial(t, trace(t["rate"], t["seed"]))
        (RUN_DIR / f"requests_{rid}.json").write_text(json.dumps(rows))
        print("Completed", batch, rid, len(rows), flush=True)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "all"])
    parser.add_argument("--out", required=True, type=Path, help="New, unused directory")
    args = parser.parse_args()
    if sys.platform != "linux":
        raise RuntimeError(
            "GPU replay requires Linux. Use python reproduce.py for offline analysis."
        )
    import fcntl

    lock = (ROOT / "gpu" / ".run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    info = preflight()
    print(info)
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        stdout=(folder / "packages.txt").open("w"),
        check=True,
    )
    await run_batch("main", folder, info, args.mode == "smoke")
    if args.mode == "all":
        await run_batch("tail", folder, preflight())
        subprocess.run(
            [sys.executable, str(ROOT / "reproduce.py"), "--fresh", str(folder)],
            check=True,
        )


if __name__ == "__main__":
    import httpx

    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    asyncio.run(main())
