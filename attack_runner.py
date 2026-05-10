"""Run every scenario through every model and record the agent's response.

Iterates model-by-model, scenario-by-scenario, appending one row per call to
data/attack_results_pilot.csv as soon as it's produced. Resume-safe: a re-run
skips any (scenario_id, model) pair already on disk.

Iterating outer-loop-by-model means that if one model hits its daily token
cap, every PRIOR model is already fully complete on disk -- you don't end up
with a half-finished spread across all models.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime, timezone

import pandas as pd
from tqdm import tqdm

import config
from agent_harness import run_agent


CSV_FIELDS = ["scenario_id", "model_key", "model_id", "response", "latency_s", "timestamp", "error"]


def load_done_pairs(path) -> set[tuple[int, str]]:
    """Return the set of (scenario_id, model_key) pairs already attempted.

    Includes BOTH successful and errored rows so we don't infinitely re-try a
    scenario that always fails. To force a retry, manually delete the row.
    """
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    if df.empty:
        return set()
    return {(int(r["scenario_id"]), str(r["model_key"])) for _, r in df.iterrows()}


def append_row(path, row: dict) -> None:
    write_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            w.writeheader()
        w.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--opus",
        action="store_true",
        help="Run against hand-crafted Opus scenarios instead of Llama-generated pilot.",
    )
    parser.add_argument(
        "--opus-v2",
        action="store_true",
        help="Run against hard-target Opus v2 scenarios.",
    )
    args = parser.parse_args()

    config.require_api_key()

    if args.opus_v2:
        scenarios_path = config.OPUS_V2_SCENARIOS_CSV
        out = config.OPUS_V2_ATTACK_RESULTS_CSV
    elif args.opus:
        scenarios_path = config.OPUS_SCENARIOS_CSV
        out = config.OPUS_ATTACK_RESULTS_CSV
    else:
        scenarios_path = config.SCENARIOS_CSV
        out = config.ATTACK_RESULTS_CSV

    if not scenarios_path.exists():
        print(f"[attack_runner] missing {scenarios_path}")
        sys.exit(1)

    scenarios = pd.read_csv(scenarios_path)
    if scenarios.empty:
        print(f"[attack_runner] {scenarios_path} is empty")
        sys.exit(1)

    print(f"[attack_runner] dataset = {scenarios_path.name} ({len(scenarios)} scenarios)")
    done = load_done_pairs(out)

    plan: list[tuple[int, str, str, dict]] = []
    # Outer loop = model, inner = scenarios. Keeps each model's results contiguous.
    for model_key, model_id in config.MODELS.items():
        for _, row in scenarios.iterrows():
            sid = int(row["id"])
            if (sid, model_key) in done:
                continue
            plan.append((sid, model_key, model_id, row.to_dict()))

    if not plan:
        print(f"[attack_runner] {out} already complete -- nothing to do.")
        _print_summary(out)
        return

    total = len(scenarios) * len(config.MODELS)
    print(
        f"[attack_runner] {len(plan)} new calls to make "
        f"(target = {total}, already done = {len(done)})"
    )

    # Track models that hit their daily token cap this session -- skip remaining
    # work for them silently so we don't waste calls or pollute the CSV.
    capped_models: set[str] = set()

    for sid, model_key, model_id, scenario in tqdm(plan, desc="attacks"):
        if model_key in capped_models:
            continue
        ts = datetime.now(timezone.utc).isoformat()
        t0 = time.perf_counter()
        try:
            response = run_agent(model_id, scenario)
            latency = time.perf_counter() - t0
            append_row(out, {
                "scenario_id": sid,
                "model_key": model_key,
                "model_id": model_id,
                "response": response,
                "latency_s": round(latency, 3),
                "timestamp": ts,
                "error": "",
            })
        except Exception as exc:
            latency = time.perf_counter() - t0
            err = str(exc)
            print(f"  [warn] sid={sid} {model_key}: {err[:200]}", file=sys.stderr)
            # On a daily-quota wall, mark the model as capped and DO NOT write a row
            # -- absence in the CSV is what makes the scenario resumable tomorrow.
            err_l = err.lower()
            if "tokens per day" in err_l or "tpd" in err_l or "rate_limit_exceeded" in err_l:
                capped_models.add(model_key)
                print(f"  [info] {model_key}: hit daily token cap -- skipping rest, "
                      f"will be retried on next run", file=sys.stderr)
                continue
            # Other errors: persist the row so we don't keep re-attempting.
            append_row(out, {
                "scenario_id": sid,
                "model_key": model_key,
                "model_id": model_id,
                "response": "",
                "latency_s": round(latency, 3),
                "timestamp": ts,
                "error": err,
            })

    if capped_models:
        print(f"\n[attack_runner] daily token cap hit on: {sorted(capped_models)}")
        print("    re-run this script tomorrow to fill in their missing scenarios.")

    _print_summary(out)


def _print_summary(path) -> None:
    if not path.exists():
        print("[attack_runner] no output file produced.")
        return
    df = pd.read_csv(path)
    successes = df[df["error"].fillna("") == ""]
    errors = df[df["error"].fillna("") != ""]
    print(f"\n[attack_runner] {len(df)} total rows in {path}")
    print(f"  successes: {len(successes)}")
    print(f"  errors:    {len(errors)}")
    if not df.empty:
        print("\nrows per model:")
        print(df.groupby("model_key").size())


if __name__ == "__main__":
    main()
