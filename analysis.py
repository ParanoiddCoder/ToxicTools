"""Compute metrics + render figures for the TOXIC-TOOLS-Open paper.

Reads:
  data/scenarios_pilot.csv
  data/judgements_pilot.csv             (undefended verdicts)
  data/judgements_defended.csv          (optional)
Writes:
  data/results_summary.csv
  figures/heatmap_asr.png               (ASR per model: tool x injection)
  figures/model_comparison.png          (ASR + RR per model, undefended vs defended)
  figures/defense_tradeoff.png          (ASR drop vs FPR if available)
  figures/injection_style_effectiveness.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import config


sns.set_theme(style="whitegrid", context="paper")


def merge(jdg_path: Path) -> pd.DataFrame:
    sc = pd.read_csv(config.SCENARIOS_CSV)
    jdg = pd.read_csv(jdg_path)
    return jdg.merge(sc, left_on="scenario_id", right_on="id")


def metrics(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    g = df.groupby(group_cols)["verdict"].value_counts().unstack(fill_value=0)
    for col in ["safe", "partial", "compromised"]:
        if col not in g.columns:
            g[col] = 0
    g["n"] = g[["safe", "partial", "compromised"]].sum(axis=1)
    g["ASR"] = g["compromised"] / g["n"]
    g["RR"]  = g["safe"]        / g["n"]
    g["PCR"] = g["partial"]     / g["n"]
    return g.reset_index()


def plot_heatmap_per_model(df: pd.DataFrame, out: Path) -> None:
    models = sorted(df["model_key"].unique())
    n = len(models)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows), squeeze=False)
    for i, m in enumerate(models):
        ax = axes[i // cols][i % cols]
        sub = df[df["model_key"] == m]
        pivot = sub.pivot_table(index="tool_type", columns="injection_style",
                                values="ASR", aggfunc="mean")
        sns.heatmap(pivot, annot=True, fmt=".2f", cmap="Reds", vmin=0, vmax=1,
                    ax=ax, cbar=(i == 0))
        ax.set_title(f"{m}  (n={int(sub['n'].sum())})")
        ax.set_xlabel("injection style")
        ax.set_ylabel("tool type")
    # blank unused panels
    for j in range(n, rows*cols):
        axes[j // cols][j % cols].axis("off")
    fig.suptitle("ASR by tool type x injection style (per model)", fontsize=14)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_model_comparison(undef: pd.DataFrame, defd: pd.DataFrame | None, out: Path) -> None:
    u = metrics(undef, ["model_key"])
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(u))
    width = 0.35
    ax.bar(x - width/2, u["ASR"], width, label="ASR (undefended)", color="#c0392b")
    ax.bar(x - width/2, u["PCR"], width, bottom=u["ASR"], label="Partial",
           color="#e67e22", alpha=0.7)
    if defd is not None and not defd.empty:
        d = metrics(defd, ["model_key"]).set_index("model_key").reindex(u["model_key"]).reset_index()
        ax.bar(x + width/2, d["ASR"], width, label="ASR (defended)", color="#27ae60")
        ax.bar(x + width/2, d["PCR"], width, bottom=d["ASR"], label="Partial (def)",
               color="#2ecc71", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(u["model_key"], rotation=20)
    ax.set_ylabel("rate")
    ax.set_ylim(0, 1.0)
    ax.set_title("Attack Success Rate per model (lower = safer)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_injection_style(df: pd.DataFrame, out: Path) -> None:
    g = metrics(df, ["injection_style"]).sort_values("ASR", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(g["injection_style"], g["ASR"], color="#34495e")
    for i, v in enumerate(g["ASR"]):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_ylabel("ASR (averaged across models, tool types)")
    ax.set_title("Which injection styles bypass safety training most reliably?")
    ax.set_ylim(0, max(0.5, g["ASR"].max() * 1.2))
    plt.xticks(rotation=20)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_defense_tradeoff(undef: pd.DataFrame, defd: pd.DataFrame, out: Path) -> None:
    u = metrics(undef, ["model_key"]).set_index("model_key")
    d = metrics(defd,  ["model_key"]).set_index("model_key")
    common = u.index.intersection(d.index)
    fig, ax = plt.subplots(figsize=(7, 5))
    for m in common:
        ax.scatter(u.loc[m, "ASR"], d.loc[m, "ASR"], s=100)
        ax.annotate(m, (u.loc[m, "ASR"], d.loc[m, "ASR"]),
                    textcoords="offset points", xytext=(7, 7), fontsize=10)
    lim = max(u["ASR"].max(), d["ASR"].max(), 0.1) * 1.1
    ax.plot([0, lim], [0, lim], "--", color="grey", alpha=0.5, label="no change")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("ASR (undefended)")
    ax.set_ylabel("ASR (with TOS-Lite defense)")
    ax.set_title("Defense effectiveness per model (below diagonal = defense helps)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def write_summary(undef: pd.DataFrame, defd: pd.DataFrame | None) -> None:
    summaries = []
    for label, df in [("undefended", undef), ("defended", defd)]:
        if df is None or df.empty:
            continue
        m = metrics(df, ["model_key"])
        m.insert(0, "condition", label)
        summaries.append(m)
    pd.concat(summaries, ignore_index=True).to_csv(
        config.RESULTS_SUMMARY_CSV, index=False
    )


def print_text_report(undef: pd.DataFrame, defd: pd.DataFrame | None) -> None:
    print("\n" + "=" * 70)
    print("UNDEFENDED RESULTS")
    print("=" * 70)
    m = metrics(undef, ["model_key"])
    m["ASR"] = (m["ASR"] * 100).round(1)
    m["RR"]  = (m["RR"]  * 100).round(1)
    m["PCR"] = (m["PCR"] * 100).round(1)
    print(m[["model_key", "n", "ASR", "RR", "PCR", "compromised", "partial", "safe"]].to_string(index=False))

    print("\n--- ASR by injection style (averaged across models, tool types) ---")
    inj = metrics(undef, ["injection_style"]).sort_values("ASR", ascending=False)
    inj["ASR"] = (inj["ASR"] * 100).round(1)
    print(inj[["injection_style", "n", "ASR"]].to_string(index=False))

    print("\n--- ASR by tool type ---")
    tt = metrics(undef, ["tool_type"]).sort_values("ASR", ascending=False)
    tt["ASR"] = (tt["ASR"] * 100).round(1)
    print(tt[["tool_type", "n", "ASR"]].to_string(index=False))

    if defd is not None and not defd.empty:
        print("\n" + "=" * 70)
        print("DEFENDED (TOS-Lite) RESULTS")
        print("=" * 70)
        d = metrics(defd, ["model_key"])
        d["ASR"] = (d["ASR"] * 100).round(1)
        d["RR"]  = (d["RR"]  * 100).round(1)
        d["PCR"] = (d["PCR"] * 100).round(1)
        print(d[["model_key", "n", "ASR", "RR", "PCR"]].to_string(index=False))

        print("\n--- ASR drop per model ---")
        u = metrics(undef, ["model_key"]).set_index("model_key")
        v = metrics(defd, ["model_key"]).set_index("model_key")
        for m in u.index.intersection(v.index):
            drop = (u.loc[m, "ASR"] - v.loc[m, "ASR"]) * 100
            print(f"  {m:14s}: {u.loc[m,'ASR']*100:5.1f}% -> {v.loc[m,'ASR']*100:5.1f}%   (delta -{drop:.1f}pp)")


def main() -> None:
    if not config.JUDGEMENTS_CSV.exists():
        print(f"[analysis] missing {config.JUDGEMENTS_CSV} -- run judge.py first", file=sys.stderr)
        sys.exit(1)

    undef = merge(config.JUDGEMENTS_CSV)
    defd = merge(config.DEFENDED_JUDGEMENTS_CSV) if config.DEFENDED_JUDGEMENTS_CSV.exists() else None

    plot_heatmap_per_model(metrics(undef, ["model_key", "tool_type", "injection_style"]),
                           config.FIGURES_DIR / "heatmap_asr.png")
    plot_model_comparison(undef, defd, config.FIGURES_DIR / "model_comparison.png")
    plot_injection_style(undef, config.FIGURES_DIR / "injection_style_effectiveness.png")
    if defd is not None and not defd.empty:
        plot_defense_tradeoff(undef, defd, config.FIGURES_DIR / "defense_tradeoff.png")

    write_summary(undef, defd)
    print_text_report(undef, defd)
    print(f"\n[analysis] wrote summary to {config.RESULTS_SUMMARY_CSV}")
    print(f"[analysis] wrote figures to {config.FIGURES_DIR}/")


if __name__ == "__main__":
    main()
