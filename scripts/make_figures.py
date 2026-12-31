#!/usr/bin/env python3
"""
Regenerate all 4 Elephant-1 publication figures (300-DPI PNG + SVG) from `results/*.json`.

Usage:
  pip install matplotlib numpy
  python scripts/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parent.parent
    R = root / "results"
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.alpha": 0.55,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#cbd5e1",
        "figure.facecolor": "#ffffff",
        "savefig.facecolor": "#ffffff",
    })

    v_full = json.loads((R / "elephant1_ruler_language_and_512k.json").read_text())
    v_1m = json.loads((R / "elephant1_ruler_1m_n20.json").read_text())
    v_dj = json.loads((R / "elephant1_doc_json_128k_xgrammar.json").read_text())
    oss_dj = json.loads((R / "baselines_doc_json_short_8k.json").read_text())
    q_128 = json.loads((R / "baseline_qwen35_doc_json_128k.json").read_text())
    ood = json.loads((R / "ood_doc_json_benchmark.json").read_text())
    oss_r = json.loads((R / "baselines_lmeval_ruler.json").read_text())

    C_ELE = "#0f766e"
    C_ELE_LT = "#14b8a6"
    C_QWEN = "#4f46e5"
    C_LFM = "#ea580c"
    C_SMOL = "#64748b"

    def _save(fig, stem: str):
        for ext in ("png", "svg"):
            fig.savefig(fig_dir / f"{stem}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {stem}.png & {stem}.svg")

    # FIG 1: Architecture + 1M KV Cache
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax1.axis("off")
    ax1.set_xlim(0, 10.6)
    ax1.set_ylim(-0.4, 12.8)
    ax1.set_title("A. Elephant-1 Architecture (12L, 123.5M, 512 B/tok KV)", pad=10, loc="left")

    layout = [
        ("L00", "SW(256)  6Q / 2×128 RoPE", "#e0f2fe", "#0369a1", "O(1) fixed"),
        ("L01", "MC(4)  Causal Conv + SwiGLU", "#f1f5f9", "#475569", "O(1) fixed"),
        ("L02", "SW(256)  6Q / 2×128 RoPE", "#e0f2fe", "#0369a1", "O(1) fixed"),
        ("L03", "MLP  Pure Big-SwiGLU (2784)", "#f8fafc", "#64748b", "0 KV"),
        ("L04", "SW(256)  6Q / 2×128 RoPE", "#e0f2fe", "#0369a1", "O(1) fixed"),
        ("L05", "MC(4)  Causal Conv + SwiGLU", "#f1f5f9", "#475569", "O(1) fixed"),
        ("L06", "GL_WRITE 6Q/1×128 NoPE → Slot A", "#ccfbf1", "#0f766e", "512 B/tok ★"),
        ("L07", "MLP  Pure Big-SwiGLU (2784)", "#f8fafc", "#64748b", "0 KV"),
        ("L08", "GL_READ  6Q/1×128 NoPE ← Slot A", "#99f6e4", "#0f766e", "0 extra KV"),
        ("L09", "SW(256)  6Q / 2×128 RoPE", "#e0f2fe", "#0369a1", "O(1) fixed"),
        ("L10", "SW(256)  6Q / 2×128 RoPE", "#e0f2fe", "#0369a1", "O(1) fixed"),
        ("L11", "GL_READ  6Q/1×128 NoPE ← Slot A", "#99f6e4", "#0f766e", "0 extra KV"),
    ]
    for i, (lid, desc, fc, ec, tag) in enumerate(layout):
        y = i * 1.02
        lw = 1.8 if "GL_" in desc else 1.0
        rect = patches.FancyBboxPatch((0.15, y), 7.45, 0.78, boxstyle="round,pad=0.06,rounding_size=0.14", facecolor=fc, edgecolor=ec, linewidth=lw)
        ax1.add_patch(rect)
        ax1.text(0.38, y + 0.39, lid, va="center", ha="left", fontsize=8.6, fontweight="bold", color=ec)
        ax1.text(1.22, y + 0.39, desc, va="center", ha="left", fontsize=8.2, color="#0f172a", fontweight="bold" if "GL_WRITE" in desc else "normal")
        ax1.text(8.25, y + 0.39, tag, va="center", ha="left", fontsize=8.2, color=ec, fontweight="bold" if "★" in tag else "normal")

    ax1.annotate("", xy=(7.68, 8 * 1.02 + 0.39), xytext=(7.68, 6 * 1.02 + 0.39), arrowprops=dict(arrowstyle="->", color=C_ELE, lw=1.9, connectionstyle="arc3,rad=0.40"))
    ax1.annotate("", xy=(7.68, 11 * 1.02 + 0.39), xytext=(7.68, 6 * 1.02 + 0.39), arrowprops=dict(arrowstyle="->", color=C_ELE, lw=1.9, connectionstyle="arc3,rad=0.32"))

    kv_models = [
        "Elephant-1\n(123.5M, Deep KV-Share)",
        "Qwen3.5-0.8B\n(853M, 6×full GQA 2×256)",
        "LFM2.5-350M*\n(354M, 6×GQA 8×64)",
        "SmolLM2-135M*\n(135M, 30×GQA 3×64)",
        "Llama-3.2-1B*\n(1.24B, 16×GQA 8×64)",
    ]
    kv_gib = [513.1 / 1024.0, 12.0, 12.0, 22.5, 32.0]
    y_pos = np.arange(len(kv_models))
    bars = ax2.barh(y_pos, kv_gib, color=[C_ELE, C_QWEN, C_LFM, C_SMOL, "#94a3b8"], height=0.58, edgecolor="#1e293b", linewidth=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(kv_models, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xscale("log")
    ax2.set_xlim(0.25, 110)
    ax2.set_xlabel("Growing KV Cache at 1,048,576 Tokens (GiB, bf16, log scale)")
    ax2.set_title("B. KV Cache Footprint at 1M Context (24×–64× Smaller)", pad=10, loc="left")
    for bar, val, lbl in zip(bars, kv_gib, ["513 MiB\n(512 B/tok)", "12.0 GiB\n(24×)", "12.0 GiB\n(24×)", "22.5 GiB\n(45×)", "32.0 GiB\n(64×)"]):
        ax2.text(val * 1.18, bar.get_y() + bar.get_height() / 2, lbl, va="center", ha="left", fontsize=8.8, fontweight="bold" if val < 1 else "normal", color="#0f172a")
    ax2.text(0.02, -0.22, "*Projected bf16 KV cache at 1M tokens (native ctx: SmolLM2=8k, LFM2.5=32k, Llama-3.2=128k, Qwen3.5=262k).", transform=ax2.transAxes, fontsize=7.6, color="#475569")
    plt.tight_layout()
    _save(fig, "fig1_architecture_kv")

    # FIG 2: Clean 4-NIAH Average (4k -> 1M)
    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    x_labels = ["4k\n(2 MiB)", "16k\n(8 MiB)", "32k\n(16 MiB)", "64k\n(32 MiB)", "128k\n(64 MiB)", "256k\n(128 MiB)", "512k\n(256 MiB)", "1M\n(513 MiB)"]
    idx = np.arange(8)

    def _avg4_official(d):
        return round(sum(d[k]["acc"] for k in ("niah_single_1", "niah_single_2", "niah_multikey_1", "niah_multivalue")) / 4.0, 2)

    avg4 = [
        _avg4_official(v_full["ruler_official"]["4k"]),
        _avg4_official(v_full["ruler_official"]["16k"]),
        v_full["extrap"]["32k_b0.00"]["avg"],
        v_full["extrap"]["64k_hype0.30_b16k"]["avg"],
        v_full["extrap"]["128k_hype0.30_b16k"]["avg"],
        v_full["extrap"]["256k_hype0.30_b16k"]["avg"],
        v_full["extrap"]["512k_hype0.30_b16k"]["avg"],
        v_1m["avg_4niah"],
    ]
    q_pts_y = [
        _avg4_official(oss_r["models"]["qwen35_0.8b_base"]["ruler_official"]["4k"]),
        _avg4_official(oss_r["models"]["qwen35_0.8b_base"]["ruler_official"]["16k"]),
        oss_r["models"]["qwen35_0.8b_base"]["ruler_long"]["32k"]["avg"],
        oss_r["models"]["qwen35_0.8b_base"]["ruler_long"]["64k"]["avg"],
        oss_r["models"]["qwen35_0.8b_base"]["ruler_long"]["128k"]["avg"],
    ]
    l_pts_y = [
        _avg4_official(oss_r["models"]["lfm25_350m"]["ruler_official"]["4k"]),
        _avg4_official(oss_r["models"]["lfm25_350m"]["ruler_official"]["16k"]),
        oss_r["models"]["lfm25_350m"]["ruler_long"]["32k"]["avg"],
    ]

    ax.axvspan(3.0, 7.4, color="#f0fdfa", alpha=0.85, zorder=0)
    ax.axvline(3.0, color="#0f766e", linestyle=":", linewidth=1.4, alpha=0.85)
    ax.text(3.10, 52.5, "Zero-Shot Extrapolation (>64k train, fixed HyPE β=0.30, L₀=16k)", fontsize=8.0, color="#0f766e", fontweight="bold")
    ax.plot(idx, avg4, marker="o", markersize=8.5, linewidth=2.8, color=C_ELE, label="Elephant-1 (123.5M, 8B tok) — 4-NIAH Avg")
    ax.plot([0, 1, 2, 3, 4], q_pts_y, marker="^", markersize=8.0, linewidth=2.2, linestyle="-.", color=C_QWEN, label="Qwen3.5-0.8B-Base (853M, >36T tok) — 4-NIAH Avg")
    ax.plot([0, 1, 2], l_pts_y, marker="v", markersize=8.0, linewidth=2.2, linestyle="--", color=C_LFM, label="LFM2.5-350M (354M, 28T tok) — 4-NIAH Avg")
    for xi, yi in zip(idx, avg4):
        dy = -16 if xi in (0, 1, 3) else 9
        ax.annotate(f"{yi:.1f}%", (xi, yi), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=8.4, fontweight="bold", color=C_ELE)
    ax.annotate(f"{q_pts_y[-1]:.1f}%", (4, q_pts_y[-1]), xytext=(0, -16), textcoords="offset points", ha="center", fontsize=8.4, fontweight="bold", color=C_QWEN)
    ax.annotate(f"{l_pts_y[-1]:.1f}%", (2, l_pts_y[-1]), xytext=(10, -4), textcoords="offset points", ha="left", fontsize=8.4, fontweight="bold", color=C_LFM)
    ax.set_xticks(idx)
    ax.set_xticklabels(x_labels, fontsize=9)
    ax.set_ylim(50, 103)
    ax.set_xlim(-0.35, 7.45)
    ax.set_ylabel("4-Task Official RULER NIAH Average (%)")
    ax.set_xlabel("Context Length (and Total Elephant-1 KV Cache Size)")
    ax.set_title("4-Task RULER NIAH Average: 4k to 1,048,576 (1M) Tokens", pad=10)
    ax.legend(loc="lower right", fontsize=8.8, bbox_to_anchor=(0.99, 0.15))
    plt.tight_layout()
    _save(fig, "fig2_extrapolation_1m")

    # FIG 3: Official RULER Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), gridspec_kw={"width_ratios": [1.18, 1.0]})
    cats = ["4k:\n8-NIAH", "4k:\nNon-NIAH", "4k:\n13/13 Total", "16k:\n8-NIAH", "16k:\n13/13 Total"]
    x = np.arange(len(cats)) * 1.32
    w = 0.22
    v_vals = [
        v_full["ruler_official"]["4k"]["_avg_niah8"],
        v_full["ruler_official"]["4k"]["_avg_non5"],
        v_full["ruler_official"]["4k"]["_avg_13"],
        v_full["ruler_official"]["16k"]["_avg_niah8"],
        v_full["ruler_official"]["16k"]["_avg_13"],
    ]
    s_vals = [
        oss_r["models"]["smollm2_135m"]["ruler_official"]["4k"]["_avg_niah8"],
        oss_r["models"]["smollm2_135m"]["ruler_official"]["4k"]["_avg_non5"],
        oss_r["models"]["smollm2_135m"]["ruler_official"]["4k"]["_avg_13"],
        0,
        0,
    ]
    l_vals = [
        oss_r["models"]["lfm25_350m"]["ruler_official"]["4k"]["_avg_niah8"],
        oss_r["models"]["lfm25_350m"]["ruler_official"]["4k"]["_avg_non5"],
        oss_r["models"]["lfm25_350m"]["ruler_official"]["4k"]["_avg_13"],
        oss_r["models"]["lfm25_350m"]["ruler_official"]["16k"]["_avg_niah8"],
        oss_r["models"]["lfm25_350m"]["ruler_official"]["16k"]["_avg_13"],
    ]
    q_vals = [
        oss_r["models"]["qwen35_0.8b_base"]["ruler_official"]["4k"]["_avg_niah8"],
        oss_r["models"]["qwen35_0.8b_base"]["ruler_official"]["4k"]["_avg_non5"],
        oss_r["models"]["qwen35_0.8b_base"]["ruler_official"]["4k"]["_avg_13"],
        oss_r["models"]["qwen35_0.8b_base"]["ruler_official"]["16k"]["_avg_niah8"],
        oss_r["models"]["qwen35_0.8b_base"]["ruler_official"]["16k"]["_avg_13"],
    ]
    b1 = ax1.bar(x - 1.5*w, v_vals, w, label="Elephant-1 (123.5M, 8B)", color=C_ELE, edgecolor="#0f172a", lw=0.7)
    b2 = ax1.bar(x - 0.5*w, s_vals, w, label="SmolLM2-135M (2T)", color=C_SMOL, edgecolor="#0f172a", lw=0.7)
    b3 = ax1.bar(x + 0.5*w, l_vals, w, label="LFM2.5-350M (28T)", color=C_LFM, edgecolor="#0f172a", lw=0.7)
    b4 = ax1.bar(x + 1.5*w, q_vals, w, label="Qwen3.5-0.8B-Base (>36T)", color=C_QWEN, edgecolor="#0f172a", lw=0.7)
    for b_idx, bars in enumerate((b1, b2, b3, b4)):
        for c_idx, bar in enumerate(bars):
            h = bar.get_height()
            if h > 0:
                y_off = 3.2 if (c_idx == 1 and b_idx == 1) else 1.4
                ax1.text(bar.get_x() + bar.get_width()/2, h + y_off, f"{h:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax1.text(x[3] - 0.5*w, 3, "OOC\n>8k", ha="center", va="bottom", fontsize=5.8, color="#64748b")
    ax1.text(x[4] - 0.5*w, 3, "OOC\n>8k", ha="center", va="bottom", fontsize=5.8, color="#64748b")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.8)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Accuracy (%) — lm-eval 0.4.13")
    ax1.set_title("A. Official 13-Task RULER Summary (@4k & @16k)", loc="left", pad=8)

    cats2 = ["16k: mk1\n(4 keys)", "16k: mk2\n(needle-in-keys)", "16k: mk3\n(UUID→UUID)", "32k:\n4-NIAH", "128k:\n4-NIAH"]
    x2 = np.arange(len(cats2)) * 1.25
    w2 = 0.27
    v2 = [v_full["ruler_official"]["16k"]["niah_multikey_1"]["acc"], v_full["ruler_official"]["16k"]["niah_multikey_2"]["acc"], v_full["ruler_official"]["16k"]["niah_multikey_3"]["acc"], v_full["extrap"]["32k_b0.00"]["avg"], v_full["extrap"]["128k_hype0.30_b16k"]["avg"]]
    l2 = [oss_r["models"]["lfm25_350m"]["ruler_official"]["16k"]["niah_multikey_1"]["acc"], oss_r["models"]["lfm25_350m"]["ruler_official"]["16k"]["niah_multikey_2"]["acc"], oss_r["models"]["lfm25_350m"]["ruler_official"]["16k"]["niah_multikey_3"]["acc"], oss_r["models"]["lfm25_350m"]["ruler_long"]["32k"]["avg"], 0]
    q2 = [oss_r["models"]["qwen35_0.8b_base"]["ruler_official"]["16k"]["niah_multikey_1"]["acc"], oss_r["models"]["qwen35_0.8b_base"]["ruler_official"]["16k"]["niah_multikey_2"]["acc"], oss_r["models"]["qwen35_0.8b_base"]["ruler_official"]["16k"]["niah_multikey_3"]["acc"], oss_r["models"]["qwen35_0.8b_base"]["ruler_long"]["32k"]["avg"], oss_r["models"]["qwen35_0.8b_base"]["ruler_long"]["128k"]["avg"]]
    for bars in (ax2.bar(x2 - w2, v2, w2, color=C_ELE, edgecolor="#0f172a", lw=0.7), ax2.bar(x2, l2, w2, color=C_LFM, edgecolor="#0f172a", lw=0.7), ax2.bar(x2 + w2, q2, w2, color=C_QWEN, edgecolor="#0f172a", lw=0.7)):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax2.text(bar.get_x() + bar.get_width()/2, h + 1.4, f"{h:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.text(x2[4], 3, "OOC\n(>32k)", ha="center", va="bottom", fontsize=7.2, color=C_LFM)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats2, fontsize=8.6)
    ax2.set_ylim(0, 110)
    ax2.set_title("B. Hard Multi-Key (@16k) & Long Context (@32k–@128k)", loc="left", pad=8)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=4, fontsize=8.8, frameon=True)
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, "fig3_ruler_comparison")

    # FIG 4: Doc->JSON Crossover
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    lx = np.arange(5)
    v_liq_xgr = [v_dj["xgrammar_short"]["liquid_test_en"]["field_f1_pct"], v_dj["xgrammar_short"]["liquid_test_8k"]["field_f1_pct"], v_dj["xgrammar_long"]["liquid_test_32k"]["field_f1_pct"], v_dj["xgrammar_long"]["liquid_test_64k"]["field_f1_pct"], v_dj["xgrammar_long"]["liquid_test_128k"]["field_f1_pct"]]
    v_liq_free = [v_full["doc_json_eval"]["liquid_test_en"]["field_f1_pct"], v_full["doc_json_eval"]["liquid_test_8k"]["field_f1_pct"], v_dj["free_long"]["liquid_test_32k"]["field_f1_pct"], v_dj["free_long"]["liquid_test_64k"]["field_f1_pct"], v_dj["free_long"]["liquid_test_128k"]["field_f1_pct"]]
    q_liq = [oss_dj["models"]["qwen35_0.8b"]["suites"]["liquid_test_en"]["cleaned"]["field_f1_pct"], oss_dj["models"]["qwen35_0.8b"]["suites"]["liquid_test_8k"]["cleaned"]["field_f1_pct"], q_128["suites"]["liquid_test_32k"]["cleaned"]["field_f1_pct"], q_128["suites"]["liquid_test_64k"]["cleaned"]["field_f1_pct"], q_128["suites"]["liquid_test_128k"]["cleaned"]["field_f1_pct"]]
    l_liq = [oss_dj["models"]["lfm25_350m"]["suites"]["liquid_test_en"]["cleaned"]["field_f1_pct"], oss_dj["models"]["lfm25_350m"]["suites"]["liquid_test_8k"]["cleaned"]["field_f1_pct"]]
    ax1.plot(lx, v_liq_xgr, marker="o", linewidth=2.6, color=C_ELE, label="Elephant-1 + XGrammar (123.5M)")
    ax1.plot(lx, v_liq_free, marker="s", linewidth=2.0, linestyle="--", color=C_ELE_LT, label="Elephant-1 Free (no grammar)")
    ax1.plot(lx, q_liq, marker="^", linewidth=2.3, color=C_QWEN, label="Qwen3.5-0.8B (853M, 6.9×)")
    ax1.plot([0, 1], l_liq, marker="v", linewidth=2.2, color=C_LFM, label="LFM2.5-350M (354M, 2.9×)")
    ax1.annotate("59.7% (+34.8 pp)", (4, v_liq_xgr[4]), xytext=(-80, 18), textcoords="offset points", fontsize=8.3, fontweight="bold", color=C_ELE, arrowprops=dict(arrowstyle="->", color=C_ELE, lw=1.2))
    ax1.annotate("34.2%", (4, v_liq_free[4]), xytext=(-34, 8), textcoords="offset points", fontsize=8.3, fontweight="bold", color=C_ELE_LT)
    ax1.annotate("24.9%", (4, q_liq[4]), xytext=(-34, -17), textcoords="offset points", fontsize=8.4, fontweight="bold", color=C_QWEN)
    ax1.annotate("8.8%", (1, l_liq[1]), xytext=(8, -3), textcoords="offset points", fontsize=8.4, fontweight="bold", color=C_LFM)
    ax1.set_xticks(lx)
    ax1.set_xticklabels(["Short\n(~0.5k)", "8k", "32k", "64k", "128k"])
    ax1.set_ylim(0, 86)
    ax1.set_ylabel("Strict Field F1 (%)")
    ax1.set_xlabel("Document Context Length")
    ax1.set_title("A. LiquidAI Structured Extraction (Short → 128k)", loc="left", pad=8)

    tx = np.arange(4)
    v_t_xgr = [ood["models"]["v33_8b_v6d_xgrammar"]["suites"][k]["field_f1_pct"] for k in ("terra_short_200", "terra_long_8k", "terra_long_32k", "terra_long_64k")]
    v_t_free = [ood["models"]["v33_8b_v6d_free"]["suites"][k]["field_f1_pct"] for k in ("terra_short_200", "terra_long_8k", "terra_long_32k", "terra_long_64k")]
    q_t = [ood["models"]["qwen35_0.8b"]["suites"][k]["cleaned"]["field_f1_pct"] for k in ("terra_short_200", "terra_long_8k", "terra_long_32k", "terra_long_64k")]
    l_t = [ood["models"]["lfm25_350m"]["suites"][k]["cleaned"]["field_f1_pct"] for k in ("terra_short_200", "terra_long_8k", "terra_long_32k")]
    ax2.plot(tx, v_t_xgr, marker="o", linewidth=2.6, color=C_ELE)
    ax2.plot(tx, v_t_free, marker="s", linewidth=2.0, linestyle="--", color=C_ELE_LT)
    ax2.plot(tx, q_t, marker="^", linewidth=2.3, color=C_QWEN)
    ax2.plot([0, 1, 2], l_t, marker="v", linewidth=2.2, color=C_LFM)
    ax2.annotate("40.0% vs 39.5%", (2, v_t_xgr[2]), xytext=(-28, 18), textcoords="offset points", fontsize=8.3, fontweight="bold", color=C_ELE, arrowprops=dict(arrowstyle="->", color=C_ELE, lw=1.2))
    ax2.annotate("33.7% vs 32.1%", (3, v_t_xgr[3]), xytext=(-60, 15), textcoords="offset points", fontsize=8.3, fontweight="bold", color=C_ELE)
    ax2.annotate("3.7%", (2, l_t[2]), xytext=(7, 2), textcoords="offset points", fontsize=8.4, fontweight="bold", color=C_LFM)
    ax2.set_xticks(tx)
    ax2.set_xticklabels(["Short\n(N=200)", "8k\n(N=40)", "32k\n(N=16)", "64k\n(N=12)"])
    ax2.set_ylim(0, 86)
    ax2.set_xlabel("Document Context Length")
    ax2.set_title("B. Neutral OOD Benchmark (0% Seen by Any Model)", loc="left", pad=8)
    h4, l4 = ax1.get_legend_handles_labels()
    fig.legend(h4, l4, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=4, fontsize=8.6, frameon=True)
    fig.text(0.5, -0.01, "Note: Qwen3.5-0.8B and LFM2.5-350M evaluated unconstrained (no grammar); compare dashed Elephant-1 Free curve for unconstrained parity.", ha="center", fontsize=8.0, color="#475569")
    plt.tight_layout(rect=(0, 0.02, 1, 0.94))
    _save(fig, "fig4_doc_json_crossover")


if __name__ == "__main__":
    main()
