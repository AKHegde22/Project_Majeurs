"""
Statistical analysis, LaTeX summary tables, case-study extraction, and
publication-grade figure generation (300 DPI PNG + vector PDF) for the
Neuro-Symbolic SLM Deep Research manuscript.
"""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results" / "full"
FIGURES_DIR = ROOT_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic styling (Times-like serif, muted colorblind-safe palette)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "react": "#7F8C8D",
    "json_retry": "#E67E22",
    "ablation_no_grammar": "#C0392B",
    "ablation_no_critic": "#2980B9",
    "full": "#1E8449",
}

METHOD_LABELS = {
    "react": "ReAct (Fixed)",
    "json_retry": "JSON + Retry (3x)",
    "ablation_no_grammar": "No Grammar",
    "ablation_no_critic": "No Critic",
    "full": "Full Framework",
}

MODEL_META = [
    ("llama32_1b", "Llama-3.2-1B", 1.2),
    ("qwen25_1.5b", "Qwen2.5-1.5B", 1.5),
    ("gemma2_2b", "Gemma-2-2B", 2.6),
    ("phi35_mini", "Phi-3.5-Mini", 3.8),
    ("mistral_7b", "Mistral-7B-v0.2", 7.2),
    ("llama3_8b", "Llama-3-8B", 8.0),
]

CORE_MODELS = [
    ("llama3_8b", "Llama-3-8B"),
    ("mistral_7b", "Mistral-7B-v0.2"),
    ("phi35_mini", "Phi-3.5-Mini (3.8B)"),
]


def load_result(model_key: str, dataset: str, method: str) -> Dict[str, Any]:
    path = RESULTS_DIR / f"{model_key}__{dataset}__{method}.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def paired_bootstrap_pvalue(vals_a: List[float], vals_b: List[float], n_boot: int = 5000, seed: int = 42) -> Tuple[float, float, float]:
    """Two-sided paired bootstrap test for mean(A) - mean(B). Returns (diff, ci_low, p_val)."""
    n = min(len(vals_a), len(vals_b))
    if n == 0:
        return 0.0, 0.0, 1.0
    diffs = [vals_a[i] - vals_b[i] for i in range(n)]
    obs = sum(diffs) / n
    rng = random.Random(seed)
    boot_means = []
    # Centered bootstrap for two-sided p-value
    centered = [d - obs for d in diffs]
    ge_count = 0
    for _ in range(n_boot):
        s_raw = 0.0
        s_cen = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            s_raw += diffs[idx]
            s_cen += centered[idx]
        boot_means.append(s_raw / n)
        if abs(s_cen / n) >= abs(obs) - 1e-12:
            ge_count += 1
    boot_means.sort()
    ci_lo = boot_means[int(0.025 * n_boot)]
    p_val = (ge_count + 1) / (n_boot + 1)
    return obs, ci_lo, p_val


def draw_architecture_figure() -> None:
    """Generate clean, technically accurate Figure 1 (Neuro-Symbolic Architecture)."""
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 5.1)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, bold=True, fs=8.5):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax.add_patch(p)
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal",
            color="#1A1A1A", linespacing=1.28,
        )

    def arrow(x1, y1, x2, y2, label="", lx=None, ly=None, rad=0.0, color="#2C3E50"):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=6,head_width=3.5",
            connectionstyle=f"arc3,rad={rad}",
            color=color, linewidth=1.35,
        )
        ax.add_patch(arr)
        if label:
            tx = (x1 + x2) / 2 if lx is None else lx
            ty = (y1 + y2) / 2 if ly is None else ly
            ax.text(
                tx, ty, label, fontsize=7.6, ha="center", va="center",
                color=color,
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.92),
            )

    neural_fc, neural_ec = "#D6EAF8", "#2471A3"
    sym_fc, sym_ec = "#FDEBD0", "#CA6F1E"
    mem_fc, mem_ec = "#D5F5E3", "#1E8449"
    io_fc, io_ec = "#EBEDEF", "#566573"

    # Dashed loop frame (strictly contains the iterative loop; Final Answer sits outside on the right)
    loop_box = FancyBboxPatch(
        (0.20, 0.25), 8.55, 3.65,
        boxstyle="round,pad=0.05,rounding_size=0.14",
        facecolor="#FAFAFA", edgecolor="#7F8C8D", linewidth=1.1, linestyle="--", zorder=0,
    )
    ax.add_patch(loop_box)
    ax.text(
        4.48, 0.37,
        r'Recursive Plan-Act-Verify Loop (up to $N_{\max}$ steps; exits early on action="finish")',
        fontsize=7.9, style="italic", color="#566573", ha="center", va="center",
    )

    # Top input centered directly over Neural Planner
    box(3.15, 4.30, 2.50, 0.56, r"User Research Question ($Q$)", io_fc, io_ec, fs=8.8)

    # Row 1 inside loop (y = 2.66..3.60)
    box(0.45, 2.66, 1.95, 0.94, "Query History ($H$)\n& Loop Guard\n(Symbolic)", sym_fc, sym_ec, fs=8.0)
    box(3.22, 2.66, 2.36, 0.94, "Neural Planner\n(Frozen 4-bit SLM)\nNative Chat Template", neural_fc, neural_ec, fs=8.1)
    box(6.40, 2.66, 2.15, 0.94, "GBNF Grammar Gate\nLogit Mask ($M_i$)\naction: search | finish", sym_fc, sym_ec, fs=8.0)

    # Row 2 inside loop (y = 0.68..1.62)
    box(0.45, 0.68, 2.15, 0.94, "Verified Working\nMemory ($C$)\n(Deduplicated Facts)", mem_fc, mem_ec, fs=8.0)
    box(3.32, 0.68, 2.38, 0.94, "Neural Critic + GBNF\n$C(Q, q_t, p_j) \\rightarrow \\{\\mathrm{YES}, \\mathrm{NO}\\}$\n($\\tau = 0$, per passage)", neural_fc, neural_ec, fs=7.8)
    box(6.45, 0.68, 2.10, 0.94, "Search Tool ($T$)\nBM25 / Web API\n(Top-$k$ Passages)", io_fc, io_ec, fs=8.0)

    # Outside right: Final Answer / Synthesis
    box(9.12, 2.40, 1.28, 1.45, "Final\nAnswer\n(GBNF\nSynthesis\nFallback)", mem_fc, mem_ec, fs=7.9)

    # Clean arrows with zero text-arrow overlap
    arrow(4.40, 4.28, 4.40, 3.63, r"Prompt ($Q, C, H$)", lx=5.32, ly=4.08)
    arrow(2.43, 3.13, 3.19, 3.13, "Past\nQueries", lx=2.81, ly=3.38)
    arrow(5.61, 3.13, 6.37, 3.13, "Raw\nLogits $z_t$", lx=5.99, ly=3.40)
    arrow(8.58, 3.13, 9.09, 3.13, "finish", lx=8.84, ly=3.36, color="#1E8449")
    arrow(7.50, 2.63, 7.50, 1.65, "search\n(Valid JSON)", lx=8.04, ly=2.14)
    arrow(6.42, 1.15, 5.73, 1.15, "Raw\nPassages", lx=6.08, ly=1.41)
    arrow(3.29, 1.15, 2.63, 1.15, "YES\nOnly", lx=2.96, ly=1.41, color="#1E8449")
    arrow(1.85, 1.65, 3.85, 2.63, "Verified Facts ($C$)", lx=2.35, ly=1.96, color="#1E8449")
    arrow(6.85, 2.63, 1.75, 2.63, "Duplicate Check & Feedback Injection", lx=4.95, ly=2.26, rad=-0.09, color="#CA6F1E")

    legend_handles = [
        mpatches.Patch(facecolor=neural_fc, edgecolor=neural_ec, label="Neural Components (Frozen Quantized SLM)"),
        mpatches.Patch(facecolor=sym_fc, edgecolor=sym_ec, label="Symbolic Control Layer (GBNF Masking & Loop Guard)"),
        mpatches.Patch(facecolor=mem_fc, edgecolor=mem_ec, label="Verified Memory & Structured Output"),
    ]
    ax.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3, frameon=False, fontsize=8.1)

    fig.savefig(FIGURES_DIR / "fig1_architecture.png")
    fig.savefig(FIGURES_DIR / "fig1_architecture.pdf")
    plt.close(fig)


def draw_main_comparison_figure() -> None:
    """Figure 2: Multi-metric comparison across 3 core models on HotpotQA-100 & 2Wiki-50."""
    methods = ["react", "json_retry", "ablation_no_grammar", "ablation_no_critic", "full"]
    metrics = [
        ("syntax_valid_pct", "Syntactic Validity (%)"),
        ("completion_pct", "Task Completion (%)"),
        ("f1_pct", "Answer Token F1 (%)"),
        ("judge_acc_pct", "Semantic Accuracy (Judge, %)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 5.8), sharex=False)
    x = np.arange(len(CORE_MODELS))
    width = 0.155

    for ax, (m_key, m_title) in zip(axes.flat, metrics):
        for idx, meth in enumerate(methods):
            vals = []
            for mk, _ in CORE_MODELS:
                # Weighted average across HotpotQA-100 (100) + 2Wiki-50 (50) = 150 Qs
                d1 = load_result(mk, "hotpotqa_100", meth).get("summary", {})
                d2 = load_result(mk, "2wiki_50", meth).get("summary", {})
                v1 = d1.get(m_key, 0.0)
                v2 = d2.get(m_key, 0.0)
                n1 = d1.get("n", 0)
                n2 = d2.get("n", 0)
                val = (v1 * n1 + v2 * n2) / (n1 + n2) if (n1 + n2) > 0 else 0.0
                vals.append(val)
            offset = (idx - 2) * width
            bars = ax.bar(
                x + offset, vals, width,
                label=METHOD_LABELS[meth],
                color=PALETTE[meth],
                edgecolor="#222222", linewidth=0.5,
            )
            if meth == "full":
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax.set_title(m_title)
        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label in CORE_MODELS])
        ax.set_ylim(0, 112 if "Validity" in m_title or "Completion" in m_title else max(75, ax.get_ylim()[1] * 1.15))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=5, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES_DIR / "fig2_main_comparison.png")
    fig.savefig(FIGURES_DIR / "fig2_main_comparison.pdf")
    plt.close(fig)


def draw_scaling_curve_figure() -> None:
    """Figure 3: Parameter scaling curve (1.2B to 8.0B) on HotpotQA-100."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))
    x = np.arange(len(MODEL_META))
    labels = [f"{n.replace('-v0.2', '')}\n({p:.1f}B)" for _, n, p in MODEL_META]

    for meth, marker, ls in [("react", "s", ":"), ("json_retry", "^", "--"), ("full", "o", "-")]:
        syn_vals, acc_vals = [], []
        for mk, _, _ in MODEL_META:
            s = load_result(mk, "hotpotqa_100", meth).get("summary", {})
            syn_vals.append(s.get("syntax_valid_pct", 0.0))
            acc_vals.append(s.get("judge_acc_pct", s.get("cover_em_pct", 0.0)))

        ax1.plot(x, syn_vals, marker=marker, linestyle=ls, linewidth=2.0, markersize=6,
                 color=PALETTE[meth], label=METHOD_LABELS[meth])
        ax2.plot(x, acc_vals, marker=marker, linestyle=ls, linewidth=2.0, markersize=6,
                 color=PALETTE[meth], label=METHOD_LABELS[meth])

    ax1.set_title("(a) Turn-Level Syntactic Validity vs. Scale")
    ax1.set_xlabel("Quantized SLM (4-bit Q4_K_M)")
    ax1.set_ylabel("Valid Tool-Call Turns (%)")
    ax1.set_ylim(20, 106)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.legend(loc="lower right", frameon=True, facecolor="white")

    ax2.set_title("(b) Semantic Accuracy vs. Scale (HotpotQA-100)")
    ax2.set_xlabel("Quantized SLM (4-bit Q4_K_M)")
    ax2.set_ylabel("Judge Semantic Accuracy (%)")
    ax2.set_ylim(-2, 65)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.6)
    ax2.axvline(x=0.5, color="#C0392B", linestyle="-.", linewidth=1.0, alpha=0.65)
    ax2.text(0.55, 57, "Cognitive\nBreakpoint\n(~1.5B)", fontsize=7.5, color="#C0392B", fontweight="bold")
    ax2.legend(loc="lower right", frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_scaling_curve.png")
    fig.savefig(FIGURES_DIR / "fig3_scaling_curve.pdf")
    plt.close(fig)


def draw_critic_and_edge_figure() -> None:
    """Figure 4: (a) Neural Critic filtering metrics; (b) Edge CPU RAM & throughput profile."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8))

    # Panel A: Critic filtering on HotpotQA-100 across all 6 models (Full Framework)
    x = np.arange(len(MODEL_META))
    w = 0.25
    precs, recs, rejs = [], [], []
    for mk, _, _ in MODEL_META:
        s = load_result(mk, "hotpotqa_100", "full").get("summary", {})
        precs.append(s.get("critic_precision_pct", 0.0))
        recs.append(s.get("critic_recall_pct", 0.0))
        rejs.append(s.get("critic_noise_rej_pct", 0.0))

    ax1.bar(x - w, precs, w, label="Gold Precision", color="#2471A3", edgecolor="#222", linewidth=0.4)
    ax1.bar(x, recs, w, label="Gold Recall", color="#1E8449", edgecolor="#222", linewidth=0.4)
    ax1.bar(x + w, rejs, w, label="Distractor Rejection", color="#D68910", edgecolor="#222", linewidth=0.4)
    ax1.set_title("(a) GBNF Neural Critic Filtering (HotpotQA-100)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([n.replace("-v0.2", "") for _, n, _ in MODEL_META], rotation=20, ha="right", fontsize=8.0)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(0, 118)
    ax1.legend(loc="upper center", ncol=3, fontsize=7.3, frameon=True, facecolor="white")

    # Panel B: Edge CPU Profile (per-model RAM footprint & constrained CPU speed)
    cpu_path = RESULTS_DIR / "cpu_edge_profile.json"
    if cpu_path.exists():
        cpu_data = json.loads(cpu_path.read_text(encoding="utf-8"))
        rams = [cpu_data.get(mk, {}).get("ram_footprint_gb", 0.0) for mk, _, _ in MODEL_META]
        toks = [cpu_data.get(mk, {}).get("cpu_constrained_tok_s", 0.0) for mk, _, _ in MODEL_META]

        ax2.bar(x, rams, 0.45, color="#5D6D7E", alpha=0.85, edgecolor="#222", linewidth=0.5, label="RAM Footprint (GB)")
        ax2.set_ylabel("Model RAM Footprint (GB)", color="#2C3E50")
        ax2.set_xticks(x)
        ax2.set_xticklabels([n.replace("-v0.2", "") for _, n, _ in MODEL_META], rotation=20, ha="right", fontsize=8.0)
        ax2.set_ylim(0, 10.8)

        ax2_r = ax2.twinx()
        ax2_r.spines["top"].set_visible(False)
        ax2_r.grid(False)
        ax2_r.plot(x, toks, color="#C0392B", marker="D", linewidth=2.0, markersize=5.5, label="CPU Speed (tok/s)")
        ax2_r.set_ylabel("Constrained CPU Speed (tok/s)", color="#C0392B")
        ax2_r.set_ylim(0, 22.5)
        ax2.set_title("(b) Edge CPU Footprint & Speed (8 vCPU, Q4_K_M)")

        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=7.3, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_efficiency_and_critic.png")
    fig.savefig(FIGURES_DIR / "fig4_efficiency_and_critic.pdf")
    plt.close(fig)


def print_full_report() -> None:
    report: Dict[str, Any] = {"main_tables": {}, "significance": {}, "case_studies": []}

    print("\n" + "=" * 95)
    print("CORE BENCHMARK SUMMARY (HotpotQA-100 & 2WikiMultiHopQA-50)")
    print("=" * 95)
    for ds in ("hotpotqa_100", "2wiki_50"):
        print(f"\n--- Dataset: {ds} ---")
        hdr = f"{'Model':18s} {'Method':20s} {'Syn%':>6s} {'Comp%':>6s} {'EM%':>6s} {'F1%':>6s} {'Cov%':>6s} {'Jdg%':>6s} {'Lat(s)':>7s} {'Toks':>7s} {'Steps':>5s}"
        print(hdr)
        print("-" * len(hdr))
        for mk, mlabel in CORE_MODELS:
            for meth in ("react", "json_retry", "ablation_no_grammar", "ablation_no_critic", "full"):
                obj = load_result(mk, ds, meth)
                if not obj:
                    continue
                s = obj["summary"]
                print(
                    f"{mlabel[:18]:18s} {meth:20s} "
                    f"{s['syntax_valid_pct']:6.1f} {s['completion_pct']:6.1f} "
                    f"{s['em_pct']:6.1f} {s['f1_pct']:6.1f} {s['cover_em_pct']:6.1f} "
                    f"{s.get('judge_acc_pct', 0.0):6.1f} {s['mean_latency_s']:7.2f} "
                    f"{s['mean_tokens']:7.0f} {s['mean_search_steps']:5.2f}"
                )

    print("\n" + "=" * 95)
    print("SCALING CURVE (1.2B -> 8.0B on HotpotQA-100)")
    print("=" * 95)
    for mk, mlabel, pb in MODEL_META:
        for meth in ("react", "json_retry", "full"):
            obj = load_result(mk, "hotpotqa_100", meth)
            if not obj:
                continue
            s = obj["summary"]
            print(
                f"{mlabel:16s} ({pb:3.1f}B) {meth:12s} | "
                f"Syn={s['syntax_valid_pct']:5.1f}% Comp={s['completion_pct']:5.1f}% "
                f"EM={s['em_pct']:5.1f}% F1={s['f1_pct']:5.1f}% Jdg={s.get('judge_acc_pct', 0.0):5.1f}% "
                f"CritP={s['critic_precision_pct']:5.1f}% CritR={s['critic_recall_pct']:5.1f}% "
                f"Rej={s['critic_noise_rej_pct']:5.1f}% FaithGap={s['faithfulness_gap_pct']:4.1f}% "
                f"Lat={s['mean_latency_s']:5.2f}s Tok={s['mean_tokens']:6.0f}"
            )

    print("\n" + "=" * 95)
    print("PAIRED BOOTSTRAP SIGNIFICANCE (Full vs Baselines, Combined 150 Qs)")
    print("=" * 95)
    for mk, mlabel in CORE_MODELS:
        for base in ("react", "json_retry", "ablation_no_grammar", "ablation_no_critic"):
            full_eps = (
                load_result(mk, "hotpotqa_100", "full").get("episodes", [])
                + load_result(mk, "2wiki_50", "full").get("episodes", [])
            )
            base_eps = (
                load_result(mk, "hotpotqa_100", base).get("episodes", [])
                + load_result(mk, "2wiki_50", base).get("episodes", [])
            )
            if not full_eps or not base_eps:
                continue
            f1_diff, _, f1_p = paired_bootstrap_pvalue([e["f1"] for e in full_eps], [e["f1"] for e in base_eps])
            jdg_diff, _, jdg_p = paired_bootstrap_pvalue(
                [e.get("judge_correct", e["cover_em"]) for e in full_eps],
                [e.get("judge_correct", e["cover_em"]) for e in base_eps],
            )
            comp_diff, _, comp_p = paired_bootstrap_pvalue(
                [float(e["completed"]) for e in full_eps],
                [float(e["completed"]) for e in base_eps],
            )
            print(
                f"{mlabel:20s} Full vs {base:20s} | "
                f"dComp={100*comp_diff:+5.1f}pp (p={comp_p:.4f}) | "
                f"dF1={100*f1_diff:+5.1f}pp (p={f1_p:.4f}) | "
                f"dJudge={100*jdg_diff:+5.1f}pp (p={jdg_p:.4f})"
            )

    # Microbenchmarks
    for fname in ("grammar_overhead_gpu.json", "cpu_edge_profile.json"):
        p = RESULTS_DIR / fname
        if p.exists():
            print(f"\n=== {fname} ===")
            print(p.read_text(encoding="utf-8"))

    # Pick a clean illustrative multi-hop case study from Llama-3-8B HotpotQA-100
    full_hp = load_result("llama3_8b", "hotpotqa_100", "full").get("episodes", [])
    react_hp = {e["question_id"]: e for e in load_result("llama3_8b", "hotpotqa_100", "react").get("episodes", [])}
    nocrit_hp = {e["question_id"]: e for e in load_result("llama3_8b", "hotpotqa_100", "ablation_no_critic").get("episodes", [])}
    print("\n=== CANDIDATE CASE STUDIES (Llama-3-8B HotpotQA-100) ===")
    shown = 0
    for ep in full_hp:
        r_ep = react_hp.get(ep["question_id"], {})
        nc_ep = nocrit_hp.get(ep["question_id"], {})
        if (
            ep.get("em", 0.0) == 1.0
            and ep["search_steps"] >= 2
            and ep["critic_tn"] >= 2
            and (r_ep.get("em", 0.0) == 0.0 or nc_ep.get("em", 0.0) == 0.0)
        ):
            print(json.dumps({
                "id": ep["question_id"],
                "question": ep["question"],
                "gold": ep["gold_answer"],
                "full_pred": ep["predicted_answer"],
                "react_pred": r_ep.get("predicted_answer"),
                "react_reason": r_ep.get("terminated_reason"),
                "nocrit_pred": nc_ep.get("predicted_answer"),
                "critic_tp_fp_tn_fn": [ep["critic_tp"], ep["critic_fp"], ep["critic_tn"], ep["critic_fn"]],
                "trace": ep["trace"],
            }, indent=2))
            shown += 1
            if shown >= 3:
                break


if __name__ == "__main__":
    draw_architecture_figure()
    if RESULTS_DIR.exists():
        draw_main_comparison_figure()
        draw_scaling_curve_figure()
        draw_critic_and_edge_figure()
        print_full_report()
        print(f"\nSaved all figures to {FIGURES_DIR}")
    else:
        print(f"Results directory {RESULTS_DIR} not found yet; generated fig1_architecture only.")
