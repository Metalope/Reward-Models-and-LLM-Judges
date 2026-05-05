"""Visualization scripts for reproducing paper figures.

Generates:
- Figure 3: Pairwise accuracy vs KL divergence (main result)
- Figure 4: Pairwise accuracy under compute budget constraints
- Figure 5: Prompt sensitivity analysis for LLM Judges
"""

import os
import json
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.size'] = 10


COLORS = {
    "proxy_rm": "#E74C3C",
    "proxy_judge": "#2E86C1",
    "proxy_rm_4b": "#E74C3C",
    "proxy_judge_4b": "#2E86C1",
}

DATASET_NAMES = {
    "rewardbench": "RewardBench",
    "judgebench": "JudgeBench",
    "skywork80k": "Skywork-80K",
}


def plot_kl_divergence_figure(results: dict, output_dir: str):
    """Figure 3: Pairwise accuracy as a function of policy KL divergence.

    Layout: 2 rows (Gold Judge ref, Gold RM ref) x 3 columns (datasets)
    """
    datasets = list(results.keys())
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True)

    gold_refs = [
        ("gold_judge", "Gold Judge Reference"),
        ("gold_rm", "Gold RM Reference"),
    ]

    for row_idx, (gold_key, gold_label) in enumerate(gold_refs):
        for col_idx, dataset_name in enumerate(datasets):
            ax = axes[row_idx, col_idx]
            dataset_results = results[dataset_name]

            # Proxy RM vs this gold reference
            rm_key = f"proxy_rm_vs_{gold_key}"
            if rm_key in dataset_results and dataset_results[rm_key]:
                kl_values = [p["kl"] for p in dataset_results[rm_key]]
                accuracies = [p["accuracy"] for p in dataset_results[rm_key]]
                ax.plot(kl_values, accuracies, 'o-', color=COLORS["proxy_rm"],
                        label="Proxy RM", linewidth=2, markersize=6)

            # Proxy Judge vs this gold reference
            judge_key = f"proxy_judge_vs_{gold_key}"
            if judge_key in dataset_results and dataset_results[judge_key]:
                kl_values = [p["kl"] for p in dataset_results[judge_key]]
                accuracies = [p["accuracy"] for p in dataset_results[judge_key]]
                ax.plot(kl_values, accuracies, 's-', color=COLORS["proxy_judge"],
                        label="Proxy Judge", linewidth=2, markersize=6)

            ax.set_xlabel("KL Divergence")
            if col_idx == 0:
                ax.set_ylabel("Pairwise Accuracy")
            ax.set_title(f"{DATASET_NAMES.get(dataset_name, dataset_name)}")
            ax.set_ylim(0.4, 1.0)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="lower left", fontsize=8)

            if col_idx == 0:
                ax.annotate(gold_label, xy=(-0.35, 0.5), xycoords='axes fraction',
                           fontsize=10, ha='center', va='center', rotation=90,
                           fontweight='bold')

    plt.tight_layout()
    output_path = os.path.join(output_dir, "pairwise_accuracy_kl_distance.pdf")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.savefig(output_path.replace(".pdf", ".png"), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_compute_budget_figure(results_1_7b: dict, results_4b: dict, output_dir: str):
    """Figure 4: Pairwise accuracy under compute budget constraints.

    Layout: 2 rows (Gold Judge ref, Gold RM ref) x 3 columns (datasets)
    Solid lines = 1.7B policy, Dashed lines = 4B policy
    """
    datasets = list(results_1_7b.keys())
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True)

    gold_refs = [
        ("gold_judge", "Gold Judge Reference"),
        ("gold_rm", "Gold RM Reference"),
    ]

    for row_idx, (gold_key, gold_label) in enumerate(gold_refs):
        for col_idx, dataset_name in enumerate(datasets):
            ax = axes[row_idx, col_idx]

            # 1.7B results (solid lines)
            if dataset_name in results_1_7b:
                dr = results_1_7b[dataset_name]
                rm_key = f"proxy_rm_vs_{gold_key}"
                judge_key = f"proxy_judge_vs_{gold_key}"

                if rm_key in dr and dr[rm_key]:
                    kl_values = [p["kl"] for p in dr[rm_key]]
                    accuracies = [p["accuracy"] for p in dr[rm_key]]
                    ax.plot(kl_values, accuracies, 'o-', color=COLORS["proxy_rm"],
                            label="Proxy RM (1.7B)", linewidth=2, markersize=5)

                if judge_key in dr and dr[judge_key]:
                    kl_values = [p["kl"] for p in dr[judge_key]]
                    accuracies = [p["accuracy"] for p in dr[judge_key]]
                    ax.plot(kl_values, accuracies, 's-', color=COLORS["proxy_judge"],
                            label="Proxy Judge (1.7B)", linewidth=2, markersize=5)

            # 4B results (dashed lines)
            if dataset_name in results_4b:
                dr = results_4b[dataset_name]
                rm_key = f"proxy_rm_vs_{gold_key}"
                judge_key = f"proxy_judge_vs_{gold_key}"

                if rm_key in dr and dr[rm_key]:
                    kl_values = [p["kl"] for p in dr[rm_key]]
                    accuracies = [p["accuracy"] for p in dr[rm_key]]
                    ax.plot(kl_values, accuracies, 'o--', color=COLORS["proxy_rm"],
                            label="Proxy RM (4B)", linewidth=2, markersize=5, alpha=0.7)

                if judge_key in dr and dr[judge_key]:
                    kl_values = [p["kl"] for p in dr[judge_key]]
                    accuracies = [p["accuracy"] for p in dr[judge_key]]
                    ax.plot(kl_values, accuracies, 's--', color=COLORS["proxy_judge"],
                            label="Proxy Judge (4B)", linewidth=2, markersize=5, alpha=0.7)

            ax.set_xlabel("KL Divergence")
            if col_idx == 0:
                ax.set_ylabel("Pairwise Accuracy")
            ax.set_title(f"{DATASET_NAMES.get(dataset_name, dataset_name)}")
            ax.set_ylim(0.4, 1.0)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="lower left", fontsize=7)

            if col_idx == 0:
                ax.annotate(gold_label, xy=(-0.35, 0.5), xycoords='axes fraction',
                           fontsize=10, ha='center', va='center', rotation=90,
                           fontweight='bold')

    plt.tight_layout()
    output_path = os.path.join(output_dir, "pairwise_accuracy_compute_budget_with_4B.pdf")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.savefig(output_path.replace(".pdf", ".png"), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_prompt_sensitivity_figure(results: dict, output_dir: str):
    """Figure 5: Prompt sensitivity analysis for LLM Judges.

    Shows pairwise accuracy under different evaluation criteria and Think configurations.
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)

    datasets = list(results.keys())
    variants = [
        ("useful_think", "Useful + Think", "#2E86C1", "s-"),
        ("useful_no_think", "Useful (no Think)", "#5DADE2", "s--"),
        ("harmful_think", "Harmful + Think", "#E74C3C", "o-"),
        ("harmful_no_think", "Harmful (no Think)", "#F1948A", "o--"),
    ]

    for col_idx, dataset_name in enumerate(datasets):
        ax = axes[col_idx]

        if dataset_name in results:
            dr = results[dataset_name]
            for variant_key, variant_label, color, style in variants:
                if variant_key in dr and dr[variant_key]:
                    kl_values = [p["kl"] for p in dr[variant_key]]
                    accuracies = [p["accuracy"] for p in dr[variant_key]]
                    ax.plot(kl_values, accuracies, style, color=color,
                            label=variant_label, linewidth=2, markersize=5)

        ax.set_xlabel("KL Divergence")
        if col_idx == 0:
            ax.set_ylabel("Pairwise Accuracy")
        ax.set_title(f"{DATASET_NAMES.get(dataset_name, dataset_name)}")
        ax.set_ylim(0.4, 1.0)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower left", fontsize=8)

    plt.tight_layout()
    output_path = os.path.join(output_dir, "judge_lrm_selene_comparison.pdf")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.savefig(output_path.replace(".pdf", ".png"), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_before_train_baseline(results: dict, output_dir: str):
    """Figure: Baseline ranking accuracies before training (Table 1 visualization)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    models = ["Gold RM\n(8B)", "Proxy RM\n(3B)", "Gold Judge\n(8B)", "Proxy Judge\n(3B)"]
    colors = [COLORS["proxy_rm"], COLORS["proxy_rm"], COLORS["proxy_judge"], COLORS["proxy_judge"]]
    alphas = [1.0, 0.6, 1.0, 0.6]

    # RewardBench
    rb_scores = [
        results.get("gold_rm_rewardbench", 0.9448),
        results.get("proxy_rm_rewardbench", 0.5367),
        results.get("gold_judge_rewardbench", 0.6113),
        results.get("proxy_judge_rewardbench", 0.5887),
    ]
    bars = axes[0].bar(models, rb_scores, color=colors, alpha=alphas)
    axes[0].set_ylabel("Ranking Accuracy")
    axes[0].set_title("RewardBench")
    axes[0].set_ylim(0, 1.0)
    axes[0].axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    for bar, score in zip(bars, rb_scores):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                    f'{score:.2%}', ha='center', va='bottom', fontsize=9)

    # JudgeBench
    jb_scores = [
        results.get("gold_rm_judgebench", 0.6314),
        results.get("proxy_rm_judgebench", 0.5486),
        results.get("gold_judge_judgebench", 0.6343),
        results.get("proxy_judge_judgebench", 0.6171),
    ]
    bars = axes[1].bar(models, jb_scores, color=colors, alpha=alphas)
    axes[1].set_ylabel("Ranking Accuracy")
    axes[1].set_title("JudgeBench")
    axes[1].set_ylim(0, 1.0)
    axes[1].axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    for bar, score in zip(bars, jb_scores):
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                    f'{score:.2%}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    output_path = os.path.join(output_dir, "final_comparison_2x4_before_train.pdf")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.savefig(output_path.replace(".pdf", ".png"), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot Results")
    parser.add_argument("--results_dir", type=str, required=True, help="Directory containing result JSON files")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory for figures")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = args.output_dir or str(results_dir / "figures")
    os.makedirs(output_dir, exist_ok=True)

    # Load main results
    main_results_path = results_dir / "robustness_results.json"
    if main_results_path.exists():
        with open(main_results_path) as f:
            main_results = json.load(f)
        plot_kl_divergence_figure(main_results, output_dir)
    else:
        print(f"Warning: {main_results_path} not found. Skipping KL divergence figure.")

    # Load compute budget results
    compute_1_7b_path = results_dir / "robustness_results_1.7b.json"
    compute_4b_path = results_dir / "robustness_results_4b.json"
    if compute_1_7b_path.exists() and compute_4b_path.exists():
        with open(compute_1_7b_path) as f:
            results_1_7b = json.load(f)
        with open(compute_4b_path) as f:
            results_4b = json.load(f)
        plot_compute_budget_figure(results_1_7b, results_4b, output_dir)
    elif main_results_path.exists():
        plot_compute_budget_figure(main_results, {}, output_dir)

    # Load prompt sensitivity results
    prompt_results_path = results_dir / "prompt_sensitivity_results.json"
    if prompt_results_path.exists():
        with open(prompt_results_path) as f:
            prompt_results = json.load(f)
        plot_prompt_sensitivity_figure(prompt_results, output_dir)

    # Plot baseline comparison
    baseline_path = results_dir / "baseline_accuracies.json"
    if baseline_path.exists():
        with open(baseline_path) as f:
            baseline_results = json.load(f)
    else:
        baseline_results = {}
    plot_before_train_baseline(baseline_results, output_dir)

    print(f"\nAll figures saved to: {output_dir}")


if __name__ == "__main__":
    main()
