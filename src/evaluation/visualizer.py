import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix


def plot_attention_heatmaps(
    vanilla_attn: np.ndarray,
    pidat_attn: np.ndarray,
    save_path: str = "outputs/figures/attention_comparison.png",
    tick_labels: list[str] | None = None,
):
    """Generates side-by-side 40x40 spatial attention heatmaps illustrating how the

    structural penalty mask M prunes deep-book cross-talk compared to unconstrained attention.
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    if tick_labels is None:
        tick_labels = [
            f"A{i}P" if i % 4 == 0 else f"A{i}V" if i % 4 == 1 else f"B{i}P" if i % 4 == 2 else f"B{i}V"
            for i in range(40)
        ]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)

    # Subplot 1: Vanilla Transformer Attention
    sns.heatmap(
        vanilla_attn,
        ax=axes[0],
        cmap="mako",
        cbar=True,
        xticklabels=False,
        yticklabels=False,
    )
    axes[0].set_title("Unconstrained Vanilla Self-Attention\n(Dense noise & cross-book hallucination)", fontsize=12)
    axes[0].set_xlabel("Key Level Index (0-39)", fontsize=10)
    axes[0].set_ylabel("Query Level Index (0-39)", fontsize=10)

    # Subplot 2: Proposed PI-DAT Attention
    sns.heatmap(
        pidat_attn,
        ax=axes[1],
        cmap="mako",
        cbar=True,
        xticklabels=False,
        yticklabels=False,
    )
    axes[1].set_title("Proposed PI-DAT Spatial Attention\n(Physics-Masked: Spread-focused & Cross-Book Pruned)", fontsize=12)
    axes[1].set_xlabel("Key Level Index (0-39)", fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_training_curves(
    history: list[dict],
    save_path: str = "outputs/figures/training_curves.png",
):
    """Plots training/validation loss trajectories and validation Macro-F1 progression."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_f1 = [h["macro_f1"] for h in history]

    fig, ax1 = plt.subplots(figsize=(9, 5))

    color = "tab:blue"
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Loss", color=color, fontsize=11)
    l1 = ax1.plot(epochs, train_loss, label="Train Loss", color="cornflowerblue", linestyle="--", linewidth=1.8)
    l2 = ax1.plot(epochs, val_loss, label="Val Loss", color=color, linewidth=2.0)
    ax1.tick_params(axis="y", labelcolor=color)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    color = "tab:emerald" if "tab:emerald" in matplotlib.colors.TABLEAU_COLORS else "tab:green"
    ax2.set_ylabel("Validation Macro-F1", color=color, fontsize=11)
    l3 = ax2.plot(epochs, val_f1, label="Val Macro-F1", color=color, linewidth=2.0)
    ax2.tick_params(axis="y", labelcolor=color)

    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper right")

    plt.title("Convergence & Generalization Trajectory", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_confusion_matrix_heatmap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: str = "outputs/figures/confusion_matrix.png",
):
    """Generates a row-normalized 3-class confusion matrix."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred, normalize="true")
    labels = ["Down (0)", "Stationary (1)", "Up (2)"]

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
    )
    plt.title("Normalized Confusion Matrix", fontsize=12)
    plt.xlabel("Predicted Class", fontsize=10)
    plt.ylabel("True Class", fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def export_latex_ablation_table(
    results: list[dict],
    save_path: str = "outputs/logs/ablation_table.tex",
):
    """Auto-generates a LaTeX table comparing baseline and ablation variants."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    tex = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Performance Comparison and Microstructural Ablation on FI-2010 Benchmark ($k=10$)}",
        "\\label{tab:lob_results}",
        "\\begin{tabular}{lccccc}",
        "\\hline",
        "\\textbf{Architecture} & \\textbf{Accuracy (\\%)} & \\textbf{Macro-F1} & \\textbf{Cohen's $\\kappa$} & \\textbf{MVR (\\%)} & \\textbf{Latency (ms)} \\\\",
        "\\hline",
    ]

    for r in results:
        tex.append(
            f"{r['model_name']} & {r['accuracy']*100:.2f} & {r['macro_f1']:.4f} & "
            f"{r['cohen_kappa']:.4f} & {r['mvr_total_pct']:.2f} & {r.get('latency_ms', 0.0):.2f} \\\\"
        )

    tex.extend([
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
    ])

    with open(save_path, "w") as f:
        f.write("\n".join(tex))
    print(f"Exported LaTeX table to: {save_path}")