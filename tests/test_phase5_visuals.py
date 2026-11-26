import pytest
import numpy as np
from pathlib import Path
from src.evaluation.visualizer import (
    plot_attention_heatmaps,
    plot_training_curves,
    plot_confusion_matrix_heatmap,
    export_latex_ablation_table,
)


def test_plot_generation(tmp_path):
    """Verifies that headless plotting produces non-empty image files."""
    # 1. Attention Heatmaps
    vanilla_attn = np.random.uniform(0.01, 0.05, size=(40, 40))
    pidat_attn = np.zeros((40, 40))
    pidat_attn[:4, :4] = 0.25

    p1 = tmp_path / "attention.png"
    plot_attention_heatmaps(vanilla_attn, pidat_attn, str(p1))
    assert p1.exists()
    assert p1.stat().st_size > 5000

    # 2. Training Curves
    history = [
        {"epoch": e, "train_loss": 1.0 / e, "val_loss": 1.1 / e, "macro_f1": 0.5 + 0.01 * e}
        for e in range(1, 6)
    ]
    p2 = tmp_path / "curves.png"
    plot_training_curves(history, str(p2))
    assert p2.exists()
    assert p2.stat().st_size > 5000

    # 3. Confusion Matrix
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 1, 0, 1, 2])
    p3 = tmp_path / "confusion.png"
    plot_confusion_matrix_heatmap(y_true, y_pred, str(p3))
    assert p3.exists()
    assert p3.stat().st_size > 5000


def test_latex_table_export(tmp_path):
    """Verifies that the ablation table exports valid LaTeX markup."""
    sample_results = [
        {
            "model_name": "Vanilla Transformer",
            "accuracy": 0.654,
            "macro_f1": 0.612,
            "cohen_kappa": 0.412,
            "mvr_total_pct": 14.82,
            "latency_ms": 1.45,
        },
        {
            "model_name": "\\textbf{PI-DAT (Proposed)}",
            "accuracy": 0.718,
            "macro_f1": 0.684,
            "cohen_kappa": 0.521,
            "mvr_total_pct": 2.15,
            "latency_ms": 1.52,
        },
    ]

    p_tex = tmp_path / "ablation_table.tex"
    export_latex_ablation_table(sample_results, str(p_tex))

    assert p_tex.exists()
    content = p_tex.read_text()
    assert "\\begin{table}" in content
    assert "\\end{table}" in content
    assert "PI-DAT (Proposed)" in content