"""End-to-end smoke test: train, extract and analyse on a tiny synthetic dataset.

Runs offline on a CPU in about a minute (no pretrained weights are downloaded).

    python -m pytest tests/test_smoke.py
"""
import os
import subprocess
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tests"))
from make_synthetic_leaves import make_dataset  # noqa: E402


def test_pipeline_runs_end_to_end(tmp_path):
    data_dir = make_dataset(str(tmp_path / "leaves"), per_class=16, size=64)
    out_dir = tmp_path / "results"
    config = {
        "project_name": "smoke",
        "image_data_root": data_dir,
        "output_dir": str(out_dir),
        "seed": 0,
        "training": {"model_architecture": "resnet18", "pretrained": False, "epochs": 1,
                     "batch_size": 16, "learning_rate": 0.001, "num_workers": 0},
        "feature_extraction": {"output_csv_name": "features.csv"},
        "visualization": {"umap": {"n_neighbors": 10, "min_dist": 0.1, "random_state": 42},
                          "hdbscan": {"min_cluster_size": 5},
                          "outlier_detection": {"contamination": 0.05}},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, os.path.join(REPO, "GINGER_pipeline.py"), "--config", str(config_path),
         "--train", "--extract", "--visualize"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert "GINGER pipeline has finished." in result.stderr
    for skipped in ("MANOVA analysis skipped", "Could not generate 3D plot", "SHAP analysis failed",
                    "GMM analysis for hybrid detection failed", "is not installed"):
        assert skipped not in result.stderr, result.stderr[-3000:]

    expected = [
        "smoke_best_model.pth", "features.csv", "smoke_manova_results.txt",
        "smoke_PCA_2D.png", "smoke_LDA_2D.png", "smoke_UMAP_2D.png",
        "smoke_pca_3D_interactive.html", "smoke_tsne_with_outliers.png",
        "smoke_shap_summary.png", "smoke_kmeans_confusion_matrix.png",
        "smoke_suspect_samples_for_review.csv",
    ]
    missing = [name for name in expected if not (out_dir / name).exists()]
    assert not missing, f"missing outputs: {missing}"
