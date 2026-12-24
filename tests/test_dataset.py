"""Tests for the compact dataset preparation workflow."""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


import pandas as pd

from scripts.dataset import build_dataset


def test_dataset_builder_uses_project_data_layout(tmp_path, monkeypatch):
    monkeypatch.setattr(build_dataset, "PROJECT_ROOT", tmp_path)
    source = tmp_path / "data" / "final" / "train_features_cleaned.csv"
    source.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "building_id": [7, 7],
            "timestamp": ["2025-01-01 00:00", "2025-01-01 01:00"],
            "meter_reading": [1.0, 2.0],
            "anomaly": [0, 1],
            "unused_feature": [99, 99],
        }
    ).to_csv(source, index=False)

    result = build_dataset.create_unified_dataset()

    output = tmp_path / "data" / "derived" / "dataset.csv"
    assert output.is_file()
    assert list(result.columns) == ["building_id", "timestamp", "meter_reading", "anomaly"]
    assert len(pd.read_csv(output)) == 2
