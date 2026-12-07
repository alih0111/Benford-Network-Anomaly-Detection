from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from thesis_benford.config import FLOW_FIELDS, FlowExperimentConfig
from thesis_benford.flow import _first_two_significant_digits, build_window_dataset, evaluate_representations


class FlowPipelineTests(unittest.TestCase):
    def test_first_two_significant_digits(self) -> None:
        actual = _first_two_significant_digits(np.array([123.4, 7.5, 0.0025, -98.3, 0.0, np.nan]))
        np.testing.assert_array_equal(actual, np.array([12, 75, 25, 98]))

    def test_grouped_evaluation_on_small_sources(self) -> None:
        with tempfile.TemporaryDirectory() as raw_directory:
            directory = Path(raw_directory)
            for source in range(4):
                rows = []
                for row in range(20):
                    item = {field: float((source + 1) * (row + 11) * (field_index + 1)) for field_index, field in enumerate(FLOW_FIELDS)}
                    item["Label"] = "BENIGN" if row < 10 else "DoS"
                    rows.append(item)
                pd.DataFrame(rows).to_csv(directory / f"source_{source}.csv", index=False)

            config = FlowExperimentConfig(
                window_size=10,
                partial_window_fraction=0.2,
                n_splits=2,
                inner_splits=2,
                chunksize=7,
                bootstrap_repetitions=0,
            )
            data = build_window_dataset(sorted(directory.glob("*.csv")), config)
            self.assertEqual(len(data.metadata), 8)
            self.assertEqual(data.metadata["source_file"].nunique(), 4)
            self.assertEqual(data.base_features.shape[1], 91)

            result = evaluate_representations(data, ["baseline", "hybrid_theoretical"], config)
            self.assertEqual(set(result.metrics["representation"]), {"baseline", "hybrid_theoretical"})
            self.assertTrue(result.predictions["score"].between(0, 1).all())
            self.assertTrue((result.predictions["fold"] >= 0).all())


if __name__ == "__main__":
    unittest.main()
