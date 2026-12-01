from hashlib import sha256
from io import StringIO
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from src.serving_paths import serving_artifact_paths
from src.training_helpers import save_predictions
from tests.support import pipeline_pitches, run_step, write_csv


class GameSplitPipelineTests(unittest.TestCase):
    def test_prediction_csv_preserves_column_order(self):
        frame = pd.DataFrame({"game_pk": [100], "top3_pitch_type": ["FF|SL|CH"]})
        for with_manifest in (False, True):
            with self.subTest(with_manifest=with_manifest):
                source = frame.copy()
                expected = frame.copy()
                if with_manifest:
                    source.insert(1, "game_split_sha256", "hash")
                    expected["game_split_sha256"] = "hash"
                stream = StringIO()
                save_predictions(source, stream)
                stream.seek(0)
                pd.testing.assert_frame_equal(pd.read_csv(stream), expected)

    def test_training_evaluation_and_export_use_the_same_game_assignments(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            rows = pipeline_pitches()
            # Introduce a target that neither classifier sees during training.
            for row in rows:
                if row["game_pk"] in {106, 108} and row["at_bat_number"] == 1 and row["pitch_number"] == 4:
                    row["pitch_type"] = "KC"
            write_csv(root, "data/raw/savant_data.csv", rows)
            # Drop only outcome labels. The same test games now have different row counts.
            for row in rows:
                if row["game_pk"] == 107 and row["at_bat_number"] <= 10 and row["pitch_number"] == 2:
                    row["delta_run_exp"] = None
            write_csv(root, "data/raw/savant_data_with_outcome.csv", rows)
            run_step(root, "game_split")
            manifest = root / "data/processed/game_split.csv"
            manifest_frame = pd.read_csv(manifest)
            expected_test = set(manifest_frame.loc[manifest_frame["split"] == "test", "game_pk"])
            self.assertEqual(expected_test, {107, 108})

            def run(step):
                return run_step(root, step, game_split=manifest)

            for step in ("preprocess", "make_sequence", "make_outcome_sequence"):
                run(step)
            for model in ("lstm", "transformer"):
                log = run(f"train_{model}")
                self.assertIn("Validation: excluded 1 of 300 rows", log)
                self.assertIn("Test: excluded 1 of 600 rows", log)
            for step in ("outcome_empirical_recommender", "export_serving_artifacts"):
                run(step)
            self.assertIn("Test: (600,", run("baseline"))

            for model in ("lstm", "transformer"):
                predictions = pd.read_csv(root / f"results/{model}_weighted_macro_predictions.csv")
                self.assertEqual(set(predictions["game_pk"]), expected_test)
                self.assertEqual(predictions.columns[-1], "game_split_sha256")
                if model == "lstm":
                    self.assertEqual(len(predictions), 600)
                    self.assertEqual(set(predictions["game_split_sha256"]), {sha256(manifest.read_bytes()).hexdigest()})
                    unscored = predictions.loc[~predictions["included_in_test_metrics"]]
                    self.assertEqual(unscored["true_pitch_type"].tolist(), ["KC"])
                    self.assertTrue(unscored["top3_pitch_type"].notna().all())
                else:
                    self.assertEqual(len(predictions), 599)
                    self.assertNotIn("KC", predictions["true_pitch_type"].tolist())
            recommendations = pd.read_csv(root / "results/outcome_empirical_recommendations.csv")
            self.assertEqual(len(recommendations), 590)
            self.assertEqual(set(recommendations["game_pk"]), expected_test)
            self.assertTrue(recommendations["lstm_top3_pitch_type"].notna().all())

            outcomes = pd.read_csv(root / "data/processed/outcome_sequence_data.csv")
            fit = outcomes.loc[~outcomes["game_pk"].isin(expected_test)]
            metrics = pd.read_csv(root / "results/outcome_empirical_eval.csv").iloc[0]
            _, ranker_path = serving_artifact_paths(root / "models")
            with ranker_path.open("rb") as stream:
                artifact = pickle.load(stream)
            self.assertAlmostEqual(metrics["global_mean"], fit["delta_run_exp"].mean())
            self.assertAlmostEqual(artifact["global_mean"], metrics["global_mean"])
            digest = sha256(manifest.read_bytes()).hexdigest()
            self.assertEqual(artifact["game_split_sha256"], digest)
            self.assertEqual(set(outcomes["game_split_sha256"]), {digest})
            sequence = pd.read_csv(root / "data/processed/sequence_data.csv")
            self.assertEqual(set(sequence["game_split_sha256"]), {digest})

            # Move the start of the test period into the original training period.
            manifest_frame.loc[manifest_frame["game_pk"] >= 105, "split"] = "test"
            manifest_frame.loc[manifest_frame["game_pk"] == 104, "split"] = "validation"
            manifest_frame.to_csv(manifest, index=False)
            for step in ("baseline", "outcome_empirical_recommender"):
                with self.subTest(step=step), self.assertRaisesRegex(AssertionError, "경기 분할 SHA-256"):
                    run(step)
            # Even a freshly prepared ranker sequence must not be exported with the old LSTM.
            run("make_outcome_sequence")
            with self.assertRaisesRegex(AssertionError, "체크포인트의 경기 분할 SHA-256"):
                run("export_serving_artifacts")
            self.assertEqual(serving_artifact_paths(root / "models")[1], ranker_path)
