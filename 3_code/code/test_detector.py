from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

import pandas as pd

import parser
from detector import (
    aggregate_window_features,
    calculate_satellite_drops,
    label_window_features,
    predict_presence,
)
from detector_pipeline import (
    build_presence_false_alarm_curve,
    remove_unrequested_csvs,
    summarize_detection_by_distance,
)
from physics_plot import (
    summarize_phase0_drop_depths,
    summarize_phase0_hit_miss,
)


class ParserOutputTests(unittest.TestCase):
    def test_parser_does_not_create_combined_gnss_signals_csv(self):
        with tempfile.TemporaryDirectory() as input_dir, tempfile.TemporaryDirectory() as output_dir:
            log_path = Path(input_dir) / "Phase1" / "session" / "pass" / "log.txt"
            log_path.parent.mkdir(parents=True)
            log_path.write_text(
                "# Status,UnixTimeMillis,ConstellationType,CarrierFrequencyHz,"
                "Svid,Cn0DbHz,AzimuthDegrees,ElevationDegrees\n"
                "Status,1767225600000,1,1575420000,1,45,10,20\n",
                encoding="utf-8",
            )

            with patch.object(
                sys,
                "argv",
                ["parser.py", "--input", input_dir, "--output", output_dir],
            ):
                parser.main()

            self.assertFalse((Path(output_dir) / "gnss_signals.csv").exists())
            self.assertTrue(
                (Path(output_dir) / "Phase1" / "session" / "pass" / "log.csv").is_file()
            )


class SatelliteDropTests(unittest.TestCase):
    def test_event_reference_does_not_absorb_the_shadow_interval(self):
        timestamps = pd.date_range(
            "2026-11-05T00:00:00Z", periods=20, freq="2s"
        )
        cn0 = [50.0 if timestamp.second < 20 or timestamp.second >= 30 else 40.0
               for timestamp in timestamps]
        measurements = pd.DataFrame({
            "utc_time": timestamps,
            "constellation": "GPS",
            "satellite_id": "1",
            "frequency_band": "L1",
            "cn0_db_hz": cn0,
            "source_file": "Phase1/1/pass.csv",
        })
        baseline = pd.DataFrame({
            "satellite_signal": ["GPS-1-L1"],
            "detection_floor_db": [1.0],
        })
        events = pd.DataFrame({
            "pass_id": ["pass-1"],
            "start_utc": ["2026-11-05T00:00:20Z"],
            "end_utc": ["2026-11-05T00:00:30Z"],
        })

        drops = calculate_satellite_drops(
            measurements,
            baseline,
            event_intervals=events,
            baseline_lookback_seconds=10,
            minimum_baseline_windows=2,
        )
        event_drop = drops.loc[drops["window_start"].eq(timestamps[10])].iloc[0]
        self.assertEqual(event_drop["baseline_cn0_db_hz"], 50.0)
        self.assertEqual(event_drop["drop_depth_db"], 10.0)
        self.assertTrue(event_drop["is_hit"])

        after_event = drops.loc[drops["window_start"].eq(timestamps[17])].iloc[0]
        self.assertEqual(after_event["baseline_cn0_db_hz"], 50.0)

    def test_unknown_noise_floor_is_not_counted_as_a_miss(self):
        timestamps = pd.date_range(
            "2026-11-05T00:00:00Z", periods=8, freq="2s"
        )
        measurements = pd.DataFrame({
            "utc_time": timestamps,
            "constellation": "GPS",
            "satellite_id": "9",
            "frequency_band": "L1",
            "cn0_db_hz": 45.0,
        })
        drops = calculate_satellite_drops(
            measurements,
            pd.DataFrame(columns=["satellite_signal", "detection_floor_db"]),
            baseline_lookback_seconds=8,
            minimum_baseline_windows=2,
        )
        features = aggregate_window_features(drops)
        self.assertTrue(features["hit_satellite_count"].isna().all())
        self.assertFalse(features["data_sufficient"].any())

    def test_strict_three_sigma_rule_does_not_count_equal_threshold_as_hit(self):
        timestamps = pd.date_range(
            "2026-11-05T00:00:00Z", periods=4, freq="2s"
        )
        measurements = pd.DataFrame({
            "utc_time": timestamps,
            "constellation": "GPS",
            "satellite_id": "1",
            "frequency_band": "L1",
            "cn0_db_hz": [50.0, 50.0, 47.0, 47.0],
        })
        baseline = pd.DataFrame({
            "satellite_signal": ["GPS-1-L1"],
            "detection_floor_db": [1.0],
        })

        drops = calculate_satellite_drops(
            measurements,
            baseline,
            baseline_lookback_seconds=4,
            minimum_baseline_windows=2,
        )
        equal_threshold_drop = drops.loc[drops["window_start"].eq(timestamps[2])].iloc[0]
        self.assertEqual(equal_threshold_drop["drop_depth_db"], 3.0)
        self.assertFalse(equal_threshold_drop["is_hit"])


class WindowFeatureTests(unittest.TestCase):
    def test_a_satellite_with_multiple_bands_counts_and_sums_once(self):
        window = pd.Timestamp("2026-11-05T00:00:00Z")
        drops = pd.DataFrame({
            "window_start": [window, window, window],
            "constellation": ["GPS", "GPS", "GALILEO"],
            "satellite_id": ["1", "1", "1"],
            "frequency_band": ["L1", "L5", "E1"],
            "drop_depth_db": [3.0, 5.0, 2.0],
            "is_hit": [True, True, False],
        })
        features = aggregate_window_features(drops).iloc[0]
        self.assertEqual(features["hit_satellite_count"], 1)
        self.assertEqual(features["max_cn0_drop_db"], 5.0)
        self.assertEqual(features["sum_positive_drop_db"], 7.0)

    def test_rule_uses_all_three_features_and_preserves_insufficient_windows(self):
        features = pd.DataFrame({
            "hit_satellite_count": [2, 2, pd.NA],
            "max_cn0_drop_db": [5.0, 5.0, pd.NA],
            "sum_positive_drop_db": [7.0, 3.0, pd.NA],
            "data_sufficient": [True, True, False],
        })
        predictions = predict_presence(
            features,
            min_hit_satellites=2,
            min_largest_drop_db=4.0,
            min_sum_positive_drop_db=6.0,
        )
        self.assertEqual(predictions["prediction"].iloc[0], 1)
        self.assertEqual(predictions["prediction"].iloc[1], 0)
        self.assertTrue(pd.isna(predictions["prediction"].iloc[2]))

    def test_labels_follow_event_overlap_distance_and_recording_bounds(self):
        starts = pd.date_range(
            "2026-11-05T00:00:00Z", periods=5, freq="2s"
        )
        features = pd.DataFrame({
            "window_start": starts,
            "source_file": "Phase1/1/pass.csv",
        })
        events = pd.DataFrame({
            "source_file": ["Phase1/1/pass.csv"],
            "phase": ["Phase1"],
            "start_utc": ["2026-11-05T00:00:02Z"],
            "end_utc": ["2026-11-05T00:00:04Z"],
            "d_m": [2.0],
            "valid": [True],
            "pass_id": ["pass-1"],
            "flags": [""],
            "side": ["N"],
            "posture": ["upright"],
            "notes": ["clean"],
        })
        labeled = label_window_features(
            features,
            events,
            "Phase1/1/pass.csv",
            "Phase1",
            target_distance_m=2.0,
            recording_start=starts[0],
            recording_end=starts[-1] + pd.Timedelta(seconds=2),
        )
        self.assertEqual(labeled["label"].tolist(), [0, 1, 0, 0, 0])
        self.assertEqual(labeled.loc[1, "event_pass_ids"], "pass-1")


class Phase0DropDepthSummaryTests(unittest.TestCase):
    def test_summary_pairs_common_signals_and_uses_per_signal_medians(self):
        drops = pd.DataFrame({
            "condition": ["Calm", "Calm", "Windy", "Windy", "Calm", "Windy"],
            "satellite_signal": [
                "GPS-1-L1", "GPS-1-L1", "GPS-1-L1", "GPS-1-L1",
                "GPS-2-L1", "GPS-3-L1",
            ],
            "drop_depth_db": [1.0, 3.0, 4.0, 6.0, 2.0, 5.0],
        })

        summary = summarize_phase0_drop_depths(drops)

        self.assertEqual(summary["satellite_signal"].tolist(), ["GPS-1-L1"])
        self.assertEqual(summary.loc[0, "calm_median_drop_depth_db"], 2.0)
        self.assertEqual(summary.loc[0, "windy_median_drop_depth_db"], 5.0)
        self.assertEqual(summary.loc[0, "windy_minus_calm_db"], 3.0)
        self.assertEqual(summary.loc[0, "calm_evaluable_windows"], 2)
        self.assertEqual(summary.loc[0, "windy_evaluable_windows"], 2)


class Phase0HitMissSummaryTests(unittest.TestCase):
    def test_summary_excludes_unevaluable_windows_from_rates(self):
        drops = pd.DataFrame({
            "condition": ["Calm"] * 3 + ["Windy"] * 4,
            "is_hit": pd.Series(
                [True, False, pd.NA, True, True, False, pd.NA],
                dtype="boolean",
            ),
        })

        summary = summarize_phase0_hit_miss(drops).set_index("condition")

        self.assertEqual(summary.loc["Calm", "hit_count"], 1)
        self.assertEqual(summary.loc["Calm", "miss_count"], 1)
        self.assertEqual(summary.loc["Calm", "unevaluable_count"], 1)
        self.assertEqual(summary.loc["Calm", "evaluable_windows"], 2)
        self.assertEqual(summary.loc["Calm", "hit_rate_pct"], 50.0)
        self.assertEqual(summary.loc["Windy", "hit_count"], 2)
        self.assertEqual(summary.loc["Windy", "miss_count"], 1)
        self.assertEqual(summary.loc["Windy", "unevaluable_count"], 1)
        self.assertAlmostEqual(summary.loc["Windy", "hit_rate_pct"], 200 / 3)


class OperatingCurveTests(unittest.TestCase):
    def test_curve_uses_walking_phases_one_to_five_and_both_phase0_sessions(self):
        rows = []
        for session_id in ("Phase0_Calm", "Phase0_Windy"):
            source_file = f"Phase0/{session_id.split('_')[1]}/recording.csv"
            for index, (hit_count, largest_drop, drop_sum) in enumerate(
                ((0, 0.0, 0.0), (2, 5.0, 7.0))
            ):
                rows.append({
                    "phase": "Phase0",
                    "session_id": session_id,
                    "source_file": source_file,
                    "window_start": pd.Timestamp("2026-11-04T00:00:00Z")
                    + pd.Timedelta(seconds=2 * index),
                    "label": 0,
                    "label_reason": "phase0_clean_baseline",
                    "evaluation_eligible": True,
                    "data_sufficient": True,
                    "hit_satellite_count": hit_count,
                    "max_cn0_drop_db": largest_drop,
                    "sum_positive_drop_db": drop_sum,
                })

        for phase in range(1, 6):
            for index, (hit_count, largest_drop, drop_sum) in enumerate(
                ((1, 3.0, 4.0), (2, 5.0, 8.0))
            ):
                rows.append({
                    "phase": f"Phase{phase}",
                    "session_id": f"walking-{phase}",
                    "source_file": f"Phase{phase}/recording.csv",
                    "window_start": pd.Timestamp("2026-11-05T00:00:00Z")
                    + pd.Timedelta(seconds=2 * index),
                    "label": 1,
                    "label_reason": "person_within_target_distance",
                    "evaluation_eligible": True,
                    "data_sufficient": True,
                    "hit_satellite_count": hit_count,
                    "max_cn0_drop_db": largest_drop,
                    "sum_positive_drop_db": drop_sum,
                })

        curve = build_presence_false_alarm_curve(pd.DataFrame(rows))

        self.assertFalse(curve.empty)
        self.assertTrue(
            curve["walking_phases"].eq(
                "Phase1;Phase2;Phase3;Phase4;Phase5"
            ).all()
        )
        self.assertEqual(curve["walking_positive_windows"].unique().tolist(), [10])
        self.assertAlmostEqual(
            curve["phase0_valid_clean_hours"].iloc[0],
            8 / 3600,
        )
        self.assertIn("Phase0_Calm_false_alarm_episodes", curve.columns)
        self.assertIn("Phase0_Windy_false_alarm_episodes", curve.columns)

    def test_curve_uses_tuning_sessions_for_candidates_and_held_out_sessions_for_metrics(self):
        rows = [
            {
                "phase": "Phase1",
                "session_id": "tune-walking",
                "source_file": "Phase1/tuning.csv",
                "window_start": pd.Timestamp("2026-11-05T00:00:00Z"),
                "label": 1,
                "label_reason": "person_within_target_distance",
                "evaluation_eligible": True,
                "data_sufficient": True,
                "hit_satellite_count": 1,
                "max_cn0_drop_db": 3.0,
                "sum_positive_drop_db": 4.0,
                "split": "tune",
            },
            {
                "phase": "Phase1",
                "session_id": "tune-walking",
                "source_file": "Phase1/tuning.csv",
                "window_start": pd.Timestamp("2026-11-05T00:00:02Z"),
                "label": 1,
                "label_reason": "person_within_target_distance",
                "evaluation_eligible": True,
                "data_sufficient": True,
                "hit_satellite_count": 2,
                "max_cn0_drop_db": 8.0,
                "sum_positive_drop_db": 20.0,
                "split": "tune",
            },
            {
                "phase": "Phase0",
                "session_id": "Phase0_Calm",
                "source_file": "Phase0/Calm/recording.csv",
                "window_start": pd.Timestamp("2026-11-05T00:00:00Z"),
                "label": 0,
                "label_reason": "phase0_clean_baseline",
                "evaluation_eligible": True,
                "data_sufficient": True,
                "hit_satellite_count": 0,
                "max_cn0_drop_db": 0.0,
                "sum_positive_drop_db": 0.0,
                "split": "tune",
            },
        ]
        tuning = pd.DataFrame(rows)
        held_out = pd.DataFrame([
            {
                "phase": "Phase0",
                "session_id": "Phase0_Windy",
                "source_file": "Phase0/Windy/recording.csv",
                "window_start": pd.Timestamp("2026-11-06T00:00:00Z")
                + pd.Timedelta(seconds=2 * index),
                "label": 0,
                "label_reason": "phase0_clean_baseline",
                "evaluation_eligible": True,
                "data_sufficient": True,
                "hit_satellite_count": hit_count,
                "max_cn0_drop_db": largest_drop,
                "sum_positive_drop_db": drop_sum,
                "split": "test",
            }
            for index, (hit_count, largest_drop, drop_sum) in enumerate(
                ((0, 0.0, 0.0), (2, 8.0, 20.0))
            )
        ] + [
            {
                "phase": "Phase4",
                "session_id": "held-out-walking",
                "source_file": "Phase4/recording.csv",
                "window_start": pd.Timestamp("2026-11-06T00:01:00Z")
                + pd.Timedelta(seconds=2 * index),
                "label": 1,
                "label_reason": "person_within_target_distance",
                "evaluation_eligible": True,
                "data_sufficient": True,
                "hit_satellite_count": hit_count,
                "max_cn0_drop_db": largest_drop,
                "sum_positive_drop_db": drop_sum,
                "split": "test",
            }
            for index, (hit_count, largest_drop, drop_sum) in enumerate(
                ((1, 3.0, 4.0), (2, 8.0, 20.0))
            )
        ])

        curve = build_presence_false_alarm_curve(
            held_out,
            tuning_features=tuning,
        )

        self.assertEqual(curve["walking_phases"].unique().tolist(), ["Phase4"])
        self.assertEqual(curve["walking_positive_windows"].unique().tolist(), [2])
        self.assertEqual(curve["phase0_sessions"].unique().tolist(), ["Phase0_Windy"])
        self.assertAlmostEqual(
            curve["phase0_valid_clean_hours"].iloc[0],
            4 / 3600,
        )
        with self.assertRaisesRegex(ValueError, "overlap tuning sessions"):
            build_presence_false_alarm_curve(
                held_out,
                tuning_features=pd.concat([tuning, held_out], ignore_index=True),
            )

    def test_detection_by_distance_is_cumulative_and_excludes_insufficient_rows(self):
        predictions = pd.DataFrame({
            "event_d_m": [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 1.0],
            "label": [1, 1, 1, 1, 1, 1, 1],
            "prediction": [1, 0, 1, 0, 1, 0, 1],
            "data_sufficient": [True, True, True, True, True, True, False],
            "evaluation_eligible": [True, True, True, True, True, True, True],
        })

        metrics = summarize_detection_by_distance(predictions, target_distance_m=12.0)

        self.assertEqual(metrics["windows_at_distance_m"].tolist(), [1, 1, 1, 1, 1, 1])
        self.assertEqual(metrics["cumulative_presence_windows"].tolist(), [1, 2, 3, 4, 5, 6])
        self.assertEqual(metrics["cumulative_true_positives"].tolist(), [1, 1, 2, 2, 3, 3])
        self.assertEqual(
            metrics["detection_rate_at_distance_pct"].tolist(),
            [100.0, 0.0, 100.0, 0.0, 100.0, 0.0],
        )
        self.assertEqual(
            metrics["cumulative_detection_rate_pct"].tolist(),
            [100.0, 50.0, 200 / 3, 50.0, 60.0, 50.0],
        )

    def test_detector_output_cleanup_keeps_only_the_two_csvs(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            (output_dir / "window_features.csv").write_text("feature\n", encoding="utf-8")
            (output_dir / "detector_predictions.csv").write_text(
                "prediction\n", encoding="utf-8"
            )
            (output_dir / "threshold_sweep.csv").write_text(
                "threshold\n", encoding="utf-8"
            )
            (output_dir / "metrics.csv").write_text("metric\n", encoding="utf-8")
            nested = output_dir / "figures"
            nested.mkdir()
            (nested / "old_export.csv").write_text("old\n", encoding="utf-8")
            (nested / "detection.png").write_bytes(b"png")

            remove_unrequested_csvs(output_dir)

            csv_files = {path.relative_to(output_dir).as_posix()
                         for path in output_dir.rglob("*.csv")}
            self.assertEqual(
                csv_files,
                {
                    "window_features.csv",
                    "detector_predictions.csv",
                    "threshold_sweep.csv",
                },
            )
            self.assertTrue((nested / "detection.png").is_file())


if __name__ == "__main__":
    unittest.main()
