import argparse
import hashlib
import logging
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from detector import (
    BASELINE_LOOKBACK_SECONDS,
    MIN_BASELINE_WINDOWS,
    WINDOW_SECONDS,
    aggregate_window_features,
    calculate_satellite_drops,
    label_window_features,
    load_measurements,
    predict_presence,
)


ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_ROOT = ROOT_DIR / "3_code" / "results"
BASELINE_PER_SESSION = (
    RESULTS_ROOT / "Phase0" / "analysis" / "baseline_noise_per_session.csv"
)
LABELS_ROOT = ROOT_DIR / "2_labels"
OUTPUT_ROOT = RESULTS_ROOT / "analysis" / "detector"
SIGNAL_ID_COLUMNS = ["constellation", "satellite_id", "frequency_band"]
DISTANCE_CUTOFFS_M = (0.5, 1.0, 2.0, 4.0, 8.0, 12.0)
SESSION_SPLITS = {
    "Phase0_Calm": "tune",
    "20261105_phase1_distance": "tune",
    "20261105_phase2_direction": "tune",
    "20261112_phase3_bodysize": "tune",
    "Phase0_Windy": "test",
    "20261108_phase4_stop": "test",
    "20261108_phase5_height": "test",
}

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

OUTPUT_CSVS = {
    "baseline_statistics.csv",
    "baseline_calibration.csv",
    "window_features.csv",
    "detector_predictions.csv",
    "threshold_tuning.csv",
    "threshold_sweep.csv",
    "held_out_metrics.csv",
    "phase_metrics.csv",
    "distance_metrics.csv",
    "detection_by_distance.csv",
    "false_alarms_by_session.csv",
    "pass_signal_summary.csv",
    "session_splits.csv",
    "time_alignment_qa.csv",
    "evaluation_metadata.csv",
    "limitations.csv",
}


def current_git_commit() -> str:
    """Return this checkout's commit hash, or 'unavailable' outside a Git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT_DIR,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unavailable"
    return result.stdout.strip() or "unavailable"


def resolve_project_path(path: Path) -> Path:
    """Resolve relative CLI paths from the repository root."""
    if path.is_absolute():
        return path
    return (ROOT_DIR / path).resolve()


def load_baseline_statistics(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not path.is_file():
        raise FileNotFoundError(f"Phase 0 baseline table not found: {path}")
    baseline = pd.read_csv(path, encoding="utf-8-sig")
    required = {
        "condition",
        "session_id",
        "satellite_signal",
        "detection_floor_db",
        "n_1s_pairs",
    }
    missing = required.difference(baseline.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    baseline["detection_floor_db"] = pd.to_numeric(
        baseline["detection_floor_db"], errors="coerce"
    )
    baseline["n_1s_pairs"] = pd.to_numeric(
        baseline["n_1s_pairs"], errors="coerce"
    )
    baseline["baseline_valid"] = (
        baseline["detection_floor_db"].notna()
        & baseline["detection_floor_db"].ge(0)
        & baseline["n_1s_pairs"].ge(30)
    )
    baseline["hit_threshold_3x_db"] = 3.0 * baseline["detection_floor_db"]
    baseline["recording_session_id"] = baseline["condition"].map(
        {"Calm": "Phase0_Calm", "Windy": "Phase0_Windy"}
    )
    baseline["used_for_detection_calibration"] = (
        baseline["recording_session_id"].eq("Phase0_Calm")
        & baseline["baseline_valid"]
    )

    calibration = baseline.loc[baseline["used_for_detection_calibration"]].copy()
    if calibration.empty:
        raise ValueError(
            "No valid Calm Phase 0 noise estimates are available for detector calibration."
        )
    calibration = (
        calibration.groupby("satellite_signal", as_index=False)
        .agg(
            constellation=("constellation", "first"),
            satellite_id=("satellite_id", "first"),
            frequency_band=("frequency_band", "first"),
            detection_floor_db=("detection_floor_db", "median"),
            calibration_sessions=("recording_session_id", "nunique"),
            valid_1s_pairs=("n_1s_pairs", "sum"),
        )
    )
    calibration["hit_threshold_3x_db"] = 3.0 * calibration["detection_floor_db"]
    calibration["threshold_rule"] = "drop_db > 3 * Phase0 Calm noise_std_db"
    return baseline, calibration


def load_event_labels(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Versioned event labels not found: {path}")
    labels = pd.read_csv(path, encoding="utf-8-sig")
    required = {"source_file", "phase", "session_id", "start_utc", "end_utc"}
    missing = required.difference(labels.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    for column in ("start_utc", "end_utc", "log_start_utc", "log_end_utc"):
        if column in labels.columns:
            labels[column] = pd.to_datetime(
                labels[column], utc=True, errors="coerce", format="mixed"
            )
    if "valid" in labels.columns:
        labels["valid"] = (
            labels["valid"].astype("string").str.strip().str.lower()
            .isin({"true", "1", "yes"})
        )
    else:
        labels["valid"] = False
    for column in ("pass_id", "d_m", "side", "posture", "notes", "flags"):
        if column not in labels.columns:
            labels[column] = pd.NA
    labels["d_m"] = pd.to_numeric(labels["d_m"], errors="coerce")
    return labels


def phase0_session_id(source_file: str) -> str:
    path = Path(source_file)
    if len(path.parts) < 2:
        return "unassigned"
    condition = path.parts[1].strip().lower()
    if condition == "calm":
        return "Phase0_Calm"
    if condition == "windy":
        return "Phase0_Windy"
    return "unassigned"


def split_for_session(session_id: object) -> str:
    return SESSION_SPLITS.get(str(session_id), "unassigned")


def event_intervals_for_baseline(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame(columns=["start_utc", "end_utc", "pass_id"])
    valid_intervals = (
        events["start_utc"].notna()
        & events["end_utc"].notna()
        & events["end_utc"].gt(events["start_utc"])
    )
    return events.loc[
        valid_intervals, ["start_utc", "end_utc", "pass_id"]
    ].copy()


def build_alignment_qa(
    measurements: pd.DataFrame,
    events: pd.DataFrame,
    noise_floors: dict[str, float],
    source_file: str,
    session_id: str,
) -> list[dict]:
    if events.empty:
        return []
    data = measurements.copy()
    data["utc_time"] = pd.to_datetime(
        data["utc_time"], utc=True, errors="coerce", format="mixed"
    )
    data["satellite_signal"] = (
        data["constellation"].astype(str).str.strip().str.upper()
        + "-"
        + data["satellite_id"].astype(str).str.strip()
        + "-"
        + data["frequency_band"].astype(str).str.strip().str.upper()
    )
    intervals = event_intervals_for_baseline(events)
    records = []
    lookback = pd.Timedelta(seconds=BASELINE_LOOKBACK_SECONDS)

    for event in events.itertuples(index=False):
        start = pd.Timestamp(event.start_utc)
        end = pd.Timestamp(event.end_utc)
        if pd.isna(start) or pd.isna(end) or end <= start:
            records.append({
                "source_file": source_file,
                "session_id": session_id,
                "pass_id": event.pass_id,
                "phase": event.phase,
                "d_m": event.d_m,
                "start_utc": event.start_utc,
                "first_strict_3sigma_drop_utc": pd.NaT,
                "onset_lag_seconds": np.nan,
                "signals_with_baseline": 0,
                "signals_crossing_threshold": 0,
                "alignment_status": "event_interval_invalid",
            })
            continue

        pre_start = start - lookback
        pre = data.loc[data["utc_time"].between(pre_start, start, inclusive="left")].copy()
        for previous in intervals.itertuples(index=False):
            previous_start = pd.Timestamp(previous.start_utc)
            previous_end = pd.Timestamp(previous.end_utc)
            if previous_start >= start:
                continue
            overlaps = pre["utc_time"].ge(previous_start) & pre["utc_time"].lt(previous_end)
            pre = pre.loc[~overlaps]

        baseline = pre.groupby("satellite_signal").agg(
            median_cn0_db_hz=("cn0_db_hz", "median"),
            baseline_windows=("window_start", "nunique"),
        )
        baseline = baseline.loc[
            baseline["baseline_windows"].ge(MIN_BASELINE_WINDOWS)
        ]
        in_event = data.loc[data["utc_time"].between(start, end, inclusive="both")]
        first_drops = []
        for signal, samples in in_event.groupby("satellite_signal", sort=False):
            if signal not in baseline.index or signal not in noise_floors:
                continue
            threshold = noise_floors[signal] * 3.0
            crossed = samples.loc[
                baseline.at[signal, "median_cn0_db_hz"]
                - samples["cn0_db_hz"] > threshold,
                "utc_time",
            ]
            if not crossed.empty:
                first_drops.append(crossed.min())

        first_drop = min(first_drops) if first_drops else pd.NaT
        lag = (
            (first_drop - start).total_seconds()
            if pd.notna(first_drop)
            else np.nan
        )
        if pd.notna(lag):
            status = "within_1s" if lag <= 1.0 else "review_lag_over_1s"
        elif baseline.empty:
            status = "insufficient_clean_pre_event_baseline"
        else:
            status = "no_strict_3sigma_drop_during_event"
        records.append({
            "source_file": source_file,
            "session_id": session_id,
            "pass_id": event.pass_id,
            "phase": event.phase,
            "d_m": event.d_m,
            "start_utc": start,
            "end_utc": end,
            "first_strict_3sigma_drop_utc": first_drop,
            "onset_lag_seconds": lag,
            "signals_with_baseline": int(len(baseline)),
            "signals_crossing_threshold": int(len(first_drops)),
            "alignment_status": status,
        })
    return records


def read_recording_paths() -> list[Path]:
    paths = []
    for phase in range(6):
        paths.extend((RESULTS_ROOT / f"Phase{phase}").rglob("*.csv"))
    return sorted(
        path for path in paths
        if "analysis" not in path.parts
    )


def feature_rows_for_recording(
    path: Path,
    labels: pd.DataFrame,
    calibration: pd.DataFrame,
    noise_floors: dict[str, float],
    target_distance_m: float,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict], str]:
    source_file = path.relative_to(RESULTS_ROOT).as_posix()
    phase = source_file.split("/", maxsplit=1)[0]
    events = labels.loc[labels["source_file"].astype(str).eq(source_file)].copy()
    if phase == "Phase0":
        session_id = phase0_session_id(source_file)
    elif not events.empty:
        sessions = events["session_id"].dropna().astype(str).unique()
        if len(sessions) != 1:
            raise ValueError(
                f"Recording {source_file} maps to multiple session IDs: {sessions.tolist()}"
            )
        session_id = sessions[0]
    else:
        session_id = "unassigned"
    split = split_for_session(session_id)

    measurements = load_measurements(path)
    recording_start = measurements["utc_time"].min()
    recording_end = measurements["utc_time"].max()
    measurements["source_file"] = source_file
    measurements["session_id"] = session_id
    measurements["phase"] = phase

    alignment = build_alignment_qa(
        measurements, events, noise_floors, source_file, session_id
    )
    intervals = event_intervals_for_baseline(events)
    drops = calculate_satellite_drops(
        measurements,
        calibration,
        event_intervals=intervals,
    )
    full_windows = (
        measurements[["window_start"]]
        .drop_duplicates()
        .sort_values("window_start")
    )
    window_end = full_windows["window_start"] + pd.Timedelta(seconds=WINDOW_SECONDS)
    full_windows = full_windows.loc[
        full_windows["window_start"].ge(recording_start)
        & window_end.le(recording_end)
    ].copy()
    valid_starts = full_windows["window_start"]
    drops = drops.loc[drops["window_start"].isin(valid_starts)].copy()
    aggregated = aggregate_window_features(drops)
    features = full_windows.merge(
        aggregated,
        on="window_start",
        how="left",
        validate="one_to_one",
    )
    features["source_file"] = source_file
    features["session_id"] = session_id
    features["phase"] = phase
    features["split"] = split
    features["recording_start_utc"] = recording_start
    features["recording_end_utc"] = recording_end
    features["evaluable_satellite_count"] = (
        pd.to_numeric(features["evaluable_satellite_count"], errors="coerce")
        .fillna(0)
        .astype("int64")
    )
    features["data_sufficient"] = features["evaluable_satellite_count"].gt(0)
    features = label_window_features(
        features,
        labels,
        source_file,
        phase,
        target_distance_m=target_distance_m,
        recording_start=recording_start,
        recording_end=recording_end,
    )
    drops["source_file"] = source_file
    drops["session_id"] = session_id
    drops["phase"] = phase
    drops["split"] = split
    if "pass_id" in drops.columns and not events.empty:
        event_columns = [
            "source_file", "pass_id", "d_m", "side", "posture", "notes", "flags"
        ]
        event_metadata = events.reindex(columns=event_columns).drop_duplicates(
            ["source_file", "pass_id"]
        )
        drops = drops.merge(
            event_metadata,
            on=["source_file", "pass_id"],
            how="left",
            suffixes=("", "_event"),
            validate="many_to_one",
        )
    return features, drops, alignment, session_id


def safe_percent(numerator: int, denominator: int) -> float:
    return 100.0 * numerator / denominator if denominator else np.nan


def valid_metric_rows(data: pd.DataFrame) -> pd.DataFrame:
    required = {"label", "prediction", "data_sufficient", "evaluation_eligible"}
    if not required.issubset(data.columns):
        raise ValueError(f"Metrics input is missing: {sorted(required - set(data.columns))}")
    labels_numeric = pd.to_numeric(data["label"], errors="coerce")
    predictions_numeric = pd.to_numeric(data["prediction"], errors="coerce")
    mask = (
        labels_numeric.notna()
        & predictions_numeric.notna()
        & data["data_sufficient"].fillna(False).astype(bool)
        & data["evaluation_eligible"].fillna(False).astype(bool)
    )
    rows = data.loc[mask].copy()
    rows["label"] = labels_numeric.loc[mask].astype(int)
    rows["prediction"] = predictions_numeric.loc[mask].astype(int)
    return rows


def clean_windows(data: pd.DataFrame) -> pd.DataFrame:
    clean_reasons = {"phase0_clean_baseline", "clean_recorded_interval"}
    return data.loc[
        data["label"].eq(0)
        & data["label_reason"].isin(clean_reasons)
        & data["evaluation_eligible"].fillna(False).astype(bool)
        & data["data_sufficient"].fillna(False).astype(bool)
    ].copy()


def count_false_alarm_episodes(data: pd.DataFrame) -> int:
    clean = clean_windows(data)
    if clean.empty:
        return 0
    false_positives = clean.loc[pd.to_numeric(clean["prediction"], errors="coerce").eq(1)]
    episodes = 0
    for _, session_rows in false_positives.groupby(
        ["session_id", "source_file"], dropna=False, sort=False
    ):
        times = pd.to_datetime(session_rows["window_start"], utc=True).sort_values()
        previous = None
        for current in times:
            if previous is None or (current - previous).total_seconds() > WINDOW_SECONDS:
                episodes += 1
            previous = current
    return episodes


def calculate_metrics(data: pd.DataFrame) -> dict:
    rows = valid_metric_rows(data)
    true_positive = int(((rows["label"] == 1) & (rows["prediction"] == 1)).sum())
    true_negative = int(((rows["label"] == 0) & (rows["prediction"] == 0)).sum())
    false_positive = int(((rows["label"] == 0) & (rows["prediction"] == 1)).sum())
    false_negative = int(((rows["label"] == 1) & (rows["prediction"] == 0)).sum())
    detection_rate = safe_percent(
        true_positive, true_positive + false_negative
    )
    precision = safe_percent(true_positive, true_positive + false_positive)
    accuracy = safe_percent(
        true_positive + true_negative,
        true_positive + true_negative + false_positive + false_negative,
    )
    f1 = (
        2.0 * precision * detection_rate / (precision + detection_rate)
        if pd.notna(precision) and pd.notna(detection_rate)
        and precision + detection_rate
        else np.nan
    )
    clean = clean_windows(data)
    clean_hours = (
        clean[["session_id", "source_file", "window_start"]]
        .drop_duplicates()
        .shape[0] * WINDOW_SECONDS / 3600.0
    )
    phase0 = clean.loc[clean["phase"].eq("Phase0")]
    phase0_hours = (
        phase0[["session_id", "source_file", "window_start"]]
        .drop_duplicates()
        .shape[0] * WINDOW_SECONDS / 3600.0
    )
    false_alarm_episodes = count_false_alarm_episodes(data)
    phase0_false_alarm_episodes = count_false_alarm_episodes(phase0)
    return {
        "true_positives": true_positive,
        "true_negatives": true_negative,
        "false_positives": false_positive,
        "false_negatives": false_negative,
        "detection_rate_pct": detection_rate,
        "precision_pct": precision,
        "accuracy_pct": accuracy,
        "f1_pct": f1,
        "false_alarm_episodes": false_alarm_episodes,
        "valid_clean_hours": clean_hours,
        "false_alarms_per_hour": (
            false_alarm_episodes / clean_hours if clean_hours else np.nan
        ),
        "phase0_false_alarm_episodes": phase0_false_alarm_episodes,
        "phase0_clean_hours": phase0_hours,
        "phase0_false_alarms_per_hour": (
            phase0_false_alarm_episodes / phase0_hours if phase0_hours else np.nan
        ),
        "evaluated_windows": len(rows),
    }


def threshold_candidates(tuning: pd.DataFrame) -> tuple[list[int], list[float], list[float]]:
    sufficient = tuning.loc[tuning["data_sufficient"].fillna(False)]
    if sufficient.empty:
        raise ValueError("No sufficient feature windows are available for threshold tuning.")

    counts = pd.to_numeric(sufficient["hit_satellite_count"], errors="coerce").dropna()
    largest = pd.to_numeric(sufficient["max_cn0_drop_db"], errors="coerce").dropna()
    sums = pd.to_numeric(sufficient["sum_positive_drop_db"], errors="coerce").dropna()
    if counts.empty or largest.empty or sums.empty:
        raise ValueError("Tuning features do not contain usable detector measurements.")

    quantiles = [0.25, 0.5, 0.75, 0.9]
    count_values = sorted(
        {max(1, int(np.ceil(value))) for value in counts.quantile(quantiles)}
    )

    def positive_candidates(values: pd.Series) -> list[float]:
        positives = values[values.gt(0)]
        if positives.empty:
            return [0.0]
        candidates = {0.0}
        candidates.update(
            round(float(value), 3)
            for value in positives.quantile(quantiles)
        )
        return sorted(candidates)

    return count_values, positive_candidates(largest), positive_candidates(sums)


def tune_thresholds(tuning: pd.DataFrame) -> pd.DataFrame:
    count_values, largest_values, sum_values = threshold_candidates(tuning)
    rows = []
    for count_threshold in count_values:
        for largest_threshold in largest_values:
            for sum_threshold in sum_values:
                predictions = predict_presence(
                    tuning,
                    min_hit_satellites=count_threshold,
                    min_largest_drop_db=largest_threshold,
                    min_sum_positive_drop_db=sum_threshold,
                )
                metrics = calculate_metrics(predictions)
                rows.append({
                    "min_hit_satellites": count_threshold,
                    "min_largest_drop_db": largest_threshold,
                    "min_sum_positive_drop_db": sum_threshold,
                    **metrics,
                })
    comparison = pd.DataFrame(rows)
    comparison = comparison.sort_values(
        [
            "f1_pct",
            "false_alarms_per_hour",
            "detection_rate_pct",
            "min_hit_satellites",
            "min_largest_drop_db",
            "min_sum_positive_drop_db",
        ],
        ascending=[False, True, False, True, False, False],
        na_position="last",
        kind="stable",
    ).reset_index(drop=True)
    if comparison.empty or comparison["f1_pct"].isna().all():
        raise ValueError("Threshold tuning could not calculate F1 on labeled tuning windows.")
    return comparison


def build_presence_false_alarm_curve(
    features: pd.DataFrame,
    tuning_features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Evaluate threshold candidates on sessions excluded from threshold tuning."""
    candidate_data = features if tuning_features is None else tuning_features
    has_session_ids = (
        tuning_features is not None
        and "session_id" in features
        and "session_id" in tuning_features
    )
    if has_session_ids:
        evaluation_sessions = set(features["session_id"].dropna().astype(str))
        tuning_sessions = set(tuning_features["session_id"].dropna().astype(str))
        overlap = evaluation_sessions & tuning_sessions
        if overlap:
            raise ValueError(
                "Threshold-curve evaluation sessions overlap tuning sessions: "
                f"{sorted(overlap)}"
            )

    phase_names = {f"Phase{phase}" for phase in range(1, 6)}
    eligible = (
        features["evaluation_eligible"].fillna(False).astype(bool)
        & features["data_sufficient"].fillna(False).astype(bool)
        & features["label"].notna()
    )
    walking = features.loc[features["phase"].isin(phase_names) & eligible].copy()
    walking_positive = walking.loc[walking["label"].eq(1)].copy()
    if walking_positive.empty:
        raise ValueError(
            "No evaluable person-present windows were found in held-out walking "
            "Phases 1–5."
        )

    phase0 = features.loc[
        features["phase"].eq("Phase0")
        & features["label"].eq(0)
        & features["label_reason"].eq("phase0_clean_baseline")
        & eligible
    ].copy()
    if phase0.empty:
        raise ValueError("No evaluable held-out Phase 0 clean windows were found.")

    tuning_eligible = (
        candidate_data["evaluation_eligible"].fillna(False).astype(bool)
        & candidate_data["data_sufficient"].fillna(False).astype(bool)
        & candidate_data["label"].notna()
    )
    tuning_walking = candidate_data.loc[
        candidate_data["phase"].isin(phase_names) & tuning_eligible
    ].copy()
    count_values, largest_values, sum_values = threshold_candidates(tuning_walking)
    phase0_sessions = sorted(phase0["session_id"].astype(str).unique())
    records = []
    for count_threshold in count_values:
        for largest_threshold in largest_values:
            for sum_threshold in sum_values:
                thresholds = {
                    "min_hit_satellites": count_threshold,
                    "min_largest_drop_db": largest_threshold,
                    "min_sum_positive_drop_db": sum_threshold,
                }
                predictions = predict_presence(features, **thresholds)
                walking_predictions = predictions.loc[walking_positive.index]
                valid_walking = valid_metric_rows(walking_predictions)
                detection_rate = safe_percent(
                    int(valid_walking["prediction"].eq(1).sum()),
                    len(valid_walking),
                )

                phase0_predictions = predictions.loc[phase0.index]
                phase0_hours = (
                    phase0_predictions[
                        ["session_id", "source_file", "window_start"]
                    ]
                    .drop_duplicates()
                    .shape[0]
                    * WINDOW_SECONDS
                    / 3600.0
                )
                phase0_episodes = count_false_alarm_episodes(phase0_predictions)
                record = {
                    **thresholds,
                    "walking_phases": ";".join(
                        sorted(walking_positive["phase"].astype(str).unique())
                    ),
                    "walking_positive_windows": len(valid_walking),
                    "true_positives": int(
                        valid_walking["prediction"].eq(1).sum()
                    ),
                    "false_negatives": int(
                        valid_walking["prediction"].eq(0).sum()
                    ),
                    "detection_rate_pct": detection_rate,
                    "phase0_sessions": ";".join(phase0_sessions),
                    "phase0_false_alarm_episodes": phase0_episodes,
                    "phase0_valid_clean_hours": phase0_hours,
                    "false_alarms_per_hour": (
                        phase0_episodes / phase0_hours if phase0_hours else np.nan
                    ),
                }
                for session_id in phase0_sessions:
                    session = phase0_predictions.loc[
                        phase0_predictions["session_id"].astype(str).eq(session_id)
                    ]
                    hours = (
                        session[["session_id", "source_file", "window_start"]]
                        .drop_duplicates()
                        .shape[0]
                        * WINDOW_SECONDS
                        / 3600.0
                    )
                    record[f"{session_id}_false_alarm_episodes"] = (
                        count_false_alarm_episodes(session)
                    )
                    record[f"{session_id}_valid_clean_hours"] = hours
                combined = pd.concat(
                    [walking_predictions, phase0_predictions],
                    ignore_index=True,
                )
                record["f1_pct"] = calculate_metrics(combined)["f1_pct"]
                records.append(record)

    return pd.DataFrame(records).sort_values(
        [
            "false_alarms_per_hour",
            "detection_rate_pct",
            "min_hit_satellites",
            "min_largest_drop_db",
            "min_sum_positive_drop_db",
        ],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)


def summarize_groups(data: pd.DataFrame, group_column: str) -> pd.DataFrame:
    records = []
    for value, group in data.groupby(group_column, dropna=False, sort=True):
        metrics = calculate_metrics(group)
        records.append({group_column: value, **metrics})
    return pd.DataFrame(records)


def summarize_detection_by_distance(
    test_predictions: pd.DataFrame,
    target_distance_m: float,
    distances_m: tuple[float, ...] = DISTANCE_CUTOFFS_M,
) -> pd.DataFrame:
    """Measure held-out detection rate for valid event windows within each distance."""
    required = {
        "event_d_m",
        "label",
        "prediction",
        "data_sufficient",
        "evaluation_eligible",
    }
    missing = required - set(test_predictions.columns)
    if missing:
        raise ValueError(
            f"Distance evaluation input is missing: {sorted(missing)}"
        )

    events = test_predictions.copy()
    events["event_d_m"] = pd.to_numeric(events["event_d_m"], errors="coerce")
    usable = (
        events["event_d_m"].notna()
        & events["label"].eq(1)
        & events["prediction"].notna()
        & events["data_sufficient"].fillna(False).astype(bool)
        & events["evaluation_eligible"].fillna(False).astype(bool)
    )
    events = events.loc[usable]

    records = []
    for distance in distances_m:
        effective_distance = min(float(distance), target_distance_m)
        within_distance = events.loc[events["event_d_m"].le(effective_distance)]
        true_positives = int(within_distance["prediction"].eq(1).sum())
        total = len(within_distance)
        exact_distance = events.loc[
            np.isclose(events["event_d_m"], distance, atol=1e-6)
        ]
        exact_true_positives = int(exact_distance["prediction"].eq(1).sum())
        exact_total = len(exact_distance)
        records.append({
            "distance_threshold_m": distance,
            "effective_distance_m": effective_distance,
            "windows_at_distance_m": exact_total,
            "true_positives_at_distance": exact_true_positives,
            "false_negatives_at_distance": exact_total - exact_true_positives,
            "detection_rate_at_distance_pct": safe_percent(
                exact_true_positives, exact_total
            ),
            "cumulative_presence_windows": total,
            "cumulative_true_positives": true_positives,
            "cumulative_false_negatives": total - true_positives,
            "cumulative_detection_rate_pct": safe_percent(true_positives, total),
        })
    return pd.DataFrame(records)


def make_pass_signal_summary(
    drops: pd.DataFrame, labels: pd.DataFrame
) -> pd.DataFrame:
    event_drops = drops.loc[drops["pass_id"].notna()].copy()
    if event_drops.empty:
        return pd.DataFrame()
    event_drops["is_hit"] = event_drops["is_hit"].astype("boolean")
    keys = [
        "source_file", "session_id", "phase", "pass_id", *SIGNAL_ID_COLUMNS
    ]
    aggregations = {
        "drop_depth_db": ("drop_depth_db", "max"),
        "is_hit": (
            "is_hit",
            lambda values: (
                bool(values.dropna().any()) if values.notna().any() else pd.NA
            ),
        ),
    }
    for column in ("azimuth_degrees", "elevation_degrees"):
        if column in event_drops.columns:
            aggregations[column] = (column, "median")
    pass_signals = (
        event_drops.groupby(keys, dropna=False, sort=True)
        .agg(**aggregations)
        .reset_index()
    )
    event_columns = [
        "source_file", "pass_id", "d_m", "side", "posture", "notes", "flags"
    ]
    pass_signals = pass_signals.merge(
        labels.reindex(columns=event_columns).drop_duplicates(
            ["source_file", "pass_id"]
        ),
        on=["source_file", "pass_id"],
        how="left",
        validate="many_to_one",
    )
    pass_signals["hit_status"] = pass_signals["is_hit"].map(
        {True: "Hit", False: "Miss"}
    ).fillna("Not evaluable")
    return pass_signals


def save_csv(data: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False, date_format="%Y-%m-%dT%H:%M:%S.%fZ")


def remove_unrequested_csvs(output_dir: Path) -> None:
    for path in output_dir.rglob("*.csv"):
        if path.parent == output_dir and path.name in OUTPUT_CSVS:
            continue
        if path.is_file():
            path.unlink()


def plot_threshold_tradeoff(comparison: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    valid = comparison.dropna(
        subset=["detection_rate_pct", "false_alarms_per_hour", "f1_pct"]
    )
    walking_phases = sorted({
        phase
        for value in comparison.get("walking_phases", pd.Series(dtype="string")).dropna()
        for phase in str(value).split(";")
        if phase
    })
    phase0_sessions = sorted({
        session
        for value in comparison.get("phase0_sessions", pd.Series(dtype="string")).dropna()
        for session in str(value).split(";")
        if session
    })
    if not valid.empty:
        points = ax.scatter(
            valid["false_alarms_per_hour"],
            valid["detection_rate_pct"],
            c=valid["f1_pct"],
            cmap="viridis",
            alpha=0.8,
            edgecolors="black",
            linewidths=0.3,
        )
        fig.colorbar(
            points,
            ax=ax,
            label="F1 (%)",
        )
    else:
        ax.text(0.5, 0.5, "No evaluable curve points", ha="center", va="center")
    ax.set(
        xlabel="False-alarm episodes per hour",
        ylabel="Detection rate (%)",
        title=(
            "Held-Out Detection Rate vs. False Alarms per Hour (detector_pipeline.py)\n"
            f"Walking: {'; '.join(walking_phases)} | "
            f"Phase 0: {'; '.join(phase0_sessions)}"
        ),
    )
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def plot_confusion_matrix(metrics: dict, out: Path) -> None:
    matrix = np.array([
        [metrics["true_negatives"], metrics["false_positives"]],
        [metrics["false_negatives"], metrics["true_positives"]],
    ])
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, label="2-second windows")
    ax.set_xticks([0, 1], labels=["No presence", "Presence"])
    ax.set_yticks([0, 1], labels=["No presence", "Presence"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Held-out Test Confusion Matrix")
    for row in range(2):
        for column in range(2):
            ax.text(column, row, str(matrix[row, column]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_phase_scores(metrics: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    if not metrics.empty:
        values = metrics.set_index("phase")[
            ["precision_pct", "detection_rate_pct", "f1_pct"]
        ]
        values.plot(kind="bar", ax=ax, color=["#4472C4", "#ED7D31", "#70AD47"])
        ax.set_ylabel("Score (%)")
        ax.legend(["Precision", "Recall / detection rate", "F1"], loc="best")
    else:
        ax.text(0.5, 0.5, "No held-out phase metrics", ha="center", va="center")
        ax.set_ylabel("Score (%)")
    ax.set_xlabel("Held-out experimental phase")
    ax.set_title("Precision, Recall, and F1 by Experimental Phase")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_false_alarms_by_session(data: pd.DataFrame, out: Path) -> None:
    clean = clean_windows(data)
    records = []
    for session, group in clean.groupby("session_id", dropna=False, sort=True):
        hours = group[["session_id", "source_file", "window_start"]].drop_duplicates().shape[0]
        hours *= WINDOW_SECONDS / 3600.0
        episodes = count_false_alarm_episodes(group)
        records.append({
            "session_id": session,
            "false_alarm_episodes": episodes,
            "valid_clean_hours": hours,
            "false_alarms_per_hour": episodes / hours if hours else np.nan,
        })
    summary = pd.DataFrame(records)
    fig, ax = plt.subplots(figsize=(9, 5))
    if not summary.empty:
        ax.bar(summary["session_id"].astype(str), summary["false_alarms_per_hour"])
        ax.tick_params(axis="x", rotation=30)
    else:
        ax.text(0.5, 0.5, "No valid clean sessions", ha="center", va="center")
    ax.set(
        xlabel="Clean recording session",
        ylabel="False alarms per hour",
        title="False Alarms per Hour by Clean Recording Session",
    )
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_detection_by_distance(metrics: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    if not metrics.empty:
        for phase, group in metrics.groupby("phase", sort=True):
            group = group.sort_values("distance_m")
            ax.plot(
                group["distance_m"],
                group["detection_rate_pct"],
                marker="o",
                label=phase,
            )
        ax.legend(title="Held-out phase")
    else:
        ax.text(0.5, 0.5, "No held-out distance data", ha="center", va="center")
    ax.set(
        xlabel="Recorded closest distance (m)",
        ylabel="Detection rate / recall (%)",
        title="Held-out Detection Rate vs. Distance",
    )
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_drop_by_distance(pass_signals: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    data = pass_signals.dropna(subset=["d_m", "drop_depth_db"])
    distances = sorted(data["d_m"].unique()) if not data.empty else []
    phases = sorted(data["phase"].dropna().astype(str).unique()) if not data.empty else []
    if distances and phases:
        distance_positions = {distance: index for index, distance in enumerate(distances)}
        colors = plt.get_cmap("tab10")
        for phase_index, phase in enumerate(phases):
            phase_data = data.loc[data["phase"].astype(str).eq(phase)]
            jitter = np.random.default_rng(phase_index).uniform(
                -0.12, 0.12, size=len(phase_data)
            )
            positions = np.array(
                [distance_positions[distance] for distance in phase_data["d_m"]]
            ) + jitter
            ax.scatter(
                positions,
                phase_data["drop_depth_db"],
                color=colors(phase_index % 10),
                alpha=0.35,
                s=12,
                label=phase,
            )
        ax.set_xticks(
            range(len(distances)),
            labels=[f"{distance:g}" for distance in distances],
        )
        ax.legend(title="Phase", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No event drop-depth data", ha="center", va="center")
    ax.set(
        xlabel="Recorded closest distance (m)",
        ylabel="Positive C/N0 drop depth (dB)",
        title="Satellite C/N0 Drop Depth vs. Distance",
    )
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_hit_elevation(pass_signals: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    data = pass_signals.dropna(subset=["d_m", "elevation_degrees"])
    styles = {"Hit": ("tab:red", "o"), "Miss": ("tab:blue", "x")}
    for (phase, status), group in data.groupby(
        ["phase", "hit_status"], dropna=False, sort=True
    ):
        color, marker = styles.get(status, ("gray", "."))
        ax.scatter(
            group["d_m"],
            group["elevation_degrees"],
            c=color,
            marker=marker,
            alpha=0.4,
            s=18,
            label=f"{phase}: {status}",
        )
    if not data.empty:
        ax.legend(fontsize=7, ncol=2)
    else:
        ax.text(0.5, 0.5, "No measured event geometry", ha="center", va="center")
    ax.set(
        xlabel="Recorded closest distance (m)",
        ylabel="Satellite elevation (degrees)",
        title="Strict 3σ Satellite Hit/Miss by Distance and Elevation",
    )
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_physics_comparison(
    pass_signals: pd.DataFrame, walker_height_m: float, out: Path
) -> None:
    data = pass_signals.dropna(subset=["d_m", "elevation_degrees"]).copy()
    data = data.loc[data["elevation_degrees"].gt(0) & data["elevation_degrees"].lt(90)]
    data["theoretical_distance_m"] = walker_height_m / np.tan(
        np.deg2rad(data["elevation_degrees"])
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    if not data.empty:
        points = ax.scatter(
            data["elevation_degrees"],
            data["theoretical_distance_m"],
            c=data["d_m"],
            cmap="plasma",
            alpha=0.45,
            s=18,
        )
        fig.colorbar(points, ax=ax, label="Recorded closest distance (m)")
    else:
        ax.text(0.5, 0.5, "No measured elevation data", ha="center", va="center")
    ax.set(
        xlabel="Satellite elevation, θ (degrees)",
        ylabel="Theoretical shadow distance, d = h / tan(θ) (m)",
        title=f"Measured Satellite Geometry and Shadow Relation (h={walker_height_m:g} m)",
    )
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def build_session_split_table(features: pd.DataFrame) -> pd.DataFrame:
    sessions = features[["session_id", "phase", "split"]].drop_duplicates()
    assignments = sessions.groupby("session_id", dropna=False)["split"].nunique()
    if assignments.gt(1).any():
        raise ValueError("A recording session appears in more than one evaluation split.")
    return (
        sessions.groupby(["session_id", "split"], dropna=False, as_index=False)
        .agg(phases=("phase", lambda values: ";".join(sorted(set(values)))))
        .sort_values(["split", "session_id"])
        .reset_index(drop=True)
    )


def run_pipeline(
    labels_path: Path,
    baseline_path: Path,
    output_dir: Path,
    target_distance_m: float,
    walker_height_m: float,
) -> None:
    baseline_stats, calibration = load_baseline_statistics(baseline_path)
    labels = load_event_labels(labels_path)
    noise_floors = dict(zip(calibration["satellite_signal"], calibration["detection_floor_db"]))
    feature_frames = []
    drop_frames = []
    alignment_rows = []
    seen_sources = set()

    for path in read_recording_paths():
        source_file = path.relative_to(RESULTS_ROOT).as_posix()
        seen_sources.add(source_file)
        logging.info("Processing %s", source_file)
        features, drops, alignment, _ = feature_rows_for_recording(
            path, labels, calibration, noise_floors, target_distance_m
        )
        feature_frames.append(features)
        drop_frames.append(drops)
        alignment_rows.extend(alignment)

    if not feature_frames:
        raise ValueError(f"No parsed GNSS CSVs found under {RESULTS_ROOT}.")
    features = pd.concat(feature_frames, ignore_index=True)
    drops = pd.concat(drop_frames, ignore_index=True)
    unprocessed_events = labels.loc[
        labels["source_file"].notna()
        & ~labels["source_file"].astype(str).isin(seen_sources)
    ].copy()
    if not unprocessed_events.empty:
        logging.warning(
            "%d event rows reference parsed files that were not found; retained in labels.",
            len(unprocessed_events),
        )

    session_splits = build_session_split_table(features)
    features["prediction"] = pd.Series(pd.NA, index=features.index, dtype="Int64")
    tuning = features.loc[features["split"].eq("tune")].copy()
    testing = features.loc[features["split"].eq("test")].copy()
    if tuning.empty or testing.empty:
        raise ValueError(
            "Session split is incomplete: require both assigned tuning and test recordings."
        )
    comparison = tune_thresholds(tuning)
    selected = comparison.iloc[0]
    selected_thresholds = {
        "min_hit_satellites": int(selected["min_hit_satellites"]),
        "min_largest_drop_db": float(selected["min_largest_drop_db"]),
        "min_sum_positive_drop_db": float(selected["min_sum_positive_drop_db"]),
    }
    predictions = predict_presence(features, **selected_thresholds)
    curve_results = build_presence_false_alarm_curve(
        testing,
        tuning_features=tuning,
    )
    test_metrics = calculate_metrics(
        predictions.loc[predictions["split"].eq("test")]
    )
    test = predictions.loc[predictions["split"].eq("test")].copy()
    test_eligible = valid_metric_rows(test)
    phase_metrics = summarize_groups(test_eligible, "phase")
    event_test = test.loc[
        test["event_d_m"].notna()
        & test["evaluation_eligible"].fillna(False)
        & test["data_sufficient"].fillna(False)
    ].copy()
    if not event_test.empty:
        event_test["d_m"] = pd.to_numeric(event_test["event_d_m"], errors="coerce")
    distance_metric_rows = []
    for (phase, distance), group in event_test.groupby(
        ["phase", "d_m"], dropna=True, sort=True
    ):
        distance_metric_rows.append({
            "phase": phase,
            "distance_m": distance,
            **calculate_metrics(group),
        })
    distance_metrics = pd.DataFrame(distance_metric_rows)
    detection_by_distance = summarize_detection_by_distance(
        test,
        target_distance_m=target_distance_m,
    )

    comparison["selected"] = False
    comparison.loc[0, "selected"] = True
    comparison["threshold_selection_split"] = "tune"
    predictions["selected_min_hit_satellites"] = selected_thresholds["min_hit_satellites"]
    predictions["selected_min_largest_drop_db"] = selected_thresholds[
        "min_largest_drop_db"
    ]
    predictions["selected_min_sum_positive_drop_db"] = selected_thresholds[
        "min_sum_positive_drop_db"
    ]

    pass_signals = make_pass_signal_summary(drops, labels)
    alignment = pd.DataFrame(alignment_rows)
    clean = clean_windows(predictions)
    clean_session_rows = []
    for (session_id, split), group in clean.groupby(
        ["session_id", "split"], dropna=False, sort=True
    ):
        hours = (
            group[["session_id", "source_file", "window_start"]]
            .drop_duplicates()
            .shape[0] * WINDOW_SECONDS / 3600.0
        )
        episodes = count_false_alarm_episodes(group)
        clean_session_rows.append({
            "session_id": session_id,
            "split": split,
            "false_alarm_episodes": episodes,
            "valid_clean_hours": hours,
            "false_alarms_per_hour": episodes / hours if hours else np.nan,
        })
    false_alarm_by_session = pd.DataFrame(clean_session_rows)
    held_out_metric_rows = [
        {
            "group_type": "overall",
            "group": "held_out_test_sessions",
            **test_metrics,
        }
    ]
    held_out_metric_rows.extend(
        {
            "group_type": "phase",
            "group": str(row["phase"]),
            **{key: value for key, value in row.items() if key != "phase"},
        }
        for row in phase_metrics.to_dict("records")
    )
    held_out_metrics = pd.DataFrame(held_out_metric_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    label_columns = [
        "source_file",
        "session_id",
        "phase",
        "split",
        "window_start",
        "recording_start_utc",
        "recording_end_utc",
        "label",
        "label_known",
        "label_reason",
        "event_pass_ids",
        "event_d_m",
        "event_side",
        "event_posture",
        "event_notes",
        "event_flags",
        "evaluation_eligible",
    ]
    feature_label_columns = {
        "label",
        "label_known",
        "label_reason",
        "event_pass_ids",
        "event_d_m",
        "event_side",
        "event_posture",
        "event_notes",
        "event_flags",
        "evaluation_eligible",
    }
    feature_export = features.drop(
        columns=[column for column in feature_label_columns if column in features.columns]
    )
    save_csv(feature_export, output_dir / "window_features.csv")
    save_csv(predictions, output_dir / "detector_predictions.csv")
    save_csv(baseline_stats, output_dir / "baseline_statistics.csv")
    save_csv(calibration, output_dir / "baseline_calibration.csv")
    save_csv(comparison, output_dir / "threshold_tuning.csv")
    save_csv(curve_results, output_dir / "threshold_sweep.csv")
    save_csv(held_out_metrics, output_dir / "held_out_metrics.csv")
    save_csv(phase_metrics, output_dir / "phase_metrics.csv")
    save_csv(distance_metrics, output_dir / "distance_metrics.csv")
    save_csv(detection_by_distance, output_dir / "detection_by_distance.csv")
    save_csv(false_alarm_by_session, output_dir / "false_alarms_by_session.csv")
    save_csv(session_splits, output_dir / "session_splits.csv")
    save_csv(alignment, output_dir / "time_alignment_qa.csv")
    save_csv(pass_signals, output_dir / "pass_signal_summary.csv")

    obsolete_figures = (
        "test_confusion_matrix.png",
        "precision_recall_f1_by_phase.png",
        "false_alarms_per_hour_by_clean_session.png",
        "test_detection_rate_vs_distance.png",
        "cn0_drop_depth_vs_distance.png",
        "satellite_hit_miss_vs_distance_elevation.png",
        "theoretical_shadow_distance_vs_elevation.png",
    )
    for filename in obsolete_figures:
        obsolete_path = figures_dir / filename
        if obsolete_path.is_file():
            obsolete_path.unlink()
    plot_threshold_tradeoff(
        curve_results,
        figures_dir / "detection_rate_vs_false_alarms_per_hour.png",
    )

    positive_test_sessions = test.loc[
        test["label"].eq(1) & test["evaluation_eligible"].fillna(False),
        "session_id",
    ].nunique()
    recorded_distances = sorted(
        pd.to_numeric(event_test["d_m"], errors="coerce").dropna().unique().tolist()
    )
    limitations = pd.DataFrame([
        {
            "finding": "independent_positive_test_sessions",
            "value": positive_test_sessions,
            "interpretation": (
                "Only two held-out positive session groups are available; "
                "generalization claims are limited."
                if positive_test_sessions <= 2
                else "More than two held-out positive session groups are available."
            ),
        },
        {
            "finding": "held_out_test_distances_m",
            "value": ";".join(f"{distance:g}" for distance in recorded_distances),
            "interpretation": (
                "Distances absent here have no independent held-out test data."
            ),
        },
        {
            "finding": "baseline_noise_calibration",
            "value": "Phase0_Calm only",
            "interpretation": (
                "The held-out Phase0_Windy session is excluded from noise calibration "
                "and is used for clean-condition false-alarm evaluation."
            ),
        },
        {
            "finding": "phase0_metadata",
            "value": "windy session metadata file missing; calm metadata timing inconsistent",
            "interpretation": (
                "Phase 0 recording identity and condition are taken from the parsed "
                "Phase0/Calm and Phase0/Windy paths; source metadata discrepancies "
                "remain visible and are not used to shift timestamps."
            ),
        },
        {
            "finding": "time_alignment",
            "value": int(alignment["alignment_status"].eq("review_lag_over_1s").sum())
            if not alignment.empty else 0,
            "interpretation": (
                "Passes with first strict 3-sigma drops more than one second after "
                "logged start are flagged in time_alignment_qa.csv, not silently shifted."
            ),
        },
        {
            "finding": "unassigned_recording_sessions",
            "value": int(session_splits["split"].eq("unassigned").sum()),
            "interpretation": (
                "Recordings without a documented split are retained but excluded "
                "from tuning and final test metrics."
            ),
        },
    ])
    save_csv(limitations, output_dir / "limitations.csv")

    metadata = pd.DataFrame([{
        "git_commit": current_git_commit(),
        "detector_script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "label_version": labels_path.parent.name,
        "label_file": labels_path.name,
        "baseline_file": baseline_path.name,
        "output_version": output_dir.name,
        "window_seconds": WINDOW_SECONDS,
        "target_distance_m": target_distance_m,
        "distance_cutoffs_m": ";".join(
            f"{distance:g}" for distance in DISTANCE_CUTOFFS_M
        ),
        "baseline_calibration": "Phase0_Calm only",
        "session_split_strategy": "preassigned whole sessions; tune/test",
        "tuning_sessions": ";".join(
            sorted(tuning["session_id"].dropna().astype(str).unique())
        ),
        "held_out_test_sessions": ";".join(
            sorted(testing["session_id"].dropna().astype(str).unique())
        ),
        "excluded_event_flag_markers": "disturbed;failed",
        "selected_min_hit_satellites": selected_thresholds["min_hit_satellites"],
        "selected_min_largest_drop_db": selected_thresholds["min_largest_drop_db"],
        "selected_min_sum_positive_drop_db": selected_thresholds[
            "min_sum_positive_drop_db"
        ],
    }])
    save_csv(metadata, output_dir / "evaluation_metadata.csv")
    remove_unrequested_csvs(output_dir)

    print(f"Git commit: {metadata.loc[0, 'git_commit']}")
    print("Selected rule thresholds (chosen on tuning sessions only):")
    print(
        f"  hit satellites >= {selected_thresholds['min_hit_satellites']}; "
        f"largest drop >= {selected_thresholds['min_largest_drop_db']:.3f} dB; "
        f"sum positive drops >= "
        f"{selected_thresholds['min_sum_positive_drop_db']:.3f} dB"
    )
    print("Held-out test metrics:")
    print(pd.Series(test_metrics).to_string())
    print(
        f"Time alignment review flags: {int(alignment['alignment_status'].eq('review_lag_over_1s').sum())} "
        f"of {len(alignment)} passes"
    )
    try:
        display_output_dir = output_dir.relative_to(ROOT_DIR)
    except ValueError:
        display_output_dir = output_dir
    print(f"Versioned detector outputs: {display_output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build and evaluate the session-aware GNSS presence detector."
    )
    parser.add_argument("--label-version", default="v2")
    parser.add_argument("--output-version", default="v2")
    parser.add_argument(
        "--target-distance-m",
        type=float,
        default=12.0,
        help="Maximum event distance labeled as presence (meters)",
    )
    parser.add_argument(
        "--walker-height-m",
        type=float,
        default=1.52,
        help="Measured walker height used for d = h / tan(theta) comparison",
    )
    parser.add_argument("--baseline", type=Path, default=BASELINE_PER_SESSION)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.target_distance_m < 0:
        raise ValueError("--target-distance-m must be non-negative.")
    if args.walker_height_m <= 0:
        raise ValueError("--walker-height-m must be positive.")
    labels_path = resolve_project_path(
        args.labels or LABELS_ROOT / args.label_version / "labels.csv"
    )
    baseline_path = resolve_project_path(args.baseline)
    output_dir = resolve_project_path(
        args.output or OUTPUT_ROOT / args.output_version
    )
    run_pipeline(
        labels_path=labels_path,
        baseline_path=baseline_path,
        output_dir=output_dir,
        target_distance_m=args.target_distance_m,
        walker_height_m=args.walker_height_m,
    )


if __name__ == "__main__":
    main()
