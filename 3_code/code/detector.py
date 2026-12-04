"""Evaluate a grouped-CV detector: valid pass overlaps are positive, Phase 0 is negative."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]
PARSED_ROOT = ROOT_DIR / "3_code" / "results"
FEATURE_COLUMNS = [
    "satellites_dropped_1db",
    "largest_drop_db",
    "sum_drop_db",
    "satellites_missing",
]
REQUIRED_LOG_COLUMNS = {
    "utc_time",
    "constellation",
    "satellite_id",
    "frequency_band",
    "cn0_db_hz",
}


def load_events(path: Path) -> pd.DataFrame:
    events = pd.read_csv(path, encoding="utf-8-sig")
    required = {"pass_id", "source_file", "start_utc", "end_utc", "d_m", "phase", "valid"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    is_valid = events["valid"].astype(str).str.strip().str.lower().isin(
        {"true", "1", "yes"}
    )
    events = events[is_valid].copy()
    events["start_utc"] = pd.to_datetime(events["start_utc"], utc=True, errors="coerce")
    events["end_utc"] = pd.to_datetime(events["end_utc"], utc=True, errors="coerce")
    events["d_m"] = pd.to_numeric(events["d_m"], errors="coerce")
    events = events.dropna(subset=["source_file", "start_utc", "end_utc", "d_m"])
    return events


def get_session_id(phase: str, folder_parts: tuple[str, ...], first_time: pd.Timestamp) -> str:
    if phase == "Phase0":
        if len(folder_parts) < 2:
            raise ValueError(f"Cannot identify Phase 0 baseline session from {folder_parts}")
        return f"Phase0/{folder_parts[1]}"
    return f"{phase}/{first_time.strftime('%Y-%m-%d')}"


def aggregate_satellites(values: pd.DataFrame, signal_to_satellite: dict) -> pd.DataFrame:
    satellite_columns: dict[str, list[str]] = {}
    for signal in values.columns:
        satellite_columns.setdefault(signal_to_satellite[signal], []).append(signal)

    return pd.DataFrame(
        {
            satellite: values[signals].max(axis=1)
            for satellite, signals in satellite_columns.items()
        },
        index=values.index,
    )


def build_file_windows(
    path: Path,
    events: pd.DataFrame,
    window_seconds: int,
) -> pd.DataFrame:
    relative_path = path.relative_to(PARSED_ROOT).as_posix()
    log = pd.read_csv(path, usecols=lambda col: col in REQUIRED_LOG_COLUMNS)
    missing = REQUIRED_LOG_COLUMNS - set(log.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    log["dt"] = pd.to_datetime(log["utc_time"], utc=True, errors="coerce")
    log["cn0_db_hz"] = pd.to_numeric(log["cn0_db_hz"], errors="coerce")
    log = log.dropna(
        subset=["dt", "cn0_db_hz", "constellation", "satellite_id", "frequency_band"]
    )
    if log.empty:
        raise ValueError(f"{path} has no usable GNSS observations")

    log["satellite"] = (
        log["constellation"].astype(str)
        + "|"
        + log["satellite_id"].astype(str)
    )
    log["signal"] = (
        log["satellite"]
        + "|"
        + log["frequency_band"].astype(str)
    )
    window_frequency = f"{window_seconds}s"
    log["window_start_utc"] = log["dt"].dt.floor(window_frequency)
    signal_windows = (
        log.groupby(["window_start_utc", "signal"])["cn0_db_hz"]
        .median()
        .unstack()
    )
    window_starts = pd.date_range(
        signal_windows.index.min(),
        signal_windows.index.max(),
        freq=window_frequency,
    )
    signal_windows = signal_windows.reindex(window_starts)

    signal_to_satellite = (
        log[["signal", "satellite"]].drop_duplicates().set_index("signal")["satellite"].to_dict()
    )
    baseline = signal_windows.rolling(window=5, min_periods=2).median().shift(1)
    drops = (baseline - signal_windows).clip(lower=0)
    drop_by_satellite = aggregate_satellites(drops, signal_to_satellite)
    baseline_by_satellite = aggregate_satellites(baseline, signal_to_satellite)
    current_by_satellite = aggregate_satellites(
        signal_windows.notna().astype(float), signal_to_satellite
    )

    first_window = window_starts[0]
    warmed_up = window_starts >= first_window + pd.Timedelta(seconds=window_seconds * 5)
    window_starts = window_starts[warmed_up]
    drop_by_satellite = drop_by_satellite.loc[warmed_up]
    baseline_by_satellite = baseline_by_satellite.loc[warmed_up]
    current_by_satellite = current_by_satellite.loc[warmed_up]

    phase = path.relative_to(PARSED_ROOT).parts[0]
    folder_parts = path.relative_to(PARSED_ROOT).parts
    session_id = get_session_id(phase, folder_parts, log["dt"].min())
    file_events = events[events["source_file"].astype(str) == relative_path]
    records = []
    for row_index, window_start in enumerate(window_starts):
        window_end = window_start + pd.Timedelta(seconds=window_seconds)
        overlapping = file_events[
            (file_events["start_utc"] < window_end)
            & (file_events["end_utc"] > window_start)
        ]

        if phase != "Phase0" and overlapping.empty:
            continue

        satellite_drops = drop_by_satellite.iloc[row_index]
        satellite_baseline = baseline_by_satellite.iloc[row_index]
        satellite_current = current_by_satellite.iloc[row_index]
        records.append(
            {
                "window_start_utc": window_start,
                "source_file": relative_path,
                "phase": phase,
                "session_id": session_id,
                "person_present": int(not overlapping.empty),
                "pass_ids": ";".join(overlapping["pass_id"].astype(str)),
                "d_m": overlapping["d_m"].iloc[0] if not overlapping.empty else np.nan,
                "satellites_dropped_1db": int((satellite_drops >= 1.0).sum()),
                "largest_drop_db": float(satellite_drops.max()) if satellite_drops.notna().any() else 0.0,
                "sum_drop_db": float(satellite_drops.sum()),
                "satellites_missing": int(
                    (satellite_baseline.notna() & satellite_current.eq(0)).sum()
                ),
            }
        )

    return pd.DataFrame.from_records(records)


def build_windows(events: pd.DataFrame, window_seconds: int) -> pd.DataFrame:
    event_by_file = events.groupby("source_file", sort=False)
    event_files = set(event_by_file.groups)
    file_paths = sorted(
        path
        for path in PARSED_ROOT.glob("Phase[0-5]/**/*.csv")
        if len(path.relative_to(PARSED_ROOT).parts) > 1
        and path.relative_to(PARSED_ROOT).parts[1] != "analysis"
    )
    records = []
    for path in file_paths:
        relative_path = path.relative_to(PARSED_ROOT).as_posix()
        phase = path.relative_to(PARSED_ROOT).parts[0]
        if phase != "Phase0" and relative_path not in event_files:
            continue
        file_events = (
            event_by_file.get_group(relative_path)
            if relative_path in event_files
            else events.iloc[0:0]
        )
        records.append(build_file_windows(path, file_events, window_seconds))

    windows = pd.concat(records, ignore_index=True)
    if windows.empty or windows["person_present"].nunique() != 2:
        raise ValueError("Expected both Phase 0 windows and valid person-present windows")
    return windows


def fit_logistic_regression(features: np.ndarray, labels: np.ndarray) -> tuple:
    means = features.mean(axis=0)
    scales = features.std(axis=0)
    scales[scales == 0] = 1.0
    standardized = (features - means) / scales
    design = np.column_stack([np.ones(len(standardized)), standardized])

    class_counts = np.bincount(labels.astype(int), minlength=2)
    if np.any(class_counts == 0):
        raise ValueError("Every training fold must contain both classes")
    weights = len(labels) / (2.0 * class_counts[labels.astype(int)])
    coefficients = np.zeros(design.shape[1])
    penalty = np.eye(design.shape[1])
    penalty[0, 0] = 0.0

    for _ in range(100):
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(design @ coefficients, -40, 40)))
        gradient = design.T @ (weights * (probabilities - labels)) / len(labels)
        gradient += penalty @ coefficients
        curvature = weights * probabilities * (1.0 - probabilities)
        hessian = (design.T * curvature) @ design / len(labels) + penalty
        step = np.linalg.solve(hessian, gradient)
        coefficients -= step
        if np.linalg.norm(step) < 1e-8:
            break
    else:
        raise RuntimeError("Logistic regression failed to converge")

    return means, scales, coefficients


def predict_probabilities(features: np.ndarray, model: tuple) -> np.ndarray:
    means, scales, coefficients = model
    design = np.column_stack([np.ones(len(features)), (features - means) / scales])
    logits = np.clip(design @ coefficients, -40, 40)
    return 1.0 / (1.0 + np.exp(-logits))


def session_held_out_predictions(windows: pd.DataFrame) -> pd.DataFrame:
    output = windows.copy()
    output["probability"] = np.nan
    sessions = sorted(output["session_id"].unique())
    for session in sessions:
        test = output["session_id"].eq(session)
        train = ~test
        model = fit_logistic_regression(
            output.loc[train, FEATURE_COLUMNS].to_numpy(dtype=float),
            output.loc[train, "person_present"].to_numpy(dtype=int),
        )
        output.loc[test, "probability"] = predict_probabilities(
            output.loc[test, FEATURE_COLUMNS].to_numpy(dtype=float),
            model,
        )
    return output


def evaluate_threshold(
    predictions: pd.DataFrame,
    pass_scores: pd.DataFrame,
    threshold: float,
    window_seconds: int,
) -> dict:
    is_positive = predictions["probability"] >= threshold
    person_windows = predictions["person_present"].eq(1)
    window_detection = (
        float(is_positive[person_windows].mean()) if person_windows.any() else np.nan
    )

    baseline = predictions[predictions["phase"].eq("Phase0")].copy()
    baseline["alarm"] = is_positive.loc[baseline.index]
    baseline = baseline.sort_values(["session_id", "window_start_utc"])
    previous_alarm = baseline.groupby("session_id")["alarm"].shift(fill_value=False)
    previous_start = baseline.groupby("session_id")["window_start_utc"].shift()
    contiguous = (
        baseline["window_start_utc"] - previous_start
    ).dt.total_seconds().le(window_seconds)
    starts = baseline["alarm"] & (~previous_alarm | ~contiguous)
    false_alarms = int(starts.sum())
    false_positive_windows = int(baseline["alarm"].sum())
    baseline_hours = len(baseline) * window_seconds / 3600.0

    pass_results = pass_scores.copy()
    pass_results["detected"] = pass_results["max_probability"] >= threshold
    evaluable_passes = pass_results[pass_results["evaluable"]]
    pass_detection = (
        float(evaluable_passes["detected"].mean())
        if not evaluable_passes.empty
        else np.nan
    )
    return {
        "threshold": threshold,
        "positive_window_detection_rate": window_detection,
        "pass_detection_rate": pass_detection,
        "detected_passes": int(evaluable_passes["detected"].sum()),
        "evaluable_passes": len(evaluable_passes),
        "false_positive_windows": false_positive_windows,
        "false_positive_windows_per_hour": (
            false_positive_windows / baseline_hours if baseline_hours else np.nan
        ),
        "false_alarm_episodes": false_alarms,
        "false_alarm_episodes_per_hour": (
            false_alarms / baseline_hours if baseline_hours else np.nan
        ),
        "phase0_time_in_alarm_pct": (
            100.0 * false_positive_windows / len(baseline) if len(baseline) else np.nan
        ),
        "phase0_hours": baseline_hours,
        "pass_results": pass_results,
    }


def score_passes(
    predictions: pd.DataFrame,
    events: pd.DataFrame,
    window_seconds: int,
) -> pd.DataFrame:
    window_starts = predictions["window_start_utc"]
    window_ends = window_starts + pd.to_timedelta(window_seconds, unit="s")
    results = []
    for event in events.itertuples(index=False):
        source_matches = predictions["source_file"].eq(event.source_file)
        overlaps = (
            source_matches
            & (window_starts < pd.to_datetime(event.end_utc, utc=True))
            & (window_ends > pd.to_datetime(event.start_utc, utc=True))
        )
        event_probabilities = predictions.loc[overlaps, "probability"]
        results.append(
            {
                "pass_id": event.pass_id,
                "d_m": event.d_m,
                "max_probability": (
                    float(event_probabilities.max())
                    if not event_probabilities.empty
                    else np.nan
                ),
                "evaluable": not event_probabilities.empty,
            }
        )
    return pd.DataFrame(results)


def evaluate_curve(
    predictions: pd.DataFrame,
    pass_scores: pd.DataFrame,
    window_seconds: int,
) -> pd.DataFrame:
    probabilities = predictions["probability"].to_numpy()
    thresholds = np.concatenate(
        [[np.inf], np.unique(probabilities)[::-1], [-np.inf]]
    )
    rows = []
    for threshold in thresholds:
        result = evaluate_threshold(predictions, pass_scores, threshold, window_seconds)
        rows.append({key: value for key, value in result.items() if key != "pass_results"})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build 2-second GNSS features and evaluate a binary detector with "
            "whole-session holdout."
        )
    )
    parser.add_argument("--window-seconds", type=int, default=2)
    parser.add_argument("--version", default="v1")
    parser.add_argument(
        "--far-targets",
        default="0,1,5,10,25,50,100,200,500,1000,1800",
        help="False-positive 2-second windows/hour operating points for the report",
    )
    parser.add_argument(
        "--distance-report-far",
        type=float,
        default=100.0,
        help="False-positive windows/hour target for per-distance pass detection",
    )
    args = parser.parse_args()
    if args.window_seconds <= 0:
        raise ValueError("--window-seconds must be positive")

    labels_path = ROOT_DIR / "2_labels" / args.version / "labels.csv"
    events = load_events(labels_path)
    windows = build_windows(events, args.window_seconds)
    predictions = session_held_out_predictions(windows)
    pass_scores = score_passes(predictions, events, args.window_seconds)
    curve = evaluate_curve(predictions, pass_scores, args.window_seconds)
    targets = [float(value) for value in args.far_targets.split(",") if value.strip()]

    operating_rows = []
    for target in targets:
        candidates = curve[curve["false_positive_windows_per_hour"] <= target]
        if candidates.empty:
            continue
        best = candidates.sort_values(
            ["pass_detection_rate", "false_positive_windows_per_hour"],
            ascending=[False, True],
        ).iloc[0]
        operating_rows.append(
            {
                "target_false_positive_windows_per_hour": target,
                "threshold": best["threshold"],
                "observed_false_positive_windows_per_hour": best[
                    "false_positive_windows_per_hour"
                ],
                "observed_false_alarm_episodes_per_hour": best[
                    "false_alarm_episodes_per_hour"
                ],
                "phase0_time_in_alarm_pct": best["phase0_time_in_alarm_pct"],
                "pass_detection_rate": best["pass_detection_rate"],
                "detected_passes": int(best["detected_passes"]),
                "evaluable_passes": int(best["evaluable_passes"]),
                "positive_window_detection_rate": best["positive_window_detection_rate"],
            }
        )

    operating_points = pd.DataFrame(operating_rows)
    if operating_points.empty:
        raise ValueError("No operating points could be computed")

    report_row = operating_points.iloc[
        (
            operating_points["target_false_positive_windows_per_hour"]
            - args.distance_report_far
        ).abs().argmin()
    ]
    report_threshold = float(report_row["threshold"])
    report_result = evaluate_threshold(
        predictions, pass_scores, report_threshold, args.window_seconds
    )
    distance_results = (
        report_result["pass_results"]
        .query("evaluable")
        .groupby("d_m", as_index=False)
        .agg(
            detected_passes=("detected", "sum"),
            evaluable_passes=("detected", "count"),
            detection_rate=("detected", "mean"),
        )
    )

    output_root = ROOT_DIR / "3_code" / "results" / "analysis" / "detector" / args.version
    output_root.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_root / "detector_windows_oof.csv", index=False)
    curve.to_csv(output_root / "detector_far_curve.csv", index=False)
    operating_points.to_csv(output_root / "detector_operating_points.csv", index=False)
    distance_results.to_csv(output_root / "detector_by_distance.csv", index=False)
    report_result["pass_results"].to_csv(
        output_root / "detector_pass_predictions.csv",
        index=False,
    )

    print(
        f"{len(windows)} evaluable windows; "
        f"{int(windows['person_present'].sum())} person-present; "
        f"{len(events)} passes across {windows['session_id'].nunique()} held-out sessions"
    )
    print(f"Features: {', '.join(FEATURE_COLUMNS)}")
    print(f"Phase 0 exposure: {report_result['phase0_hours']:.3f} hours")
    print("\nBest observed pass detection at or below each false-positive-window rate:")
    print(operating_points.to_string(index=False))
    print(
        "\nPass detection at the operating point nearest "
        f"{args.distance_report_far:g} false-positive windows/hour:"
    )
    print(
        f"Selected threshold {report_threshold:.6g}; "
        f"{report_result['false_positive_windows_per_hour']:.1f} false-positive "
        f"windows/hour, {report_result['false_alarm_episodes_per_hour']:.2f} "
        f"merged alarm episodes/hour, "
        f"{report_result['phase0_time_in_alarm_pct']:.1f}% of baseline windows alarming"
    )
    print(distance_results.to_string(index=False))
    print(f"\nResults saved under {output_root.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()