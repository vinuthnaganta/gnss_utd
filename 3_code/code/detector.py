import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
BASELINE_THRESHOLDS_CSV = (
    ROOT_DIR / "3_code" / "results" / "Phase0" / "analysis" / "baseline_noise_overall.csv"
)
WINDOW_SECONDS = 2
BASELINE_LOOKBACK_SECONDS = 30
MIN_BASELINE_WINDOWS = 8
TIMESTAMP_COLUMN = "utc_time"
SATELLITE_COLUMNS = ("constellation", "satellite_id")
SIGNAL_COLUMNS = (*SATELLITE_COLUMNS, "frequency_band")
TARGET_DISTANCE_MIN_M = 0.5
TARGET_DISTANCE_MAX_M = 12.0
WALKING_PHASES = {"Phase1", "Phase2", "Phase3", "Phase4", "Phase5"}
DEFAULT_MIN_HIT_SATELLITES = 2
DEFAULT_MIN_LARGEST_DROP_DB = 4.0
DEFAULT_MIN_SUM_DROP_DB = 0.0


def load_measurements(csv_path: Path) -> pd.DataFrame:
    measurements = pd.read_csv(csv_path, encoding="utf-8-sig")
    measurements.columns = measurements.columns.str.strip()

    required_columns = {
        TIMESTAMP_COLUMN,
        *SIGNAL_COLUMNS,
        "cn0_db_hz",
    }
    missing_columns = required_columns - set(measurements.columns)
    if missing_columns:
        raise ValueError(f"{csv_path} is missing columns: {sorted(missing_columns)}")

    measurements[TIMESTAMP_COLUMN] = pd.to_datetime(
        measurements[TIMESTAMP_COLUMN], utc=True, errors="raise", format="mixed"
    )
    measurements["cn0_db_hz"] = pd.to_numeric(
        measurements["cn0_db_hz"], errors="raise"
    )
    if measurements[list(SIGNAL_COLUMNS)].isna().any().any():
        raise ValueError(f"{csv_path} contains measurements without a satellite signal identity.")
    if measurements["cn0_db_hz"].isna().any():
        raise ValueError(f"{csv_path} contains measurements without a C/N0 value.")
    measurements = measurements.sort_values(
        TIMESTAMP_COLUMN, kind="stable"
    ).reset_index(drop=True)
    measurements["window_start"] = measurements[TIMESTAMP_COLUMN].dt.floor(
        f"{WINDOW_SECONDS}s"
    )
    return measurements


def group_measurements(measurements: pd.DataFrame):
    return measurements.groupby(
        ["window_start", *SIGNAL_COLUMNS], sort=True, dropna=False
    )


def _satellite_signal_key(measurements: pd.DataFrame) -> pd.Series:
    parts = [
        measurements[column].astype(str).str.strip().str.upper()
        for column in SIGNAL_COLUMNS
    ]
    return parts[0].str.cat(parts[1:], sep="-")


def _load_hit_thresholds(
    baseline_thresholds: pd.DataFrame | None,
) -> dict[str, float]:
    if baseline_thresholds is None:
        if not BASELINE_THRESHOLDS_CSV.is_file():
            raise FileNotFoundError(
                f"Phase 0 baseline thresholds not found: {BASELINE_THRESHOLDS_CSV}"
            )
        baseline_thresholds = pd.read_csv(
            BASELINE_THRESHOLDS_CSV, encoding="utf-8-sig"
        )

    baseline_thresholds = baseline_thresholds.copy()
    baseline_thresholds.columns = baseline_thresholds.columns.str.strip()
    required_columns = {"satellite_signal"}
    missing_columns = required_columns - set(baseline_thresholds.columns)
    if missing_columns:
        raise ValueError(
            f"Baseline thresholds are missing columns: {sorted(missing_columns)}"
        )

    thresholds = baseline_thresholds.copy()
    thresholds["satellite_signal"] = (
        thresholds["satellite_signal"].astype(str).str.strip().str.upper()
    )
    if "detection_floor_db" in thresholds.columns:
        noise_floor = pd.to_numeric(
            thresholds["detection_floor_db"], errors="coerce"
        )
        thresholds["hit_threshold_3x_db"] = 3.0 * noise_floor
    elif "hit_threshold_3x_db" in thresholds.columns:
        thresholds["hit_threshold_3x_db"] = pd.to_numeric(
            thresholds["hit_threshold_3x_db"], errors="coerce"
        )
    else:
        raise ValueError(
            "Baseline thresholds require detection_floor_db or hit_threshold_3x_db."
        )
    thresholds = thresholds.dropna(subset=["hit_threshold_3x_db"])
    if thresholds.empty:
        return {}

    return (
        thresholds.groupby("satellite_signal")["hit_threshold_3x_db"]
        .median()
        .to_dict()
    )


def calculate_satellite_drops(
    measurements: pd.DataFrame,
    baseline_thresholds: pd.DataFrame | None = None,
    *,
    event_intervals: pd.DataFrame | None = None,
    baseline_lookback_seconds: int = BASELINE_LOOKBACK_SECONDS,
    minimum_baseline_windows: int = MIN_BASELINE_WINDOWS,
) -> pd.DataFrame:
    """Calculate per-signal drops from clean local references and Phase 0 noise.

    Event-window references are frozen at the clean pre-event median. Other
    windows use only earlier windows outside every logged event interval.
    """
    if baseline_lookback_seconds < WINDOW_SECONDS:
        raise ValueError(
            f"baseline_lookback_seconds must be at least {WINDOW_SECONDS}."
        )
    if minimum_baseline_windows < 1:
        raise ValueError("minimum_baseline_windows must be at least 1.")
    if minimum_baseline_windows * WINDOW_SECONDS > baseline_lookback_seconds:
        raise ValueError(
            "minimum_baseline_windows cannot exceed the number of windows "
            "in the baseline lookback."
        )

    required_columns = {TIMESTAMP_COLUMN, *SIGNAL_COLUMNS, "cn0_db_hz"}
    missing_columns = required_columns - set(measurements.columns)
    if missing_columns:
        raise ValueError(
            f"GNSS measurements are missing columns: {sorted(missing_columns)}"
        )

    data = measurements.copy()
    data[TIMESTAMP_COLUMN] = pd.to_datetime(
        data[TIMESTAMP_COLUMN], utc=True, errors="raise", format="mixed"
    )
    data["cn0_db_hz"] = pd.to_numeric(data["cn0_db_hz"], errors="raise")
    if data[TIMESTAMP_COLUMN].isna().any():
        raise ValueError("GNSS measurements contain invalid timestamps.")
    if data[list(SIGNAL_COLUMNS)].isna().any().any():
        raise ValueError("GNSS measurements contain rows without a satellite signal identity.")
    if data["cn0_db_hz"].isna().any():
        raise ValueError("GNSS measurements contain rows without a C/N0 value.")

    data["window_start"] = data[TIMESTAMP_COLUMN].dt.floor(
        f"{WINDOW_SECONDS}s"
    )
    data["satellite_signal"] = _satellite_signal_key(data)
    file_column = ["source_file"] if "source_file" in data.columns else []
    window_group_columns = [
        "window_start",
        *SIGNAL_COLUMNS,
        "satellite_signal",
        *file_column,
    ]
    aggregations = {
        "median_cn0_db_hz": ("cn0_db_hz", "median"),
        "min_cn0_db_hz": ("cn0_db_hz", "min"),
    }
    for column in ("azimuth_degrees", "elevation_degrees"):
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")
            aggregations[column] = (column, "median")
    signal_windows = (
        data.groupby(window_group_columns, sort=True, dropna=False)
        .agg(**aggregations)
        .reset_index()
    )
    if signal_windows.empty:
        raise ValueError("No satellite signal windows found in GNSS measurements.")

    events = pd.DataFrame(columns=["start_utc", "end_utc", "pass_id", "source_file"])
    if event_intervals is not None and not event_intervals.empty:
        events = event_intervals.copy()
        if not {"start_utc", "end_utc"}.issubset(events.columns):
            raise ValueError("Event intervals require start_utc and end_utc columns.")
        events["start_utc"] = pd.to_datetime(
            events["start_utc"], utc=True, errors="raise", format="mixed"
        )
        events["end_utc"] = pd.to_datetime(
            events["end_utc"], utc=True, errors="raise", format="mixed"
        )
        if events[["start_utc", "end_utc"]].isna().any().any():
            raise ValueError("Event intervals contain missing timestamps.")
        if (events["end_utc"] <= events["start_utc"]).any():
            raise ValueError("Event intervals must have positive duration.")

    thresholds = _load_hit_thresholds(baseline_thresholds)
    signal_group_columns = [*file_column, "satellite_signal"]
    lookback = pd.Timedelta(seconds=baseline_lookback_seconds)
    window_duration = pd.Timedelta(seconds=WINDOW_SECONDS)
    drop_records = []

    for group_key, signal_group in signal_windows.groupby(
        signal_group_columns, sort=False, dropna=False
    ):
        if file_column:
            source_file = group_key[0]
            signal_key = group_key[1]
            signal_events = events.loc[
                events.get("source_file", pd.Series(index=events.index, dtype="object"))
                .astype(str)
                .eq(str(source_file))
            ] if "source_file" in events.columns else events
        else:
            source_file = None
            signal_key = (
                group_key[-1] if isinstance(group_key, tuple) else group_key
            )
            signal_events = events

        event_rows = list(signal_events.itertuples(index=False))
        signal_group = signal_group.sort_values("window_start", kind="stable")
        window_rows = list(signal_group.to_dict("records"))
        window_starts = pd.DatetimeIndex(signal_group["window_start"])
        median_values = signal_group["median_cn0_db_hz"].to_numpy(dtype="float64")
        overlaps = []
        for start in window_starts:
            overlapping = [
                event for event in event_rows
                if start < event.end_utc and start + window_duration > event.start_utc
            ]
            overlaps.append(overlapping)

        clean_mask = np.array([not overlapping for overlapping in overlaps])
        clean_history = pd.Series(
            np.where(clean_mask, median_values, np.nan),
            index=window_starts,
        )
        rolling_baselines = clean_history.rolling(
            f"{baseline_lookback_seconds}s",
            closed="left",
            min_periods=minimum_baseline_windows,
        ).median().to_numpy(dtype="float64")
        event_baselines: dict[pd.Timestamp, float] = {}
        for event in event_rows:
            event_start = pd.Timestamp(event.start_utc)
            eligible = (
                (window_starts >= event_start - lookback)
                & ((window_starts + window_duration) <= event_start)
                & clean_mask
            )
            clean_values = median_values[eligible]
            event_baselines[event_start] = (
                float(np.median(clean_values))
                if len(clean_values) >= minimum_baseline_windows
                else float("nan")
            )

        for index, row in enumerate(window_rows):
            current_events = overlaps[index]
            active_event = current_events[0] if current_events else None
            baseline = (
                event_baselines[pd.Timestamp(active_event.start_utc)]
                if active_event is not None
                else rolling_baselines[index]
            )
            threshold = thresholds.get(str(signal_key), float("nan"))
            drop_depth = (
                max(0.0, baseline - float(row["min_cn0_db_hz"]))
                if pd.notna(baseline)
                else float("nan")
            )
            is_hit = (
                drop_depth > threshold
                if pd.notna(drop_depth) and pd.notna(threshold)
                else pd.NA
            )
            result = {
                **row,
                "baseline_cn0_db_hz": baseline,
                "noise_floor_db": threshold / 3.0 if pd.notna(threshold) else float("nan"),
                "hit_threshold_3x_db": threshold,
                "drop_depth_db": drop_depth,
                "is_hit": is_hit,
                "pass_id": getattr(active_event, "pass_id", pd.NA),
            }
            if file_column:
                result["source_file"] = source_file
            for column in ("session_id", "phase"):
                if column in data.columns:
                    result[column] = data[column].iloc[0]
            drop_records.append(result)

    drops = pd.DataFrame(drop_records)
    if "is_hit" in drops.columns:
        drops["is_hit"] = drops["is_hit"].astype("boolean")
    return drops.reset_index(drop=True)


def aggregate_window_features(satellite_drops: pd.DataFrame) -> pd.DataFrame:
    """Aggregate satellite-window drop depths and hit flags into three features."""
    window_column = "window_start"
    drop_column = "drop_depth_db"
    hit_column = "is_hit"
    required_columns = {
        window_column,
        *SATELLITE_COLUMNS,
        drop_column,
        hit_column,
    }
    missing_columns = required_columns - set(satellite_drops.columns)
    if missing_columns:
        raise ValueError(f"Satellite drop data is missing columns: {sorted(missing_columns)}")
    if satellite_drops[window_column].isna().any():
        raise ValueError("Satellite drop data contains rows without a 2-second window.")
    if satellite_drops[list(SATELLITE_COLUMNS)].isna().any().any():
        raise ValueError("Satellite drop data contains rows without a satellite identity.")

    source_columns = ["source_file"] if "source_file" in satellite_drops.columns else []
    drops = satellite_drops.copy()
    drops["positive_drop_db"] = pd.to_numeric(
        drops[drop_column], errors="raise"
    ).clip(lower=0)
    normalized_hits = drops[hit_column].astype("string").str.strip().str.lower()
    accepted_hits = {"true", "false", "1", "0", "1.0", "0.0", "yes", "no"}
    invalid_hits = drops[hit_column].notna() & ~normalized_hits.isin(accepted_hits)
    if invalid_hits.any():
        invalid_values = drops.loc[invalid_hits, hit_column].unique().tolist()
        raise ValueError(f"Unrecognized hit values: {invalid_values}")
    drops["hit"] = normalized_hits.map(
        {
            "true": True,
            "1": True,
            "1.0": True,
            "yes": True,
            "false": False,
            "0": False,
            "0.0": False,
            "no": False,
        }
    ).astype("boolean")

    satellite_windows = (
        drops.groupby(
            [*source_columns, window_column, *SATELLITE_COLUMNS],
            sort=True,
            dropna=False,
        )
        .agg(
            hit=("hit", "max"),
            evaluated=("hit", "count"),
            positive_drop_db=("positive_drop_db", "max"),
        )
        .reset_index()
    )
    satellite_windows.loc[satellite_windows["evaluated"].eq(0), "hit"] = pd.NA

    features = (
        satellite_windows.groupby(
            [*source_columns, window_column], sort=True, dropna=False
        )
        .agg(
            hit_satellite_count=("hit", lambda values: values.sum(min_count=1)),
            evaluable_satellite_count=("evaluated", lambda values: int(values.gt(0).sum())),
            max_cn0_drop_db=("positive_drop_db", "max"),
            sum_positive_drop_db=(
                "positive_drop_db",
                lambda values: values.sum(min_count=1),
            ),
        )
        .reset_index()
    )
    features["hit_satellite_count"] = features["hit_satellite_count"].astype("Int64")
    features["data_sufficient"] = features["evaluable_satellite_count"].gt(0)
    return features


def predict_presence(
    window_features: pd.DataFrame,
    min_hit_satellites: int = DEFAULT_MIN_HIT_SATELLITES,
    min_largest_drop_db: float = DEFAULT_MIN_LARGEST_DROP_DB,
    min_sum_positive_drop_db: float = DEFAULT_MIN_SUM_DROP_DB,
) -> pd.DataFrame:
    """Apply the configurable three-feature presence rule."""
    if isinstance(min_hit_satellites, bool) or not isinstance(
        min_hit_satellites, int
    ) or min_hit_satellites < 0:
        raise ValueError("min_hit_satellites must be a non-negative integer.")
    if (
        not isinstance(min_largest_drop_db, (int, float))
        or isinstance(min_largest_drop_db, bool)
        or not pd.notna(min_largest_drop_db)
        or not float("-inf") < min_largest_drop_db < float("inf")
        or min_largest_drop_db < 0
    ):
        raise ValueError("min_largest_drop_db must be a finite non-negative number.")

    if (
        not isinstance(min_sum_positive_drop_db, (int, float))
        or isinstance(min_sum_positive_drop_db, bool)
        or not pd.notna(min_sum_positive_drop_db)
        or not float("-inf") < min_sum_positive_drop_db < float("inf")
        or min_sum_positive_drop_db < 0
    ):
        raise ValueError(
            "min_sum_positive_drop_db must be a finite non-negative number."
        )

    required_columns = {
        "hit_satellite_count",
        "max_cn0_drop_db",
        "sum_positive_drop_db",
    }
    missing_columns = required_columns - set(window_features.columns)
    if missing_columns:
        raise ValueError(f"Window features are missing columns: {sorted(missing_columns)}")

    detector_features = window_features.copy()
    for column in required_columns:
        detector_features[column] = pd.to_numeric(
            detector_features[column], errors="raise"
        )
    if "data_sufficient" in detector_features.columns:
        sufficient_values = (
            detector_features["data_sufficient"]
            .astype("string")
            .str.strip()
            .str.lower()
        )
        sufficient = sufficient_values.isin({"true", "1", "yes"})
    else:
        sufficient = detector_features[list(required_columns)].notna().all(axis=1)
    sufficient &= detector_features[list(required_columns)].notna().all(axis=1)
    predictions = pd.Series(pd.NA, index=detector_features.index, dtype="Int64")
    predictions.loc[sufficient] = (
        detector_features.loc[sufficient, "hit_satellite_count"]
        .ge(min_hit_satellites)
        & detector_features.loc[sufficient, "max_cn0_drop_db"]
        .ge(min_largest_drop_db)
        & detector_features.loc[sufficient, "sum_positive_drop_db"]
        .ge(min_sum_positive_drop_db)
    ).astype("int64")
    detector_features["prediction"] = predictions
    return detector_features


def label_window_features(
    window_features: pd.DataFrame,
    event_labels: pd.DataFrame,
    source_file: str,
    phase: str,
    *,
    target_distance_m: float = TARGET_DISTANCE_MAX_M,
    recording_start: pd.Timestamp | None = None,
    recording_end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Label pass windows and recorded clean windows for one parsed file."""
    if "window_start" not in window_features.columns:
        raise ValueError("Window features are missing the 'window_start' column.")
    if "label" in window_features.columns:
        raise ValueError("Window features already contain a 'label' column.")
    if window_features["window_start"].isna().any():
        raise ValueError("Window features contain rows without a window start.")

    windows = window_features.copy()
    windows["window_start"] = pd.to_datetime(
        windows["window_start"], utc=True, errors="raise", format="mixed"
    )
    if (windows["window_start"] != windows["window_start"].dt.floor(
        f"{WINDOW_SECONDS}s"
    )).any():
        raise ValueError("Window starts must be aligned to 2-second boundaries.")

    if (
        not isinstance(target_distance_m, (int, float))
        or isinstance(target_distance_m, bool)
        or not pd.notna(target_distance_m)
        or not float("-inf") < target_distance_m < float("inf")
        or target_distance_m < 0
    ):
        raise ValueError("target_distance_m must be a non-negative number.")

    if phase == "Phase0":
        windows["label"] = pd.Series(0, index=windows.index, dtype="Int64")
        windows["label_known"] = True
        windows["label_reason"] = "phase0_clean_baseline"
        windows["event_pass_ids"] = ""
        windows["event_d_m"] = pd.NA
        windows["event_side"] = ""
        windows["event_posture"] = ""
        windows["event_notes"] = ""
        windows["event_flags"] = ""
        windows["evaluation_eligible"] = True
        return windows
    if phase not in WALKING_PHASES:
        raise ValueError(f"Unsupported phase for detector labels: {phase}")

    required_event_columns = {
        "source_file",
        "phase",
        "start_utc",
        "end_utc",
        "d_m",
    }
    missing_columns = required_event_columns - set(event_labels.columns)
    if missing_columns:
        raise ValueError(f"Event labels are missing columns: {sorted(missing_columns)}")

    events = event_labels.loc[
        event_labels["source_file"].astype(str) == source_file
    ].copy()
    if not events.empty and not events["phase"].astype(str).eq(phase).all():
        raise ValueError(f"Event phase does not match {phase} for {source_file}.")

    if "valid" not in events.columns:
        events["valid"] = False
    if "flags" not in events.columns:
        events["flags"] = ""
    for column in ("side", "posture", "notes", "pass_id"):
        if column not in events.columns:
            events[column] = ""
    events["start_utc"] = pd.to_datetime(
        events["start_utc"], utc=True, errors="coerce", format="mixed"
    )
    events["end_utc"] = pd.to_datetime(
        events["end_utc"], utc=True, errors="coerce", format="mixed"
    )
    events["d_m"] = pd.to_numeric(events["d_m"], errors="coerce")
    valid_values = events["valid"].astype("string").str.strip().str.lower()
    events["event_valid"] = valid_values.isin({"true", "1", "yes"})
    events["event_interval_valid"] = (
        events["start_utc"].notna()
        & events["end_utc"].notna()
        & events["end_utc"].gt(events["start_utc"])
    )
    events = events.sort_values("start_utc", kind="stable", na_position="last")

    if recording_start is None and "log_start_utc" in events.columns:
        bounds = pd.to_datetime(
            events["log_start_utc"], utc=True, errors="coerce", format="mixed"
        ).dropna()
        recording_start = bounds.min() if not bounds.empty else None
    if recording_end is None and "log_end_utc" in events.columns:
        bounds = pd.to_datetime(
            events["log_end_utc"], utc=True, errors="coerce", format="mixed"
        ).dropna()
        recording_end = bounds.max() if not bounds.empty else None
    if recording_start is not None:
        recording_start = pd.to_datetime(recording_start, utc=True)
    if recording_end is not None:
        recording_end = pd.to_datetime(recording_end, utc=True)

    starts = windows["window_start"]
    ends = starts + pd.Timedelta(seconds=WINDOW_SECONDS)
    within_recording = pd.Series(True, index=windows.index)
    if recording_start is not None:
        within_recording &= starts.ge(recording_start)
    if recording_end is not None:
        within_recording &= ends.le(recording_end)

    labels = pd.Series(pd.NA, index=windows.index, dtype="Int64")
    reasons = pd.Series("event_information_insufficient", index=windows.index, dtype="string")
    pass_ids = pd.Series("", index=windows.index, dtype="string")
    event_distances = pd.Series(pd.NA, index=windows.index, dtype="Float64")
    event_sides = pd.Series("", index=windows.index, dtype="string")
    event_postures = pd.Series("", index=windows.index, dtype="string")
    event_notes = pd.Series("", index=windows.index, dtype="string")
    event_flags = pd.Series("", index=windows.index, dtype="string")
    evaluation_eligible = pd.Series(False, index=windows.index, dtype=bool)
    assigned_event = pd.Series(False, index=windows.index, dtype=bool)

    if events.empty:
        reasons.loc[within_recording] = "event_record_missing"
    elif events["event_interval_valid"].any():
        reasons.loc[within_recording] = "clean_recorded_interval"
        labels.loc[within_recording] = 0
        evaluation_eligible.loc[within_recording] = True

    for event in events.loc[events["event_interval_valid"]].itertuples(index=False):
        overlaps_event = starts.lt(event.end_utc) & ends.gt(event.start_utc)
        overlaps_event &= within_recording
        if not overlaps_event.any():
            continue
        assigned_event |= overlaps_event
        current_flags = "" if pd.isna(event.flags) else str(event.flags)
        flags_lower = current_flags.lower()
        is_eligible = bool(event.event_valid) and not any(
            marker in flags_lower for marker in ("disturbed", "failed")
        )
        if pd.notna(event.d_m):
            event_label = int(float(event.d_m) <= target_distance_m)
            labels.loc[overlaps_event] = event_label
            reasons.loc[overlaps_event] = (
                "person_within_target_distance"
                if event_label
                else "person_outside_target_distance"
            )
        else:
            labels.loc[overlaps_event] = pd.NA
            reasons.loc[overlaps_event] = "event_distance_missing"
        pass_ids.loc[overlaps_event] = (
            "" if pd.isna(event.pass_id) else str(event.pass_id)
        )
        if pd.notna(event.d_m):
            event_distances.loc[overlaps_event] = float(event.d_m)
        event_sides.loc[overlaps_event] = (
            "" if pd.isna(event.side) else str(event.side)
        )
        event_postures.loc[overlaps_event] = (
            "" if pd.isna(event.posture) else str(event.posture)
        )
        event_notes.loc[overlaps_event] = (
            "" if pd.isna(event.notes) else str(event.notes)
        )
        event_flags.loc[overlaps_event] = current_flags
        evaluation_eligible.loc[overlaps_event] = (
            is_eligible and pd.notna(event.d_m)
        )

    if events["event_interval_valid"].any():
        invalid_intervals = events.loc[~events["event_interval_valid"]]
        if not invalid_intervals.empty:
            uncertain_windows = within_recording & ~assigned_event
            labels.loc[uncertain_windows] = pd.NA
            reasons.loc[uncertain_windows] = "recording_contains_event_without_valid_interval"

    windows = windows.loc[within_recording].copy()
    windows["label"] = labels.loc[within_recording]
    windows["label_known"] = windows["label"].notna()
    windows["label_reason"] = reasons.loc[within_recording]
    windows["event_pass_ids"] = pass_ids.loc[within_recording]
    windows["event_d_m"] = event_distances.loc[within_recording]
    windows["event_side"] = event_sides.loc[within_recording]
    windows["event_posture"] = event_postures.loc[within_recording]
    windows["event_notes"] = event_notes.loc[within_recording]
    windows["event_flags"] = event_flags.loc[within_recording]
    windows["evaluation_eligible"] = evaluation_eligible.loc[within_recording]
    return windows.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate GNSS drops and detect nearby person presence."
    )
    parser.add_argument(
        "measurements_csv", type=Path, help="Parsed GNSS measurements CSV"
    )
    parser.add_argument(
        "--min-hit-satellites",
        type=int,
        default=DEFAULT_MIN_HIT_SATELLITES,
        help=f"Minimum hit satellites (default: {DEFAULT_MIN_HIT_SATELLITES})",
    )
    parser.add_argument(
        "--min-largest-drop-db",
        type=float,
        default=DEFAULT_MIN_LARGEST_DROP_DB,
        help=f"Minimum largest C/N0 drop in dB (default: {DEFAULT_MIN_LARGEST_DROP_DB:g})",
    )
    parser.add_argument(
        "--min-sum-positive-drop-db",
        type=float,
        default=DEFAULT_MIN_SUM_DROP_DB,
        help=(
            "Minimum sum of positive satellite drops in dB "
            f"(default: {DEFAULT_MIN_SUM_DROP_DB:g})"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for the prediction CSV (otherwise print to stdout)",
    )
    parser.add_argument(
        "--baseline-thresholds",
        type=Path,
        default=BASELINE_THRESHOLDS_CSV,
        help="Phase 0 baseline noise table",
    )
    parser.add_argument(
        "--baseline-lookback-seconds",
        type=int,
        default=BASELINE_LOOKBACK_SECONDS,
        help=f"Trailing baseline interval (default: {BASELINE_LOOKBACK_SECONDS})",
    )
    parser.add_argument(
        "--minimum-baseline-windows",
        type=int,
        default=MIN_BASELINE_WINDOWS,
        help=f"Minimum prior windows for a signal baseline (default: {MIN_BASELINE_WINDOWS})",
    )
    args = parser.parse_args()

    measurements = load_measurements(args.measurements_csv)
    if not args.baseline_thresholds.is_file():
        raise FileNotFoundError(
            f"Phase 0 baseline thresholds not found: {args.baseline_thresholds}"
        )
    baseline_thresholds = pd.read_csv(
        args.baseline_thresholds, encoding="utf-8-sig"
    )
    baseline_thresholds.columns = baseline_thresholds.columns.str.strip()
    satellite_drops = calculate_satellite_drops(
        measurements,
        baseline_thresholds,
        baseline_lookback_seconds=args.baseline_lookback_seconds,
        minimum_baseline_windows=args.minimum_baseline_windows,
    )
    features = aggregate_window_features(satellite_drops)
    predictions = predict_presence(
        features,
        min_hit_satellites=args.min_hit_satellites,
        min_largest_drop_db=args.min_largest_drop_db,
        min_sum_positive_drop_db=args.min_sum_positive_drop_db,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(args.output, index=False)
        print(f"Saved predictions for {len(predictions)} windows to {args.output}")
    else:
        print(predictions.to_string(index=False))


if __name__ == "__main__":
    main()