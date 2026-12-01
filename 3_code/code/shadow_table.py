import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
PARSED_ROOT = ROOT_DIR / "3_code" / "results"
LABELS_ROOT = ROOT_DIR / "2_labels"
BASELINE_CSV = PARSED_ROOT / "Phase0" / "analysis" / "baseline_noise_overall.csv"
OUTPUT_ROOT = ROOT_DIR / "3_code" / "results" / "analysis" / "shadow_tables"

MIN_HIT_DB = 1.5
PAD_S = 1.0

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

def parse_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce", format="mixed")

def make_signal_key(df: pd.DataFrame) -> pd.Series:
    const = df["constellation"].astype(str).str.upper().str.strip()
    sat = df["satellite_id"].astype(str).str.strip()
    band = df["frequency_band"].astype(str).str.upper().str.strip()
    return const + "-" + sat + "-" + band

def check_columns(df: pd.DataFrame, required: set[str], source_name: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{source_name} is missing columns: {sorted(missing)}")

def load_labels(labels_path: Path) -> pd.DataFrame:
    labels = pd.read_csv(labels_path, encoding="utf-8-sig")
    labels.columns = labels.columns.str.strip()

    required = { "pass_id", "start_utc", "end_utc", "closest_approach_utc", "d_m", "side", "posture", "source_file", "phase" }
    check_columns(labels, required, "labels.csv")

    for col in ("start_utc", "end_utc", "closest_approach_utc"):
        labels[col] = parse_utc(labels[col])

    labels["d_m"] = pd.to_numeric(labels["d_m"], errors="coerce")

    if "valid" in labels.columns:
        labels["valid"] = labels["valid"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
    else:
        labels["valid"] = True

    return labels

def load_baseline() -> tuple[dict, dict]:
    if not BASELINE_CSV.is_file():
        raise FileNotFoundError(f"baseline noise table not found: {BASELINE_CSV}")

    noise_df = pd.read_csv(BASELINE_CSV, encoding="utf-8-sig")
    check_columns(noise_df, { "satellite_signal", "hit_threshold_3x_db", "detection_floor_db"}, "Baseline table")

    for col in ("hit_threshold_3x_db", "detection_floor_db"):
        noise_df[col] = pd.to_numeric(noise_df[col], errors="coerce")

    grouped = noise_df.groupby("satellite_signal").median(numeric_only=True)
    return grouped["hit_threshold_3x_db"].to_dict(), grouped["detection_floor_db"].to_dict()

def load_parsed_file(path: Path, cache: dict[str, pd.DataFrame]) -> pd.DataFrame:
    key = str(path)
    if key in cache:
        return cache[key]
    if not path.is_file():
        raise FileNotFoundError(f"parsed GNSS file not found: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()

    required = { "utc_time", "constellation", "satellite_id", "frequency_band", "cn0_db_hz", "azimuth_degrees", "elevation_degrees" }
    check_columns(df, required, path.name)

    df["dt"] = parse_utc(df["utc_time"])
    for col in ("cn0_db_hz", "azimuth_degrees", "elevation_degrees"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["dt", "cn0_db_hz", "azimuth_degrees", "elevation_degrees"]).copy()
    df["satellite_signal"] = make_signal_key(df)

    cache[key] = df
    return df

def remove_other_passes(window: pd.DataFrame, labels: pd.DataFrame, source_file: str, current_pass_id: str) -> pd.DataFrame:
    others = labels[
        (labels["source_file"].astype(str) == source_file)
        & (labels["pass_id"].astype(str) != current_pass_id)
    ].dropna(subset=["start_utc", "end_utc"])

    if others.empty:
        return window

    buffer = pd.Timedelta(seconds=2)
    is_other_pass = pd.Series(False, index=window.index)
    for _, other in others.iterrows():
        is_other_pass |= window["dt"].between(other["start_utc"] - buffer, other["end_utc"] + buffer)

    return window[~is_other_pass]

def calculate_signal_record(ev: pd.Series,signal: str,grp: pd.DataFrame,noise_map: dict,floor_map: dict,min_baseline_samples: int) -> dict:
    start, end, center = ev["start_utc"], ev["end_utc"], ev["closest_approach_utc"]

    pad = pd.Timedelta(seconds=PAD_S)
    baseline = grp.loc[grp["dt"] < start - pad, "cn0_db_hz"]
    in_pass = grp[grp["dt"].between(start - pad, end + pad)]

    geom_source = in_pass if not in_pass.empty else grp
    geometry = geom_source.loc[(geom_source["dt"] - center).abs().idxmin()]

    pre_median, pass_min, drop_depth = np.nan, np.nan, np.nan
    if len(baseline) >= min_baseline_samples and not in_pass.empty:
        pre_median = float(baseline.median())
        pass_min = float(in_pass["cn0_db_hz"].min())
        drop_depth = max(0.0, pre_median - pass_min)

    detection_floor = floor_map.get(signal, np.nan)
    threshold, source = noise_map.get(signal, np.nan), "phase0_signal"

    if pd.isna(threshold):
        source = "pre_pass_std_x3"
        threshold = 3.0 * float(baseline.std(ddof=1)) if len(baseline) >= 2 else np.nan
    used = max(MIN_HIT_DB, threshold) if pd.notna(threshold) else np.nan
    is_hit = bool(drop_depth > used) if (pd.notna(drop_depth) and pd.notna(used)) else pd.NA

    return {
        "pass_id": ev["pass_id"],
        "date": ev.get("date", ""),
        "phase": ev.get("phase", ""),
        "scenario": ev.get("scenario", ""),
        "detail": ev.get("detail", ""),
        "source_file": ev["source_file"],
        "d_m": ev["d_m"],
        "side": ev["side"],
        "posture": ev["posture"],
        "notes": ev["notes"],
        "flags": ev["flags"],
        "satellite_signal": signal,
        "constellation": grp["constellation"].iloc[0],
        "satellite_id": grp["satellite_id"].iloc[0],
        "frequency_band": grp["frequency_band"].iloc[0],
        "azimuth_degrees": float(geometry["azimuth_degrees"]),
        "elevation_degrees": float(geometry["elevation_degrees"]),
        "baseline_samples": len(baseline),
        "pass_samples": len(in_pass),
        "pre_pass_median_cn0_db_hz": pre_median,
        "min_pass_cn0_db_hz": pass_min,
        "drop_depth_db": drop_depth,
        "phase0_noise_floor_db": detection_floor,
        "hit_threshold_3x_db": threshold,
        "hit_threshold_used_db": used,
        "threshold_source": source,
        "is_hit": is_hit,
    }

def build_pass_summary(labels: pd.DataFrame, per_signal: pd.DataFrame) -> pd.DataFrame:
    pass_cols = ["pass_id", "date", "phase", "scenario", "d_m", "side", "posture", "source_file", "flags"]
    per_pass = labels[pass_cols].drop_duplicates().copy()

    if per_signal.empty:
        for col in ("total_signals", "evaluable_signals", "n_hits"):
            per_pass[col] = 0
        for col in ("max_drop_db", "mean_drop_db", "mean_hit_drop_db", "pct_signals_hit"):
            per_pass[col] = np.nan
        return per_pass

    df = per_signal.copy()
    df["hit_bool"] = df["is_hit"].fillna(False).astype(bool)
    df["hit_drop_db"] = df["drop_depth_db"].where(df["hit_bool"])

    summary = (df.groupby(["source_file", "pass_id"], dropna=False)
               .agg(
                    total_signals=("satellite_signal", "count"),
                    evaluable_signals=("is_hit", "count"),
                    n_hits=("hit_bool", "sum"),
                    max_drop_db=("drop_depth_db", "max"),
                    mean_drop_db=("drop_depth_db", "mean"),
                    mean_hit_drop_db=("hit_drop_db", "mean"),
                ).reset_index())

    per_pass = per_pass.merge(summary, on=["source_file", "pass_id"], how="left")
    for col in ("total_signals", "evaluable_signals", "n_hits"):
        per_pass[col] = per_pass[col].fillna(0).astype(int)

    per_pass["pct_signals_hit"] = np.where(
        per_pass["evaluable_signals"] > 0,
        100.0 * per_pass["n_hits"] / per_pass["evaluable_signals"],
        np.nan)
    return per_pass

def build_distance_summary(per_pass: pd.DataFrame) -> pd.DataFrame:
    per_pass = per_pass.assign(has_hit=(per_pass["n_hits"] > 0) * 100.0)
    return (per_pass.groupby(["phase", "d_m"], dropna=False)
            .agg(
                passes=("pass_id", "count"),
                mean_hits_per_pass=("n_hits", "mean"),
                median_hits_per_pass=("n_hits", "median"),
                mean_max_drop_db=("max_drop_db", "mean"),
                median_max_drop_db=("max_drop_db", "median"),
                pct_passes_with_hit=("has_hit", "mean")
            ).reset_index())

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate per-signal GNSS shadow tables.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--version", default="v1", help="Label version folder")
    parser.add_argument("--window", type=float, default=20.0, help="Seconds before/after closest approach")
    parser.add_argument("--min-baseline-samples", type=int, default=8, help="minimum pre-pass samples required")
    args = parser.parse_args()

    if args.window <= 0:
        raise ValueError("--window must be positive")
    if args.min_baseline_samples < 1:
        raise ValueError("--min-baseline-samples must be at least 1")

    labels_path = LABELS_ROOT / args.version / "labels.csv"
    if not labels_path.is_file():
        raise FileNotFoundError(f"Labels not found: {labels_path}")

    all_labels = load_labels(labels_path)
    labels = all_labels[all_labels["valid"]].copy()
    if labels.empty:
        raise ValueError("No valid passes found in labels.csv")

    for col in ("date", "scenario", "detail", "notes", "flags", "side", "posture"):
        if col not in labels.columns:
            labels[col] = ""

    noise_map, floor_map = load_baseline()
    file_cache, records = {}, []
    half_window = pd.Timedelta(seconds=args.window)

    for _, ev in labels.iterrows():
        center = ev["closest_approach_utc"]
        if pd.isna(center):
            logging.warning("Skipping pass %s: missing closest approach", ev["pass_id"])
            continue

        source_file = str(ev["source_file"])
        df = load_parsed_file(PARSED_ROOT / source_file, file_cache)

        window = df[df["dt"].between(center - half_window, center + half_window)].copy()
        if window.empty:
            logging.warning("No GNSS measurements in window for %s", ev["pass_id"])
            continue
        window = remove_other_passes(window, all_labels, source_file, str(ev["pass_id"]))
        if window.empty:
            continue

        for signal, grp in window.groupby("satellite_signal", sort=True):
            records.append(calculate_signal_record(ev, signal, grp, noise_map, floor_map, args.min_baseline_samples))
    output_dir = OUTPUT_ROOT / args.version
    output_dir.mkdir(parents=True, exist_ok=True)

    per_signal = pd.DataFrame(records)
    per_signal_path = output_dir / "shadow_table_per_signal.csv"
    per_signal.round(3).to_csv(per_signal_path, index=False)
    logging.info("Saved per-signal table: %d rows -> %s", len(per_signal), per_signal_path)

    per_pass = build_pass_summary(labels, per_signal)
    per_pass_path = output_dir / "shadow_table_per_pass.csv"
    per_pass.round(3).to_csv(per_pass_path, index=False)

    by_distance = build_distance_summary(per_pass)
    by_distance_path = output_dir / "shadow_table_by_distance.csv"
    by_distance.round(3).to_csv(by_distance_path, index=False)

    logging.info("Saved pass summary: %s", per_pass_path)
    logging.info("Saved distance summary: %s", by_distance_path)
    print("\nShadow Table Summary by Phase and Distance:")
    print(by_distance.to_string(index=False))

if __name__ == "__main__":
    main()
