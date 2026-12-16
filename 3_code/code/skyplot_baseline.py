import logging
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CURR_PATH = Path(__file__).resolve()
ROOT_DIR = CURR_PATH.parents[2]
RESULTS_DIR = ROOT_DIR / "3_code" / "results"

PHASE0_DIR = next((
    p for p in RESULTS_DIR.iterdir()
    if p.is_dir() and p.name.lower() == "phase0"
    ),
    RESULTS_DIR / "phase0"
)

OUTPUT_DIR = PHASE0_DIR / "analysis"
TRIM_BEG_END_SEC = 35

WINDOW_SEC = 1.0
MIN_1S_PAIRS = 30

PLOT_FREQUENCY_BANDS: set[str] | None = None
DEDUPLICATE_EPOCH_SIGNAL = True

TIME_COL = "utc_time"
CONST_COL = "constellation"
SVID_COL = "satellite_id"
BAND_COL = "frequency_band"
CN0_COL = "cn0_db_hz"
AZ_COL = "azimuth_degrees"
EL_COL = "elevation_degrees"
REQ_COLS = {TIME_COL, CONST_COL, SVID_COL, BAND_COL, CN0_COL, AZ_COL, EL_COL}

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)

def find_csv(root: Path) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(
            f"Phase 0 folder not found: {root}\n")

    files: list[Path] = []
    for path in root.rglob("*.csv"):
        try:
            path.relative_to(OUTPUT_DIR)
            continue
        except ValueError:
            pass

        if any(part.lower() in {"analysis"} for part in path.parts):
            continue
        files.append(path)
    return sorted(files)

def infer_condition(path: Path, df: pd.DataFrame) -> str:
    if "folder_scenario" in df.columns:
        vals = df["folder_scenario"].dropna().astype(str).str.strip()
        vals = vals[vals.ne("")]
        if not vals.empty:
            value = vals.mode().iloc[0]
            if value.lower() in {"calm day", "calm"}:
                return "Calm"
            if value.lower() in {"windy day", "windy"}:
                return "Windy"
            return value

    path_text = " ".join(part.lower() for part in path.parts)
    if "calm" in path_text:
        return "Calm"
    if "windy" in path_text:
        return "Windy"

    if "folder_detail" in df.columns:
        vals = df["folder_detail"].dropna().astype(str).str.strip()
        vals = vals[vals.ne("")]
        if not vals.empty:
            return vals.mode().iloc[0]

    return path.parent.name

def safe_slug(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value).strip().lower())
    return slug.strip("_") or "unknown"

def satellite_signal_key(df: pd.DataFrame) -> pd.Series:
    constellation = df[CONST_COL].astype(str).str.upper().str.strip()
    svid = df[SVID_COL].astype(str).str.strip()
    band = df[BAND_COL].astype(str).str.upper().str.strip()
    return constellation + "-" + svid + "-" + band

def load_data(files: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    skipped: list[str] = []

    for file in files:
        try:
            df = pd.read_csv(file, encoding="utf-8-sig")
        except Exception as e:
            logging.warning(f"couldn't read %s: %s", file, e)
            continue
        missing = REQ_COLS - (set(df.columns))
        if missing:
            skipped.append(f"{file} (missing {', '.join(sorted(missing))})")
            continue

        df = df.copy()
        if "source_file" not in df.columns or df["source_file"].isna().all():
            df["source_file"] = file.as_posix()
        else:
            df["source_file"] = df["source_file"].astype(str).str.strip()
        df["session_id"] = df["source_file"].apply(lambda p: Path(p).parent.name or file.parent.name)
        df["condition"] = infer_condition(file, df)

        df["dt"] = pd.to_datetime(df[TIME_COL], utc=True, errors="coerce")
        for col in (CN0_COL, AZ_COL, EL_COL, SVID_COL):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df["satellite_signal"] = satellite_signal_key(df)
        df = df.dropna(subset=["dt", CN0_COL, AZ_COL, EL_COL, SVID_COL])
        df = df[df[EL_COL].between(-5, 90) & df[AZ_COL].between(0, 360)]
        df[AZ_COL] = df[AZ_COL] % 360.0

        if DEDUPLICATE_EPOCH_SIGNAL:
            df = (
                df.sort_values(CN0_COL)
                .drop_duplicates(
                    subset=["source_file", "dt", "satellite_signal"],
                    keep="last"))
        if df.empty:
            logging.warning("no usable rows in %s", file)
            continue
        frames.append(df)

    if skipped:
        logging.warning("skipped %d csvs with incompatible cols:", len(skipped))
        for item in skipped:
            logging.warning(" %s", item)

    if not frames:
        raise ValueError("no usable parsed phase0 csvs found.")

    data = pd.concat(frames, ignore_index=True)

    if "phase" in data.columns:
        phase = data["phase"].astype(str).str.strip().str.lower()
        phase0 = data[phase.str.contains("phase\\s*0|phase0", regex=True, na=False)]
        if not phase0.empty:
            data = phase0.copy()

    if TRIM_BEG_END_SEC > 0:
        kept = []
        trim = pd.Timedelta(seconds=TRIM_BEG_END_SEC)
        for _, group in data.groupby("source_file", sort=False):
            start, end = group["dt"].min(), group["dt"].max()
            if end - start <= 2 * trim:
                logging.warning("file shorter than trim interval, keep full file: %s", group["source_file"].iloc[0])
                kept.append(group)
                continue
            group = group[(group["dt"] >= start + trim) & (group["dt"] <= end - trim)]
            if not group.empty:
                kept.append(group)
        if kept:
            data = pd.concat(kept, ignore_index=True)

    if PLOT_FREQUENCY_BANDS is not None:
        plot_data = data[
            data[BAND_COL].astype(str).str.upper().isin(
                {x.upper() for x in PLOT_FREQUENCY_BANDS}
            )
        ].copy()
    else:
        plot_data = data.copy()

    return data, plot_data

def plot_sky(session_df: pd.DataFrame, condition: str, session_name: str,
             colors: dict[str, tuple[float, float, float]]) -> Path:
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlim(0, 90)
    ax.set_yticks([0, 30, 60, 90])
    ax.set_yticklabels(["90° (zenith)", "60°", "30°", "0° (horizon)"])

    df = session_df.copy()
    df["phys_sat"] = df[CONST_COL].astype(str).str.upper().str.strip() + "-" + df[SVID_COL].astype(str).str.strip()

    for phys_sat, group in df.groupby("phys_sat"):
        group = group.sort_values("dt").drop_duplicates(subset=["dt"])
        theta = np.deg2rad(group[AZ_COL].to_numpy())
        radius = 90.0 - group[EL_COL].to_numpy()
        first_signal = group["satellite_signal"].iloc[0]
        color = colors[first_signal]

        ax.plot(theta, radius, color=color, linewidth=1.1, alpha=0.75)
        ax.scatter(theta, radius, color=[color], s=12, alpha=0.65)

        if len(group):
            ax.scatter(
                [theta[-1]], [radius[-1]], color=[color],
                s=32, edgecolors="black", linewidths=0.5, zorder=5,
            )
            ax.annotate(
                phys_sat, (theta[-1], radius[-1]),
                xytext=(4, 3), textcoords="offset points",
                fontsize=7.5, color="#111111", fontweight="bold",
            )
    ax.set_title(f"Phase 0 Sky Plot - {condition}\n{session_name}", pad=18)
    ax.grid(True, alpha=0.35)
    fig.tight_layout()

    fig.text(
        0.99,
        0.01,
        f"Generated by: 3_code/code/{CURR_PATH.name}",
        ha="right",
        va="bottom",
        fontsize=7,
        color="#555555",
        style="italic",
    )

    out = OUTPUT_DIR / f"skyplot_baseline_skyplot_{safe_slug(condition)}_{safe_slug(session_name)}.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out

def plot_cn0(session_df: pd.DataFrame, condition: str, session_name: str,
             colors: dict[str, tuple[float, float, float]]) -> Path:
    fig, ax = plt.subplots(figsize=(13,6))
    start = session_df["dt"].min()
    for sat, group in session_df.groupby("satellite_signal"):
        group = group.sort_values("dt")
        elapsed = (group["dt"] - start).dt.total_seconds() / 60.0
        ax.plot(
            elapsed,
            group[CN0_COL],
            color=colors[sat],
            linewidth=1.0,
            alpha=0.85,
            label=sat,
        )
    ax.set_xlabel("Elapsed time (minutes)")
    ax.set_ylabel("C/N0 (dB-Hz)")
    ax.set_title(f"Phase 0 C/N0 Over Time - {condition}\n{session_name}")
    ax.grid(True, alpha=0.3)
    ax.legend(
        loc="center left", bbox_to_anchor=(1.01, 0.5),
        ncol=3, fontsize=7, title="Satellite / band",
    )

    fig.text(
        0.99,
        0.01,
        f"Generated by: 3_code/code/{CURR_PATH.name}",
        ha="right",
        va="bottom",
        fontsize=7,
        color="#555555",
        style="italic",
    )

    out = OUTPUT_DIR / f"skyplot_baseline_cn0_{safe_slug(condition)}_{safe_slug(session_name)}.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out

def estimate_noise_for_group(group: pd.DataFrame) -> dict:
    group = group.sort_values("dt").copy()
    dt_s = group["dt"].diff().dt.total_seconds()
    diff_cn0 = group[CN0_COL].diff()
    diffs = diff_cn0[dt_s.between(0.8, 1.2) & diff_cn0.notna()]

    if len(diffs) >= MIN_1S_PAIRS:
        noise_std = float(diffs.std(ddof=1) / np.sqrt(2.0))
    else:
        noise_std = np.nan

    return {
        "n_observations": int(len(group)),
        "n_1s_pairs": int(len(diffs)),
        "detection_floor_db": noise_std,
        "median_cn0_db_hz": float(group[CN0_COL].median()),
        "first_utc": group["dt"].min().isoformat(),
        "last_utc": group["dt"].max().isoformat(),
    }

def calculate_baseline_tables(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    keys = [
        "condition", "session_id", "source_file",
        CONST_COL, SVID_COL, BAND_COL, "satellite_signal",
    ]

    per_session = pd.DataFrame([
        {**dict(zip(keys, k)), **estimate_noise_for_group(g)}
        for k, g in data.groupby(keys, dropna=False, sort=True)
    ])

    def summarize(group_keys: list[str]) -> pd.DataFrame:
        df = (
            per_session.groupby(group_keys, dropna=False)
            .agg(
                detection_floor_db=("detection_floor_db", "median"),
                mean_session_noise_db=("detection_floor_db", "mean"),
                sessions=("session_id", "nunique"),
                valid_1s_pairs=("n_1s_pairs", "sum"),
                median_cn0_db_hz=("median_cn0_db_hz", "median"),
            )
            .reset_index()
        )
        df["hit_threshold_3x_db"] = 3.0 * df["detection_floor_db"].clip(lower=0.15)
        return df

    per_condition = summarize(["condition", CONST_COL, SVID_COL, BAND_COL, "satellite_signal"])
    overall = summarize([CONST_COL, SVID_COL, BAND_COL, "satellite_signal"])
    return per_session, per_condition, overall

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logging.info("Project root: %s", ROOT_DIR)
    logging.info("Phase 0 input: %s", PHASE0_DIR)
    logging.info("Output folder: %s", OUTPUT_DIR)

    csv_files = find_csv(PHASE0_DIR)
    logging.info("found %d csv files", len(csv_files))

    data, plot_data = load_data(csv_files)

    cmap = plt.get_cmap("tab20")
    colors = {sat: cmap(i % 20)[:3] for i, sat in enumerate(sorted(data["satellite_signal"].unique()))}

    plot_groups = plot_data.groupby(
        ["condition", "source_file", "session_id"],
        dropna=False, sort=True
    )
    plot_count = 0
    for (condition, source_file, session_id), group in plot_groups:
        if group.empty:
            continue
        session_name = Path(source_file).stem
        plot_sky(group, str(condition), session_name, colors)
        plot_cn0(group, str(condition), session_name, colors)
        plot_count += 2

    per_session, per_condition, overall = calculate_baseline_tables(data)

    per_session.to_csv(OUTPUT_DIR / "baseline_noise_per_session.csv", index=False)
    per_condition.to_csv(OUTPUT_DIR / "baseline_noise_by_condition.csv", index=False)
    overall.to_csv(OUTPUT_DIR / "baseline_noise_overall.csv", index=False)

    summary = {
        "input_csv_files": len(csv_files),
        "usable_rows": int(len(data)),
        "source_sessions": int(data["source_file"].nunique()),
        "conditions": ", ".join(sorted(data["condition"].astype(str).unique())),
        "plot_count": plot_count,
        "signals_with_valid_1s_noise": int(
            per_session["detection_floor_db"].notna().sum()
        ),
        "signals_without_valid_1s_noise": int(
            per_session["detection_floor_db"].isna().sum()
        ),
        "trim_edge_seconds": TRIM_BEG_END_SEC,
        "window_seconds": WINDOW_SEC,
        "minimum_samples_per_window": MIN_1S_PAIRS,
    }
    pd.Series(summary, name="value").to_csv(
        OUTPUT_DIR / "analysis_summary.csv", header=True
    )

    logging.info("saved %d plots.", plot_count)
    logging.info("saved baseline tables to %s", OUTPUT_DIR)
    logging.info(
        "valid 1-second noise estimates: %d / %d signal-session groups.",
        per_session["detection_floor_db"].notna().sum(),
        len(per_session),
    )

if __name__ == "__main__":
    main()