import argparse
import logging
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
SCRIPT_NAME = Path(__file__).name
PARSED_ROOT = ROOT_DIR / "3_code" / "results"
LABELS_ROOT = ROOT_DIR / "2_labels"
OUTPUT_ROOT = ROOT_DIR / "3_code" / "results" / "analysis" / "event_aligned_plots"
BASELINE_ROOT = ROOT_DIR / "3_code" / "results" / "Phase0" / "analysis"

REQ_LAB_COLS = {"pass_id", "source_file", "closest_approach_utc", "start_utc", "end_utc"}
REQ_PAR_COLS = {"utc_time", "constellation", "satellite_id", "frequency_band","cn0_db_hz", "elevation_degrees"}

def parse_utc(series):
    return pd.to_datetime(series, utc=True, errors="coerce", format="mixed")

def safe_name(value):
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(value))

def load_labels(path, include_invalid=False):
    labels = pd.read_csv(path, encoding="utf-8-sig")
    labels.columns = labels.columns.str.strip()

    missing = REQ_LAB_COLS - set(labels.columns)
    if missing:
        raise ValueError(f"labels.csv is missing columns: {sorted(missing)}")

    if not include_invalid and "valid" in labels.columns:
        is_valid = labels["valid"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
        labels = labels[is_valid].copy()

    for col in ("closest_approach_utc", "start_utc", "end_utc"):
        labels[col] = parse_utc(labels[col])

    labels = labels.dropna(subset=["pass_id", "source_file", "closest_approach_utc", "start_utc", "end_utc"])

    dupes = labels.loc[labels["pass_id"].duplicated(), "pass_id"].tolist()
    if dupes:
        raise ValueError(f"duplicated pass_ids in labels: {dupes}")

    return labels

def resolve_parser_file(source_file):
    path = PARSED_ROOT / str(source_file)
    if not path.is_file():
        raise FileNotFoundError(f"parser csv not found for source file: {path}")
    return path

def make_signal_key(df):
    parts = [
        df["constellation"].astype(str).str.strip().str.upper(),
        df["satellite_id"].astype(str).str.strip(),
        df["frequency_band"].astype(str).str.strip().str.upper(),
    ]
    return parts[0].str.cat(parts[1:], sep="-")

def load_baseline_thresholds(path):
    if not path.is_file():
        raise FileNotFoundError(f"Phase 0 baseline table not found: {path}")
    baseline = pd.read_csv(path, encoding="utf-8-sig")
    required = {"satellite_signal", "detection_floor_db"}
    missing = required - set(baseline.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    baseline["detection_floor_db"] = pd.to_numeric(
        baseline["detection_floor_db"], errors="coerce"
    )
    baseline = baseline.dropna(subset=["detection_floor_db"])
    return (
        baseline.assign(
            satellite_signal=baseline["satellite_signal"]
            .astype(str)
            .str.strip()
            .str.upper(),
            hit_threshold_db=3.0 * baseline["detection_floor_db"],
        )
        .groupby("satellite_signal")["hit_threshold_db"]
        .median()
        .to_dict()
    )

def make_pass_plot(label,window_s,output_dir,min_baseline_samples,baseline_thresholds,only_hits=True):
    pass_id = str(label["pass_id"])
    parser_path = resolve_parser_file(label["source_file"])

    data = pd.read_csv(parser_path, encoding="utf-8-sig")
    data.columns = data.columns.str.strip()

    missing = REQ_PAR_COLS - set(data.columns)
    if missing:
        raise ValueError(f"{parser_path} is missing columns: {sorted(missing)}")

    data["dt"] = parse_utc(data["utc_time"])
    for col in ("cn0_db_hz", "elevation_degrees"):
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=["dt", "cn0_db_hz", "elevation_degrees"])
    if data.empty:
        logging.warning("%s: no usable parser observations", pass_id)
        return None
    data["signal"] = make_signal_key(data)

    closest = label["closest_approach_utc"]
    pass_start = label["start_utc"]
    pass_end = label["end_utc"]
    left = closest - pd.Timedelta(seconds=window_s)
    right = closest + pd.Timedelta(seconds=window_s)

    plot_data = data[data["dt"].between(left, right)].copy()
    if plot_data.empty:
        logging.warning("%s: no observations in +/- %.1f s window", pass_id, window_s)
        return None
    plot_data["t_rel_s"] = (plot_data["dt"] - closest).dt.total_seconds()

    summaries = []
    for signal, group in plot_data.groupby("signal", sort=True):
        group = group.sort_values("dt")
        base = group.loc[group["dt"] < pass_start, "cn0_db_hz"]

        if len(base) < min_baseline_samples:
            logging.warning("%s / %s: only %d baseline samples (minimum %d); skipping signal",
                pass_id, signal, len(base), min_baseline_samples)
            continue

        baseline_median = float(base.median())
        baseline_noise = float(base.std(ddof=1)) if len(base) >= 2 else float("nan")
        group["relative_cn0_db"] = group["cn0_db_hz"] - baseline_median

        in_pass = group.loc[group["dt"].between(pass_start, pass_end), "cn0_db_hz"]
        drop_depth = 0.0 if in_pass.empty else max(0.0, float(baseline_median - in_pass.min()))
        hit_threshold = baseline_thresholds.get(signal, float("nan"))
        is_hit = bool(pd.notna(hit_threshold) and drop_depth > hit_threshold)

        summaries.append({
            "signal": signal,
            "group": group,
            "baseline_median_cn0_db_hz": baseline_median,
            "baseline_noise_std_db": baseline_noise,
            "baseline_samples": int(len(base)),
            "median_elevation_deg": float(group["elevation_degrees"].median()),
            "drop_depth_db": drop_depth,
            "hit_threshold_db": hit_threshold,
            "threshold_source": (
                "phase0_noise_3sigma" if pd.notna(hit_threshold) else "missing_phase0_noise"
            ),
            "is_hit": is_hit
        })
    if not summaries:
        logging.warning("%s: no signals had enough pre pass baseline samples", pass_id)
        return None

    all_signal_count = len(summaries)
    qa_base = {
        "pass_id": pass_id,
        "source_file": str(label["source_file"]),
        "signals_in_window": int(plot_data["signal"].nunique()),
        "signals_meeting_baseline": all_signal_count,
        "window_start_utc": left.isoformat(),
        "window_end_utc": right.isoformat()
    }

    if only_hits:
        summaries = [item for item in summaries if item["is_hit"]]
        if not summaries:
            logging.warning("%s: no signals exceeded 3x baseline noise; no hit-only plot saved", pass_id)
            return {
                **qa_base,
                "plot_path": "",
                "signals_plotted": 0,
                "hit_signals": 0,
                "baseline_rule": "pre-pass median; hit if drop > 3x Phase 0 1-second noise std",
                "status": (
                    "no_baseline_threshold"
                    if not any(pd.notna(item["hit_threshold_db"]) for item in summaries)
                    else "no_hits"
                ),
            }

    cmap = plt.get_cmap("turbo")
    norm = mpl.colors.Normalize(vmin=0, vmax=90)
    fig, ax = plt.subplots(figsize=(12, 6.5))

    for item in summaries:
        elev = item["median_elevation_deg"]
        drop = item["drop_depth_db"]
        group = item["group"]
        is_hit = item["is_hit"] or (item["drop_depth_db"] >= 2.5)
        ax.plot(
            group["t_rel_s"],
            group["relative_cn0_db"],
            color=cmap(norm(elev)),
            linewidth=1.9 if is_hit else 0.9,
            alpha=0.95 if is_hit else 0.30,
            zorder=3 if is_hit else 1,
            marker=".",
            markersize=3 if is_hit else 0,
            label=f"{item['signal']} | elev {elev:.0f}° | drop {drop:.1f} dB",
        )
    pass_start_rel = (pass_start - closest).total_seconds()
    pass_end_rel = (pass_end - closest).total_seconds()
    ax.axvspan(pass_start_rel, pass_end_rel, alpha=0.12, color="grey", label="logged pass")
    ax.axvline(0, color="black", linewidth=1, linestyle="--", label="closest approach")

    dist = label.get("d_m", label.get("scenario", ""))
    title = (
        f"{pass_id} | {label.get('phase', '')} | d={dist} m | "
        f"side={label.get('side', '')} | posture={label.get('posture', '')}"
    )
    ax.set(
        xlim=(-window_s, window_s),
        xlabel="Time relative to closest approach (s)",
        ylabel="C/N0 relative to pre-pass median (dB)",
        title=title,
    )
    ax.grid(True, alpha=0.25)

    cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.02)
    cbar.set_label("Median satellite elevation in plotted window (degrees)")

    fig.text(
        0.99,
        0.01,
        f"Generated by: 3_code/code/{SCRIPT_NAME}",
        ha="right",
        va="bottom",
        fontsize=7,
        color="#555555",
        style="italic",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"event_aligned_plots_{safe_name(pass_id)}.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    return {
        **qa_base,
        "plot_path": str(out_path.relative_to(ROOT_DIR)),
        "signals_plotted": len(summaries),
        "hit_signals": sum(item["is_hit"] for item in summaries),
        "baseline_rule": "pre-pass median; hit if drop > 3x Phase 0 1-second noise std",
        "status": "ok",
    }

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Generate event aligned GNSS C/N0 plots.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--version", default="v2", help="Label version folder")
    parser.add_argument("--window", type=float, default=20.0, help="Seconds before/after closest approach")
    parser.add_argument("--min-baseline-samples", type=int, default=8, help="Minimum pre-pass observations per signal")
    parser.add_argument("--include-invalid", action="store_true", help="Include passes marked invalid in labels.csv")
    parser.add_argument("--all-satellites", action="store_true", default=True, help="Plot all signals, not just hit signals (>3x noise)")
    parser.add_argument("--limit", type=int, default=0, help="Process only first N passes (0 = all)")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=BASELINE_ROOT / "baseline_noise_per_session.csv",
        help="Per-session Phase 0 noise statistics",
    )
    args = parser.parse_args()

    baseline_thresholds = load_baseline_thresholds(args.baseline)
    labels_path = LABELS_ROOT / args.version / "labels.csv"
    if not labels_path.is_file():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    labels = load_labels(labels_path, include_invalid=args.include_invalid)
    if args.limit > 0:
        labels = labels.head(args.limit)

    output_dir = OUTPUT_ROOT / args.version
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.info("Processing %d passes from %s -> %s", len(labels), labels_path, output_dir)

    qa_rows, failures = [], []
    for _, label in labels.iterrows():
        try:
            qa = make_pass_plot(
                label,
                window_s=args.window,
                output_dir=output_dir,
                min_baseline_samples=args.min_baseline_samples,
                baseline_thresholds=baseline_thresholds,
                only_hits=not args.all_satellites,
            )
            if qa is not None:
                qa_rows.append(qa)
        except Exception as exc:
            logging.exception("Failed pass %s", label.get("pass_id", "?"))
            failures.append({
                "pass_id": label.get("pass_id", ""),
                "source_file": label.get("source_file", ""),
                "error": str(exc),
            })

    qa_path = output_dir / "plot_qa.csv"
    pd.DataFrame(qa_rows).to_csv(qa_path, index=False)
    if failures:
        pd.DataFrame(failures).to_csv(output_dir / "plot_failures.csv", index=False)

    plots_created = sum(row.get("status") == "ok" for row in qa_rows)
    logging.info("Created %d plots; %d failures; QA saved", plots_created, len(failures))

if __name__ == "__main__":
    main()