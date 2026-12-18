import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from detector import (
    BASELINE_LOOKBACK_SECONDS,
    MIN_BASELINE_WINDOWS,
    WINDOW_SECONDS,
    calculate_satellite_drops,
    load_measurements,
)


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT_DIR / "3_code" / "results" / "analysis" / "shadow_tables" / "v1" / "shadow_table_per_signal.csv"
DEFAULT_PHASE0_INPUT = ROOT_DIR / "3_code" / "results" / "Phase0" / "analysis" / "baseline_noise_by_condition.csv"
DEFAULT_PHASE0_DATA_DIR = ROOT_DIR / "3_code" / "results" / "Phase0"
DEFAULT_OUTPUT = ROOT_DIR / "3_code" / "results" / "analysis" / "physics_plots"


def phase_sort_key(phase: object) -> tuple[int, object]:
    match = re.search(r"(\d+)", str(phase))
    return (int(match.group(1)) if match else 10_000, str(phase))


def numeric_order(values: pd.Series) -> list[float]:
    return sorted({float(value) for value in values.dropna()})


def safe_name(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_").lower()


def plot_phase0_elevation_by_condition(
    input_path: Path, data_dir: Path, output_dir: Path
) -> Path:
    df = pd.read_csv(input_path)
    required = {"condition", "satellite_signal"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required Phase 0 columns: {', '.join(sorted(missing))}")

    elevation_frames = []
    for condition in ("Calm", "Windy"):
        for path in sorted((data_dir / condition).glob("*.csv")):
            elevation_df = pd.read_csv(
                path,
                usecols=[
                    "constellation",
                    "satellite_id",
                    "frequency_band",
                    "elevation_degrees",
                ],
            )
            elevation_df["condition"] = condition
            elevation_df["satellite_signal"] = (
                elevation_df["constellation"].astype(str).str.upper().str.strip()
                + "-"
                + elevation_df["satellite_id"].astype(str).str.strip()
                + "-"
                + elevation_df["frequency_band"].astype(str).str.upper().str.strip()
            )
            elevation_df["elevation_degrees"] = pd.to_numeric(
                elevation_df["elevation_degrees"], errors="coerce"
            )
            elevation_frames.append(
                elevation_df.dropna(subset=["elevation_degrees"])
                .groupby(["condition", "satellite_signal"], as_index=False)[
                    "elevation_degrees"
                ]
                .median()
            )
    if not elevation_frames:
        raise FileNotFoundError(f"No Phase 0 Calm/Windy logs found in {data_dir}")

    elevations = pd.concat(elevation_frames, ignore_index=True)
    elevations = elevations.groupby(
        ["condition", "satellite_signal"], as_index=False
    )["elevation_degrees"].median()
    plot_df = df[["condition", "satellite_signal"]].merge(
        elevations, on=["condition", "satellite_signal"], how="inner"
    )
    plot_df = plot_df.dropna(subset=["condition", "elevation_degrees"])
    if plot_df.empty:
        raise ValueError("Phase 0: no baseline signals matched to elevations")

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.boxplot(
        ax=ax,
        data=plot_df,
        x="condition",
        y="elevation_degrees",
        order=["Calm", "Windy"],
        showfliers=False,
        color="lightgray",
    )
    sns.stripplot(
        ax=ax,
        data=plot_df,
        x="condition",
        y="elevation_degrees",
        order=["Calm", "Windy"],
        hue="condition",
        hue_order=["Calm", "Windy"],
        palette={"Calm": "tab:blue", "Windy": "tab:orange"},
        alpha=0.65,
        size=4,
        jitter=0.2,
        legend=False,
    )
    ax.set_xlabel("Weather condition")
    ax.set_ylabel("Elevation (degrees)")
    ax.set_title("Phase 0: Satellite elevation by weather conditions (script: physics_plot.py)")
    ax.grid(True, axis="y", alpha=0.2)
    fig.tight_layout()

    output = output_dir / "phase0_elevation_by_condition.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


def summarize_phase0_drop_depths(drops: pd.DataFrame) -> pd.DataFrame:
    """Return paired per-signal median drop depths for Calm and Windy recordings."""
    required = {"condition", "satellite_signal", "drop_depth_db"}
    missing = required.difference(drops.columns)
    if missing:
        raise ValueError(
            f"Phase 0 drops are missing columns: {', '.join(sorted(missing))}"
        )

    per_signal = (
        drops.dropna(subset=["drop_depth_db"])
        .groupby(["condition", "satellite_signal"], as_index=False)
        .agg(
            median_drop_depth_db=("drop_depth_db", "median"),
            evaluable_windows=("drop_depth_db", "count"),
        )
    )
    medians = per_signal.pivot(
        index="satellite_signal",
        columns="condition",
        values="median_drop_depth_db",
    )
    counts = per_signal.pivot(
        index="satellite_signal",
        columns="condition",
        values="evaluable_windows",
    )
    if not {"Calm", "Windy"}.issubset(medians.columns):
        raise ValueError("Phase 0 drop-depth comparison requires Calm and Windy data.")

    paired = medians[["Calm", "Windy"]].dropna()
    if paired.empty:
        raise ValueError("No satellite signals have drop depths in both conditions.")
    paired_counts = counts.reindex(paired.index)
    return pd.DataFrame({
        "satellite_signal": paired.index,
        "calm_median_drop_depth_db": paired["Calm"].round(3).to_numpy(),
        "windy_median_drop_depth_db": paired["Windy"].round(3).to_numpy(),
        "windy_minus_calm_db": (
            paired["Windy"] - paired["Calm"]
        ).round(3).to_numpy(),
        "calm_evaluable_windows": paired_counts["Calm"].astype("int64").to_numpy(),
        "windy_evaluable_windows": paired_counts["Windy"].astype("int64").to_numpy(),
    }).reset_index(drop=True)


def plot_phase0_drop_depth_by_condition(
    baseline_path: Path, data_dir: Path, output_dir: Path
) -> tuple[Path, Path]:
    """Compare matched satellite-signal median drops in Phase 0 Calm and Windy data."""
    baseline = pd.read_csv(baseline_path, encoding="utf-8-sig")
    required = {"satellite_signal"}
    if not ({"detection_floor_db", "hit_threshold_3x_db"} & set(baseline.columns)):
        required.add("detection_floor_db")
    missing = required.difference(baseline.columns)
    if missing:
        raise ValueError(
            f"Phase 0 baseline is missing columns: {', '.join(sorted(missing))}"
        )

    drop_frames = []
    for condition in ("Calm", "Windy"):
        files = sorted((data_dir / condition).glob("*.csv"))
        if not files:
            raise FileNotFoundError(
                f"No Phase 0 {condition} measurement files found in {data_dir / condition}"
            )
        for path in files:
            measurements = load_measurements(path)
            measurements["source_file"] = path.relative_to(data_dir).as_posix()
            drops = calculate_satellite_drops(
                measurements,
                baseline_thresholds=baseline,
            )
            drops["condition"] = condition
            drop_frames.append(drops[["condition", "satellite_signal", "drop_depth_db"]])

    summary = summarize_phase0_drop_depths(
        pd.concat(drop_frames, ignore_index=True)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "phase0_drop_depth_by_condition.csv"
    summary.to_csv(summary_path, index=False)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = {"Calm": "tab:blue", "Windy": "tab:orange"}
    values = [
        summary["calm_median_drop_depth_db"].to_numpy(),
        summary["windy_median_drop_depth_db"].to_numpy(),
    ]
    boxplot = ax.boxplot(
        values,
        positions=[0, 1],
        widths=0.36,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.5},
    )
    for patch, condition in zip(boxplot["boxes"], ("Calm", "Windy")):
        patch.set_facecolor(colors[condition])
        patch.set_alpha(0.35)

    rng = np.random.default_rng(42)
    offsets = rng.uniform(-0.07, 0.07, len(summary))
    for index, row in summary.iterrows():
        calm_x = offsets[index]
        windy_x = 1 + offsets[index]
        calm_drop = row["calm_median_drop_depth_db"]
        windy_drop = row["windy_median_drop_depth_db"]
        ax.plot(
            [calm_x, windy_x],
            [calm_drop, windy_drop],
            color="0.55",
            linewidth=0.7,
            alpha=0.45,
            zorder=2,
        )
        ax.scatter(
            calm_x,
            calm_drop,
            color=colors["Calm"],
            s=24,
            alpha=0.8,
            zorder=3,
        )
        ax.scatter(
            windy_x,
            windy_drop,
            color=colors["Windy"],
            s=24,
            alpha=0.8,
            zorder=3,
        )

    ax.set_xticks([0, 1], labels=["Calm", "Windy"])
    ax.set_xlabel("Phase 0 weather condition")
    ax.set_ylabel(
        f"Per-signal median C/N0 drop depth (dB)\n"
        f"{WINDOW_SECONDS}s window minimum vs prior "
        f"{BASELINE_LOOKBACK_SECONDS}s median "
        f"(at least {MIN_BASELINE_WINDOWS} baseline windows)"
    )
    ax.set_title(
        "Phase 0: Calm vs Windy drop depth\n"
        f"Matched satellite signals (n={len(summary)}; one recording per condition)"
    )
    ax.grid(True, axis="y", alpha=0.2)
    fig.tight_layout()

    output = output_dir / "phase0_drop_depth_by_condition.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output, summary_path


def summarize_phase0_hit_miss(drops: pd.DataFrame) -> pd.DataFrame:
    """Count evaluable Phase 0 satellite windows as hits or misses by condition."""
    required = {"condition", "is_hit"}
    missing = required.difference(drops.columns)
    if missing:
        raise ValueError(
            f"Phase 0 hit/miss data are missing columns: {', '.join(sorted(missing))}"
        )

    summaries = []
    for condition in ("Calm", "Windy"):
        condition_drops = drops.loc[drops["condition"].eq(condition)]
        if condition_drops.empty:
            raise ValueError(
                f"Phase 0 hit/miss comparison requires {condition} data."
            )
        evaluable = condition_drops["is_hit"].dropna().astype(bool)
        if evaluable.empty:
            raise ValueError(
                f"Phase 0 {condition} data have no evaluable satellite windows."
            )
        hits = int(evaluable.sum())
        misses = int(len(evaluable) - hits)
        evaluable_count = len(evaluable)
        summaries.append({
            "condition": condition,
            "hit_count": hits,
            "miss_count": misses,
            "unevaluable_count": len(condition_drops) - evaluable_count,
            "evaluable_windows": evaluable_count,
            "hit_rate_pct": 100.0 * hits / evaluable_count,
            "miss_rate_pct": 100.0 * misses / evaluable_count,
        })
    return pd.DataFrame(summaries)


def plot_phase0_hit_miss_by_condition(
    baseline_path: Path, data_dir: Path, output_dir: Path
) -> tuple[Path, Path]:
    """Compare Calm/Windy Phase 0 hit and miss rates using condition-specific noise floors."""
    baseline = pd.read_csv(baseline_path, encoding="utf-8-sig")
    required = {"condition", "satellite_signal"}
    if not ({"detection_floor_db", "hit_threshold_3x_db"} & set(baseline.columns)):
        required.add("detection_floor_db")
    missing = required.difference(baseline.columns)
    if missing:
        raise ValueError(
            f"Phase 0 baseline is missing columns: {', '.join(sorted(missing))}"
        )

    drop_frames = []
    for condition in ("Calm", "Windy"):
        condition_baseline = baseline.loc[baseline["condition"].eq(condition)]
        if condition_baseline.empty:
            raise ValueError(
                f"Phase 0 baseline has no noise thresholds for {condition}."
            )
        files = sorted((data_dir / condition).glob("*.csv"))
        if not files:
            raise FileNotFoundError(
                f"No Phase 0 {condition} measurement files found in {data_dir / condition}"
            )
        for path in files:
            measurements = load_measurements(path)
            measurements["source_file"] = path.relative_to(data_dir).as_posix()
            drops = calculate_satellite_drops(
                measurements,
                baseline_thresholds=condition_baseline,
            )
            drops["condition"] = condition
            drop_frames.append(drops[["condition", "is_hit"]])

    summary = summarize_phase0_hit_miss(
        pd.concat(drop_frames, ignore_index=True)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "phase0_hit_miss_by_condition.csv"
    summary.to_csv(summary_path, index=False)

    fig, ax = plt.subplots(figsize=(9, 6))
    positions = np.arange(len(summary))
    miss_rates = summary["miss_rate_pct"].to_numpy()
    hit_rates = summary["hit_rate_pct"].to_numpy()
    ax.bar(positions, miss_rates, color="tab:orange", label="Miss")
    ax.bar(
        positions,
        hit_rates,
        bottom=miss_rates,
        color="tab:blue",
        label="Hit",
    )
    for position, row in zip(positions, summary.itertuples(index=False)):
        ax.text(
            position,
            row.miss_rate_pct / 2,
            f"Miss {row.miss_rate_pct:.2f}%",
            ha="center",
            va="center",
            color="black",
            fontsize=9,
        )
        ax.text(
            position,
            102,
            f"Hit {row.hit_rate_pct:.2f}% ({row.hit_count:,})",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xticks(
        positions,
        labels=[
            f"{row.condition}\nN={row.evaluable_windows:,}"
            for row in summary.itertuples(index=False)
        ],
    )
    ax.set_ylim(0, 112)
    ax.set_xlabel("Phase 0 weather condition")
    ax.set_ylabel("Share of evaluable satellite-signal windows (%)")
    ax.set_title(
        "Phase 0 baseline: detector Hit vs Miss by weather condition (script: physics_plot.py)"
    )
    ax.grid(True, axis="y", alpha=0.2)
    fig.tight_layout()

    output = output_dir / "phase0_hit_miss_by_condition.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output, summary_path


def plot_hit_or_miss(
    phase_df: pd.DataFrame,
    phase: str,
    output_dir: Path,
    walker_height_m: float,
) -> Path:
    plot_df = phase_df[
        ["d_m", "elevation_degrees", "is_hit", "scenario", "side", "posture"]
    ].dropna(subset=["d_m", "elevation_degrees", "is_hit"]).copy()
    if plot_df.empty:
        raise ValueError(f"{phase}: no usable hit/miss rows")

    hit_status = pd.to_numeric(plot_df["is_hit"], errors="coerce").fillna(0).astype(bool)
    plot_df["hit_status"] = np.where(hit_status, "Hit", "Miss")
    distances = numeric_order(plot_df["d_m"])

    rng = np.random.default_rng(42)
    plot_df["plot_distance"] = plot_df["d_m"].astype(float) + rng.uniform(
        -0.12, 0.12, len(plot_df)
    )

    fig, ax = plt.subplots(figsize=(12, 7))
    sns.scatterplot(
        ax=ax,
        data=plot_df,
        x="plot_distance",
        y="elevation_degrees",
        hue="hit_status",
        hue_order=["Miss", "Hit"],
        palette={"Miss": "tab:orange", "Hit": "tab:blue"},
        s=32,
        alpha=0.65,
        edgecolor="white",
        linewidth=0.3,
    )

    if distances:
        curve_elevations = np.linspace(
            max(1.0, float(plot_df["elevation_degrees"].min())),
            min(89.0, float(plot_df["elevation_degrees"].max())),
            400,
        )
        curve_distances = walker_height_m / np.tan(np.radians(curve_elevations))
        ax.plot(
            curve_distances,
            curve_elevations,
            color="black",
            linewidth=2,
            label=(
                f"d_m = {walker_height_m:g} / "
                "tan(elevation_degrees)"
            ),
            zorder=3,
        )

    ax.set_xticks(distances)
    ax.set_xlim(min(distances) - 0.25, max(distances) + 0.25)
    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("Elevation (degrees)")
    ax.set_title(f"{phase}: GNSS signal hits and misses (script: physics_plot.py)")
    ax.legend(title="Hit status", loc="best")
    ax.grid(True, alpha=0.2)

    fig.tight_layout()

    output = output_dir / f"{safe_name(phase)}_hit_miss_vs_elevation.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_drop_depth(phase_df: pd.DataFrame, phase: str, output_dir: Path) -> Path:
    plot_df = phase_df[["d_m", "drop_depth_db", "scenario", "side", "posture"]].dropna(
        subset=["d_m", "drop_depth_db"]
    ).copy()
    if plot_df.empty:
        raise ValueError(f"{phase}: no usable drop-depth rows")

    distances = numeric_order(plot_df["d_m"])
    scenario_col = "posture" if plot_df["posture"].nunique(dropna=True) > 1 else None

    fig, ax = plt.subplots(figsize=(12, 7))
    boxplot_args = {
        "hue": scenario_col,
        "showfliers": False,
    }
    if scenario_col:
        boxplot_args["palette"] = "Set2"
    sns.boxplot(
        ax=ax,
        data=plot_df,
        x="d_m",
        y="drop_depth_db",
        order=distances,
        **boxplot_args,
    )
    stripplot_args = {
        "hue": scenario_col,
        "dodge": bool(scenario_col),
        "alpha": 0.25,
        "size": 3,
        "legend": False,
    }
    if scenario_col:
        stripplot_args["palette"] = "dark:#222222"
    sns.stripplot(
        ax=ax,
        data=plot_df,
        x="d_m",
        y="drop_depth_db",
        order=distances,
        **stripplot_args,
    )
    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("Drop depth (dB)")
    ax.set_title(f"{phase}: Drop depth by distance (script: physics_plot.py)")
    if scenario_col:
        ax.legend(title=scenario_col.replace("_", " ").title(), loc="best")
    ax.grid(True, axis="y", alpha=0.2)
    fig.tight_layout()

    output = output_dir / f"{safe_name(phase)}_drop_depth_vs_distance.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create Phase 0 condition plots and hit/miss and drop-depth plots "
            "for every experimental phase."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--phase0-baseline-input", type=Path, default=DEFAULT_PHASE0_INPUT)
    parser.add_argument("--phase0-data-dir", type=Path, default=DEFAULT_PHASE0_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--walker-height",
        type=float,
        default=1.524,
        help="Walker height in meters used for d_m = h / tan(elevation_degrees)",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Shadow table not found: {args.input}")
    if not args.phase0_baseline_input.exists():
        raise FileNotFoundError(f"Phase 0 baseline table not found: {args.phase0_baseline_input}")
    if not args.phase0_data_dir.exists():
        raise FileNotFoundError(f"Phase 0 data folder not found: {args.phase0_data_dir}")
    if args.walker_height <= 0:
        raise ValueError("--walker-height must be positive")

    df = pd.read_csv(args.input)
    required = {"phase", "d_m", "elevation_degrees", "is_hit", "drop_depth_db"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    args.output.mkdir(parents=True, exist_ok=True)
    plot_paths: list[Path] = [
        plot_phase0_elevation_by_condition(
            args.phase0_baseline_input,
            args.phase0_data_dir,
            args.output,
        )
    ]
    phase0_drop_plot, phase0_drop_summary = plot_phase0_drop_depth_by_condition(
        args.phase0_baseline_input,
        args.phase0_data_dir,
        args.output,
    )
    plot_paths.append(phase0_drop_plot)
    phase0_hit_miss_plot, phase0_hit_miss_summary = (
        plot_phase0_hit_miss_by_condition(
            args.phase0_baseline_input,
            args.phase0_data_dir,
            args.output,
        )
    )
    plot_paths.append(phase0_hit_miss_plot)

    phase_names = sorted(
        (str(value) for value in df["phase"].dropna().unique()),
        key=phase_sort_key,
    )
    for phase in phase_names:
        phase_df = df[df["phase"].eq(phase)].copy()
        row = {"phase": phase, "hit_miss_plot": "", "drop_depth_plot": "", "status": "ok"}
        try:
            hit_miss = plot_hit_or_miss(
                phase_df,
                phase,
                args.output,
                args.walker_height,
            )
            drop_depth = plot_drop_depth(phase_df, phase, args.output)
            row["hit_miss_plot"] = str(hit_miss)
            row["drop_depth_plot"] = str(drop_depth)
            plot_paths.extend([hit_miss, drop_depth])
        except ValueError as exc:
            row["status"] = str(exc)
        
    print(f"Created {len(plot_paths)} plots in {args.output}")
    for path in plot_paths:
        print(path)
    print(f"Phase 0 paired drop-depth data: {phase0_drop_summary}")
    print(f"Phase 0 hit/miss data: {phase0_hit_miss_summary}")


if __name__ == "__main__":
    main()
