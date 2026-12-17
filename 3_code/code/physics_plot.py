import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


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
            "Create a Phase 0 elevation plot and hit/miss and drop-depth "
            "plots for every experimental phase."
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


if __name__ == "__main__":
    main()
