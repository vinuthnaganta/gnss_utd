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
DEFAULT_OUTPUT = ROOT_DIR / "3_code" / "results" / "analysis" / "physics_plots"


def phase_sort_key(phase: object) -> tuple[int, object]:
    match = re.search(r"(\d+)", str(phase))
    return (int(match.group(1)) if match else 10_000, str(phase))


def numeric_order(values: pd.Series) -> list[float]:
    return sorted({float(value) for value in values.dropna()})


def safe_name(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_").lower()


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
        style="posture" if plot_df["posture"].nunique(dropna=True) > 1 else "side",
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
    ax.set_xlabel("Distance (m; points slightly jittered horizontally)")
    ax.set_ylabel("Elevation (degrees)")
    ax.set_title(f"{phase}: GNSS signal hits and misses")
    ax.legend(title="Status / marker", loc="best")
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
    scenario_col = (
        "posture"
        if plot_df["posture"].nunique(dropna=True) > 1
        else "side"
        if plot_df["side"].nunique(dropna=True) > 1
        else "scenario"
    )

    fig, ax = plt.subplots(figsize=(12, 7))
    sns.boxplot(
        ax=ax,
        data=plot_df,
        x="d_m",
        y="drop_depth_db",
        order=distances,
        hue=scenario_col,
        showfliers=False,
        palette="Set2",
    )
    sns.stripplot(
        ax=ax,
        data=plot_df,
        x="d_m",
        y="drop_depth_db",
        order=distances,
        hue=scenario_col,
        dodge=True,
        palette="dark:#222222",
        alpha=0.25,
        size=3,
        legend=False,
    )
    ax.set_xlabel("Distance (m)")
    ax.set_ylabel("Drop depth (dB)")
    ax.set_title(f"{phase}: Drop depth by distance")
    ax.legend(title=scenario_col.replace("_", " ").title(), loc="best")
    ax.grid(True, axis="y", alpha=0.2)
    fig.tight_layout()

    output = output_dir / f"{safe_name(phase)}_drop_depth_vs_distance.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create hit/miss and drop-depth plots for every experimental phase."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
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
    if args.walker_height <= 0:
        raise ValueError("--walker-height must be positive")

    df = pd.read_csv(args.input)
    required = {"phase", "d_m", "elevation_degrees", "is_hit", "drop_depth_db"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    args.output.mkdir(parents=True, exist_ok=True)
    plot_paths: list[Path] = []
    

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
