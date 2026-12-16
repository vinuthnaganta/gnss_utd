import argparse
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
EVENT_DIR = ROOT_DIR / "1_raw_data"
PARSED_DIR = ROOT_DIR / "3_code" / "results"
SIDES = {"N": "North", "E": "East", "S": "South", "W": "West"}
WAIT_S = 10

def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

def clean_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().lower()

def folder_ok(folder, e):
    ok = f"{float(e['d_m']):g}"
    if folder.get("scenario") != ok:
        return False
    phase = folder.get("phase")
    detail = clean_text(folder.get("detail"))

    if phase == "Phase2":
        side_key = clean_text(e.get("side")).upper()
        expected_side = SIDES.get(side_key, "?").lower()
        return detail == expected_side
    if phase == "Phase3":
        posture = clean_text(e.get("posture"))
        return bool(detail) and bool(posture) and (detail in posture or posture in detail)

    return True

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1")
    ap.add_argument("--offset", type=float, default=0.0, help="seconds added to every event time")
    args = ap.parse_args()

    # load and combine all event logs
    files = sorted(EVENT_DIR.rglob("*event_log*.csv"))
    if not files:
        raise SystemExit(f"No event logs found under {EVENT_DIR}")

    dataframes = []
    for file_path in files:
        df = pd.read_csv(file_path)
        df["event_log"] = file_path.name
        df["event_log_path"] = file_path.relative_to(ROOT_DIR).as_posix()
        df["session_id"] = file_path.parent.name
        dataframes.append(df)
    ev = pd.concat(dataframes, ignore_index=True)

    missing = {"pass_id", "date", "start_utc", "end_utc", "d_m"} - set(ev.columns)
    if missing:
        raise SystemExit(f"Missing columns: {sorted(missing)}")
    dupes = ev.loc[ev['pass_id'].duplicated(), 'pass_id'].tolist()
    if dupes:
        raise SystemExit(f"duplicate pass_id: {dupes}")

    # parse timestapms
    day = ev["date"].astype(str)
    ev["event_start"] = pd.to_datetime(day + " " + ev["start_utc"].astype(str), utc=True, format="mixed")
    ev["event_end"] = pd.to_datetime(day + " " + ev["end_utc"].astype(str), utc = True, format="mixed")
    ev.loc[ev["event_end"] < ev["event_start"], "event_end"] += pd.Timedelta(days=1)

    shift = pd.Timedelta(seconds=args.offset)
    ev["event_start"] += shift
    ev["event_end"] += shift

    # index parsed files
    rows = []
    for p in sorted(PARSED_DIR.glob("Phase[1-5]*/**/*.csv")):
        rel = p.relative_to(PARSED_DIR)
        t = pd.to_datetime(pd.read_csv(p, usecols=["utc_time"])["utc_time"], utc=True, format="ISO8601")
        rows.append({
            "source_file": rel.as_posix(), "phase": rel.parts[0],
            "scenario": rel.parts[1] if len(rel.parts) > 2 else "",
            "detail": rel.parts[2] if len(rel.parts) > 3 else "",
            "log_start": t.min(), "log_end": t.max()
        })
    logs = pd.DataFrame(rows)

    # match event to parsed
    base_rows = ev.drop(columns=["event_start", "event_end"]).to_dict("records")
    out = []
    for (_, e), row in zip(ev.iterrows(), base_rows):
        in_window = (logs["log_start"] <= e["event_start"]) & (e["event_end"] <= logs["log_end"])
        matches = logs[in_window]
        flags = []

        if len(matches) == 0:
            flags.append("no_match")
        elif len(matches) > 1:
            flags.append("ambiguous")
        else:
            log = matches.iloc[0]
            if not folder_ok(log, e):
                flags.append("folder_mismatch")

            pre_wait = round((e["event_start"] - log["log_start"]).total_seconds(), 2)
            post_wait = round((log["log_end"] - e["event_end"]).total_seconds(), 2)

            if pre_wait < WAIT_S:
                flags.append("short_prewait")
            if post_wait < WAIT_S:
                flags.append("short_postwait")

            row.update({"source_file": log["source_file"], "phase": log["phase"], "scenario": log["scenario"],
                        "detail": log["detail"], "log_start_utc": iso(log["log_start"]),
                        "log_end_utc": iso(log["log_end"]),
                        "pre_wait_s": round((e["event_start"] - log["log_start"]).total_seconds(), 2),
                        "post_wait_s": round((log["log_end"] - e["event_end"]).total_seconds(), 2)})

        if "disturb" in str(e.get("notes", "")).lower():
            flags.append("disturbed")

        midpoint = e["event_start"] + (e["event_end"] - e["event_start"]) / 2
        row.update({"start_utc": iso(e["event_start"]), "end_utc": iso(e["event_end"]),
                    "closest_approach_utc": iso(midpoint)})
        row["flags"] = ";".join(flags)
        row["valid"] = not ({"no_match", "ambiguous", "folder_mismatch"} & set(flags))
        out.append(row)

    lab = pd.DataFrame(out)
    if "source_file" not in lab.columns:
        lab["source_file"] = pd.NA
    has_file = lab["source_file"].notna()
    is_shared = lab.groupby("source_file")["pass_id"].transform("count") > 1

    for i in lab.index[has_file & is_shared]:
        existing = lab.at[i, "flags"]
        lab.at[i, "flags"] = f"{existing};shared_log" if existing else "shared_log"

    dest = ROOT_DIR / "2_labels" / args.version / "labels.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    lab.to_csv(dest, index=False)

    valid_count = int(lab["valid"].sum())
    rel_dest = dest.relative_to(ROOT_DIR)
    print(f"{len(lab)} passes, {valid_count} valid, offset {args.offset:+g} s -> {rel_dest}")

    flagged = lab[lab["flags"] != ""]
    if not flagged.empty:
        summary_cols = ["pass_id", "d_m", "side", "pre_wait_s", "post_wait_s", "flags"]
        print("\nFlagged passes:")
        print(flagged.reindex(columns=summary_cols).to_string(index=False))

    active_phases = lab["phase"].dropna() if "phase" in lab else []
    matched_files = lab["source_file"].dropna() if "source_file" in lab else []
    unused = logs[logs["phase"].isin(active_phases) & ~logs["source_file"].isin(matched_files)]

    if not unused.empty:
        print("\nLogs in the labelled phases that no pass matched (aborted/extra recordings?):")
        print(unused["source_file"].to_string(index=False))

    if not lab["valid"].all():
        raise SystemExit(
            "\nERROR: some passes are not valid (no_match / ambiguous / folder_mismatch).")

if __name__ == "__main__":
    main()