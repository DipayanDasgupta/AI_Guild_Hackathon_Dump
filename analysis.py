#!/usr/bin/env python3
"""
HaulMark Challenge — Secondary Analysis & Route-Level Benchmarking
===================================================================
Covers:
  1. Data exploration & sanity checks
  2. Haul cycle segmentation using analog dump switch
  3. Route-level fuel benchmark (load-zone → dump-zone pairs)
  4. Dumper / operator efficiency decomposition
  5. Daily fuel consistency validation

Run after solution.py to enrich your report.
"""

import os, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")
DATA_DIR = "data/"

# ─────────────────────────────────────────────────────────────
# A. LOAD TRAINING DATA (Jan + Feb train splits)
# ─────────────────────────────────────────────────────────────
print("Loading train parquets...")
TRAIN_FILES = [
    "telemetry_2026-01-01_2026-01-10.parquet",
    "telemetry_2026-01-11_2026-01-20.parquet",
    "telemetry_2026-02-01_2026-02-10.parquet",
    "telemetry_2026-02-11_2026-02-20.parquet",
]
df = pd.concat([
    pd.read_parquet(os.path.join(DATA_DIR, f)) for f in TRAIN_FILES
    if os.path.exists(os.path.join(DATA_DIR, f))
], ignore_index=True)

def ensure_ist(s):
    if s.dt.tz is None:
        return pd.to_datetime(s).dt.tz_localize("Asia/Kolkata")
    return s.dt.tz_convert("Asia/Kolkata")

df["ts"] = ensure_ist(df["ts"])

def assign_dpr_date(ts):
    return (ts + pd.Timedelta(hours=2)).dt.date

df["dpr_date"] = assign_dpr_date(df["ts"])
df = df.sort_values(["vehicle", "ts"])

fleet = pd.read_csv(os.path.join(DATA_DIR, "fleet.csv"))
dumper_list = fleet[fleet["fleet"] == "Dumper"]["vehicle"].tolist()
df_d = df[df["vehicle"].isin(dumper_list)].copy()

print(f"  Rows (all)   : {len(df):,}")
print(f"  Rows (dumpers): {len(df_d):,}")
print(f"  Unique dumpers: {df_d['vehicle'].nunique()}")

# ─────────────────────────────────────────────────────────────
# B. EXTRACT LABELS
# ─────────────────────────────────────────────────────────────
if "date_dpr" in df_d.columns:
    df_d["label_date"] = pd.to_datetime(df_d["date_dpr"]).dt.date
else:
    df_d["label_date"] = df_d["dpr_date"]

label_df = (
    df_d[["vehicle", "label_date", "fuel_volume"]]
    .dropna(subset=["fuel_volume"])
    .drop_duplicates(subset=["vehicle", "label_date"])
    .rename(columns={"label_date": "dpr_date"})
)
label_df["dpr_date"] = pd.to_datetime(label_df["dpr_date"])
print(f"\n  Label records: {len(label_df)}")

# ─────────────────────────────────────────────────────────────
# C. SECTION 1 — DAILY FUEL DISTRIBUTION
# ─────────────────────────────────────────────────────────────
print("\n[1] Daily Fuel Distribution")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].hist(label_df["fuel_volume"], bins=40, edgecolor="white", color="#3a86ff")
axes[0].set_xlabel("Daily Fuel Consumption (litres)")
axes[0].set_ylabel("Count")
axes[0].set_title("Distribution of Daily Fuel Consumption")

# Per-vehicle median
veh_med = label_df.groupby("vehicle")["fuel_volume"].median().sort_values()
axes[1].barh(range(len(veh_med)), veh_med.values, color="#ff6b6b")
axes[1].set_yticks(range(len(veh_med)))
axes[1].set_yticklabels(veh_med.index, fontsize=7)
axes[1].set_xlabel("Median Daily Fuel (litres)")
axes[1].set_title("Per-Vehicle Median Fuel Consumption")

plt.tight_layout()
plt.savefig("plot_fuel_distribution.png", dpi=120)
plt.close()
print("  Saved plot_fuel_distribution.png")

# ─────────────────────────────────────────────────────────────
# D. SECTION 2 — HAUL CYCLE SEGMENTATION
#
#    A haul cycle = Load → Travel (loaded) → Dump → Travel (empty) → Load
#    Dump events: analog_input_1 > 2.5 V
#    Available from March data; we use the same logic on Jan/Feb for
#    vehicles that have the signal (non-zero values).
# ─────────────────────────────────────────────────────────────
print("\n[2] Haul Cycle Segmentation")

def segment_cycles(vehicle_df):
    """
    Returns a DataFrame with one row per detected haul cycle, with:
    - cycle_start, cycle_end timestamps
    - distance_km  (Haversine sum)
    - net_lift_m   (elevation delta load→dump)
    - duration_min
    """
    df = vehicle_df.copy().sort_values("ts").reset_index(drop=True)
    dump_mask = df["analog_input_1"].fillna(0) > 2.5

    # Find dump events (rising edges only)
    dump_starts = (dump_mask & ~dump_mask.shift(1).fillna(False))
    dump_indices = df.index[dump_starts].tolist()

    if len(dump_indices) < 2:
        return pd.DataFrame()

    cycles = []
    for i in range(len(dump_indices) - 1):
        i_start = dump_indices[i]
        i_end   = dump_indices[i + 1]
        segment = df.loc[i_start:i_end]
        dist_km = segment["disthav"].fillna(0).sum() / 1000
        alt_start = df.loc[i_start, "altitude"]
        alt_end   = df.loc[i_end,   "altitude"]
        dur_min   = (df.loc[i_end, "ts"] - df.loc[i_start, "ts"]).total_seconds() / 60
        cycles.append({
            "cycle_start": df.loc[i_start, "ts"],
            "cycle_end"  : df.loc[i_end,   "ts"],
            "distance_km": dist_km,
            "net_lift_m" : alt_end - alt_start,
            "duration_min": dur_min,
        })
    return pd.DataFrame(cycles)

# Only for vehicles with dump switch data (signal > 0 somewhere)
has_dump_signal = (
    df_d.groupby("vehicle")["analog_input_1"]
    .apply(lambda x: (x.fillna(0) > 2.5).sum())
)
signal_vehicles = has_dump_signal[has_dump_signal > 0].index.tolist()
print(f"  Vehicles with dump switch signal: {len(signal_vehicles)}")

all_cycles = []
for veh in signal_vehicles:
    sub = df_d[df_d["vehicle"] == veh]
    cycles = segment_cycles(sub)
    if not cycles.empty:
        cycles["vehicle"] = veh
        all_cycles.append(cycles)

if all_cycles:
    cycles_df = pd.concat(all_cycles, ignore_index=True)
    print(f"  Total haul cycles detected: {len(cycles_df)}")
    print(f"  Cycle duration stats (min):")
    print(f"    mean={cycles_df['duration_min'].mean():.1f}  "
          f"median={cycles_df['duration_min'].median():.1f}  "
          f"max={cycles_df['duration_min'].max():.1f}")
    print(f"  Cycle distance stats (km):")
    print(f"    mean={cycles_df['distance_km'].mean():.2f}  "
          f"median={cycles_df['distance_km'].median():.2f}")

    # Save cycle summary
    cycles_df.to_csv("cycle_summary.csv", index=False)
    print("  Saved cycle_summary.csv")

    # Plot cycle duration distribution
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(cycles_df["duration_min"].clip(0, 120), bins=40, color="#06d6a0", edgecolor="white")
    ax.set_xlabel("Cycle Duration (minutes)")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of Haul Cycle Durations")
    plt.tight_layout()
    plt.savefig("plot_cycle_durations.png", dpi=120)
    plt.close()
    print("  Saved plot_cycle_durations.png")
else:
    print("  No cycles detected (check if analog_input_1 is populated)")
    cycles_df = pd.DataFrame()

# ─────────────────────────────────────────────────────────────
# E. SECTION 3 — ROUTE-LEVEL FUEL BENCHMARK
#
#    Identify route pairs from GPS clustering (simplified:
#    cluster lat/lon positions at dump events and load events).
#    Compute median fuel per trip per route pair.
# ─────────────────────────────────────────────────────────────
print("\n[3] Route-Level Fuel Benchmark (simplified)")

# For each vehicle-day, compute approximate fuel per cycle
# using: daily_fuel / n_cycles_that_day
if not cycles_df.empty:
    cycles_df["dpr_date"] = assign_dpr_date(cycles_df["cycle_start"])
    cycles_df["dpr_date"] = pd.to_datetime(cycles_df["dpr_date"])
    label_df_dt = label_df.copy()
    label_df_dt["dpr_date"] = pd.to_datetime(label_df_dt["dpr_date"])
    cycles_per_day = cycles_df.groupby(["vehicle", "dpr_date"]).size().rename("n_cycles").reset_index()
    bench = cycles_per_day.merge(label_df_dt, on=["vehicle", "dpr_date"], how="inner")
    bench = bench[bench["n_cycles"] > 0]
    bench["fuel_per_cycle"] = bench["fuel_volume"] / bench["n_cycles"]
    veh_route_bench = bench.groupby("vehicle")["fuel_per_cycle"].agg(["mean", "median", "std"])
    veh_route_bench.columns = ["mean_fuel_per_cycle", "median_fuel_per_cycle", "std_fuel_per_cycle"]
    print(veh_route_bench.to_string())
    veh_route_bench.to_csv("route_fuel_benchmark.csv")
    print("  Saved route_fuel_benchmark.csv")

# ─────────────────────────────────────────────────────────────
# F. SECTION 4 — VEHICLE / OPERATOR EFFICIENCY DECOMPOSITION
# ─────────────────────────────────────────────────────────────
print("\n[4] Vehicle Efficiency Decomposition")

# Compute daily features needed for efficiency
df_d["dt"] = (
    df_d.groupby("vehicle")["ts"]
    .transform(lambda x: x.diff().dt.total_seconds())
    .fillna(0).clip(0, 120)
)
df_d["ign_on"] = (df_d["ignition"] == 1).astype(float)
df_d["ign_sec"]  = df_d["ign_on"] * df_d["dt"]
df_d["dist_m"]   = df_d["disthav"].fillna(0).clip(0, 2000)

daily_ops = df_d.groupby(["vehicle", "dpr_date"]).agg(
    ign_hr  = ("ign_sec", lambda x: x.sum() / 3600),
    dist_km = ("dist_m",  lambda x: x.sum() / 1000),
).reset_index()
daily_ops["dpr_date"] = pd.to_datetime(daily_ops["dpr_date"])
label_df2 = label_df.copy()
label_df2["dpr_date"] = pd.to_datetime(label_df2["dpr_date"])

eff = daily_ops.merge(label_df2, on=["vehicle", "dpr_date"], how="inner")
eff = eff[eff["ign_hr"] > 0]
eff["litres_per_hr"]  = eff["fuel_volume"] / eff["ign_hr"]
eff["litres_per_km"]  = np.where(eff["dist_km"] > 0, eff["fuel_volume"] / eff["dist_km"], np.nan)

vehicle_efficiency = (
    eff.groupby("vehicle")[["litres_per_hr", "litres_per_km", "fuel_volume"]]
    .mean()
    .sort_values("litres_per_hr", ascending=False)
)
print(vehicle_efficiency.to_string())
vehicle_efficiency.to_csv("vehicle_efficiency.csv")
print("  Saved vehicle_efficiency.csv")

# ─────────────────────────────────────────────────────────────
# G. SECTION 5 — DAILY FUEL CONSISTENCY CHECK
#    Compare model's OOF predictions vs actuals at daily level
# ─────────────────────────────────────────────────────────────
print("\n[5] Daily Fuel Consistency")

oof_path = "oof_predictions.csv"
if os.path.exists(oof_path):
    oof = pd.read_csv(oof_path)
    oof["dpr_date"] = pd.to_datetime(oof["dpr_date"])

    daily_actual = oof.groupby("dpr_date")["fuel_volume"].sum()
    daily_pred   = oof.groupby("dpr_date")["oof_pred"].sum()

    fig, ax = plt.subplots(figsize=(12, 4))
    dates = daily_actual.index
    ax.plot(dates, daily_actual.values, "o-", label="Actual",    color="#3a86ff", lw=2)
    ax.plot(dates, daily_pred.values,   "s--",label="OOF Pred",  color="#ff6b6b", lw=2)
    ax.set_xlabel("Date")
    ax.set_ylabel("Total Fleet Fuel (litres)")
    ax.set_title("Daily Fleet Fuel: Actual vs OOF Predictions")
    ax.legend()
    plt.tight_layout()
    plt.savefig("plot_daily_consistency.png", dpi=120)
    plt.close()
    print("  Saved plot_daily_consistency.png")

    corr = np.corrcoef(daily_actual, daily_pred)[0, 1]
    print(f"  Daily fleet-level correlation (actual vs OOF): r = {corr:.4f}")
else:
    print("  oof_predictions.csv not found — run solution.py first")

print("\n[DONE] Secondary analysis complete.")
print("Files written:")
for f in ["plot_fuel_distribution.png", "cycle_summary.csv",
          "route_fuel_benchmark.csv", "vehicle_efficiency.csv",
          "plot_cycle_durations.png", "plot_daily_consistency.png"]:
    if os.path.exists(f):
        print(f"  ✓ {f}")
