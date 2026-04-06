#!/usr/bin/env python3
"""
HaulMark Challenge — Dumper Fuel Consumption Prediction
=======================================================
Top-tier end-to-end pipeline.

Run:
    python solution.py

Outputs:
    submission.csv   — Kaggle-format predictions (id, predicted_fuel_value)
    oof_predictions.csv — Out-of-fold CV diagnostics

Strategy
--------
1. Assign correct DPR day boundaries (22:00 prev → 21:59 curr, IST).
2. Extract ground-truth labels from repeated DPR columns in training rows.
3. Engineer rich daily features per (vehicle, dpr_date):
   - Time-weighted operational hours (ignition, moving, idle)
   - Distance (sum of disthav, cumdist delta)
   - Elevation profile (ascent, descent, net lift, std)
   - Speed statistics (mean, max, std, percentiles, weighted avg)
   - Dump event count (analog_input_1 > 2.5 V)
   - Heading variability (road curvature proxy)
   - Accelerometer stats (driving behaviour / road roughness)
   - Stop-go count (number of full stops while ignition-on)
   - Refueling events per day (from RFID data)
4. Encode vehicle identity and add fleet metadata (tank capacity).
5. Add vehicle-level historical statistics as cross-feature.
6. Train LightGBM with GroupKFold CV (groups = vehicle).
7. Blend 5-fold predictions, apply non-negative clipping, map to id_mapping.
"""

import os, sys, warnings
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")
pd.options.display.max_columns = 50

# ─────────────────────────────────────────────────────────────
# CONFIG  —  change DATA_DIR if your files live elsewhere
# ─────────────────────────────────────────────────────────────
DATA_DIR = "data/"

TRAIN_FILES = [
    "telemetry_2026-01-01_2026-01-10.parquet",
    "telemetry_2026-01-11_2026-01-20.parquet",
    "telemetry_2026-02-01_2026-02-10.parquet",
    "telemetry_2026-02-11_2026-02-20.parquet",
]
TEST_FILES = [
    "telemetry_2026-01-21_2026-01-31.parquet",
    "telemetry_2026-02-21_2026-02-28.parquet",
]

LGB_PARAMS = dict(
    objective       = "regression",
    metric          = "rmse",
    num_leaves      = 127,
    learning_rate   = 0.01,
    n_estimators    = 12000,
    feature_fraction= 0.80,
    bagging_fraction= 0.80,
    bagging_freq    = 5,
    reg_alpha       = 0.05,
    reg_lambda      = 0.10,
    min_child_samples = 4,
    verbose         = -1,
    random_state    = 42,
)

# ─────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1 — Loading raw data")
print("=" * 60)

def load_parquets(files, data_dir):
    dfs = []
    for f in files:
        path = os.path.join(data_dir, f)
        if os.path.exists(path):
            dfs.append(pd.read_parquet(path))
        else:
            print(f"  WARNING: {path} not found, skipping.")
    if not dfs:
        raise FileNotFoundError("No parquet files found. Check DATA_DIR.")
    return pd.concat(dfs, ignore_index=True)

train_raw = load_parquets(TRAIN_FILES, DATA_DIR)
test_raw  = load_parquets(TEST_FILES,  DATA_DIR)

id_map  = pd.read_csv(os.path.join(DATA_DIR, "id_mapping.csv"))
fleet   = pd.read_csv(os.path.join(DATA_DIR, "fleet.csv"))

refuel_path = os.path.join(DATA_DIR, "rfid_refuels_2026-01-01_2026-02-28.parquet")
refuels = pd.read_parquet(refuel_path) if os.path.exists(refuel_path) else pd.DataFrame()

print(f"  Train rows : {len(train_raw):>10,}")
print(f"  Test rows  : {len(test_raw):>10,}")
print(f"  Refuel rows: {len(refuels):>10,}")
print(f"  Fleet rows : {len(fleet):>10,}")
print(f"  ID map rows: {len(id_map):>10,}")

# ─────────────────────────────────────────────────────────────
# 2. TIMESTAMP NORMALISATION  →  IST
# ─────────────────────────────────────────────────────────────
print("\nSTEP 2 — Normalising timestamps to IST")

def ensure_ist(series):
    if series.dt.tz is None:
        return pd.to_datetime(series).dt.tz_localize("Asia/Kolkata")
    return series.dt.tz_convert("Asia/Kolkata")

train_raw["ts"] = ensure_ist(train_raw["ts"])
test_raw["ts"]  = ensure_ist(test_raw["ts"])

if not refuels.empty:
    ts_col = "ts" if "ts" in refuels.columns else refuels.columns[0]
    if refuels[ts_col].dt.tz is None:
        refuels[ts_col] = (
            pd.to_datetime(refuels[ts_col])
            .dt.tz_localize("UTC")
            .dt.tz_convert("Asia/Kolkata")
        )
    else:
        refuels[ts_col] = refuels[ts_col].dt.tz_convert("Asia/Kolkata")
    refuels.rename(columns={ts_col: "ts"}, inplace=True)

# ─────────────────────────────────────────────────────────────
# 3. DPR DATE ASSIGNMENT
#    Day boundary: 22:00 IST (prev calendar day) → 21:59 IST
#    Shift forward 2 h so 22:00 becomes 00:00 of next day.
# ─────────────────────────────────────────────────────────────
def assign_dpr_date(ts_series):
    shifted = ts_series + pd.Timedelta(hours=2)
    return shifted.dt.date

train_raw["dpr_date"] = assign_dpr_date(train_raw["ts"])
test_raw["dpr_date"]  = assign_dpr_date(test_raw["ts"])
if not refuels.empty:
    refuels["dpr_date"] = assign_dpr_date(refuels["ts"])

# ─────────────────────────────────────────────────────────────
# 4. EXTRACT GROUND-TRUTH LABELS
#    In training parquets the DPR values (incl. fuel_volume = daily
#    consumption in litres) are repeated for every row in that
#    vehicle-day window.  Extract unique (vehicle, dpr_date) → label.
# ─────────────────────────────────────────────────────────────
print("\nSTEP 3 — Extracting labels from training DPR columns")

DPR_COLS = [
    "fuel_volume", "prod_hr_dpr", "idle_hr_dpr", "km_dpr",
    "tonnage", "hmr_dpr", "total_trip", "maint_hr_dpr", "bd_hr_dpr",
]
AVAILABLE_DPR = [c for c in DPR_COLS if c in train_raw.columns]

# Use date_dpr if present (authoritative), otherwise use our computed dpr_date
if "date_dpr" in train_raw.columns:
    train_raw["label_date"] = pd.to_datetime(train_raw["date_dpr"]).dt.date
else:
    train_raw["label_date"] = train_raw["dpr_date"]

label_df = (
    train_raw[["vehicle", "label_date"] + AVAILABLE_DPR]
    .dropna(subset=["fuel_volume"])
    .drop_duplicates(subset=["vehicle", "label_date"])
    .rename(columns={"label_date": "dpr_date"})
    .reset_index(drop=True)
)
label_df["dpr_date"] = pd.to_datetime(label_df["dpr_date"])

print(f"  Label records   : {len(label_df):>6,}")
print(f"  Unique vehicles : {label_df['vehicle'].nunique():>6,}")
print(f"  fuel_volume stats:")
print(f"    mean={label_df['fuel_volume'].mean():.1f}  "
      f"std={label_df['fuel_volume'].std():.1f}  "
      f"min={label_df['fuel_volume'].min():.1f}  "
      f"max={label_df['fuel_volume'].max():.1f}")

# ─────────────────────────────────────────────────────────────
# 5. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────
print("\nSTEP 4 — Engineering daily telemetry features")

def compute_stop_count(grp):
    """Number of times speed drops to ≤2 km/h from above 5 km/h while ignition=ON."""
    ign_on  = grp["ignition"].fillna(0) == 1
    was_moving = (grp["speed"].shift(1).fillna(0) > 5) & ign_on
    now_stopped = (grp["speed"] <= 2) & ign_on
    return int((was_moving & now_stopped).sum())

def engineer_features(df, label="dataset"):
    df = df.copy().sort_values(["vehicle", "ts"])

    # ── time delta per vehicle (cap 2 min to exclude long silent gaps) ──
    df["dt"] = (
        df.groupby("vehicle")["ts"]
        .transform(lambda x: x.diff().dt.total_seconds())
        .fillna(0).clip(0, 120)
    )

    # ── altitude changes ─────────────────────────────────────────────────
    df["alt_chg"]  = df.groupby("vehicle")["altitude"].diff().fillna(0)
    df["ascent"]   = df["alt_chg"].clip(lower=0)
    df["descent"]  = (-df["alt_chg"]).clip(lower=0)

    # ── operational state flags ─────────────────────────────────────────
    df["ign"]       = (df["ignition"] == 1).astype(float)
    df["moving"]    = ((df["speed"] > 2)  & (df["ignition"] == 1)).astype(float)
    df["idle"]      = ((df["speed"] <= 2) & (df["ignition"] == 1)).astype(float)
    df["high_spd"]  = ((df["speed"] > 30) & (df["ignition"] == 1)).astype(float)
    df["dump_evt"]  = (df["analog_input_1"].fillna(0) > 2.5).astype(float)

    # ── time-weighted seconds ────────────────────────────────────────────
    for col in ["ign", "moving", "idle", "high_spd"]:
        df[f"{col}_sec"] = df[col] * df["dt"]

    # ── distance: clip per-row noise ─────────────────────────────────────
    df["dist_m"] = df["disthav"].fillna(0).clip(0, 2000)

    # ── heading change (curvature proxy) ─────────────────────────────────
    raw_hchg = df.groupby("vehicle")["angle"].diff().fillna(0).abs()
    df["hchg"] = raw_hchg.apply(lambda x: min(x, 360 - x))

    # ── cumdist daily range (alt distance estimate) ───────────────────────
    df["cumdist"] = df["cumdist"].fillna(0)

    key = ["vehicle", "dpr_date"]
    pct = lambda p: (lambda x: float(np.percentile(x, p)))

    agg = df.groupby(key).agg(
        # coverage
        n_rows          = ("ts",        "count"),
        total_dt_sec    = ("dt",        "sum"),
        # operational time (seconds, convert to hours below)
        ign_sec         = ("ign_sec",   "sum"),
        moving_sec      = ("moving_sec","sum"),
        idle_sec        = ("idle_sec",  "sum"),
        high_spd_sec    = ("high_spd_sec", "sum"),
        # distance
        dist_m_sum      = ("dist_m",    "sum"),
        cumdist_max     = ("cumdist",   "max"),
        cumdist_min     = ("cumdist",   "min"),
        # altitude
        alt_mean        = ("altitude",  "mean"),
        alt_std         = ("altitude",  lambda x: x.std() if len(x) > 1 else 0.0),
        alt_min         = ("altitude",  "min"),
        alt_max         = ("altitude",  "max"),
        total_ascent    = ("ascent",    "sum"),
        total_descent   = ("descent",   "sum"),
        # speed
        spd_mean        = ("speed",     "mean"),
        spd_std         = ("speed",     lambda x: x.std() if len(x) > 1 else 0.0),
        spd_max         = ("speed",     "max"),
        spd_p25         = ("speed",     pct(25)),
        spd_p75         = ("speed",     pct(75)),
        # dump events
        n_dumps         = ("dump_evt",  "sum"),
        # heading variability
        hchg_sum        = ("hchg",      "sum"),
        hchg_mean       = ("hchg",      "mean"),
        # accelerometer
        ax_std          = ("axis_x",    lambda x: x.std() if len(x) > 1 else 0.0),
        ay_std          = ("axis_y",    lambda x: x.std() if len(x) > 1 else 0.0),
        az_mean         = ("axis_z",    "mean"),
        az_std          = ("axis_z",    lambda x: x.std() if len(x) > 1 else 0.0),
    ).reset_index()

    # ── stop-go count per vehicle-day (expensive; subsample to ~1 row/min) ──
    df_sub = df[df["ignition"] == 1].copy()
    if not df_sub.empty:
        stop_counts = (
            df_sub.groupby(key)
            .apply(compute_stop_count)
            .rename("stop_count")
            .reset_index()
        )
        agg = agg.merge(stop_counts, on=key, how="left")
    else:
        agg["stop_count"] = 0
    agg["stop_count"] = agg["stop_count"].fillna(0)

    # ── derived ratios ───────────────────────────────────────────────────
    agg["ign_hr"]     = agg["ign_sec"]      / 3600
    agg["moving_hr"]  = agg["moving_sec"]   / 3600
    agg["idle_hr"]    = agg["idle_sec"]     / 3600
    agg["high_spd_hr"]= agg["high_spd_sec"] / 3600

    agg["dist_km"]    = agg["dist_m_sum"]   / 1000
    agg["cumdist_km"] = agg["cumdist_max"]  - agg["cumdist_min"]  # daily km from odometer
    agg["net_lift"]   = agg["total_ascent"] - agg["total_descent"]
    agg["alt_range"]  = agg["alt_max"]      - agg["alt_min"]

    eps = 1e-6
    agg["idle_ratio"]     = agg["idle_hr"]    / (agg["ign_hr"]    + eps)
    agg["moving_ratio"]   = agg["moving_hr"]  / (agg["ign_hr"]    + eps)
    agg["km_per_ign_hr"]  = agg["dist_km"]    / (agg["ign_hr"]    + eps)
    agg["ascent_per_km"]  = agg["total_ascent"]/ (agg["dist_km"]  + eps)
    agg["dumps_per_hr"]   = agg["n_dumps"]    / (agg["ign_hr"]    + eps)
    agg["stops_per_hr"]   = agg["stop_count"] / (agg["ign_hr"]    + eps)

    # speed when moving (weighted by dt) — approximate via overall stats
    agg["spd_iqr"]        = agg["spd_p75"] - agg["spd_p25"]

    print(f"  {label}: {len(agg)} vehicle-day records from {agg['vehicle'].nunique()} vehicles")
    return agg.fillna(0)

train_feat = engineer_features(train_raw, "TRAIN")
test_feat  = engineer_features(test_raw,  "TEST ")

# ─────────────────────────────────────────────────────────────
# 6. REFUELING FEATURES
# ─────────────────────────────────────────────────────────────
print("\nSTEP 5 — Adding refueling features")

def aggregate_refuels(refuels_df):
    if refuels_df.empty:
        return pd.DataFrame(columns=["vehicle", "dpr_date", "refuel_qty", "n_refuels"])
    r = refuels_df.copy()
    # Find the quantity column (whatever it's called)
    num_cols = r.select_dtypes(include="number").columns.tolist()
    qty_col  = next(
        (c for c in num_cols if any(k in c.lower() for k in ["qty", "fuel", "liter", "vol", "amount"])),
        num_cols[0] if num_cols else None
    )
    if qty_col is None or "vehicle" not in r.columns:
        return pd.DataFrame(columns=["vehicle", "dpr_date", "refuel_qty", "n_refuels"])
    out = r.groupby(["vehicle", "dpr_date"]).agg(
        refuel_qty = (qty_col, "sum"),
        n_refuels  = (qty_col, "count"),
    ).reset_index()
    out["dpr_date"] = pd.to_datetime(out["dpr_date"])
    return out

refuel_agg = aggregate_refuels(refuels)
print(f"  Refuel agg records: {len(refuel_agg)}")

def attach_refuels(feat_df, refuel_agg):
    feat_df["dpr_date"] = pd.to_datetime(feat_df["dpr_date"])
    merged = feat_df.merge(refuel_agg, on=["vehicle", "dpr_date"], how="left")
    merged["refuel_qty"] = merged["refuel_qty"].fillna(0)
    merged["n_refuels"]  = merged["n_refuels"].fillna(0)
    return merged

train_feat = attach_refuels(train_feat, refuel_agg)
test_feat  = attach_refuels(test_feat,  refuel_agg)

# ─────────────────────────────────────────────────────────────
# 7. MERGE LABELS & METADATA
# ─────────────────────────────────────────────────────────────
print("\nSTEP 6 — Merging labels and metadata")

train_feat["dpr_date"] = pd.to_datetime(train_feat["dpr_date"])
label_df["dpr_date"]   = pd.to_datetime(label_df["dpr_date"])

train_data = train_feat.merge(
    label_df[["vehicle", "dpr_date", "fuel_volume"]],
    on=["vehicle", "dpr_date"], how="inner"
)
print(f"  Training records after merge: {len(train_data)}")

# ── vehicle encoding ─────────────────────────────────────────
all_veh = sorted(set(train_data["vehicle"]) | set(test_feat["vehicle"]))
veh_enc_map = {v: i for i, v in enumerate(all_veh)}
train_data["veh_enc"] = train_data["vehicle"].map(veh_enc_map)
test_feat["veh_enc"]  = test_feat["vehicle"].map(veh_enc_map).fillna(-1).astype(int)

# ── fleet metadata ───────────────────────────────────────────
dumpers = fleet[fleet["fleet"] == "Dumper"][["vehicle", "tankcap"]].copy()
train_data = train_data.merge(dumpers, on="vehicle", how="left")
test_feat  = test_feat.merge(dumpers, on="vehicle", how="left")
train_data["tankcap"] = train_data["tankcap"].fillna(1311).astype(float)
test_feat["tankcap"]  = test_feat["tankcap"].fillna(1311).astype(float)

# mine assignment
mine_map = fleet.set_index("vehicle")["mine_anon"].to_dict()
mine_enc = {"mine001": 0, "mine002": 1}
for df in [train_data, test_feat]:
    df["mine_id"] = df["vehicle"].map(mine_map).map(mine_enc).fillna(-1).astype(int)

# ── temporal features ────────────────────────────────────────
for df in [train_data, test_feat]:
    df["dow"]   = df["dpr_date"].dt.dayofweek
    df["dom"]   = df["dpr_date"].dt.day
    df["month"] = df["dpr_date"].dt.month
    df["is_weekend"] = (df["dow"] >= 5).astype(int)

# ── vehicle-level historical statistics ─────────────────────
veh_stats = (
    train_data.groupby("vehicle")["fuel_volume"]
    .agg(veh_mean="mean", veh_median="median", veh_std="std", veh_min="min", veh_max="max")
    .reset_index()
)
train_data = train_data.merge(veh_stats, on="vehicle", how="left")
test_feat  = test_feat.merge(veh_stats,  on="vehicle", how="left")
global_mean = train_data["fuel_volume"].mean()
for col in ["veh_mean", "veh_median", "veh_std", "veh_min", "veh_max"]:
    test_feat[col]  = test_feat[col].fillna(global_mean)
    train_data[col] = train_data[col].fillna(global_mean)

# ── lagged vehicle mean by day-of-week (capture weekly patterns) ─
dow_stats = (
    train_data.groupby(["vehicle", "dow"])["fuel_volume"]
    .mean().rename("veh_dow_mean").reset_index()
)
train_data = train_data.merge(dow_stats, on=["vehicle", "dow"], how="left")
test_feat  = test_feat.merge(dow_stats,  on=["vehicle", "dow"], how="left")
test_feat["veh_dow_mean"]  = test_feat["veh_dow_mean"].fillna(global_mean)
train_data["veh_dow_mean"] = train_data["veh_dow_mean"].fillna(global_mean)

# ── ratio: today's operational hours vs vehicle's historical mean ─
for df in [train_data, test_feat]:
    df["ign_hr_vs_veh"] = df["ign_hr"] / (df["veh_mean"] / (global_mean + 1e-6) + 1e-6)

print(f"  Final train shape: {train_data.shape}")
print(f"  Final test shape : {test_feat.shape}")

# ─────────────────────────────────────────────────────────────
# 8. FEATURE SELECTION
# ─────────────────────────────────────────────────────────────
FEATURES = [
    # identity / metadata
    "veh_enc", "mine_id", "tankcap",
    # operational hours
    "ign_hr", "moving_hr", "idle_hr", "high_spd_hr",
    # distance
    "dist_km", "cumdist_km",
    # elevation
    "alt_mean", "alt_std", "alt_min", "alt_max",
    "total_ascent", "total_descent", "net_lift", "alt_range",
    # speed
    "spd_mean", "spd_std", "spd_max", "spd_p25", "spd_p75", "spd_iqr",
    # dump events
    "n_dumps", "dumps_per_hr",
    # driving behaviour
    "hchg_sum", "hchg_mean",
    "stop_count", "stops_per_hr",
    # accelerometer
    "ax_std", "ay_std", "az_mean", "az_std",
    # ratios
    "idle_ratio", "moving_ratio", "km_per_ign_hr",
    "ascent_per_km",
    # refueling
    "refuel_qty", "n_refuels",
    # vehicle history
    "veh_mean", "veh_median", "veh_std", "veh_min", "veh_max",
    "veh_dow_mean", "ign_hr_vs_veh",
    # temporal
    "dow", "dom", "month", "is_weekend",
    # coverage
    "n_rows", "total_dt_sec",
]
FEATURES = [f for f in FEATURES if f in train_data.columns and f in test_feat.columns]

TARGET = "fuel_volume"
X      = train_data[FEATURES].values.astype(np.float32)
y      = train_data[TARGET].values.astype(np.float32)
groups = train_data["vehicle"].values

print(f"\nFeature matrix : {X.shape[0]} samples × {X.shape[1]} features")
print(f"Target stats   : mean={y.mean():.1f}  std={y.std():.1f}  "
      f"min={y.min():.1f}  max={y.max():.1f}")

# ─────────────────────────────────────────────────────────────
# 9. TRAIN — GroupKFold CV (groups = vehicle)
# ─────────────────────────────────────────────────────────────
print("\nSTEP 7 — LightGBM 5-fold GroupKFold training")

gkf    = GroupKFold(n_splits=5)
oof    = np.zeros(len(X), dtype=np.float64)
models = []
feat_imp_list = []

for fold, (tr_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_vl, y_vl = X[val_idx], y[val_idx]

    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_vl, y_vl)],
        callbacks=[
            lgb.early_stopping(150, verbose=False),
            lgb.log_evaluation(period=0),   # silent
        ],
    )
    oof[val_idx] = model.predict(X_vl)
    rmse = np.sqrt(mean_squared_error(y_vl, oof[val_idx]))
    print(f"  Fold {fold+1} | RMSE: {rmse:>10.2f} | "
          f"best_iter: {model.best_iteration_:>5d} | "
          f"val_veh: {np.unique(groups[val_idx]).tolist()}")
    models.append(model)
    feat_imp_list.append(model.feature_importances_)

oof_rmse = np.sqrt(mean_squared_error(y, oof))
print(f"\n  ★ OOF RMSE: {oof_rmse:.2f}")

# Feature importance table
imp_df = pd.DataFrame({
    "feature":    FEATURES,
    "importance": np.mean(feat_imp_list, axis=0),
}).sort_values("importance", ascending=False).reset_index(drop=True)
print("\n  Top-20 Features:")
print(imp_df.head(20).to_string(index=False))

# Save OOF
oof_df = train_data[["vehicle", "dpr_date", TARGET]].copy()
oof_df["oof_pred"] = oof
oof_df.to_csv("oof_predictions.csv", index=False)
print("\n  Saved oof_predictions.csv")

# ─────────────────────────────────────────────────────────────
# 10. TEST PREDICTIONS (blend of 5 models)
# ─────────────────────────────────────────────────────────────
print("\nSTEP 8 — Generating test predictions")

X_test      = test_feat[FEATURES].values.astype(np.float32)
test_preds  = np.mean([m.predict(X_test) for m in models], axis=0)
test_preds  = np.maximum(test_preds, 0.0)   # fuel cannot be negative

test_feat["pred_fuel"] = test_preds

# ─────────────────────────────────────────────────────────────
# 11. BUILD SUBMISSION
# ─────────────────────────────────────────────────────────────
print("\nSTEP 9 — Building submission.csv")

id_map["date"]  = pd.to_datetime(id_map["date"]).dt.date
test_feat["_date"] = test_feat["dpr_date"].dt.date

sub = id_map.merge(
    test_feat[["vehicle", "_date", "pred_fuel"]],
    left_on=["vehicle", "date"],
    right_on=["vehicle", "_date"],
    how="left",
)

# Fallback: if a vehicle-day has no telemetry in the test window, use
# the vehicle's historical mean.  This avoids NaN predictions.
veh_mean_map = veh_stats.set_index("vehicle")["veh_mean"].to_dict()
def fill_missing(row):
    if pd.notna(row["pred_fuel"]) and row["pred_fuel"] > 0:
        return row["pred_fuel"]
    return veh_mean_map.get(row["vehicle"], global_mean)

sub["pred_fuel"] = sub.apply(fill_missing, axis=1)

# Use the column name the competition expects
sub = sub[["id", "pred_fuel"]].rename(columns={"pred_fuel": "predicted_fuel_value"})

# Sanity check
assert sub["id"].nunique() == len(sub), "Duplicate IDs in submission!"
assert sub["predicted_fuel_value"].isna().sum() == 0, "NaN predictions found!"

sub.to_csv("submission.csv", index=False)
print(f"  submission.csv  : {len(sub)} rows")
print(f"  Prediction stats: mean={sub['predicted_fuel_value'].mean():.1f}  "
      f"std={sub['predicted_fuel_value'].std():.1f}  "
      f"min={sub['predicted_fuel_value'].min():.1f}  "
      f"max={sub['predicted_fuel_value'].max():.1f}")
print(sub.head(10).to_string(index=False))

print("\n" + "=" * 60)
print("DONE  ✓  submission.csv ready to upload to Kaggle")
print("=" * 60)
