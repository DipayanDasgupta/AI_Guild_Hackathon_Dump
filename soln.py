#!/usr/bin/env python3
"""
HaulMark Challenge — Full Memory-Optimized + Rich Feature Pipeline
==================================================================
Processes one large parquet file at a time to avoid OOM.
All original rich features preserved.
"""

import os
import gc
import warnings
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")
pd.options.display.max_columns = 50
gc.enable()

# ─────────────────────────────────────────────────────────────
# CONFIG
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
    objective="regression",
    metric="rmse",
    num_leaves=127,
    learning_rate=0.01,
    n_estimators=12000,
    feature_fraction=0.80,
    bagging_fraction=0.80,
    bagging_freq=5,
    reg_alpha=0.05,
    reg_lambda=0.10,
    min_child_samples=4,
    verbose=-1,
    random_state=42,
)

CORE_COLUMNS = [
    'vehicle', 'ts', 'altitude', 'speed', 'ignition', 'angle',
    'analog_input_1', 'disthav', 'cumdist', 'fuel_volume', 'date_dpr',
    'axis_x', 'axis_y', 'axis_z'
]

print("=" * 70)
print("HaulMark Challenge — Full Memory-Optimized Rich Feature Pipeline")
print("=" * 70)

# ─────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────
def ensure_ist(series):
    if series.dt.tz is None:
        return pd.to_datetime(series).dt.tz_localize("Asia/Kolkata")
    return series.dt.tz_convert("Asia/Kolkata")

def assign_dpr_date(ts_series):
    return (ts_series + pd.Timedelta(hours=2)).dt.date

def compute_stop_count(grp):
    """Number of times speed drops to ≤2 km/h from above 5 km/h while ignition=ON."""
    ign_on = grp["ignition"].fillna(0) == 1
    was_moving = (grp["speed"].shift(1).fillna(0) > 5) & ign_on
    now_stopped = (grp["speed"] <= 2) & ign_on
    return int((was_moving & now_stopped).sum())

def engineer_features_one_file(df, label="file"):
    print(f"  → Engineering features for {label} ({len(df):,} rows)...")
    df = df.copy()
    
    # Timestamp handling
    df["ts"] = ensure_ist(df["ts"])
    df["dpr_date"] = assign_dpr_date(df["ts"])
    
    df = df.sort_values(["vehicle", "ts"])
    
    # Time delta
    df["dt"] = df.groupby("vehicle")["ts"].diff().dt.total_seconds().fillna(0).clip(0, 120)
    
    # Altitude changes
    df["alt_chg"] = df.groupby("vehicle")["altitude"].diff().fillna(0)
    df["ascent"] = df["alt_chg"].clip(lower=0)
    df["descent"] = (-df["alt_chg"]).clip(lower=0)
    
    # State flags
    df["ign"] = (df["ignition"] == 1).astype(float)
    df["moving"] = ((df["speed"] > 2) & (df["ignition"] == 1)).astype(float)
    df["idle"] = ((df["speed"] <= 2) & (df["ignition"] == 1)).astype(float)
    df["high_spd"] = ((df["speed"] > 30) & (df["ignition"] == 1)).astype(float)
    df["dump_evt"] = (df["analog_input_1"].fillna(0) > 2.5).astype(float)
    
    # Time-weighted seconds
    for col in ["ign", "moving", "idle", "high_spd"]:
        df[f"{col}_sec"] = df[col] * df["dt"]
    
    # Distance and heading
    df["dist_m"] = df["disthav"].fillna(0).clip(0, 2000)
    raw_hchg = df.groupby("vehicle")["angle"].diff().fillna(0).abs()
    df["hchg"] = raw_hchg.apply(lambda x: min(x, 360 - x) if pd.notna(x) else 0)
    
    key = ["vehicle", "dpr_date"]
    pct = lambda p: lambda x: float(np.percentile(x.dropna(), p)) if len(x.dropna()) > 0 else 0.0
    
    agg = df.groupby(key).agg(
        n_rows=("ts", "count"),
        total_dt_sec=("dt", "sum"),
        ign_sec=("ign_sec", "sum"),
        moving_sec=("moving_sec", "sum"),
        idle_sec=("idle_sec", "sum"),
        high_spd_sec=("high_spd_sec", "sum"),
        dist_m_sum=("dist_m", "sum"),
        cumdist_max=("cumdist", "max"),
        cumdist_min=("cumdist", "min"),
        alt_mean=("altitude", "mean"),
        alt_std=("altitude", lambda x: x.std() if len(x) > 1 else 0.0),
        alt_min=("altitude", "min"),
        alt_max=("altitude", "max"),
        total_ascent=("ascent", "sum"),
        total_descent=("descent", "sum"),
        spd_mean=("speed", "mean"),
        spd_std=("speed", lambda x: x.std() if len(x) > 1 else 0.0),
        spd_max=("speed", "max"),
        spd_p25=("speed", pct(25)),
        spd_p75=("speed", pct(75)),
        n_dumps=("dump_evt", "sum"),
        hchg_sum=("hchg", "sum"),
        hchg_mean=("hchg", "mean"),
        ax_std=("axis_x", lambda x: x.std() if len(x) > 1 else 0.0),
        ay_std=("axis_y", lambda x: x.std() if len(x) > 1 else 0.0),
        az_mean=("axis_z", "mean"),
        az_std=("axis_z", lambda x: x.std() if len(x) > 1 else 0.0),
    ).reset_index()
    
    # Stop-go count
    df_sub = df[df["ignition"] == 1].copy()
    if not df_sub.empty:
        stop_counts = df_sub.groupby(key).apply(compute_stop_count).rename("stop_count").reset_index()
        agg = agg.merge(stop_counts, on=key, how="left")
    else:
        agg["stop_count"] = 0
    agg["stop_count"] = agg["stop_count"].fillna(0)
    
    # Derived ratios
    agg["ign_hr"] = agg["ign_sec"] / 3600
    agg["moving_hr"] = agg["moving_sec"] / 3600
    agg["idle_hr"] = agg["idle_sec"] / 3600
    agg["high_spd_hr"] = agg["high_spd_sec"] / 3600
    
    agg["dist_km"] = agg["dist_m_sum"] / 1000
    agg["cumdist_km"] = agg["cumdist_max"] - agg["cumdist_min"]
    agg["net_lift"] = agg["total_ascent"] - agg["total_descent"]
    agg["alt_range"] = agg["alt_max"] - agg["alt_min"]
    
    eps = 1e-6
    agg["idle_ratio"] = agg["idle_hr"] / (agg["ign_hr"] + eps)
    agg["moving_ratio"] = agg["moving_hr"] / (agg["ign_hr"] + eps)
    agg["km_per_ign_hr"] = agg["dist_km"] / (agg["ign_hr"] + eps)
    agg["ascent_per_km"] = agg["total_ascent"] / (agg["dist_km"] + eps)
    agg["dumps_per_hr"] = agg["n_dumps"] / (agg["ign_hr"] + eps)
    agg["stops_per_hr"] = agg["stop_count"] / (agg["ign_hr"] + eps)
    agg["spd_iqr"] = agg["spd_p75"] - agg["spd_p25"]
    
    print(f"    → Done: {len(agg)} vehicle-days from {agg['vehicle'].nunique()} vehicles")
    
    del df, df_sub
    gc.collect()
    return agg.fillna(0)

# ─────────────────────────────────────────────────────────────
# 1. PROCESS TRAIN FILES SEQUENTIALLY
# ─────────────────────────────────────────────────────────────
print("\nSTEP 1 — Processing Train Files Sequentially")

train_feat_list = []
for f in TRAIN_FILES:
    path = os.path.join(DATA_DIR, f)
    if not os.path.exists(path):
        print(f"  WARNING: {f} not found")
        continue
    print(f"  Loading {f} ...")
    df = pd.read_parquet(path, columns=CORE_COLUMNS)
    feat = engineer_features_one_file(df, f)
    train_feat_list.append(feat)
    del df
    gc.collect()

train_feat = pd.concat(train_feat_list, ignore_index=True)
del train_feat_list
gc.collect()

# ─────────────────────────────────────────────────────────────
# 2. EXTRACT LABELS
# ─────────────────────────────────────────────────────────────
print("\nSTEP 2 — Extracting Labels")
label_df = pd.concat([
    pd.read_parquet(os.path.join(DATA_DIR, f), columns=["vehicle", "date_dpr", "fuel_volume"])
    for f in TRAIN_FILES if os.path.exists(os.path.join(DATA_DIR, f))
], ignore_index=True)

label_df = label_df.dropna(subset=["fuel_volume"]).drop_duplicates(subset=["vehicle", "date_dpr"])
label_df["dpr_date"] = pd.to_datetime(label_df["date_dpr"]).dt.date
label_df = label_df[["vehicle", "dpr_date", "fuel_volume"]].reset_index(drop=True)
label_df["dpr_date"] = pd.to_datetime(label_df["dpr_date"])

print(f"  Label records: {len(label_df)}")

# ─────────────────────────────────────────────────────────────
# 3. PROCESS TEST FILES SEQUENTIALLY
# ─────────────────────────────────────────────────────────────
print("\nSTEP 3 — Processing Test Files Sequentially")
test_feat_list = []
test_cols = [c for c in CORE_COLUMNS if c not in ['fuel_volume', 'date_dpr']]

for f in TEST_FILES:
    path = os.path.join(DATA_DIR, f)
    if not os.path.exists(path):
        continue
    print(f"  Loading {f} ...")
    df = pd.read_parquet(path, columns=test_cols)
    feat = engineer_features_one_file(df, f)
    test_feat_list.append(feat)
    del df
    gc.collect()

test_feat = pd.concat(test_feat_list, ignore_index=True)
del test_feat_list
gc.collect()

# ─────────────────────────────────────────────────────────────
# 4. REFUELING FEATURES
# ─────────────────────────────────────────────────────────────
print("\nSTEP 4 — Adding Refueling Features")
refuel_path = os.path.join(DATA_DIR, "rfid_refuels_2026-01-01_2026-02-28.parquet")
refuels = pd.read_parquet(refuel_path) if os.path.exists(refuel_path) else pd.DataFrame()

def aggregate_refuels(r):
    if r.empty:
        return pd.DataFrame(columns=["vehicle", "dpr_date", "refuel_qty", "n_refuels"])
    num_cols = r.select_dtypes(include="number").columns.tolist()
    qty_col = next((c for c in num_cols if any(k in c.lower() for k in ["qty","fuel","liter","vol","amount"])), None)
    if qty_col is None:
        return pd.DataFrame(columns=["vehicle", "dpr_date", "refuel_qty", "n_refuels"])
    out = r.groupby(["vehicle", "dpr_date"]).agg(
        refuel_qty=(qty_col, "sum"),
        n_refuels=(qty_col, "count")
    ).reset_index()
    out["dpr_date"] = pd.to_datetime(out["dpr_date"])
    return out

refuel_agg = aggregate_refuels(refuels)

def attach_refuels(feat_df, ref_agg):
    feat_df["dpr_date"] = pd.to_datetime(feat_df["dpr_date"])
    merged = feat_df.merge(ref_agg, on=["vehicle", "dpr_date"], how="left")
    merged["refuel_qty"] = merged["refuel_qty"].fillna(0)
    merged["n_refuels"] = merged["n_refuels"].fillna(0)
    return merged

train_feat = attach_refuels(train_feat, refuel_agg)
test_feat = attach_refuels(test_feat, refuel_agg)

# ─────────────────────────────────────────────────────────────
# 5. MERGE LABELS & METADATA
# ─────────────────────────────────────────────────────────────
print("\nSTEP 5 — Merging labels and metadata")

train_feat["dpr_date"] = pd.to_datetime(train_feat["dpr_date"])
label_df["dpr_date"] = pd.to_datetime(label_df["dpr_date"])

train_data = train_feat.merge(
    label_df[["vehicle", "dpr_date", "fuel_volume"]],
    on=["vehicle", "dpr_date"], how="inner"
)
print(f"  Training records after merge: {len(train_data)}")

# Vehicle encoding
all_veh = sorted(set(train_data["vehicle"]) | set(test_feat["vehicle"]))
veh_enc_map = {v: i for i, v in enumerate(all_veh)}
train_data["veh_enc"] = train_data["vehicle"].map(veh_enc_map)
test_feat["veh_enc"] = test_feat["vehicle"].map(veh_enc_map).fillna(-1).astype(int)

# Fleet metadata
fleet = pd.read_csv(os.path.join(DATA_DIR, "fleet.csv"))
dumpers = fleet[fleet["fleet"] == "Dumper"][["vehicle", "tankcap"]].copy()
train_data = train_data.merge(dumpers, on="vehicle", how="left")
test_feat = test_feat.merge(dumpers, on="vehicle", how="left")
train_data["tankcap"] = train_data["tankcap"].fillna(1311).astype(float)
test_feat["tankcap"] = test_feat["tankcap"].fillna(1311).astype(float)

# Mine encoding
mine_map = fleet.set_index("vehicle")["mine_anon"].to_dict()
mine_enc = {"mine001": 0, "mine002": 1}
for df_ in [train_data, test_feat]:
    df_["mine_id"] = df_["vehicle"].map(mine_map).map(mine_enc).fillna(-1).astype(int)

# Temporal features
for df_ in [train_data, test_feat]:
    df_["dow"] = df_["dpr_date"].dt.dayofweek
    df_["dom"] = df_["dpr_date"].dt.day
    df_["month"] = df_["dpr_date"].dt.month
    df_["is_weekend"] = (df_["dow"] >= 5).astype(int)

# Vehicle-level historical statistics
veh_stats = (
    train_data.groupby("vehicle")["fuel_volume"]
    .agg(veh_mean="mean", veh_median="median", veh_std="std", veh_min="min", veh_max="max")
    .reset_index()
)
train_data = train_data.merge(veh_stats, on="vehicle", how="left")
test_feat = test_feat.merge(veh_stats, on="vehicle", how="left")
global_mean = train_data["fuel_volume"].mean()

for col in ["veh_mean", "veh_median", "veh_std", "veh_min", "veh_max"]:
    test_feat[col] = test_feat[col].fillna(global_mean)
    train_data[col] = train_data[col].fillna(global_mean)

# Day-of-week stats
dow_stats = (
    train_data.groupby(["vehicle", "dow"])["fuel_volume"]
    .mean().rename("veh_dow_mean").reset_index()
)
train_data = train_data.merge(dow_stats, on=["vehicle", "dow"], how="left")
test_feat = test_feat.merge(dow_stats, on=["vehicle", "dow"], how="left")
test_feat["veh_dow_mean"] = test_feat["veh_dow_mean"].fillna(global_mean)
train_data["veh_dow_mean"] = train_data["veh_dow_mean"].fillna(global_mean)

# Ign hours vs vehicle mean
for df_ in [train_data, test_feat]:
    df_["ign_hr_vs_veh"] = df_["ign_hr"] / (df_["veh_mean"] / (global_mean + 1e-6) + 1e-6)

print(f"  Final train shape: {train_data.shape}")
print(f"  Final test shape : {test_feat.shape}")

# ─────────────────────────────────────────────────────────────
# 6. FEATURE SELECTION
# ─────────────────────────────────────────────────────────────
FEATURES = [
    "veh_enc", "mine_id", "tankcap",
    "ign_hr", "moving_hr", "idle_hr", "high_spd_hr",
    "dist_km", "cumdist_km",
    "alt_mean", "alt_std", "alt_min", "alt_max",
    "total_ascent", "total_descent", "net_lift", "alt_range",
    "spd_mean", "spd_std", "spd_max", "spd_p25", "spd_p75", "spd_iqr",
    "n_dumps", "dumps_per_hr",
    "hchg_sum", "hchg_mean",
    "stop_count", "stops_per_hr",
    "ax_std", "ay_std", "az_mean", "az_std",
    "idle_ratio", "moving_ratio", "km_per_ign_hr", "ascent_per_km",
    "refuel_qty", "n_refuels",
    "veh_mean", "veh_median", "veh_std", "veh_min", "veh_max",
    "veh_dow_mean", "ign_hr_vs_veh",
    "dow", "dom", "month", "is_weekend",
    "n_rows", "total_dt_sec",
]

FEATURES = [f for f in FEATURES if f in train_data.columns and f in test_feat.columns]

print(f"\nUsing {len(FEATURES)} features")

# ─────────────────────────────────────────────────────────────
# 7. TRAINING
# ─────────────────────────────────────────────────────────────
X = train_data[FEATURES].values.astype(np.float32)
y = train_data["fuel_volume"].values.astype(np.float32)
groups = train_data["vehicle"].values

print(f"\nTraining on {len(X)} samples with {len(FEATURES)} features...")

gkf = GroupKFold(n_splits=5)
oof = np.zeros(len(X), dtype=np.float64)
models = []
feat_imp_list = []

for fold, (tr_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_vl, y_vl = X[val_idx], y[val_idx]
    
    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_vl, y_vl)],
        callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(period=0)]
    )
    oof[val_idx] = model.predict(X_vl)
    rmse = np.sqrt(mean_squared_error(y_vl, oof[val_idx]))
    print(f"  Fold {fold+1} | RMSE: {rmse:.2f} | best_iter: {model.best_iteration_}")
    models.append(model)
    feat_imp_list.append(model.feature_importances_)

print(f"\nOverall OOF RMSE: {np.sqrt(mean_squared_error(y, oof)):.2f}")

# Save OOF
oof_df = train_data[["vehicle", "dpr_date", "fuel_volume"]].copy()
oof_df["oof_pred"] = oof
oof_df.to_csv("oof_predictions.csv", index=False)

# ─────────────────────────────────────────────────────────────
# 8. TEST PREDICTION & SUBMISSION
# ─────────────────────────────────────────────────────────────
print("\nGenerating test predictions...")
X_test = test_feat[FEATURES].values.astype(np.float32)
test_preds = np.mean([m.predict(X_test) for m in models], axis=0)
test_preds = np.maximum(test_preds, 0.0)

test_feat["pred_fuel"] = test_preds

# Build submission
id_map = pd.read_csv(os.path.join(DATA_DIR, "id_mapping.csv"))
id_map["date"] = pd.to_datetime(id_map["date"]).dt.date
test_feat["_date"] = test_feat["dpr_date"].dt.date

sub = id_map.merge(
    test_feat[["vehicle", "_date", "pred_fuel"]],
    left_on=["vehicle", "date"],
    right_on=["vehicle", "_date"],
    how="left"
)

veh_mean_map = veh_stats.set_index("vehicle")["veh_mean"].to_dict()
global_mean = train_data["fuel_volume"].median()

def fill_missing(row):
    if pd.notna(row["pred_fuel"]) and row["pred_fuel"] > 0:
        return row["pred_fuel"]
    return veh_mean_map.get(row["vehicle"], global_mean)

sub["predicted_fuel_value"] = sub.apply(fill_missing, axis=1)

sub = sub[["id", "predicted_fuel_value"]]
sub.to_csv("submission.csv", index=False)

print(f"\n✅ Submission saved: {len(sub)} rows")
print(f"   Mean prediction: {sub['predicted_fuel_value'].mean():.1f}")
print(sub.head(10))

print("\n" + "=" * 60)
print("DONE — submission.csv is ready for upload!")
print("=" * 60)