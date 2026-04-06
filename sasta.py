#!/usr/bin/env python3
"""
HaulMark Challenge — Final Fixed Memory-Safe Pipeline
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
gc.enable()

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

LGB_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "verbosity": -1,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "feature_fraction": 0.82,
    "bagging_fraction": 0.75,
    "bagging_freq": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "min_child_samples": 5,
    "n_estimators": 5000,
    "random_state": 42
}

CORE_COLS = ['vehicle', 'ts', 'altitude', 'speed', 'ignition', 'angle',
             'analog_input_1', 'disthav', 'cumdist', 'fuel_volume', 'date_dpr',
             'axis_x', 'axis_y', 'axis_z']

def process_file(file_path, is_train=True):
    print(f"  → Processing {os.path.basename(file_path)}")
    cols = CORE_COLS if is_train else [c for c in CORE_COLS if c not in ['fuel_volume', 'date_dpr']]
    
    df = pd.read_parquet(file_path, columns=cols)
    
    # Timestamp to IST
    if df["ts"].dt.tz is None:
        df["ts"] = pd.to_datetime(df["ts"]).dt.tz_localize("Asia/Kolkata")
    else:
        df["ts"] = df["ts"].dt.tz_convert("Asia/Kolkata")
    
    df["dpr_date"] = (df["ts"] + pd.Timedelta(hours=2)).dt.date
    df = df.sort_values(["vehicle", "ts"])
    
    df["dt"] = df.groupby("vehicle")["ts"].diff().dt.total_seconds().fillna(0).clip(0, 120)
    
    df["ign"] = (df["ignition"] == 1).astype(float)
    df["moving"] = ((df["speed"] > 2) & (df["ignition"] == 1)).astype(float)
    df["idle"] = ((df["speed"] <= 2) & (df["ignition"] == 1)).astype(float)
    df["dump_evt"] = (df["analog_input_1"].fillna(0) > 2.5).astype(float)
    
    df["alt_chg"] = df.groupby("vehicle")["altitude"].diff().fillna(0)
    df["ascent"] = df["alt_chg"].clip(lower=0)
    df["descent"] = (-df["alt_chg"]).clip(lower=0)
    
    df["hchg"] = df.groupby("vehicle")["angle"].diff().fillna(0).abs()
    df["hchg"] = df["hchg"].apply(lambda x: min(x, 360 - x) if pd.notna(x) else 0)
    
    key = ["vehicle", "dpr_date"]
    
    agg_dict = {
        "ign_hr":       ("ign", lambda x: (x * df.loc[x.index, "dt"]).sum() / 3600),
        "moving_hr":    ("moving", lambda x: (x * df.loc[x.index, "dt"]).sum() / 3600),
        "idle_hr":      ("idle", lambda x: (x * df.loc[x.index, "dt"]).sum() / 3600),
        "dist_km":      ("disthav", lambda x: x.sum() / 1000),
        "cumdist_km":   ("cumdist", lambda x: x.max() - x.min()),
        "alt_std":      ("altitude", "std"),
        "alt_mean":     ("altitude", "mean"),
        "total_ascent": ("ascent", "sum"),
        "total_descent":("descent", "sum"),
        "spd_mean":     ("speed", "mean"),
        "spd_max":      ("speed", "max"),
        "spd_std":      ("speed", "std"),
        "n_dumps":      ("dump_evt", "sum"),
        "hchg_mean":    ("hchg", "mean"),
        "az_mean":      ("axis_z", "mean"),
        "az_std":       ("axis_z", "std"),
        "n_rows":       ("ts", "count")
    }
    
    daily = df.groupby(key).agg(**agg_dict).reset_index()
    
    eps = 1e-6
    daily["net_lift"] = daily["total_ascent"] - daily["total_descent"]
    daily["idle_ratio"] = daily["idle_hr"] / (daily["ign_hr"] + eps)
    daily["km_per_ign_hr"] = daily["dist_km"] / (daily["ign_hr"] + eps)
    daily["ascent_per_km"] = daily["total_ascent"] / (daily["dist_km"] + eps)
    
    if is_train:
        label_df = df.dropna(subset=["fuel_volume"])[["vehicle", "dpr_date", "fuel_volume"]].drop_duplicates()
        daily = daily.merge(label_df, on=["vehicle", "dpr_date"], how="inner")
    
    del df
    gc.collect()
    return daily

# ========================= MAIN =========================
print("=== Starting Memory-Safe Pipeline ===\n")

# Process Train
train_list = []
for f in TRAIN_FILES:
    path = os.path.join(DATA_DIR, f)
    if os.path.exists(path):
        train_list.append(process_file(path, is_train=True))
train_data = pd.concat(train_list, ignore_index=True)
del train_list
gc.collect()

print(f"Train vehicle-days: {len(train_data)}")

# Process Test
test_list = []
for f in TEST_FILES:
    path = os.path.join(DATA_DIR, f)
    if os.path.exists(path):
        test_list.append(process_file(path, is_train=False))
test_feat = pd.concat(test_list, ignore_index=True)
del test_list
gc.collect()

print(f"Test vehicle-days: {len(test_feat)}")

# Refuels with consistent dpr_date type
refuel_path = os.path.join(DATA_DIR, "rfid_refuels_2026-01-01_2026-02-28.parquet")
if os.path.exists(refuel_path):
    refuels = pd.read_parquet(refuel_path)
    refuels["ts"] = pd.to_datetime(refuels["ts"])
    if refuels["ts"].dt.tz is None:
        refuels["ts"] = refuels["ts"].dt.tz_localize("UTC").dt.tz_convert("Asia/Kolkata")
    else:
        refuels["ts"] = refuels["ts"].dt.tz_convert("Asia/Kolkata")
    
    refuels["dpr_date"] = (refuels["ts"] + pd.Timedelta(hours=2)).dt.date
    refuel_agg = refuels.groupby(["vehicle", "dpr_date"]).size().rename("n_refuels").reset_index()
    refuel_agg["dpr_date"] = pd.to_datetime(refuel_agg["dpr_date"])
    
    # Make sure train and test dpr_date are datetime
    train_data["dpr_date"] = pd.to_datetime(train_data["dpr_date"])
    test_feat["dpr_date"] = pd.to_datetime(test_feat["dpr_date"])
    
    train_data = train_data.merge(refuel_agg, on=["vehicle", "dpr_date"], how="left")
    test_feat = test_feat.merge(refuel_agg, on=["vehicle", "dpr_date"], how="left")
    train_data["n_refuels"] = train_data["n_refuels"].fillna(0)
    test_feat["n_refuels"] = test_feat["n_refuels"].fillna(0)

# Fleet
fleet = pd.read_csv(os.path.join(DATA_DIR, "fleet.csv"))
train_data = train_data.merge(fleet[["vehicle", "tankcap", "mine_anon"]], on="vehicle", how="left")
test_feat = test_feat.merge(fleet[["vehicle", "tankcap", "mine_anon"]], on="vehicle", how="left")

train_data["tankcap"] = train_data["tankcap"].fillna(1311)
test_feat["tankcap"] = test_feat["tankcap"].fillna(1311)

# Vehicle stats
veh_stats = train_data.groupby("vehicle")["fuel_volume"].agg(
    veh_mean="mean", veh_median="median", veh_std="std"
).reset_index()

train_data = train_data.merge(veh_stats, on="vehicle", how="left")
test_feat = test_feat.merge(veh_stats, on="vehicle", how="left")

# Encoding
train_data["mine_id"] = pd.factorize(train_data["mine_anon"])[0]
test_feat["mine_id"] = pd.factorize(test_feat["mine_anon"])[0]

# Temporal
for df in [train_data, test_feat]:
    df["dow"] = df["dpr_date"].dt.dayofweek

# Features
features = [
    "ign_hr", "moving_hr", "idle_hr", "dist_km", "cumdist_km",
    "alt_std", "alt_mean", "total_ascent", "total_descent", "net_lift",
    "spd_mean", "spd_max", "spd_std", "n_dumps", "hchg_mean",
    "az_mean", "az_std", "idle_ratio", "km_per_ign_hr", "ascent_per_km",
    "n_refuels", "tankcap", "mine_id", "veh_mean", "veh_median", "veh_std",
    "dow"
]

# Training
X = train_data[features].astype(np.float32)
y = train_data["fuel_volume"].astype(np.float32)
groups = train_data["vehicle"].values

print(f"\nTraining on {len(X)} samples with {len(features)} features...")

gkf = GroupKFold(n_splits=5)
oof = np.zeros(len(X))
models = []

for fold, (tr_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
    X_tr = X.iloc[tr_idx]
    y_tr = y.iloc[tr_idx]
    X_vl = X.iloc[val_idx]
    y_vl = y.iloc[val_idx]
    
    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(X_tr, y_tr, eval_set=[(X_vl, y_vl)],
              callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(0)])
    
    oof[val_idx] = model.predict(X_vl)
    models.append(model)
    print(f"Fold {fold+1} RMSE: {np.sqrt(mean_squared_error(y_vl, oof[val_idx])):.2f}")

print(f"\nFinal OOF RMSE: {np.sqrt(mean_squared_error(y, oof)):.2f}")

# Test predictions
X_test = test_feat[features].astype(np.float32)
test_pred = np.mean([m.predict(X_test) for m in models], axis=0)
test_pred = np.clip(test_pred, 50, 1500)

# Build submission
id_map = pd.read_csv(os.path.join(DATA_DIR, "id_mapping.csv"))
id_map["date"] = pd.to_datetime(id_map["date"]).dt.date

# Create a temporary dataframe for merging
test_temp = test_feat[["vehicle", "dpr_date"]].copy()
test_temp["pred_fuel"] = test_pred
test_temp["dpr_date"] = pd.to_datetime(test_temp["dpr_date"])

sub = id_map.merge(
    test_temp,
    left_on=["vehicle", "date"],
    right_on=["vehicle", "dpr_date"],
    how="left"
)

veh_median = veh_stats.set_index("vehicle")["veh_median"].to_dict()
global_med = train_data["fuel_volume"].median()

sub["predicted_fuel_value"] = sub["pred_fuel"].fillna(
    sub["vehicle"].map(veh_median).fillna(global_med)
)

sub = sub[["id", "predicted_fuel_value"]]
sub.to_csv("submission.csv", index=False)

print("\n✅ submission.csv created successfully!")
print(f"   Rows: {len(sub)} | Mean pred: {sub['predicted_fuel_value'].mean():.1f}")
print("\nDONE! Upload submission.csv")