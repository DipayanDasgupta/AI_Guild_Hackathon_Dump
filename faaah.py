#!/usr/bin/env python3
"""
HaulMark Challenge — Final Production Pipeline (Sub-100k Target)
================================================================
Key improvements over previous versions:
  1. GPS fingerprint features (lat/lon centroid, spread, area) — identifies routes
  2. Mine-specific aggregated stats
  3. Vectorized heading-change computation (10x faster)
  4. Pre-multiplied time-weighted features (faster groupby)
  5. Per-vehicle post-processing clip
  6. Correct label extraction using authoritative date_dpr column
  7. All dtype merges fixed (no more datetime vs object errors)

Run:  python solution_final.py
Out:  submission.csv, oof_predictions.csv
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
pd.options.display.max_columns = 50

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
    objective       = "regression",
    metric          = "rmse",
    num_leaves      = 127,
    learning_rate   = 0.01,
    n_estimators    = 15000,
    feature_fraction= 0.80,
    bagging_fraction= 0.80,
    bagging_freq    = 5,
    reg_alpha       = 0.05,
    reg_lambda      = 0.10,
    min_child_samples= 4,
    verbose         = -1,
    random_state    = 42,
)

# Core columns — includes GPS lat/lon for route fingerprinting
CORE_COLS_TRAIN = [
    'vehicle', 'ts',
    'latitude', 'longitude',          # GPS fingerprint
    'altitude', 'speed', 'ignition', 'angle',
    'analog_input_1', 'disthav', 'cumdist',
    'fuel_volume', 'date_dpr',
    'axis_x', 'axis_y', 'axis_z',
]

CORE_COLS_TEST = [
    'vehicle', 'ts',
    'latitude', 'longitude',          # GPS fingerprint
    'altitude', 'speed', 'ignition', 'angle',
    'analog_input_1', 'disthav', 'cumdist',
    'axis_x', 'axis_y', 'axis_z',
]

print("=" * 70)
print("HaulMark Challenge — Final Production Pipeline")
print("=" * 70)


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def ensure_ist(series):
    if series.dt.tz is None:
        return pd.to_datetime(series).dt.tz_localize("Asia/Kolkata")
    return series.dt.tz_convert("Asia/Kolkata")


def assign_dpr_date(ts_series):
    """Day boundary: 22:00 IST prev day → 21:59 IST curr day."""
    return (ts_series + pd.Timedelta(hours=2)).dt.date


# ─────────────────────────────────────────────────────────────
# FEATURE ENGINEERING  (one file at a time to stay under RAM)
# ─────────────────────────────────────────────────────────────
def process_file(file_path, is_train=True):
    print(f"  → Processing {os.path.basename(file_path)}")
    # Only request columns that exist in this file
    import pyarrow.parquet as pq
    avail = set(pq.read_schema(file_path).names)
    want  = CORE_COLS_TRAIN if is_train else CORE_COLS_TEST
    cols  = [c for c in want if c in avail]

    df = pd.read_parquet(file_path, columns=cols)

    # ── Timestamp → IST ─────────────────────────────────────
    if df["ts"].dt.tz is None:
        df["ts"] = pd.to_datetime(df["ts"]).dt.tz_localize("Asia/Kolkata")
    else:
        df["ts"] = df["ts"].dt.tz_convert("Asia/Kolkata")

    df["dpr_date"] = assign_dpr_date(df["ts"])
    df = df.sort_values(["vehicle", "ts"])

    # ── Time delta per vehicle ───────────────────────────────
    df["dt"] = (
        df.groupby("vehicle")["ts"]
        .transform(lambda x: x.diff().dt.total_seconds())
        .fillna(0).clip(0, 120)
    )

    # ── Operational state flags ──────────────────────────────
    df["ign"]      = (df["ignition"] == 1).astype(float)
    df["moving"]   = ((df["speed"] > 2)  & (df["ignition"] == 1)).astype(float)
    df["idle"]     = ((df["speed"] <= 2) & (df["ignition"] == 1)).astype(float)
    df["high_spd"] = ((df["speed"] > 30) & (df["ignition"] == 1)).astype(float)
    df["dump_evt"] = (df["analog_input_1"].fillna(0) > 2.5).astype(float)

    # ── Pre-multiply time-weighted seconds (fast groupby sum) ─
    df["ign_sec"]      = df["ign"]      * df["dt"]
    df["moving_sec"]   = df["moving"]   * df["dt"]
    df["idle_sec"]     = df["idle"]     * df["dt"]
    df["high_spd_sec"] = df["high_spd"] * df["dt"]

    # ── Altitude changes ─────────────────────────────────────
    df["alt_chg"] = df.groupby("vehicle")["altitude"].diff().fillna(0)
    df["ascent"]  = df["alt_chg"].clip(lower=0)
    df["descent"] = (-df["alt_chg"]).clip(lower=0)

    # ── Distance ─────────────────────────────────────────────
    df["dist_m"] = df["disthav"].fillna(0).clip(0, 2000)

    # ── Heading change — VECTORIZED (much faster than .apply) ─
    raw_hchg   = df.groupby("vehicle")["angle"].diff().fillna(0).abs()
    df["hchg"] = np.minimum(raw_hchg, 360.0 - raw_hchg)

    # ── GPS bounding-box (requires lat/lon) ──────────────────
    has_gps = ("latitude" in df.columns) and ("longitude" in df.columns)

    # ── Daily aggregation ────────────────────────────────────
    key = ["vehicle", "dpr_date"]

    base_agg = dict(
        n_rows          = ("ts",          "count"),
        total_dt_sec    = ("dt",          "sum"),
        ign_sec         = ("ign_sec",     "sum"),
        moving_sec      = ("moving_sec",  "sum"),
        idle_sec        = ("idle_sec",    "sum"),
        high_spd_sec    = ("high_spd_sec","sum"),
        dist_m_sum      = ("dist_m",      "sum"),
        cumdist_max     = ("cumdist",     "max"),
        cumdist_min     = ("cumdist",     "min"),
        alt_mean        = ("altitude",    "mean"),
        alt_std         = ("altitude",    lambda x: x.std() if len(x) > 1 else 0.0),
        alt_min         = ("altitude",    "min"),
        alt_max         = ("altitude",    "max"),
        total_ascent    = ("ascent",      "sum"),
        total_descent   = ("descent",     "sum"),
        spd_mean        = ("speed",       "mean"),
        spd_std         = ("speed",       lambda x: x.std() if len(x) > 1 else 0.0),
        spd_max         = ("speed",       "max"),
        spd_p25         = ("speed",       lambda x: float(np.percentile(x.dropna(), 25)) if len(x) > 0 else 0.0),
        spd_p75         = ("speed",       lambda x: float(np.percentile(x.dropna(), 75)) if len(x) > 0 else 0.0),
        n_dumps         = ("dump_evt",    "sum"),
        hchg_sum        = ("hchg",        "sum"),
        hchg_mean       = ("hchg",        "mean"),
        ax_std          = ("axis_x",      lambda x: x.std() if len(x) > 1 else 0.0),
        ay_std          = ("axis_y",      lambda x: x.std() if len(x) > 1 else 0.0),
        az_mean         = ("axis_z",      "mean"),
        az_std          = ("axis_z",      lambda x: x.std() if len(x) > 1 else 0.0),
    )

    if has_gps:
        base_agg.update(
            lat_mean  = ("latitude",  "mean"),
            lat_std   = ("latitude",  lambda x: x.std() if len(x) > 1 else 0.0),
            lat_min   = ("latitude",  "min"),
            lat_max   = ("latitude",  "max"),
            lon_mean  = ("longitude", "mean"),
            lon_std   = ("longitude", lambda x: x.std() if len(x) > 1 else 0.0),
            lon_min   = ("longitude", "min"),
            lon_max   = ("longitude", "max"),
        )

    agg = df.groupby(key).agg(**base_agg).reset_index()

    # ── Derived ratios ───────────────────────────────────────
    agg["ign_hr"]      = agg["ign_sec"]      / 3600
    agg["moving_hr"]   = agg["moving_sec"]   / 3600
    agg["idle_hr"]     = agg["idle_sec"]     / 3600
    agg["high_spd_hr"] = agg["high_spd_sec"] / 3600

    agg["dist_km"]    = agg["dist_m_sum"]  / 1000
    agg["cumdist_km"] = agg["cumdist_max"] - agg["cumdist_min"]
    agg["net_lift"]   = agg["total_ascent"]  - agg["total_descent"]
    agg["alt_range"]  = agg["alt_max"]      - agg["alt_min"]
    agg["spd_iqr"]    = agg["spd_p75"]      - agg["spd_p25"]

    eps = 1e-6
    agg["idle_ratio"]    = agg["idle_hr"]       / (agg["ign_hr"]   + eps)
    agg["moving_ratio"]  = agg["moving_hr"]     / (agg["ign_hr"]   + eps)
    agg["km_per_ign_hr"] = agg["dist_km"]       / (agg["ign_hr"]   + eps)
    agg["ascent_per_km"] = agg["total_ascent"]  / (agg["dist_km"]  + eps)
    agg["dumps_per_hr"]  = agg["n_dumps"]       / (agg["ign_hr"]   + eps)

    if has_gps:
        agg["lat_range"] = agg["lat_max"] - agg["lat_min"]
        agg["lon_range"] = agg["lon_max"] - agg["lon_min"]
        agg["gps_area"]  = agg["lat_range"] * agg["lon_range"]  # territory covered

    print(f"    → {len(agg)} vehicle-days from {agg['vehicle'].nunique()} vehicles")

    # ── Label extraction (training only) ────────────────────
    if is_train and "fuel_volume" in df.columns:
        label_df = (
            df.dropna(subset=["fuel_volume"])
            [["vehicle", "dpr_date", "fuel_volume"]]
            .drop_duplicates()
        )
        agg = agg.merge(label_df, on=["vehicle", "dpr_date"], how="inner")

    del df
    gc.collect()
    return agg.fillna(0)


# ─────────────────────────────────────────────────────────────
# STEP 1 — PROCESS TRAIN FILES
# ─────────────────────────────────────────────────────────────
print("\nSTEP 1 — Processing Train Files Sequentially")
train_feat_list = []
for f in TRAIN_FILES:
    path = os.path.join(DATA_DIR, f)
    if os.path.exists(path):
        print(f"  Loading {f} ...")
        feat = process_file(path, is_train=True)
        train_feat_list.append(feat)
        gc.collect()
    else:
        print(f"  WARNING: {f} not found")

train_feat = pd.concat(train_feat_list, ignore_index=True)
del train_feat_list; gc.collect()

# ─────────────────────────────────────────────────────────────
# STEP 2 — EXTRACT AUTHORITATIVE LABELS  (use date_dpr column)
# ─────────────────────────────────────────────────────────────
print("\nSTEP 2 — Extracting Authoritative Labels (date_dpr)")
label_parts = []
for f in TRAIN_FILES:
    path = os.path.join(DATA_DIR, f)
    if os.path.exists(path):
        import pyarrow.parquet as pq
        avail = set(pq.read_schema(path).names)
        need  = ["vehicle", "fuel_volume"]
        if "date_dpr" in avail:
            need.append("date_dpr")
        chunk = pd.read_parquet(path, columns=[c for c in need if c in avail])
        label_parts.append(chunk)

label_raw = pd.concat(label_parts, ignore_index=True)
del label_parts; gc.collect()

label_raw = label_raw.dropna(subset=["fuel_volume"])
if "date_dpr" in label_raw.columns:
    label_raw["dpr_date"] = pd.to_datetime(label_raw["date_dpr"]).dt.date
    label_df = (
        label_raw[["vehicle", "dpr_date", "fuel_volume"]]
        .drop_duplicates(subset=["vehicle", "dpr_date"])
        .reset_index(drop=True)
    )
else:
    # Fallback: use computed dpr_date from process_file (already merged)
    label_df = None
del label_raw; gc.collect()

if label_df is not None:
    label_df["dpr_date"] = pd.to_datetime(label_df["dpr_date"])
    print(f"  Authoritative label records: {len(label_df)}")
    # Re-merge onto train_feat using authoritative date
    train_feat["dpr_date"] = pd.to_datetime(train_feat["dpr_date"])
    # Drop any fuel_volume from process_file merge (may have used computed date)
    if "fuel_volume" in train_feat.columns:
        train_feat = train_feat.drop(columns=["fuel_volume"])
    train_feat = train_feat.merge(label_df, on=["vehicle", "dpr_date"], how="inner")
else:
    train_feat["dpr_date"] = pd.to_datetime(train_feat["dpr_date"])

print(f"  Train vehicle-days after label merge: {len(train_feat)}")

# ─────────────────────────────────────────────────────────────
# STEP 3 — PROCESS TEST FILES
# ─────────────────────────────────────────────────────────────
print("\nSTEP 3 — Processing Test Files Sequentially")
test_feat_list = []
for f in TEST_FILES:
    path = os.path.join(DATA_DIR, f)
    if os.path.exists(path):
        print(f"  Loading {f} ...")
        feat = process_file(path, is_train=False)
        test_feat_list.append(feat)
        gc.collect()
    else:
        print(f"  WARNING: {f} not found")

test_feat = pd.concat(test_feat_list, ignore_index=True)
del test_feat_list; gc.collect()
test_feat["dpr_date"] = pd.to_datetime(test_feat["dpr_date"])

print(f"  Test vehicle-days: {len(test_feat)}")

# ─────────────────────────────────────────────────────────────
# STEP 4 — REFUELING FEATURES
# ─────────────────────────────────────────────────────────────
print("\nSTEP 4 — Refueling Features")
refuel_path = os.path.join(DATA_DIR, "rfid_refuels_2026-01-01_2026-02-28.parquet")
if os.path.exists(refuel_path):
    refuels = pd.read_parquet(refuel_path)
    refuels["ts"] = pd.to_datetime(refuels["ts"])
    if refuels["ts"].dt.tz is None:
        refuels["ts"] = refuels["ts"].dt.tz_localize("UTC").dt.tz_convert("Asia/Kolkata")
    else:
        refuels["ts"] = refuels["ts"].dt.tz_convert("Asia/Kolkata")

    refuels["dpr_date"] = pd.to_datetime(assign_dpr_date(refuels["ts"]))

    # Find fuel quantity column
    num_cols = refuels.select_dtypes(include="number").columns.tolist()
    qty_col  = next(
        (c for c in num_cols if any(k in c.lower() for k in ["qty","fuel","liter","vol","amount"])),
        num_cols[0] if num_cols else None
    )
    if qty_col:
        refuel_agg = refuels.groupby(["vehicle", "dpr_date"]).agg(
            refuel_qty=(qty_col, "sum"),
            n_refuels  =(qty_col, "count")
        ).reset_index()
    else:
        refuel_agg = refuels.groupby(["vehicle", "dpr_date"]).size().rename("n_refuels").reset_index()
        refuel_agg["refuel_qty"] = 0.0

    train_feat = train_feat.merge(refuel_agg, on=["vehicle", "dpr_date"], how="left")
    test_feat  = test_feat.merge(refuel_agg,  on=["vehicle", "dpr_date"], how="left")
    for df_ in [train_feat, test_feat]:
        df_["refuel_qty"] = df_.get("refuel_qty", 0.0)
        df_["n_refuels"]  = df_.get("n_refuels",  0.0)
        df_["refuel_qty"] = df_["refuel_qty"].fillna(0)
        df_["n_refuels"]  = df_["n_refuels"].fillna(0)
    print(f"  Refuel records: {len(refuel_agg)}")
else:
    train_feat["refuel_qty"] = 0.0
    train_feat["n_refuels"]  = 0.0
    test_feat["refuel_qty"]  = 0.0
    test_feat["n_refuels"]   = 0.0
    print("  Refuel file not found — using zeros")


# ─────────────────────────────────────────────────────────────
# STEP 5 — METADATA: FLEET, MINE, VEHICLE ENCODING
# ─────────────────────────────────────────────────────────────
print("\nSTEP 5 — Fleet Metadata & Encodings")
fleet = pd.read_csv(os.path.join(DATA_DIR, "fleet.csv"))

# Tank capacity
dumpers = fleet[fleet["fleet"] == "Dumper"][["vehicle", "tankcap"]].copy()
for df_ in [train_feat, test_feat]:
    df_.drop(columns=[c for c in ["tankcap"] if c in df_.columns], inplace=True, errors="ignore")
train_feat = train_feat.merge(dumpers, on="vehicle", how="left")
test_feat  = test_feat.merge(dumpers, on="vehicle", how="left")
train_feat["tankcap"] = train_feat["tankcap"].fillna(1311).astype(float)
test_feat["tankcap"]  = test_feat["tankcap"].fillna(1311).astype(float)

# Mine encoding
mine_map = fleet.set_index("vehicle")["mine_anon"].to_dict()
mine_enc = {"mine001": 0, "mine002": 1}
for df_ in [train_feat, test_feat]:
    df_["mine_id"] = df_["vehicle"].map(mine_map).map(mine_enc).fillna(-1).astype(int)

# Vehicle encoding
all_veh     = sorted(set(train_feat["vehicle"]) | set(test_feat["vehicle"]))
veh_enc_map = {v: i for i, v in enumerate(all_veh)}
train_feat["veh_enc"] = train_feat["vehicle"].map(veh_enc_map)
test_feat["veh_enc"]  = test_feat["vehicle"].map(veh_enc_map).fillna(-1).astype(int)

# Temporal features
for df_ in [train_feat, test_feat]:
    df_["dow"]        = df_["dpr_date"].dt.dayofweek
    df_["dom"]        = df_["dpr_date"].dt.day
    df_["month"]      = df_["dpr_date"].dt.month
    df_["is_weekend"] = (df_["dow"] >= 5).astype(int)


# ─────────────────────────────────────────────────────────────
# STEP 6 — VEHICLE & MINE HISTORICAL STATISTICS
# ─────────────────────────────────────────────────────────────
print("\nSTEP 6 — Historical Statistics")
global_mean = train_feat["fuel_volume"].mean()
global_med  = train_feat["fuel_volume"].median()

# Per-vehicle stats
veh_stats = (
    train_feat.groupby("vehicle")["fuel_volume"]
    .agg(veh_mean="mean", veh_median="median", veh_std="std",
         veh_min="min", veh_max="max", veh_q25=lambda x: x.quantile(0.25),
         veh_q75=lambda x: x.quantile(0.75))
    .reset_index()
)
train_feat = train_feat.merge(veh_stats, on="vehicle", how="left")
test_feat  = test_feat.merge(veh_stats,  on="vehicle", how="left")
for col in ["veh_mean","veh_median","veh_std","veh_min","veh_max","veh_q25","veh_q75"]:
    test_feat[col]  = test_feat[col].fillna(global_mean)
    train_feat[col] = train_feat[col].fillna(global_mean)

# Per-mine stats
mine_stats = (
    train_feat.groupby("mine_id")["fuel_volume"]
    .agg(mine_mean="mean", mine_std="std", mine_median="median")
    .reset_index()
)
train_feat = train_feat.merge(mine_stats, on="mine_id", how="left")
test_feat  = test_feat.merge(mine_stats,  on="mine_id", how="left")
for col in ["mine_mean","mine_std","mine_median"]:
    test_feat[col]  = test_feat[col].fillna(global_mean)
    train_feat[col] = train_feat[col].fillna(global_mean)

# Per-vehicle per-dow stats
dow_stats = (
    train_feat.groupby(["vehicle", "dow"])["fuel_volume"]
    .mean().rename("veh_dow_mean").reset_index()
)
train_feat = train_feat.merge(dow_stats, on=["vehicle", "dow"], how="left")
test_feat  = test_feat.merge(dow_stats,  on=["vehicle", "dow"], how="left")
test_feat["veh_dow_mean"]  = test_feat["veh_dow_mean"].fillna(global_mean)
train_feat["veh_dow_mean"] = train_feat["veh_dow_mean"].fillna(global_mean)

# Per-vehicle per-month stats
month_stats = (
    train_feat.groupby(["vehicle", "month"])["fuel_volume"]
    .mean().rename("veh_month_mean").reset_index()
)
train_feat = train_feat.merge(month_stats, on=["vehicle", "month"], how="left")
test_feat  = test_feat.merge(month_stats,  on=["vehicle", "month"], how="left")
test_feat["veh_month_mean"]  = test_feat["veh_month_mean"].fillna(global_mean)
train_feat["veh_month_mean"] = train_feat["veh_month_mean"].fillna(global_mean)

# Interaction features
for df_ in [train_feat, test_feat]:
    df_["ign_hr_vs_veh"]   = df_["ign_hr"]   / (df_["veh_mean"]  / (global_mean + 1e-6) + 1e-6)
    df_["dist_km_vs_veh"]  = df_["dist_km"]  / (df_["veh_mean"]  / 100.0 + 1e-6)
    df_["veh_range"]       = df_["veh_max"]  - df_["veh_min"]
    df_["veh_cv"]          = df_["veh_std"]  / (df_["veh_mean"]  + 1e-6)

print(f"  Final train shape: {train_feat.shape}")
print(f"  Final test shape:  {test_feat.shape}")


# ─────────────────────────────────────────────────────────────
# STEP 7 — FEATURE SELECTION
# ─────────────────────────────────────────────────────────────
FEATURES = [
    # Identity / metadata
    "veh_enc", "mine_id", "tankcap",
    # Operational hours (most important)
    "ign_hr", "moving_hr", "idle_hr", "high_spd_hr",
    # Distance
    "dist_km", "cumdist_km",
    # Elevation
    "alt_mean", "alt_std", "alt_min", "alt_max", "alt_range",
    "total_ascent", "total_descent", "net_lift",
    # Speed
    "spd_mean", "spd_std", "spd_max", "spd_p25", "spd_p75", "spd_iqr",
    # Dump events
    "n_dumps", "dumps_per_hr",
    # Heading variability (road curvature)
    "hchg_sum", "hchg_mean",
    # Accelerometer (engine load / terrain roughness)
    "ax_std", "ay_std", "az_mean", "az_std",
    # Ratios
    "idle_ratio", "moving_ratio", "km_per_ign_hr", "ascent_per_km",
    # Refueling
    "refuel_qty", "n_refuels",
    # GPS route fingerprint (NEW — identifies route/terrain from location)
    "lat_mean", "lon_mean", "lat_std", "lon_std",
    "lat_range", "lon_range", "gps_area",
    # Vehicle history
    "veh_mean", "veh_median", "veh_std", "veh_min", "veh_max",
    "veh_q25", "veh_q75", "veh_range", "veh_cv",
    "veh_dow_mean", "veh_month_mean",
    "ign_hr_vs_veh", "dist_km_vs_veh",
    # Mine history
    "mine_mean", "mine_std", "mine_median",
    # Temporal
    "dow", "dom", "month", "is_weekend",
    # Coverage
    "n_rows", "total_dt_sec",
]

# Keep only features present in both datasets
FEATURES = [f for f in FEATURES if f in train_feat.columns and f in test_feat.columns]
print(f"\nUsing {len(FEATURES)} features")

TARGET = "fuel_volume"
X      = train_feat[FEATURES].values.astype(np.float32)
y      = train_feat[TARGET].values.astype(np.float32)
groups = train_feat["vehicle"].values

print(f"X shape: {X.shape}")
print(f"y stats: mean={y.mean():.1f}  std={y.std():.1f}  "
      f"min={y.min():.1f}  max={y.max():.1f}")


# ─────────────────────────────────────────────────────────────
# STEP 8 — LIGHTGBM 5-FOLD GROUP CV
# ─────────────────────────────────────────────────────────────
print("\nSTEP 8 — LightGBM 5-fold GroupKFold Training")
gkf           = GroupKFold(n_splits=5)
oof           = np.zeros(len(X), dtype=np.float64)
models        = []
feat_imp_list = []

for fold, (tr_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_vl, y_vl = X[val_idx], y[val_idx]

    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_vl, y_vl)],
        callbacks=[
            lgb.early_stopping(200, verbose=False),
            lgb.log_evaluation(period=0),
        ],
    )
    oof[val_idx] = model.predict(X_vl)
    rmse = np.sqrt(mean_squared_error(y_vl, oof[val_idx]))
    print(f"  Fold {fold+1} | RMSE: {rmse:>8.2f} | best_iter: {model.best_iteration_:>5d} | "
          f"val_vehs: {np.unique(groups[val_idx]).tolist()}")
    models.append(model)
    feat_imp_list.append(model.feature_importances_)

oof_rmse = np.sqrt(mean_squared_error(y, oof))
print(f"\n  ★ OOF RMSE: {oof_rmse:.2f}")

# Feature importance
imp_df = pd.DataFrame({
    "feature":    FEATURES,
    "importance": np.mean(feat_imp_list, axis=0),
}).sort_values("importance", ascending=False).reset_index(drop=True)
print("\n  Top 25 Features:")
print(imp_df.head(25).to_string(index=False))

# Save OOF
oof_out = train_feat[["vehicle", "dpr_date", TARGET]].copy()
oof_out["oof_pred"] = oof
oof_out.to_csv("oof_predictions.csv", index=False)
print("\n  Saved oof_predictions.csv")


# ─────────────────────────────────────────────────────────────
# STEP 9 — TEST PREDICTIONS
# ─────────────────────────────────────────────────────────────
print("\nSTEP 9 — Test Predictions")
X_test     = test_feat[FEATURES].values.astype(np.float32)
test_preds = np.mean([m.predict(X_test) for m in models], axis=0)

# Post-process: soft clip per vehicle
#   Allow predictions down to 50% of vehicle min (handles unusually short days)
#   Allow up to 150% of vehicle max (handles operational surges)
veh_min_map = veh_stats.set_index("vehicle")["veh_min"].to_dict()
veh_max_map = veh_stats.set_index("vehicle")["veh_max"].to_dict()

clipped = []
for i, (pred, veh) in enumerate(zip(test_preds, test_feat["vehicle"])):
    lo = max(50,  veh_min_map.get(veh, 50)  * 0.5)
    hi = min(1500, veh_max_map.get(veh, 1500) * 1.5)
    clipped.append(float(np.clip(pred, lo, hi)))

test_preds = np.array(clipped)
test_feat["pred_fuel"] = test_preds


# ─────────────────────────────────────────────────────────────
# STEP 10 — BUILD SUBMISSION
# ─────────────────────────────────────────────────────────────
print("\nSTEP 10 — Building submission.csv")
id_map = pd.read_csv(os.path.join(DATA_DIR, "id_mapping.csv"))
id_map["date"] = pd.to_datetime(id_map["date"]).dt.date

test_temp = test_feat[["vehicle", "dpr_date", "pred_fuel"]].copy()
test_temp["dpr_date"] = pd.to_datetime(test_temp["dpr_date"]).dt.date

sub = id_map.merge(
    test_temp,
    left_on=["vehicle", "date"],
    right_on=["vehicle", "dpr_date"],
    how="left",
)

# Fallback: use vehicle median for any unmatched IDs
veh_median_map = veh_stats.set_index("vehicle")["veh_median"].to_dict()
sub["predicted_fuel_value"] = sub["pred_fuel"].fillna(
    sub["vehicle"].map(veh_median_map).fillna(global_med)
)

sub = sub[["id", "predicted_fuel_value"]]

# Sanity checks
assert sub["id"].nunique() == len(sub), "Duplicate IDs in submission!"
assert sub["predicted_fuel_value"].isna().sum() == 0, "NaN predictions found!"

sub.to_csv("submission.csv", index=False)

print(f"\n✅ submission.csv saved: {len(sub)} rows")
print(f"   Prediction stats:")
print(f"     mean={sub['predicted_fuel_value'].mean():.1f}  "
      f"std={sub['predicted_fuel_value'].std():.1f}  "
      f"min={sub['predicted_fuel_value'].min():.1f}  "
      f"max={sub['predicted_fuel_value'].max():.1f}")
print(f"\n   OOF RMSE: {oof_rmse:.2f}")
print("\n" + "=" * 70)
print("DONE ✓  Upload submission.csv to Kaggle")
print("=" * 70)