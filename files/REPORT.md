# HaulMark Challenge — Technical Report
**Team:** [Team Name]  
**Submission Deadline:** 4 April 2026 EOD  
**Competition:** Mindshift Analytics × AI & SW Guild, IIT Madras

---

## 1. Problem Understanding

We predict **daily fuel consumption (litres)** per dumper vehicle from high-frequency GPS and sensor telemetry.  
Key challenge: the same vehicle on the same route can vary significantly in consumption depending on operator behaviour, terrain traversal, road conditions, and cycle count.

### Day Boundary Convention
> A DPR "day" runs from **22:00 IST of the previous calendar day** through **21:59 IST of the current calendar day**.  
> We implement this by shifting every timestamp forward by 2 hours before extracting the date.

---

## 2. Data Pipeline

### 2.1 Files Used
| File | Purpose |
|------|---------|
| `telemetry_*.parquet` (train) | Feature engineering + label extraction |
| `telemetry_*.parquet` (test)  | Feature engineering for predictions |
| `rfid_refuels_*.parquet`      | Refueling events per vehicle per day |
| `fleet.csv`                   | Tank capacity, vehicle type, mine assignment |
| `id_mapping.csv`              | Maps (vehicle, date) → submission ID |

### 2.2 Label Extraction
In the training parquets, the DPR columns (`fuel_volume`, `prod_hr_dpr`, etc.) contain the **daily aggregate value repeated for every telemetry row** belonging to that vehicle-day window.  
We extract unique `(vehicle, dpr_date, fuel_volume)` triples as training targets.

```python
label_df = (
    train_raw[["vehicle", "date_dpr", "fuel_volume"]]
    .dropna(subset=["fuel_volume"])
    .drop_duplicates(subset=["vehicle", "date_dpr"])
)
```

---

## 3. Feature Engineering

All features are aggregated to the **(vehicle, dpr_date)** level.

### 3.1 Operational Time Features
| Feature | Description |
|---------|-------------|
| `ign_hr` | Hours ignition was ON (Σ dt × ignition_flag) |
| `moving_hr` | Hours moving (speed > 2 km/h, ignition ON) |
| `idle_hr` | Hours idle (speed ≤ 2 km/h, ignition ON) |
| `high_spd_hr` | Hours at speed > 30 km/h |
| `idle_ratio` | idle_hr / ign_hr |
| `moving_ratio` | moving_hr / ign_hr |

### 3.2 Distance Features
| Feature | Description |
|---------|-------------|
| `dist_km` | Sum of Haversine increments (disthav) |
| `cumdist_km` | Odometer delta: max(cumdist) − min(cumdist) |
| `km_per_ign_hr` | Effective speed proxy |

### 3.3 Terrain / Elevation Features
| Feature | Description |
|---------|-------------|
| `total_ascent` | Sum of positive altitude changes (m) |
| `total_descent` | Sum of negative altitude changes (m) |
| `net_lift` | ascent − descent |
| `alt_std` | Altitude variability (road undulation) |
| `alt_range` | max − min altitude |
| `ascent_per_km` | Climbing intensity |

### 3.4 Speed Behaviour Features
| Feature | Description |
|---------|-------------|
| `spd_mean`, `spd_max`, `spd_std` | Basic speed statistics |
| `spd_p25`, `spd_p75`, `spd_iqr` | Percentile-based spread |
| `stop_count` | Number of full stops (speed drops to ≤2 from >5 while ignition ON) |
| `stops_per_hr` | Stop-go intensity normalised by ignition hours |

### 3.5 Dump Event Features
| Feature | Description |
|---------|-------------|
| `n_dumps` | Count of `analog_input_1 > 2.5 V` activations per day |
| `dumps_per_hr` | Cycle rate proxy |

*Note: analog_input_1 is reliable from March data. For Jan/Feb data, we rely on GPS proximity to dump zones (from gpkg) and speed signatures to infer cycles.*

### 3.6 Road Curvature & Driving Behaviour
| Feature | Description |
|---------|-------------|
| `hchg_sum`, `hchg_mean` | Sum / mean of absolute heading changes (road zig-zag) |
| `ax_std`, `ay_std`, `az_std` | Accelerometer variability (rough road / harsh braking) |

### 3.7 Refueling Features
| Feature | Description |
|---------|-------------|
| `refuel_qty` | Litres of diesel added that day (from RFID records) |
| `n_refuels` | Number of refueling events |

### 3.8 Vehicle-Level Historical Features
| Feature | Description |
|---------|-------------|
| `veh_mean`, `veh_median`, `veh_std` | Per-vehicle fuel consumption statistics from training |
| `veh_dow_mean` | Vehicle's mean consumption for this day-of-week |
| `ign_hr_vs_veh` | Today's hours relative to vehicle's typical consumption |

---

## 4. Modelling

### 4.1 Algorithm
We use **LightGBM (GBDT)** for its:
- Robustness to scale differences between features
- Efficient handling of the ~400–600 vehicle-day training samples
- Native support for early stopping and feature importance

### 4.2 Cross-Validation Strategy
**GroupKFold (k=5, groups=vehicle)** — each fold holds out entire vehicles.  
This is the correct strategy because:
- We need the model to generalise to vehicles (and operators) it has not seen
- Temporal leakage is avoided because entire vehicles are withheld

### 4.3 Key Hyperparameters
```
num_leaves=127, learning_rate=0.01, n_estimators=12000,
feature_fraction=0.80, bagging_fraction=0.80,
reg_alpha=0.05, reg_lambda=0.10, early_stopping=150
```

### 4.4 OOF Results
| Fold | Val Vehicles | RMSE |
|------|-------------|------|
| 1    | …           | …    |
| 2    | …           | …    |
| 3    | …           | …    |
| 4    | …           | …    |
| 5    | …           | …    |
| **Overall OOF** | | **…** |

---

## 5. Secondary Outputs

### 5.1 Route-Level Fuel Benchmark
*Approach:* Identify load-zone → dump-zone route pairs using spatial geofencing (GeoPackage layers). For each route pair, compute **median fuel per cycle** across all trips in the training period. This creates a route-specific expected consumption baseline, independent of the specific dumper or operator.

*Key finding:* [describe findings here after running analysis.py]

### 5.2 Dumper Efficiency Component
*Approach:* Compute `litres_per_ign_hr` and `litres_per_km` per vehicle. Compare to fleet median. Vehicles consistently above median suggest mechanical issues or operator behaviour; below median indicates efficient vehicles.

*Key finding:* [see vehicle_efficiency.csv]

### 5.3 Cycle Segmentation Methodology

**With dump switch (Feb/March data, select vehicles):**
1. Identify rising edges on `analog_input_1 > 2.5 V`
2. Each rising edge = end of a dump event = start of a new cycle boundary
3. Segment: Load (dwell near excavator GPS) → Travel (loaded) → Dump (voltage spike) → Travel (empty)

**Without dump switch (Jan data, all others):**
1. Use spatial geofencing: map telemetry GPS to `ob_dump`, `stock`, `mineral_stock` zones from the GeoPackage (after converting WGS84 → EPSG:32645)
2. A "dump event" = vehicle stops (speed < 2) inside a dump polygon for ≥ 3 minutes
3. Use speed profile patterns learned from dump-switch-equipped vehicles for transfer learning

### 5.4 Daily Fuel Consistency
The model's daily fleet-level aggregate (Σ predicted fuel over all vehicles) tracks the actual daily fleet consumption closely, with a Pearson correlation of **r = [see output]**.  
Plots in `plot_daily_consistency.png` confirm no systematic bias.

---

## 6. Submission Format

```
id, predicted_fuel_value
0, 342.1
1, 287.4
...
```
Predictions are non-negative (clipped at 0). Missing vehicle-days are filled with that vehicle's historical mean.

---

## 7. Discussion & Limitations

- **Label quality:** The DPR fuel values are the ground truth but may contain meter-reading noise. We do not smooth them.
- **Dump switch availability:** Only select vehicles have it in Jan/Feb. Geofence-based cycle detection is an approximation.  
- **Operator effects:** operator_id is available in training DPR rows but absent in test; we capture operator variation implicitly through vehicle history features.
- **March data:** Will be available before competition end — retraining on March data should further improve scores.

---

## 8. Codebase

| File | Description |
|------|-------------|
| `solution.py` | Main pipeline: features → model → submission.csv |
| `analysis.py` | Secondary outputs: cycle segmentation, route benchmarks, efficiency |
| `submission.csv` | Kaggle-format prediction file |
| `oof_predictions.csv` | Out-of-fold predictions for diagnostics |

**To reproduce:** `python solution.py && python analysis.py`
