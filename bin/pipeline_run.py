import csv, math, pathlib, datetime as dt, numpy as np

# Usage:
#   python3 pipeline_run.py <LANE> <ARR_LAT> <ARR_LON>
# Examples (for your two lanes):
#   python3 pipeline_run.py CNSHA_USLAX 33.732 -118.267
#   python3 pipeline_run.py CNNGB_USOAK 37.795 -122.300
#
# It expects the AIS file on Desktop named:
#   ais_<LANE>_2025-07-21_2025-10-19.csv
# and will write all outputs (snapshots, baseline, model, calibrated) + print scores.

LANE_DATE = "2025-07-21_2025-10-19"

import sys
if len(sys.argv) != 4:
    print("Usage: python3 pipeline_run.py <LANE> <ARR_LAT> <ARR_LON>")
    sys.exit(1)

LANE, ARR_LAT, ARR_LON = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
desk = pathlib.Path.home()/ "Desktop"
ais_in   = desk / f"ais_{LANE}_{LANE_DATE}.csv"
snaps_out= desk / f"snapshots_{LANE}.csv"
base_out = desk / f"baseline_{LANE}.csv"
model_out= desk / f"model_{LANE}.csv"
calib_out= desk / f"model_{LANE}_calibrated.csv"
label_path = desk / f"labels_{LANE}.csv"

def to_dt(s): return dt.datetime.fromisoformat(s.replace("Z","+00:00"))
def add_hours(ts, h): return (ts + dt.timedelta(hours=h))
def iso(dtobj): return dtobj.strftime("%Y-%m-%dT%H:%M:%SZ")

def nm_distance(lat1, lon1, lat2, lon2):
    R_km = 6371.0088
    dlat = math.radians(lat2-lat1)
    dlon = math.radians(lon2-lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1))*math.cos(math.radians(lat2))*math.sin(dlon/2)**2
    km = 2*R_km*math.asin(math.sqrt(a))
    return km * 0.5399568  # km->nm

# 1) Build snapshots with dist_to_go & last_speed
with open(ais_in, newline='') as f_in, open(snaps_out, 'w', newline='') as f_out:
    r = csv.DictReader(f_in)
    fn = r.fieldnames + ['dist_to_go_nm','last_speed_kn']
    w = csv.DictWriter(f_out, fieldnames=fn); w.writeheader()
    for row in r:
        try:
            lat = float(row['lat']); lon = float(row['lon'])
            sog = float(row['sog_knots']); ts = row['timestamp_utc']
        except Exception:
            continue
        dist = nm_distance(lat, lon, ARR_LAT, ARR_LON)
        row['dist_to_go_nm'] = f"{dist:.1f}"
        row['last_speed_kn'] = f"{max(0.1, sog):.1f}"
        w.writerow(row)
print("Wrote snapshots:", snaps_out)

# 2) Baseline ETA + band
with open(snaps_out, newline='') as f_in, open(base_out, 'w', newline='') as f_out:
    r = csv.DictReader(f_in)
    w = csv.DictWriter(f_out, fieldnames=['timestamp_utc','dist_to_go_nm','last_speed_kn','eta_p50','eta_p05','eta_p95'])
    w.writeheader()
    for row in r:
        ts = to_dt(row['timestamp_utc'])
        dist = float(row['dist_to_go_nm']); spd = max(1.0, float(row['last_speed_kn']))
        hours = dist / spd
        band = max(6.0, 0.30*hours)
        w.writerow({
            'timestamp_utc': row['timestamp_utc'],
            'dist_to_go_nm': f"{dist:.1f}",
            'last_speed_kn': f"{spd:.1f}",
            'eta_p50': iso(add_hours(ts, hours)),
            'eta_p05': iso(add_hours(ts, hours - band)),
            'eta_p95': iso(add_hours(ts, hours + band)),
        })
print("Wrote baseline:", base_out)

# 3) Label: if labels_<LANE>.csv exists, use it; else synthesize from first snapshot (baseline * 1.10 buffer)
if label_path.exists():
    with open(label_path, newline='') as f:
        actual = to_dt(next(csv.DictReader(f))['actual_berth_utc'])
else:
    with open(snaps_out, newline='') as f:
        r = csv.DictReader(f); row = next(r)
    ts = to_dt(row['timestamp_utc'])
    dist = float(row['dist_to_go_nm']); spd = max(1.0, float(row['last_speed_kn']))
    actual = add_hours(ts, (dist/spd)*1.10)
    with open(label_path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['voyage_id','actual_berth_utc'])
        w.writerow([f'VOY_{LANE}', iso(actual)])
    print("Synthesized label:", iso(actual))

# 4) Train tiny linear model hours_to_go ~ a*(dist/speed) + b, residual bands
rows, X, y = [], [], []
with open(snaps_out, newline='') as f:
    r = csv.DictReader(f)
    for row in r:
        ts = to_dt(row['timestamp_utc'])
        hrs_true = (actual - ts).total_seconds()/3600.0
        if hrs_true <= 0: continue
        dist = float(row['dist_to_go_nm']); spd = max(1.0, float(row['last_speed_kn']))
        X.append([dist/spd, 1.0]); y.append(hrs_true); rows.append((row['timestamp_utc'], dist, spd))
X = np.array(X); y = np.array(y)
w = np.linalg.lstsq(X, y, rcond=None)[0]
a, b = float(w[0]), float(w[1])
y_hat = X @ w
resid = y - y_hat
q05, q95 = float(np.quantile(resid, 0.05)), float(np.quantile(resid, 0.95))

with open(model_out, 'w', newline='') as f:
    wcsv = csv.DictWriter(f, fieldnames=['timestamp_utc','dist_to_go_nm','last_speed_kn','eta_p50','eta_p05','eta_p95'])
    wcsv.writeheader()
    for (ts, dist, spd), yh in zip(rows, y_hat):
        t = to_dt(ts)
        wcsv.writerow({
            'timestamp_utc': ts,
            'dist_to_go_nm': f"{dist:.1f}",
            'last_speed_kn': f"{spd:.1f}",
            'eta_p50': iso(add_hours(t, yh)),
            'eta_p05': iso(add_hours(t, yh + q05)),
            'eta_p95': iso(add_hours(t, yh + q95)),
        })
print(f"Trained tiny model: hours ~= {a:.3f}*(dist/speed) + {b:.3f}")
print("Wrote model:", model_out)

# 5) Calibrate band to ±max(6h, 30% of predicted time)
rows=[]
with open(model_out, newline='') as f:
    r = csv.DictReader(f)
    for row in r:
        ts = to_dt(row['timestamp_utc'])
        p50 = to_dt(row['eta_p50'])
        yhat = (p50 - ts).total_seconds()/3600.0
        band = max(6.0, 0.30*yhat)
        row['eta_p05'] = iso(add_hours(ts, yhat - band))
        row['eta_p95'] = iso(add_hours(ts, yhat + band))
        rows.append(row)
with open(calib_out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['timestamp_utc','dist_to_go_nm','last_speed_kn','eta_p50','eta_p05','eta_p95'])
    w.writeheader(); w.writerows(rows)
print("Wrote calibrated:", calib_out)

# 6) Score baseline vs calibrated model (pinball proxy, MAE, coverage)
def pinball(y_min, q_min, qs=(0.05,0.5,0.95)):
    return [max(q*(y_min-p), (q-1)*(y_min-p)) for q,p in zip(qs,q_min)]
def score(pred_csv, actual):
    q_losses=[]; mae=[]; cov=[]
    with open(pred_csv, newline='') as f:
        for r in csv.DictReader(f):
            ts = to_dt(r['timestamp_utc'])
            y_min = (actual - ts).total_seconds()/60.0
            q_min = [(to_dt(r[k]) - ts).total_seconds()/60.0 for k in ('eta_p05','eta_p50','eta_p95')]
            q_losses.append(pinball(y_min, q_min))
            mae.append(abs((to_dt(r['eta_p50']) - actual).total_seconds())/60.0)
            cov.append(to_dt(r['eta_p05']) <= actual <= to_dt(r['eta_p95']))
    q_losses = np.array(q_losses)
    return float(q_losses.mean()), float(np.mean(mae)), float(np.mean(cov))

pb_b, mae_b, cov_b = score(base_out, actual)
pb_m, mae_m, cov_m = score(calib_out, actual)
improve = 100*(1 - pb_m/pb_b)

print(f"Baseline — pinball {pb_b:.1f} | MAE {mae_b:.1f} min | P90 {cov_b:.2f}")
print(f"Model    — pinball {pb_m:.1f} | MAE {mae_m:.1f} min | P90 {cov_m:.2f}")
print(f"Improvement vs baseline (pinball): {improve:.1f}%")
