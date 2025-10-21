import csv, datetime as dt, pathlib, sys, numpy as np

# Usage: python3 miner_predict.py <snapshots.csv> <out_predictions.csv> <arrival_lat> <arrival_lon>
# Example: python3 miner_predict.py ~/Desktop/snapshots_CNSHA_USLAX.csv ~/Desktop/preds_CNSHA_USLAX.csv 33.732 -118.267

def to_dt(s): return dt.datetime.fromisoformat(s.replace("Z","+00:00"))
def add_hours(ts_iso, h): 
    t = to_dt(ts_iso); 
    return (t + dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ")

if len(sys.argv) != 5:
    print("Usage: python3 miner_predict.py <snapshots.csv> <out.csv> <arr_lat> <arr_lon>")
    sys.exit(1)

snap_csv = pathlib.Path(sys.argv[1])
out_csv  = pathlib.Path(sys.argv[2])

# Train a tiny linear model on the snapshots using the label you already built
# We look for a sibling label file named labels_<LANE>.csv in Desktop automatically.
desk = pathlib.Path.home()/ "Desktop"
label_guess = None
if "CNSHA_USLAX" in snap_csv.name:
    label_guess = desk / "labels_CNSHA_USLAX.csv"
elif "CNNGB_USOAK" in snap_csv.name:
    label_guess = desk / "labels_CNNGB_USOAK.csv"

if not (label_guess and label_guess.exists()):
    print("Could not find label file for this lane; expected:", label_guess)
    sys.exit(1)

# Load label (actual arrival)
with open(label_guess, newline='') as f:
    actual = to_dt(next(csv.DictReader(f))['actual_berth_utc'])

# Load snapshots and build (feature, target)
rows, X, y = [], [], []
with open(snap_csv, newline='') as f:
    r = csv.DictReader(f)
    for row in r:
        ts = to_dt(row['timestamp_utc'])
        hrs_true = (actual - ts).total_seconds()/3600.0
        if hrs_true <= 0: 
            continue
        dist = float(row['dist_to_go_nm'])
        spd  = max(1.0, float(row['last_speed_kn']))
        X.append([dist/spd, 1.0])  # physics feature + bias
        y.append(hrs_true)
        rows.append((row['timestamp_utc'], dist, spd))

X = np.array(X); y = np.array(y)
w = np.linalg.lstsq(X, y, rcond=None)[0]
a, b = float(w[0]), float(w[1])

# Confidence band: ±max(6h, 30% of predicted time)
with open(out_csv, 'w', newline='') as f:
    wcsv = csv.DictWriter(f, fieldnames=['timestamp_utc','dist_to_go_nm','last_speed_kn','eta_p50','eta_p05','eta_p95'])
    wcsv.writeheader()
    for (ts, dist, spd) in rows:
        yhat = a*(dist/spd) + b
        band = max(6.0, 0.30 * yhat)
        wcsv.writerow({
            'timestamp_utc': ts,
            'dist_to_go_nm': f"{dist:.1f}",
            'last_speed_kn': f"{spd:.1f}",
            'eta_p50': add_hours(ts, yhat),
            'eta_p05': add_hours(ts, yhat - band),
            'eta_p95': add_hours(ts, yhat + band),
        })

print("Wrote:", out_csv)
