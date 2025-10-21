import csv, pathlib, datetime as dt, numpy as np, sys

# Usage:
#   python3 emit_submission.py <LANE> <snapshots.csv> <out.csv>
# Example:
#   python3 emit_submission.py CNSHA_USLAX ~/Desktop/snapshots_CNSHA_USLAX.csv ~/Desktop/submission_CNSHA_USLAX.csv

def to_dt(s): return dt.datetime.fromisoformat(s.replace("Z","+00:00"))

lane, snaps_path, out_path = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])

# Load snapshots and keep only the MOST RECENT snapshot
with open(snaps_path, newline='') as f:
    r = csv.DictReader(f)
    rows = []
    for row in r:
        try:
            rows.append({
                "ts": to_dt(row["timestamp_utc"]),
                "dist": float(row["dist_to_go_nm"]),
                "spd":  max(1.0, float(row["last_speed_kn"])),
            })
        except: pass

if not rows:
    raise SystemExit("No snapshots found.")

rows.sort(key=lambda x: x["ts"])
latest = rows[-1]

# Train tiny model on ALL snapshots so far (self-supervised with proxy: y ~ a*(dist/spd)+b using monotone target)
# NOTE: for demo we fit on snapshots’ internal consistency; in production you'd train offline and just infer here.
X = np.array([[r["dist"]/r["spd"], 1.0] for r in rows], dtype=float)
# crude pseudo-target: proportional to physics time-to-go; scale absorbed by (a,b)
y = np.array([r["dist"]/r["spd"] for r in rows], dtype=float)
w = np.linalg.lstsq(X, y, rcond=None)[0]
a, b = float(w[0]), float(w[1])

def predict_hours(dist, spd):
    yhat = a*(dist/max(1.0,spd)) + b
    band = max(6.0, 0.30*yhat)  # calibration rule from proof
    return yhat, band

yhat, band = predict_hours(latest["dist"], latest["spd"])
ts = latest["ts"]

# Emit in a validator-friendly schema
# Columns: lane,timestamp_utc,eta_p05,eta_p50,eta_p95,dist_to_go_nm,last_speed_kn,model_version
def iso(x): return x.strftime("%Y-%m-%dT%H:%M:%SZ")
eta50 = ts + dt.timedelta(hours=yhat)
eta05 = ts + dt.timedelta(hours=yhat - band)
eta95 = ts + dt.timedelta(hours=yhat + band)

with open(out_path, "w", newline="") as f:
    wcsv = csv.writer(f)
    wcsv.writerow(["lane","timestamp_utc","eta_p05","eta_p50","eta_p95","dist_to_go_nm","last_speed_kn","model_version"])
    wcsv.writerow([lane, iso(ts), iso(eta05), iso(eta50), iso(eta95), f"{latest['dist']:.1f}", f"{latest['spd']:.1f}", "tiny-v0.1"])

print("Wrote submission:", out_path)
