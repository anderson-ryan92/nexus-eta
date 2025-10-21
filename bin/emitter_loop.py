import csv, json, time, pathlib, datetime as dt

desk = pathlib.Path.home()/ "Desktop"
LANES = {
  "CNSHA_USLAX": {"params": desk/"params_CNSHA_USLAX.json",           "snap": desk/"snapshots_CNSHA_USLAX.csv", "out": desk/"submission_CNSHA_USLAX.csv"},
  "CNNGB_USOAK": {"params": desk/"params_CNNGB_USOAK.json",           "snap": desk/"snapshots_CNNGB_USOAK.csv", "out": desk/"submission_CNNGB_USOAK.csv"},
  "NGAPP_ZACPT": {"params": desk/"params_NGAPP_ZACPT_touch20.json",   "snap": desk/"snapshots_NGAPP_ZACPT.csv", "out": desk/"submission_NGAPP_ZACPT.csv"},
}

def to_dt(s): return dt.datetime.fromisoformat(s.replace("Z","+00:00"))
def iso(x):   return x.strftime("%Y-%m-%dT%H:%M:%SZ")

def load_params(p):
    d = json.loads(p.read_text())
    return d["a"], d["b"], float(d["resid_q05_h"]), float(d["resid_q95_h"]), float(d["band_floor_hours"]), float(d["band_pct"]), d.get("model_version","tiny-tsplit-v1")

def latest_snapshot(snap_path):
    rows=[]
    with open(snap_path, newline='') as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                rows.append({
                    "ts": to_dt(row["timestamp_utc"]),
                    "dist": float(row["dist_to_go_nm"]),
                    "spd":  max(1.0, float(row["last_speed_kn"])),
                })
            except: pass
    if not rows: return None
    rows.sort(key=lambda x: x["ts"])
    return rows[-1]

def emit_submission(lane, latest, a,b,q05,q95, band_floor, band_pct, out_path, model_version):
    yhat = a*(latest["dist"]/latest["spd"]) + b
    mband = max(band_floor, band_pct * yhat)
    lo_h  = min(q05, -mband)
    hi_h  = max(q95,  mband)

    ts   = latest["ts"]
    p50  = ts + dt.timedelta(hours=yhat)
    p05  = ts + dt.timedelta(hours=yhat + lo_h)
    p95  = ts + dt.timedelta(hours=yhat + hi_h)

    with open(out_path, "w", newline='') as f:
        w=csv.writer(f)
        w.writerow(["lane","timestamp_utc","eta_p05","eta_p50","eta_p95","dist_to_go_nm","last_speed_kn","model_version"])
        w.writerow([lane, iso(ts), iso(p05), iso(p50), iso(p95), f"{latest['dist']:.1f}", f"{latest['spd']:.1f}", model_version])

    print(f"[{dt.datetime.utcnow().isoformat()}Z] {lane}: wrote {out_path.name} (ts={iso(ts)})")

def main():
    last_ts = {lane: None for lane in LANES}
    while True:
        for lane, cfg in LANES.items():
            try:
                if not cfg["params"].exists() or not cfg["snap"].exists():
                    continue
                a,b,q05,q95,band_floor,band_pct,ver = load_params(cfg["params"])
                snap = latest_snapshot(cfg["snap"])
                if snap is None: 
                    continue
                prev = last_ts[lane]
                if prev is None or snap["ts"] > prev:
                    emit_submission(lane, snap, a,b,q05,q95, band_floor, band_pct, cfg["out"], ver)
                    last_ts[lane] = snap["ts"]
            except Exception as e:
                print(f"ERROR {lane}: {e}")
        time.sleep(60)

if __name__ == "__main__":
    main()
