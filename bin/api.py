import os, csv, pathlib, datetime as dt
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

app = FastAPI(title="Nexus-ETA API", version="0.1")

def latest_row(path: pathlib.Path):
    if not path.exists(): return None
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
        if not rows: return None
        # pick the newest snapshot by timestamp_utc
        rows.sort(key=lambda r: r.get("timestamp_utc",""))
        return rows[-1]

@app.get("/health")
def health():
    return {"ok": True, "time_utc": dt.datetime.utcnow().isoformat() + "Z"}

@app.get("/lanes/{lane}/latest")
def lane_latest(lane: str):
    # Expect a submission_{LANE}.csv (what your emitter writes)
    sub = DATA / f"submission_{lane}.csv"
    row = latest_row(sub)
    if not row:
        raise HTTPException(status_code=404, detail=f"No submission rows for lane {lane}")
    # minimal buyer payload
    payload = {
        "lane": lane,
        "timestamp_utc": row["timestamp_utc"],
        "eta": {
            "p05": row["eta_p05"],
            "p50": row["eta_p50"],
            "p95": row["eta_p95"],
        },
        "dist_to_go_nm": row.get("dist_to_go_nm"),
        "last_speed_kn": row.get("last_speed_kn"),
        "model_version": row.get("model_version",""),
    }
    return JSONResponse(payload)
