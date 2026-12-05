"""FastAPI backend: ingest counts from detectors, serve analytics and the dashboard.

Run:  uvicorn app.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import csv
import io
import os
import time
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import analytics
from .db import DEFAULT_DB, ROOT, Database

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_SNAPSHOT_BYTES = 3 * 1024 * 1024
LIVE_AFTER_S = 180  # a source is "live" if it reported within this window

SourceId = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")


class SourceIn(BaseModel):
    id: str = SourceId
    name: str = Field(min_length=1, max_length=120)
    kind: Literal["crowd", "parking"] = "crowd"
    capacity: int | None = Field(default=None, ge=1)


class CountIn(BaseModel):
    source_id: str = SourceId
    count: int = Field(ge=0)
    ts: float | None = Field(default=None, description="unix seconds; defaults to server time")
    slots: dict[str, bool] | None = None


class CountBatch(BaseModel):
    counts: list[CountIn] = Field(max_length=5000)


def create_app(db_path: str | None = None, snapshot_dir: str | None = None) -> FastAPI:
    db = Database(db_path or DEFAULT_DB)
    snaps = Path(snapshot_dir or (ROOT / "data" / "snapshots"))
    snaps.mkdir(parents=True, exist_ok=True)
    api_key = os.environ.get("OCC_API_KEY")

    app = FastAPI(title="Campus Occupancy API", version="1.0.0")
    app.state.db = db

    def require_key(x_api_key: str | None = Header(default=None)):
        if api_key and x_api_key != api_key:
            raise HTTPException(401, "Invalid or missing X-API-Key")

    def source_or_404(source_id: str) -> dict:
        src = db.get_source(source_id)
        if not src:
            raise HTTPException(404, f"Unknown source '{source_id}'")
        return src

    # -- ingest --------------------------------------------------------------
    @app.post("/api/sources", dependencies=[Depends(require_key)])
    def upsert_source(body: SourceIn):
        return db.upsert_source(body.id, body.name, body.kind, body.capacity)

    @app.delete("/api/sources/{source_id}", dependencies=[Depends(require_key)])
    def delete_source(source_id: str):
        if not db.delete_source(source_id):
            raise HTTPException(404, "Unknown source")
        return {"deleted": source_id}

    def _store(counts: list[CountIn]) -> int:
        known = {s["id"] for s in db.list_sources()}
        missing = {c.source_id for c in counts} - known
        if missing:
            raise HTTPException(404, f"Unknown source(s): {', '.join(sorted(missing))}. Register via POST /api/sources")
        now = time.time()
        return db.add_counts([(c.source_id, c.ts or now, c.count, c.slots) for c in counts])

    @app.post("/api/counts", dependencies=[Depends(require_key)])
    def add_count(body: CountIn):
        return {"stored": _store([body])}

    @app.post("/api/counts/batch", dependencies=[Depends(require_key)])
    def add_counts(body: CountBatch):
        return {"stored": _store(body.counts)}

    @app.put("/api/sources/{source_id}/snapshot", dependencies=[Depends(require_key)])
    async def put_snapshot(source_id: str, request: Request):
        source_or_404(source_id)  # also guarantees a safe filename
        data = await request.body()
        if not data.startswith(b"\xff\xd8") or len(data) > MAX_SNAPSHOT_BYTES:
            raise HTTPException(400, "Expected a JPEG under 3 MB")
        tmp = snaps / f"{source_id}.jpg.tmp"
        tmp.write_bytes(data)
        tmp.replace(snaps / f"{source_id}.jpg")
        return {"ok": True}

    # -- read ----------------------------------------------------------------
    @app.get("/api/sources")
    def list_sources():
        now = time.time()
        out = []
        for s in db.list_sources():
            latest = db.latest(s["id"])
            s["latest"] = latest
            s["live"] = bool(latest and now - latest["ts"] < LIVE_AFTER_S)
            out.append(s)
        return out

    @app.get("/api/sources/{source_id}/latest")
    def latest(source_id: str):
        src = source_or_404(source_id)
        row = db.latest(source_id)
        if not row:
            return {"source": src, "latest": None, "live": False}
        pct = round(100 * row["count"] / src["capacity"], 1) if src["capacity"] else None
        return {"source": src, "latest": {**row, "pct": pct},
                "live": time.time() - row["ts"] < LIVE_AFTER_S,
                "has_snapshot": (snaps / f"{source_id}.jpg").exists()}

    @app.get("/api/sources/{source_id}/snapshot")
    def get_snapshot(source_id: str):
        source_or_404(source_id)
        path = snaps / f"{source_id}.jpg"
        if not path.exists():
            raise HTTPException(404, "No snapshot yet")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/sources/{source_id}/timeseries")
    def timeseries(source_id: str, hours: float = Query(24, gt=0, le=24 * 90),
                   bucket: int = Query(300, ge=10, le=86400)):
        source_or_404(source_id)
        rows = db.series(source_id, time.time() - hours * 3600)
        return {"bucket_s": bucket, "points": analytics.timeseries(rows, bucket)}

    @app.get("/api/sources/{source_id}/hourly")
    def hourly(source_id: str, days: int = Query(28, ge=1, le=365)):
        source_or_404(source_id)
        rows = db.series(source_id, time.time() - days * 86400)
        return {"days": days, "hours": analytics.hourly_profile(rows, analytics.get_tz())}

    @app.get("/api/sources/{source_id}/heatmap")
    def heatmap(source_id: str, days: int = Query(28, ge=1, le=365)):
        source_or_404(source_id)
        rows = db.series(source_id, time.time() - days * 86400)
        return analytics.heatmap(rows, analytics.get_tz())

    @app.get("/api/sources/{source_id}/summary")
    def summary(source_id: str, days: int = Query(28, ge=1, le=365)):
        src = source_or_404(source_id)
        tz = analytics.get_tz()
        now = time.time()
        rows = db.series(source_id, now - days * 86400)
        today = db.series(source_id, analytics.start_of_today(tz, now))
        return {"days": days, **analytics.summary(rows, today, tz, src["capacity"])}

    @app.get("/api/sources/{source_id}/export.csv")
    def export_csv(source_id: str, days: int = Query(28, ge=1, le=365)):
        source_or_404(source_id)
        tz = analytics.get_tz()
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["timestamp_local", "unix_ts", "count"])
        for ts, c in db.series(source_id, time.time() - days * 86400):
            w.writerow([analytics._local(ts, tz).isoformat(timespec="seconds"), round(ts, 1), c])
        return Response(buf.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{source_id}.csv"'})

    @app.get("/api/health")
    def health():
        return {"ok": True}

    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="dashboard")
    return app


app = create_app()
