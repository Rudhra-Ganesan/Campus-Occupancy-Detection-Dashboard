"""Fill the database with realistic synthetic history so the dashboard has something to show.

    python scripts/seed_demo.py                 # 28 days, library + parking lot
    python scripts/seed_demo.py --days 60 --reset
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.db import DEFAULT_DB, Database  # noqa: E402


def bump(h: float, centre: float, width: float, height: float) -> float:
    return height * math.exp(-((h - centre) ** 2) / (2 * width ** 2))


def library_level(dt: datetime) -> float:
    """Fraction of capacity in use. Open 8:00-23:00; lunch, afternoon and evening study peaks."""
    h = dt.hour + dt.minute / 60
    if h < 8 or h >= 23:
        return 0.0
    level = bump(h, 11.5, 1.4, 0.55) + bump(h, 15.5, 1.8, 0.80) + bump(h, 20.0, 1.5, 0.50) + 0.05
    if dt.weekday() == 4:   # Friday evening is quiet
        level *= 0.85 if h < 17 else 0.5
    if dt.weekday() >= 5:   # weekend
        level *= 0.45
    return level


def parking_level(dt: datetime) -> float:
    """Commuter lot: fills fast 8-10, stays full through lectures, empties after 17."""
    h = dt.hour + dt.minute / 60
    if h < 6 or h >= 23:
        return 0.02
    fill = 1 / (1 + math.exp(-(h - 8.8) * 2.2))
    empty = 1 / (1 + math.exp((h - 17.0) * 1.3))
    level = 0.05 + 0.92 * fill * empty + bump(h, 19.5, 1.0, 0.12)
    if dt.weekday() >= 5:
        level = 0.05 + 0.25 * fill * empty
    return level


SOURCES = [
    ("library", "Main Library", "crowd", 250, library_level),
    ("lot-a", "Parking Lot A", "parking", 120, parking_level),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", default=DEFAULT_DB)
    p.add_argument("--days", type=int, default=28)
    p.add_argument("--step", type=int, default=300, help="seconds between samples")
    p.add_argument("--reset", action="store_true", help="delete existing demo sources first")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    rng = random.Random(args.seed)
    db = Database(args.db)
    now = time.time()
    start = now - args.days * 86400
    for sid, name, kind, cap, level_fn in SOURCES:
        if args.reset:
            db.delete_source(sid)
        db.upsert_source(sid, name, kind, cap)
        rows = []
        exam_start = now - 7 * 86400  # last week = exam week, library busier
        ts = start
        while ts <= now:
            dt = datetime.fromtimestamp(ts)
            lvl = level_fn(dt)
            if kind == "crowd" and ts >= exam_start and lvl > 0:
                lvl *= 1.25
            day_factor = 1 + 0.08 * math.sin(ts / 86400 * 2.1)  # day-to-day variation
            n = cap * lvl * day_factor + rng.gauss(0, cap * 0.025)
            rows.append((sid, ts, int(max(0, min(cap, round(n)))), None))
            ts += args.step
        db.add_counts(rows)
        print(f"{sid}: {len(rows)} samples over {args.days} days")
    print(f"Database: {args.db}")


if __name__ == "__main__":
    main()
