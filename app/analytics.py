"""Pure analytics over (unix_ts, count) rows. Times are bucketed in the campus' local timezone.

Set OCC_TZ (e.g. "Asia/Kolkata") to pin the timezone; otherwise the server's local zone is used.
"""
from __future__ import annotations

import os
from datetime import datetime, tzinfo
from zoneinfo import ZoneInfo

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
Rows = list[tuple[float, int]]


def get_tz() -> tzinfo:
    name = os.environ.get("OCC_TZ")
    return ZoneInfo(name) if name else datetime.now().astimezone().tzinfo


def _local(ts: float, tz: tzinfo) -> datetime:
    return datetime.fromtimestamp(ts, tz)


def _avg(total: float, n: int):
    return round(total / n, 1) if n else None


def hourly_profile(rows: Rows, tz: tzinfo) -> list[dict]:
    """Average count for each hour of day (0-23)."""
    sums, ns, peaks = [0.0] * 24, [0] * 24, [0] * 24
    for ts, c in rows:
        h = _local(ts, tz).hour
        sums[h] += c
        ns[h] += 1
        peaks[h] = max(peaks[h], c)
    return [{"hour": h, "avg": _avg(sums[h], ns[h]), "max": peaks[h] if ns[h] else None, "samples": ns[h]}
            for h in range(24)]


def heatmap(rows: Rows, tz: tzinfo) -> dict:
    """7x24 grid (Mon..Sun x hour) of average counts."""
    sums = [[0.0] * 24 for _ in range(7)]
    ns = [[0] * 24 for _ in range(7)]
    for ts, c in rows:
        d = _local(ts, tz)
        sums[d.weekday()][d.hour] += c
        ns[d.weekday()][d.hour] += 1
    return {"days": WEEKDAYS, "values": [[_avg(sums[d][h], ns[d][h]) for h in range(24)] for d in range(7)]}


def timeseries(rows: Rows, bucket_s: int) -> list[dict]:
    """Downsample to fixed buckets (avg and max per bucket)."""
    buckets: dict[int, list[int]] = {}
    for ts, c in rows:
        buckets.setdefault(int(ts // bucket_s) * bucket_s, []).append(c)
    return [{"ts": b, "avg": round(sum(v) / len(v), 1), "max": max(v)} for b, v in sorted(buckets.items())]


def weekday_profile(rows: Rows, tz: tzinfo) -> list[dict]:
    sums, ns = [0.0] * 7, [0] * 7
    for ts, c in rows:
        d = _local(ts, tz).weekday()
        sums[d] += c
        ns[d] += 1
    return [{"day": WEEKDAYS[d], "avg": _avg(sums[d], ns[d])} for d in range(7)]


def hour_label(h: int) -> str:
    def fmt(x):
        x %= 24
        return f"{12 if x % 12 == 0 else x % 12} {'AM' if x < 12 else 'PM'}"
    return f"{fmt(h)}–{fmt(h + 1)}"


def summary(rows: Rows, today_rows: Rows, tz: tzinfo, capacity: int | None, top_n: int = 3) -> dict:
    """Headline numbers for the dashboard."""
    prof = [p for p in hourly_profile(rows, tz) if p["avg"] is not None]
    out: dict = {"samples": len(rows), "capacity": capacity, "peak_hours": [], "quiet_hours": [],
                 "busiest_day": None, "quietest_day": None, "overall_avg": None, "all_time_max": None,
                 "today_peak": None}
    if not prof:
        return out

    ranked = sorted(prof, key=lambda p: p["avg"], reverse=True)
    out["peak_hours"] = [{**p, "label": hour_label(p["hour"])} for p in ranked[:top_n]]

    # "Best time to go": quietest hours while the place is actually in use
    # (ignore closed hours, i.e. below 10% of the busiest hour's average).
    top = ranked[0]["avg"] or 0
    open_hours = [p for p in prof if top and p["avg"] >= 0.10 * top]
    out["quiet_hours"] = [{**p, "label": hour_label(p["hour"])}
                          for p in sorted(open_hours, key=lambda p: p["avg"])[:top_n]]

    days = [d for d in weekday_profile(rows, tz) if d["avg"] is not None]
    out["busiest_day"] = max(days, key=lambda d: d["avg"])["day"]
    out["quietest_day"] = min(days, key=lambda d: d["avg"])["day"]
    out["overall_avg"] = round(sum(c for _, c in rows) / len(rows), 1)
    out["all_time_max"] = max(c for _, c in rows)

    if today_rows:
        ts, c = max(today_rows, key=lambda r: r[1])
        out["today_peak"] = {"count": c, "ts": ts, "time": _local(ts, tz).strftime("%I:%M %p").lstrip("0")}
    if capacity and top:
        out["peak_utilisation_pct"] = round(100 * top / capacity, 1)
    return out


def start_of_today(tz: tzinfo, now: float) -> float:
    d = _local(now, tz)
    return d.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
