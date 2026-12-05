from datetime import datetime, timezone

from app import analytics

UTC = timezone.utc


def ts(day, hour, minute=0):
    # 2026-11-02 is a Monday
    return datetime(2026, 11, 2 + day, hour, minute, tzinfo=UTC).timestamp()


def make_rows():
    rows = []
    for day in range(7):
        for hour in range(24):
            if 8 <= hour < 22:
                n = 100 if hour in (14, 15) else (80 if hour == 11 else 30)
                if day >= 5:
                    n //= 2
            else:
                n = 0
            rows.append((ts(day, hour), n))
            rows.append((ts(day, hour, 30), n))
    return rows


def test_hourly_profile():
    prof = analytics.hourly_profile(make_rows(), UTC)
    assert len(prof) == 24
    assert prof[3]["avg"] == 0
    assert prof[14]["samples"] == 14
    assert prof[14]["avg"] > prof[11]["avg"] > prof[9]["avg"]


def test_heatmap_shape_and_weekend():
    hm = analytics.heatmap(make_rows(), UTC)
    assert hm["days"][0] == "Mon" and len(hm["values"]) == 7 and len(hm["values"][0]) == 24
    assert hm["values"][0][14] == 100 and hm["values"][6][14] == 50


def test_heatmap_missing_is_none():
    hm = analytics.heatmap([(ts(0, 9), 5)], UTC)
    assert hm["values"][0][9] == 5 and hm["values"][1][9] is None


def test_summary_peaks_and_quiet_ignore_closed_hours():
    rows = make_rows()
    today = [r for r in rows if r[0] >= ts(6, 0)]
    s = analytics.summary(rows, today, UTC, capacity=200)
    assert {p["hour"] for p in s["peak_hours"][:2]} == {14, 15}
    assert s["peak_hours"][0]["label"] in ("2 PM–3 PM", "3 PM–4 PM")
    assert all(8 <= q["hour"] < 22 for q in s["quiet_hours"])  # closed hours excluded
    assert s["busiest_day"] == "Mon" and s["quietest_day"] in ("Sat", "Sun")
    assert s["today_peak"]["count"] == 50
    assert s["all_time_max"] == 100
    assert 0 < s["peak_utilisation_pct"] <= 50


def test_summary_empty():
    s = analytics.summary([], [], UTC, None)
    assert s["peak_hours"] == [] and s["busiest_day"] is None


def test_timeseries_buckets():
    rows = [(0, 2), (100, 4), (300, 10)]
    out = analytics.timeseries(rows, 300)
    assert out == [{"ts": 0, "avg": 3.0, "max": 4}, {"ts": 300, "avg": 10.0, "max": 10}]


def test_hour_label_wraps():
    assert analytics.hour_label(23) == "11 PM–12 AM"
    assert analytics.hour_label(0) == "12 AM–1 AM"
