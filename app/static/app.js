const $ = (id) => document.getElementById(id);
const REFRESH_MS = 15000;
let charts = {};
let current = null;

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const api = async (path) => {
  const r = await fetch(path, { cache: "no-store" });
  if (!r.ok) throw new Error(`${r.status} ${path}`);
  return r.json();
};
const fmtHour = (h) => `${h % 12 === 0 ? 12 : h % 12}${h < 12 ? "a" : "p"}`;
const ago = (ts) => {
  const s = Math.max(0, Date.now() / 1000 - ts);
  if (s < 90) return `${Math.round(s)}s ago`;
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  if (s < 172800) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} days ago`;
};

async function loadSources() {
  const sources = await api("/api/sources");
  const sel = $("source");
  const prev = sel.value || new URLSearchParams(location.search).get("source");
  sel.innerHTML = "";
  for (const s of sources) {
    const o = document.createElement("option");
    o.value = s.id;
    o.textContent = `${s.name}${s.kind === "parking" ? " (parking)" : ""}${s.live ? "" : " · offline"}`;
    sel.appendChild(o);
  }
  $("empty").hidden = sources.length > 0;
  if (sources.some((s) => s.id === prev)) sel.value = prev;
  return sources;
}

function chartDefaults() {
  Chart.defaults.color = css("--muted");
  Chart.defaults.borderColor = css("--line");
  Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
}

function renderNow(latest, unit) {
  const l = latest.latest;
  const cap = latest.source.capacity;
  $("nowCount").textContent = l ? l.count : "—";
  $("nowCap").textContent = cap ? ` / ${cap}` : "";
  const pct = l && cap ? Math.min(100, (100 * l.count) / cap) : 0;
  const bar = $("nowBar");
  bar.style.width = `${pct}%`;
  bar.style.background = pct >= 90 ? css("--bad") : pct >= 70 ? css("--warn") : css("--ok");
  $("nowFoot").textContent = l ? `${cap ? Math.round(pct) + "% full · " : ""}updated ${ago(l.ts)}` : "No data yet";
  const st = $("status");
  st.textContent = latest.live ? "Live" : "Offline";
  st.className = "pill " + (latest.live ? "live" : "stale");

  const slots = l && l.slots;
  $("slots").hidden = !slots;
  if (slots) {
    $("slots").innerHTML = Object.entries(slots)
      .map(([id, occ]) => `<span class="${occ ? "occ" : ""}" title="${occ ? "occupied" : "free"}">${id}</span>`)
      .join("");
  }
  const img = $("snapshot");
  if (latest.has_snapshot) {
    img.src = `/api/sources/${encodeURIComponent(current)}/snapshot?t=${Date.now()}`;
    img.hidden = false;
    $("noSnap").hidden = true;
  } else {
    img.hidden = true;
    $("noSnap").hidden = false;
  }
}

function renderSummary(s, unit) {
  $("todayPeak").textContent = s.today_peak ? s.today_peak.count : "—";
  $("todayPeakAt").textContent = s.today_peak ? `at ${s.today_peak.time}` : "No data today";
  const p = s.peak_hours[0];
  $("peakHour").textContent = p ? p.label : "—";
  $("peakHourFoot").textContent = p
    ? `avg ${p.avg} ${unit}${s.peak_utilisation_pct ? ` · ${s.peak_utilisation_pct}% full` : ""}`
    : "Not enough data";
  const q = s.quiet_hours[0];
  $("quietHour").textContent = q ? q.label : "—";
  $("quietHourFoot").textContent = q ? `avg ${q.avg} ${unit} while open` : "Not enough data";
  $("busyDay").textContent = s.busiest_day || "—";
  $("busyDayFoot").textContent = s.quietest_day ? `quietest: ${s.quietest_day}` : "";
}

function renderLine(ts, capacity, unit) {
  const data = ts.points.map((p) => ({ x: p.ts * 1000, y: p.avg }));
  const labels = data.map((d) => new Date(d.x).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }));
  const datasets = [{
    label: unit, data: data.map((d) => d.y), borderColor: css("--accent"), backgroundColor: css("--accent-soft"),
    fill: true, tension: 0.3, pointRadius: 0, borderWidth: 2,
  }];
  if (capacity) {
    datasets.push({ label: "Capacity", data: data.map(() => capacity), borderColor: css("--muted"),
      borderDash: [4, 4], pointRadius: 0, borderWidth: 1, fill: false });
  }
  charts.line?.destroy();
  charts.line = new Chart($("lineChart"), {
    type: "line",
    data: { labels, datasets },
    options: {
      maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
      plugins: { legend: { display: !!capacity, align: "end" } },
      scales: { x: { ticks: { maxTicksLimit: 12 }, grid: { display: false } }, y: { beginAtZero: true } },
    },
  });
}

function renderHourly(hourly, summary, unit) {
  const top = new Set(summary.peak_hours.map((p) => p.hour));
  const accent = css("--accent"), soft = css("--accent-soft");
  charts.hour?.destroy();
  charts.hour = new Chart($("hourChart"), {
    type: "bar",
    data: {
      labels: hourly.hours.map((h) => fmtHour(h.hour)),
      datasets: [{
        label: `avg ${unit}`, data: hourly.hours.map((h) => h.avg ?? 0),
        backgroundColor: hourly.hours.map((h) => (top.has(h.hour) ? accent : soft)), borderRadius: 3,
      }],
    },
    options: {
      maintainAspectRatio: false, plugins: { legend: { display: false },
        tooltip: { callbacks: { afterLabel: (c) => `peak seen: ${hourly.hours[c.dataIndex].max ?? "—"}` } } },
      scales: { x: { grid: { display: false } }, y: { beginAtZero: true } },
    },
  });
}

function renderHeatmap(hm, unit) {
  const el = $("heatmap");
  const flat = hm.values.flat().filter((v) => v != null);
  const max = Math.max(1, ...flat);
  let html = "<div></div>" + Array.from({ length: 24 }, (_, h) => `<div class="hd">${h % 3 === 0 ? fmtHour(h) : ""}</div>`).join("");
  hm.values.forEach((row, d) => {
    html += `<div class="rl">${hm.days[d]}</div>`;
    row.forEach((v, h) => {
      if (v == null) { html += `<div class="cell na" data-t="${hm.days[d]} ${fmtHour(h)}: no data"></div>`; return; }
      const pct = Math.round((100 * v) / max);
      html += `<div class="cell" style="background: color-mix(in oklab, var(--heat-1) ${pct}%, var(--heat-0))" data-t="${hm.days[d]} ${fmtHour(h)}: avg ${v} ${unit}"></div>`;
    });
  });
  el.innerHTML = html;
}

async function refresh() {
  if (!current) return;
  const days = $("days").value;
  const id = encodeURIComponent(current);
  $("csv").href = `/api/sources/${id}/export.csv?days=${days}`;
  try {
    const [latest, summary, hourly, hm, ts] = await Promise.all([
      api(`/api/sources/${id}/latest`),
      api(`/api/sources/${id}/summary?days=${days}`),
      api(`/api/sources/${id}/hourly?days=${days}`),
      api(`/api/sources/${id}/heatmap?days=${days}`),
      api(`/api/sources/${id}/timeseries?hours=24&bucket=300`),
    ]);
    const unit = latest.source.kind === "parking" ? "cars" : "people";
    renderNow(latest, unit);
    renderSummary(summary, unit);
    renderLine(ts, latest.source.capacity, unit);
    renderHourly(hourly, summary, unit);
    renderHeatmap(hm, unit);
  } catch (e) {
    console.error(e);
    $("status").textContent = "API error";
    $("status").className = "pill stale";
  }
}

// heatmap tooltip
document.addEventListener("mousemove", (e) => {
  const t = e.target.closest?.(".cell");
  const tip = $("tooltip");
  if (!t) { tip.hidden = true; return; }
  tip.textContent = t.dataset.t;
  tip.style.left = `${e.clientX + 12}px`;
  tip.style.top = `${e.clientY + 12}px`;
  tip.hidden = false;
});

async function init() {
  if (typeof Chart === "undefined") {
    document.body.insertAdjacentHTML("afterbegin", '<p class="empty">Chart.js failed to load (needs internet for the CDN).</p>');
    return;
  }
  chartDefaults();
  const sources = await loadSources();
  current = $("source").value || (sources[0] && sources[0].id);
  $("source").addEventListener("change", () => { current = $("source").value; refresh(); });
  $("days").addEventListener("change", refresh);
  await refresh();
  setInterval(async () => { await loadSources(); refresh(); }, REFRESH_MS);
}
init();
