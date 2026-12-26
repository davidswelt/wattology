"""Long-term monthly energy trend builder, Open-Meteo historical temperature fetcher, and SVG renderer.

Pure Python stdlib + NumPy (zero third-party plotting libraries required) so
Home Assistant can serve a crisp dual-axis SVG (`image/svg+xml`) directly from
a native `ImageEntity` with no custom Lovelace JS cards and no API keys.
"""

from __future__ import annotations

import calendar
import datetime as dt
import html
import json
import math
import urllib.parse
import urllib.request
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def _month_key_and_days(ts_ms: float, tz: ZoneInfo) -> tuple[str, str, int]:
    """Convert Unix-ms (or Unix-s) timestamp to `(YYYY-MM, 'Mon YY', days_in_month)`."""
    ts_s = ts_ms / 1000.0 if ts_ms > 1e11 else ts_ms
    d = dt.datetime.fromtimestamp(ts_s, tz=tz)
    key = d.strftime("%Y-%m")
    label = d.strftime("%b '%y")
    days_in_m = calendar.monthrange(d.year, d.month)[1]
    return key, label, days_in_m


def fetch_open_meteo_monthly_temps(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    *,
    time_zone: str = "UTC",
    temperature_unit: str = "fahrenheit",
    timeout: float = 10.0,
) -> dict[str, float]:
    """Fetch historical daily mean temperatures from Open-Meteo Archive and average by `YYYY-MM`.

    Free for non-commercial use with zero API keys. Returns `{}` on any network,
    timeout, or parse error so the chart degrades gracefully to energy-only bars.
    """
    params = urllib.parse.urlencode({
        "latitude": f"{round(float(latitude), 1):.1f}",
        "longitude": f"{round(float(longitude), 1):.1f}",
        "start_date": start_date,
        "end_date": end_date,
        "daily": "temperature_2m_mean",
        "temperature_unit": "fahrenheit" if temperature_unit.lower().startswith("f") else "celsius",
        "timezone": time_zone or "UTC",
    })
    url = f"{OPEN_METEO_ARCHIVE_URL}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "wattology/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {}

    daily = payload.get("daily") or {}
    dates = daily.get("time") or []
    temps = daily.get("temperature_2m_mean") or []
    if not dates or len(dates) != len(temps):
        return {}

    buckets: dict[str, list[float]] = {}
    for d_str, t_val in zip(dates, temps):
        if t_val is None:
            continue
        try:
            tf = float(t_val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(tf):
            continue
        m_key = str(d_str)[:7]
        buckets.setdefault(m_key, []).append(tf)

    return {k: round(sum(v) / len(v), 1) for k, v in sorted(buckets.items()) if v}


def _preferred_temp_unit(ha_config: dict[str, Any] | None) -> tuple[str, str]:
    cfg = ha_config or {}
    unit_sys = cfg.get("unit_system")
    if isinstance(unit_sys, dict):
        t_unit = str(unit_sys.get("temperature") or "")
        if "F" in t_unit.upper():
            return "fahrenheit", "°F"
        if "C" in t_unit.upper():
            return "celsius", "°C"
    country = str(cfg.get("country") or "").upper()
    if country == "US":
        return "fahrenheit", "°F"
    return "celsius", "°C"


_POWER_UNIT_TO_W: dict[str, float] = {
    "W": 1.0,
    "w": 1.0,
    "kW": 1000.0,
    "kw": 1000.0,
    "KW": 1000.0,
    "mW": 0.001,
    "mw": 0.001,
    "MW": 1_000_000.0,
}

_ENERGY_UNIT_TO_KWH: dict[str, float] = {
    "kWh": 1.0,
    "kwh": 1.0,
    "KWH": 1.0,
    "Wh": 0.001,
    "wh": 0.001,
    "MWh": 1000.0,
    "mwh": 1000.0,
}


def build_long_term_trend(
    monthly_power_stats: list[dict[str, Any]] | None = None,
    monthly_energy_stats: list[dict[str, Any]] | None = None,
    *,
    ha_config: dict[str, Any] | None = None,
    monthly_temps: dict[str, float] | None = None,
    fetch_temps: bool = True,
    power_unit: str = "W",
    energy_unit: str = "kWh",
) -> dict[str, Any]:
    """Combine HA monthly Long-Term Statistics with monthly average outside temperatures.

    Uses exact monthly `change` (kWh) from `monthly_energy_stats` when available,
    falling back to `mean_w * 24 * days_in_month / 1000` from `monthly_power_stats`.
    """
    cfg = ha_config or {}
    tz_name = str(cfg.get("time_zone") or "UTC").strip() or "UTC"
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz_name = "UTC"
        tz = ZoneInfo("UTC")

    temp_unit_name, temp_symbol = _preferred_temp_unit(cfg)
    p_scale = _POWER_UNIT_TO_W.get(str(power_unit or "W").strip(), 1.0)
    e_scale = _ENERGY_UNIT_TO_KWH.get(str(energy_unit or "kWh").strip(), 1.0)

    by_month: dict[str, dict[str, Any]] = {}
    for row in monthly_power_stats or []:
        start = row.get("start")
        if start is None:
            continue
        try:
            start_f = float(start)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(start_f):
            continue
        key, label, days_in_m = _month_key_and_days(start_f, tz)
        entry = by_month.setdefault(key, {"month": key, "label": label, "days_in_month": days_in_m})
        if row.get("mean") is not None:
            try:
                mean_f = float(row["mean"]) * p_scale
            except (TypeError, ValueError):
                mean_f = float("nan")
            if math.isfinite(mean_f):
                entry["mean_w"] = round(mean_f, 1)
                entry.setdefault("kwh", round(max(0.0, mean_f * 24.0 * days_in_m / 1000.0), 1))
        if row.get("min") is not None:
            try:
                min_f = float(row["min"]) * p_scale
                if math.isfinite(min_f):
                    entry["min_w"] = round(min_f, 1)
            except (TypeError, ValueError):
                pass
        if row.get("max") is not None:
            try:
                max_f = float(row["max"]) * p_scale
                if math.isfinite(max_f):
                    entry["max_w"] = round(max_f, 1)
            except (TypeError, ValueError):
                pass

    for row in monthly_energy_stats or []:
        start = row.get("start")
        chg = row.get("change")
        if start is None or chg is None:
            continue
        try:
            start_f = float(start)
            chg_f = float(chg) * e_scale
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(start_f) and math.isfinite(chg_f)):
            continue
        key, label, days_in_m = _month_key_and_days(start_f, tz)
        entry = by_month.setdefault(key, {"month": key, "label": label, "days_in_month": days_in_m})
        entry["kwh"] = round(max(0.0, chg_f), 1)

    ordered = [by_month[k] for k in sorted(by_month.keys()) if by_month[k].get("kwh") is not None]
    if not ordered:
        return {
            "months": [],
            "temp_unit": temp_symbol,
            "total_kwh": 0.0,
            "peak_month": None,
            "low_month": None,
            "temp_corr": None,
        }

    # Mark first & last months as potentially partial if we have >= 3 months and their kWh
    # is noticeably below their mean_w * full-month projection (or last month is current month).
    now_m = dt.datetime.now(tz).strftime("%Y-%m")
    for idx, m in enumerate(ordered):
        is_partial = False
        if idx == len(ordered) - 1 and m["month"] == now_m:
            is_partial = True
        elif idx == 0 and m.get("mean_w") and m["kwh"] < 0.85 * (m["mean_w"] * 24.0 * m["days_in_month"] / 1000.0):
            is_partial = True
        m["partial"] = is_partial

    # Fetch historical monthly outside temperatures from Open-Meteo if not pre-supplied
    temps_map: dict[str, float] = dict(monthly_temps or {})
    if not temps_map and fetch_temps:
        lat = cfg.get("latitude")
        lon = cfg.get("longitude")
        if lat is not None and lon is not None:
            try:
                lat_f, lon_f = float(lat), float(lon)
                first_m = ordered[0]["month"]
                last_m = ordered[-1]["month"]
                y_end, mo_end = int(last_m[:4]), int(last_m[5:7])
                last_day = calendar.monthrange(y_end, mo_end)[1]
                # Cap end_date at yesterday (Open-Meteo archive lags ~1-2 days behind today)
                today_d = dt.datetime.now(tz).date()
                end_d = min(dt.date(y_end, mo_end, last_day), today_d - dt.timedelta(days=1))
                start_d = f"{first_m}-01"
                if end_d.isoformat() >= start_d:
                    temps_map = fetch_open_meteo_monthly_temps(
                        lat_f,
                        lon_f,
                        start_d,
                        end_d.isoformat(),
                        time_zone=tz_name,
                        temperature_unit=temp_unit_name,
                    )
            except Exception:
                temps_map = {}

    for m in ordered:
        if m["month"] in temps_map:
            m["avg_temp"] = temps_map[m["month"]]

    total_kwh = round(sum(float(m["kwh"]) for m in ordered), 1)
    full_months = [m for m in ordered if not m.get("partial")] or ordered
    peak_m = max(full_months, key=lambda x: float(x["kwh"]))
    low_m = min(full_months, key=lambda x: float(x["kwh"]))

    # Optional correlation between full-month kWh and outside temperature
    paired = [(float(m["kwh"]), float(m["avg_temp"])) for m in full_months if m.get("avg_temp") is not None]
    temp_corr: float | None = None
    if len(paired) >= 4:
        arr_k = np.array([p[0] for p in paired], dtype=float)
        arr_t = np.array([p[1] for p in paired], dtype=float)
        if float(np.std(arr_k)) > 1e-6 and float(np.std(arr_t)) > 1e-6:
            temp_corr = round(float(np.corrcoef(arr_k, arr_t)[0, 1]), 3)

    return {
        "months": ordered,
        "temp_unit": temp_symbol,
        "total_kwh": total_kwh,
        "peak_month": {"label": peak_m["label"], "kwh": peak_m["kwh"]},
        "low_month": {"label": low_m["label"], "kwh": low_m["kwh"]},
        "temp_corr": temp_corr,
    }


def _catmull_rom_svg_path(pts: list[tuple[float, float]], tension: float = 0.25) -> str:
    """Convert `(x, y)` points into a smooth cubic Bezier SVG path string."""
    if not pts:
        return ""
    if len(pts) == 1:
        return f"M {pts[0][0]:.1f} {pts[0][1]:.1f}"
    if len(pts) == 2:
        return f"M {pts[0][0]:.1f} {pts[0][1]:.1f} L {pts[1][0]:.1f} {pts[1][1]:.1f}"
    parts = [f"M {pts[0][0]:.1f} {pts[0][1]:.1f}"]
    n = len(pts)
    for i in range(n - 1):
        p0 = pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(n - 1, i + 2)]
        cp1x = p1[0] + (p2[0] - p0[0]) * tension
        cp1y = p1[1] + (p2[1] - p0[1]) * tension
        cp2x = p2[0] - (p3[0] - p1[0]) * tension
        cp2y = p2[1] - (p3[1] - p1[1]) * tension
        parts.append(f"C {cp1x:.1f} {cp1y:.1f}, {cp2x:.1f} {cp2y:.1f}, {p2[0]:.1f} {p2[1]:.1f}")
    return " ".join(parts)


def render_long_term_energy_svg(
    trend: dict[str, Any],
    *,
    width: int = 760,
    height: int = 340,
    theme: str = "auto",
) -> bytes:
    """Render a self-contained dual-axis SVG chart (Monthly kWh bars + smooth Outside Temp curve).

    With `theme="auto"` (default), uses CSS `@media (prefers-color-scheme: dark)` so the
    chart automatically matches Light and Dark mode with zero extra configuration.
    """
    months = list(trend.get("months") or [])
    temp_unit = html.escape(str(trend.get("temp_unit") or "°F"))

    light_css = (
        ".bg{fill:#ffffff;stroke:#e5e7eb}"
        ".title{fill:#111827}"
        ".sub,.axis,.legend{fill:#6b7280}"
        ".bar-lbl{fill:#374151}"
        ".grid{stroke:#e5e7eb}"
        ".kwh-hdr{fill:#2563eb}"
        ".temp-lbl,.temp-hdr{fill:#d97706}"
        ".temp-line{stroke:#d97706}"
        ".temp-dot{fill:#d97706;stroke:#ffffff}"
    )
    dark_css = (
        ".bg{fill:#1c1f26;stroke:#2f3542}"
        ".title{fill:#f3f4f6}"
        ".sub,.axis,.legend{fill:#9ca3af}"
        ".bar-lbl{fill:#d1d5db}"
        ".grid{stroke:#2f3542}"
        ".kwh-hdr{fill:#60a5fa}"
        ".temp-lbl,.temp-hdr{fill:#f59e0b}"
        ".temp-line{stroke:#f59e0b}"
        ".temp-dot{fill:#f59e0b;stroke:#1c1f26}"
    )
    if theme == "dark":
        style_block = f"<style>{dark_css}</style>"
    elif theme == "light":
        style_block = f"<style>{light_css}</style>"
    else:
        style_block = f"<style>{light_css}@media (prefers-color-scheme:dark){{{dark_css}}}</style>"

    if not months:
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">'
            f'{style_block}'
            f'<rect class="bg" x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12" stroke-width="1"/>'
            f'<text class="sub" x="{width / 2:.0f}" y="{height / 2:.0f}" text-anchor="middle" '
            f'font-family="system-ui,-apple-system,sans-serif" font-size="16">'
            f'Waiting for Home Assistant long-term energy statistics...</text></svg>'
        )
        return svg.encode("utf-8")

    # Show up to the most recent 24 months so bars stay wide and legible
    months = months[-24:]
    n = len(months)
    has_temp = any(m.get("avg_temp") is not None for m in months)

    pad_l = 56.0
    pad_r = 84.0 if has_temp else 22.0
    pad_t = 74.0
    pad_b = 52.0
    cw = width - pad_l - pad_r
    ch = height - pad_t - pad_b

    max_kwh = max(float(m["kwh"]) for m in months)
    # Round y-axis ceiling cleanly
    step_kwh = 100.0 if max_kwh <= 500 else (200.0 if max_kwh <= 1200 else 500.0)
    y_max_kwh = max(step_kwh, float(int(max_kwh / step_kwh) + 1) * step_kwh)

    # Right axis temperature bounds
    temp_vals = [float(m["avg_temp"]) for m in months if m.get("avg_temp") is not None]
    if temp_vals:
        t_lo = min(temp_vals) - 5.0
        t_hi = max(temp_vals) + 5.0
        if t_hi - t_lo < 10.0:
            t_hi = t_lo + 10.0
    else:
        t_lo, t_hi = 0.0, 100.0

    els: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        style_block,
        f'<rect class="bg" x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12" stroke-width="1"/>',
    ]

    # Title & KPI subtitle
    date_span = f"{months[0]['label']} – {months[-1]['label']}"
    tot_kwh = float(trend.get("total_kwh") or sum(float(m["kwh"]) for m in months))
    peak = trend.get("peak_month")
    peak_txt = f" · Peak {peak['label']} ({peak['kwh']:.0f} kWh)" if peak else ""
    els.append(
        f'<text class="title" x="20" y="26" font-family="system-ui,-apple-system,sans-serif" '
        f'font-size="15" font-weight="600">Long-Term Energy Usage'
        f'{" &amp; Outside Temperature" if has_temp else ""}</text>'
    )
    els.append(
        f'<text class="sub" x="20" y="44" font-family="system-ui,-apple-system,sans-serif" '
        f'font-size="12">{html.escape(date_span)} · {tot_kwh:,.0f} kWh total{html.escape(peak_txt)}</text>'
    )

    # Horizontal grid lines & left axis (kWh)
    n_ticks = 4
    for ti in range(n_ticks + 1):
        val = (y_max_kwh / n_ticks) * ti
        y = pad_t + ch - (val / y_max_kwh) * ch
        dash = ' stroke-dasharray="3,3"' if ti > 0 else ""
        els.append(f'<line class="grid" x1="{pad_l:.1f}" x2="{width - pad_r:.1f}" y1="{y:.1f}" y2="{y:.1f}"{dash}/>')
        els.append(
            f'<text class="axis" x="{pad_l - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-family="system-ui,-apple-system,sans-serif" font-size="11">{val:.0f}</text>'
        )
    els.append(
        f'<text class="kwh-hdr" x="{pad_l - 8:.1f}" y="{pad_t - 10:.1f}" text-anchor="end" '
        f'font-family="system-ui,-apple-system,sans-serif" font-size="11" font-weight="600">kWh</text>'
    )

    # Right axis (Temperature)
    if has_temp:
        for ti in range(n_ticks + 1):
            tv = t_lo + (t_hi - t_lo) * (ti / n_ticks)
            y = pad_t + ch - (ti / n_ticks) * ch
            els.append(
                f'<text class="temp-lbl" x="{width - pad_r + 8:.1f}" y="{y + 4:.1f}" text-anchor="start" '
                f'font-family="system-ui,-apple-system,sans-serif" font-size="11">{tv:.0f}{temp_unit}</text>'
            )
        els.append(
            f'<text class="temp-hdr" x="{width - 12:.1f}" y="{pad_t - 10:.1f}" text-anchor="end" '
            f'font-family="system-ui,-apple-system,sans-serif" font-size="11" font-weight="600">Outside Temp</text>'
        )

    # Bars (Monthly kWh) + X labels
    step = cw / n
    bar_w = max(10.0, min(42.0, step * 0.62))
    temp_pts: list[tuple[float, float]] = []

    for i, m in enumerate(months):
        cx = pad_l + (i + 0.5) * step
        kwh = float(m["kwh"])
        bh = (kwh / y_max_kwh) * ch
        by = pad_t + ch - bh
        bx = cx - bar_w / 2.0
        is_partial = bool(m.get("partial"))
        fill = "#38bdf8" if is_partial else "#3b82f6"
        opacity = "0.55" if is_partial else "0.88"
        els.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{fill}" opacity="{opacity}"/>')
        temp_y: float | None = None
        if m.get("avg_temp") is not None:
            temp_y = pad_t + ch - ((float(m["avg_temp"]) - t_lo) / (t_hi - t_lo)) * ch
            temp_pts.append((cx, temp_y))
        if n <= 16:
            lbl_y = by - 4.0
            # Avoid overlapping the temperature curve/dot at the same column
            if temp_y is not None and abs(lbl_y - temp_y) < 13.0:
                if bh >= 22.0 and (by + 14.0 - temp_y) > 9.0:
                    lbl_y = by + 13.0
                else:
                    lbl_y = max(pad_t + 8.0, min(by - 4.0, temp_y - 11.0))
            els.append(
                f'<text class="bar-lbl" x="{cx:.1f}" y="{lbl_y:.1f}" text-anchor="middle" '
                f'font-family="system-ui,-apple-system,sans-serif" font-size="10">{kwh:.0f}</text>'
            )
        lbl = m["label"] + ("*" if is_partial else "")
        if n <= 15 or i % 2 == 0 or i == n - 1:
            els.append(
                f'<text class="axis" x="{cx:.1f}" y="{pad_t + ch + 18:.1f}" text-anchor="middle" '
                f'font-family="system-ui,-apple-system,sans-serif" font-size="11">{html.escape(lbl)}</text>'
            )

    # Smooth outside temperature curve
    if len(temp_pts) >= 2:
        path_d = _catmull_rom_svg_path(temp_pts, tension=0.22)
        els.append(f'<path class="temp-line" d="{path_d}" fill="none" stroke-width="2.5" stroke-linecap="round"/>')
        for px, py in temp_pts:
            els.append(f'<circle class="temp-dot" cx="{px:.1f}" cy="{py:.1f}" r="3.2" stroke-width="1.2"/>')

    # Footer legend
    ly = height - 12
    els.append(f'<rect x="20" y="{ly - 9}" width="10" height="10" rx="2" fill="#3b82f6" opacity="0.88"/>')
    els.append(f'<text class="legend" x="35" y="{ly}" font-family="system-ui,-apple-system,sans-serif" font-size="11">Monthly kWh</text>')
    els.append(f'<rect x="118" y="{ly - 9}" width="10" height="10" rx="2" fill="#38bdf8" opacity="0.55"/>')
    els.append(f'<text class="legend" x="133" y="{ly}" font-family="system-ui,-apple-system,sans-serif" font-size="11">*Partial month</text>')
    if has_temp:
        els.append(f'<line class="temp-line" x1="230" x2="246" y1="{ly - 4}" y2="{ly - 4}" stroke-width="2.5"/>')
        els.append(
            f'<text class="legend" x="252" y="{ly}" font-family="system-ui,-apple-system,sans-serif" font-size="11">'
            f'Avg outside temp ({temp_unit}, Open-Meteo)</text>'
        )

    els.append("</svg>")
    return "".join(els).encode("utf-8")
