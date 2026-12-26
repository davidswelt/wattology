"""Deterministic home energy audit, HA location/climate/rate inference, and AI coach prompt builder.

Pure Python stdlib + NumPy (zero HA network dependencies). Uses Home Assistant's
own `/api/config` metadata (`time_zone`, `country`, `currency`, `latitude`,
`longitude`) rather than external Geo-IP lookups so everything works offline,
behind VPNs, and without leaking IP/GPS data.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from .model import (
    _extract_series,
    _extract_watts_series,
    _state_to_feature,
    resolve_virtual_total_channels,
    synthesize_virtual_total_series,
)

# Default currency by country when HA config omits `currency`
_COUNTRY_CURRENCIES: dict[str, str] = {
    "US": "USD",
    "CA": "CAD",
    "GB": "GBP",
    "DE": "EUR",
    "NL": "EUR",
    "BE": "EUR",
    "FR": "EUR",
    "ES": "EUR",
    "IT": "EUR",
    "AT": "EUR",
    "IE": "EUR",
    "DK": "DKK",
    "SE": "SEK",
    "NO": "NOK",
    "CH": "CHF",
    "PL": "PLN",
    "AU": "AUD",
    "NZ": "NZD",
    "JP": "JPY",
}

_CURRENCY_SYMBOLS: dict[str, str] = {
    "USD": "$",
    "CAD": "CA$",
    "AUD": "A$",
    "NZD": "NZ$",
    "EUR": "€",
    "GBP": "£",
    "CHF": "CHF ",
    "SEK": "kr ",
    "DKK": "kr ",
    "NOK": "kr ",
    "PLN": "zł ",
    "JPY": "¥",
}

_TRANSIENT_ROOM_KEYWORDS = (
    "hall", "stair", "bath", "closet", "cabinet", "attic",
    "loft", "storage", "garage", "entry", "entrance", "guest",
    "gym", "laundry", "utility", "pantry", "basement",
)


_SUBUNIT_CURRENCY_PREFIXES = frozenset({
    "ct", "c", "¢", "cent", "cents", "eurocent", "eur ct", "p", "pence", "øre", "ore", "rp", "rappen", "gr",
})

_MAJOR_CURRENCY_PREFIXES = frozenset({
    "$", "€", "£", "¥", "₹", "kr", "zł", "zl", "kč", "kc", "ft", "fr", "fr.", "rm",
    "usd", "eur", "gbp", "cad", "aud", "nzd", "chf", "sek", "nok", "dkk", "pln",
    "czk", "huf", "jpy", "krw", "inr", "brl", "mxn", "zar", "sgd", "hkd", "twd",
    "ils", "try", "ron", "bgn", "isk", "us$", "ca$", "au$", "nz$", "r$",
})

_NON_ELECTRICITY_TARIFF_KEYWORDS = (
    "co2", "carbon", "emission", "gas", "export", "feed_in", "feedin",
    "sell", "return", "compensation", "teruglever", "einspeise",
)


def _parse_kwh_price_state(st: dict[str, Any], *, require_currency_unit: bool = False) -> float | None:
    """Parse a `/kWh` sensor state into major currency units/kWh (converting ct/¢/p to ÷100)."""
    try:
        val = float(st.get("state"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    attrs = st.get("attributes") or {}
    uom = str(attrs.get("unit_of_measurement") or "").strip().lower()
    if uom.endswith("/kwh"):
        prefix = uom[:-4].strip()
        if prefix in _SUBUNIT_CURRENCY_PREFIXES:
            val /= 100.0
        elif require_currency_unit and prefix not in _MAJOR_CURRENCY_PREFIXES:
            return None
    elif require_currency_unit:
        return None
    if 0.005 <= val <= 50.0:
        return val
    return None


def discover_ha_kwh_rate(
    states_by_id: dict[str, dict[str, Any]] | None = None,
    energy_prefs: dict[str, Any] | None = None,
) -> tuple[float, str] | None:
    """Discover the user's real electricity price (/kWh) already configured in Home Assistant.

    Checks in order:
      1. HA Energy Dashboard grid preferences (`number_energy_price` or `entity_energy_price`,
         either directly on the grid source or inside `flow_from`).
      2. Any available HA sensor/number whose `unit_of_measurement` is a currency `/kWh`
         (converting sub-units like `ct/kWh`, `¢/kWh`, `p/kWh` by ÷100 and ignoring
         carbon-intensity `gCO2eq/kWh`, gas, and export/feed-in sensors).
    """
    states = states_by_id or {}

    if isinstance(energy_prefs, dict):
        for src in energy_prefs.get("energy_sources") or []:
            if not isinstance(src, dict) or src.get("type") != "grid":
                continue
            entries: list[dict[str, Any]] = [src]
            for flow in src.get("flow_from") or []:
                if isinstance(flow, dict):
                    entries.append(flow)
            for item in entries:
                num_p = item.get("number_energy_price")
                if num_p is not None:
                    try:
                        val = float(num_p)
                        if math.isfinite(val) and 0.005 <= val <= 50.0:
                            return val, "ha_energy_dashboard"
                    except (TypeError, ValueError):
                        pass
                ent_p = str(item.get("entity_energy_price") or "").strip()
                if ent_p and ent_p in states:
                    val = _parse_kwh_price_state(states[ent_p])
                    if val is not None:
                        return val, f"ha_energy_dashboard:{ent_p}"

    for eid, st in states.items():
        if not (eid.startswith("sensor.") or eid.startswith("input_number.") or eid.startswith("number.")):
            continue
        attrs = st.get("attributes") or {}
        uom = str(attrs.get("unit_of_measurement") or "").strip()
        if not uom.lower().endswith("/kwh"):
            continue
        blob = f"{eid} {attrs.get('friendly_name') or ''}".lower()
        if any(kw in blob for kw in _NON_ELECTRICITY_TARIFF_KEYWORDS):
            continue
        val = _parse_kwh_price_state(st, require_currency_unit=True)
        if val is not None:
            return val, f"ha_sensor:{eid}"

    return None


def build_rate_lookup_prompt(
    ha_config: dict[str, Any] | None = None,
    *,
    now: dt.datetime | None = None,
) -> str:
    """Build a concise, privacy-preserving prompt for an LLM to estimate local residential /kWh price."""
    cfg = ha_config or {}
    tz_name = str(cfg.get("time_zone") or "UTC").strip() or "UTC"
    country = str(cfg.get("country") or "").strip().upper()
    currency = str(cfg.get("currency") or _COUNTRY_CURRENCIES.get(country, "USD")).strip().upper()
    year = (now or dt.datetime.now(dt.timezone.utc)).year

    loc_parts: list[str] = []
    if country:
        loc_parts.append(f"country={country}")
    if tz_name and tz_name != "UTC":
        loc_parts.append(f"time_zone={tz_name}")
    try:
        if cfg.get("latitude") is not None and cfg.get("longitude") is not None:
            # Round to 0.1 deg (~11 km) for privacy — enough for metro/state pricing, never exact address
            lat_r = round(float(cfg["latitude"]), 1)
            lon_r = round(float(cfg["longitude"]), 1)
            loc_parts.append(f"approx_coords=({lat_r}, {lon_r})")
    except (TypeError, ValueError):
        pass
    loc_str = ", ".join(loc_parts) or "United States"
    return (
        f"What is the approximate current average residential retail electricity price "
        f"(all-in, including delivery/supply) in {currency} per kWh for {loc_str} in {year}? "
        f"Reply with ONLY a single decimal number (for example: 0.27). Do not include units or explanation."
    )


def parse_rate_from_llm_response(text: str | None) -> float | None:
    """Extract a sane decimal electricity rate (/kWh) from an LLM reply."""
    if not text:
        return None
    m = re.search(r"(?<![A-Za-z0-9])(\d+(?:\.\d+)?)(?![A-Za-z0-9])", str(text).strip())
    if not m:
        return None
    try:
        val = float(m.group(1))
    except ValueError:
        return None
    if 0.005 <= val <= 100.0:
        return round(val, 4)
    return None


def _infer_us_region_label(lat: float | None, lon: float | None, tz_name: str) -> str:
    """Coarse US geographic region label from lat/lon + timezone (for audit context)."""
    if lat is not None and lon is not None:
        if lat < 23.0 and lon < -150.0:
            return "Hawaii (US)"
        if lat > 55.0:
            return "Alaska (US)"
        if lat >= 39.5 and lon >= -80.5:
            return "US Northeast"
        if 32.5 <= lat <= 42.0 and -124.5 <= lon <= -114.0:
            return "California (US)"
        if lat > 42.0 and lon <= -116.0:
            return "US Pacific Northwest"
        if lat < 36.5 and lon > -106.0:
            return "US South"
        return "US Midwest/Mountain"
    if "New_York" in tz_name:
        return "US Eastern"
    if "Los_Angeles" in tz_name:
        return "US Pacific"
    return "United States"


def infer_location_context(
    ha_config: dict[str, Any] | None = None,
    *,
    kwh_rate_override: float | None = None,
    rate_source_override: str | None = None,
    states_by_id: dict[str, dict[str, Any]] | None = None,
    energy_prefs: dict[str, Any] | None = None,
    now: dt.datetime | None = None,
) -> dict[str, Any]:
    """Infer timezone, coarse climate zone, season, and local electricity rate.

    Electricity rate priority (avoiding hard-coded price tables):
      1. Explicit `kwh_rate_override` (user option or LLM-estimated rate)
      2. Home Assistant's own Energy Dashboard tariff or any `*/kWh` sensor
      3. Neutral fallback (`0.20`) only when offline with no HA tariff or LLM.
    """
    cfg = ha_config or {}
    tz_name = str(cfg.get("time_zone") or "UTC").strip() or "UTC"
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz_name = "UTC"
        tz = ZoneInfo("UTC")

    country = str(cfg.get("country") or "").strip().upper()
    currency = str(cfg.get("currency") or "").strip().upper()
    lat = cfg.get("latitude")
    lon = cfg.get("longitude")
    try:
        lat_f = float(lat) if lat is not None else None
    except (TypeError, ValueError):
        lat_f = None
    try:
        lon_f = float(lon) if lon is not None else None
    except (TypeError, ValueError):
        lon_f = None

    # Infer country from timezone if HA config omitted it
    if not country:
        if tz_name.startswith("America/New_York") or tz_name.startswith("America/Chicago") or tz_name.startswith("America/Denver") or tz_name.startswith("America/Los_Angeles"):
            country = "US"
        elif tz_name.startswith("America/Toronto") or tz_name.startswith("America/Vancouver"):
            country = "CA"
        elif tz_name.startswith("Europe/London"):
            country = "GB"
        elif tz_name.startswith("Europe/Berlin"):
            country = "DE"

    # Coarse climate zone from latitude (hemisphere-agnostic)
    if lat_f is None:
        climate_zone = "Unknown"
    else:
        abs_lat = abs(lat_f)
        if abs_lat < 23.5:
            climate_zone = "Tropical (cooling-dominated year-round)"
        elif abs_lat < 35.0:
            climate_zone = "Subtropical / Hot-Humid (cooling-dominated)"
        elif abs_lat < 45.0:
            climate_zone = "Temperate / Mixed (heating in winter, cooling in summer)"
        elif abs_lat < 56.0:
            climate_zone = "Cool Temperate / Continental (heating-dominated)"
        else:
            climate_zone = "Subarctic / Cold (heavily heating-dominated)"

    # Current season (hemisphere-aware)
    ref_now = (now or dt.datetime.now(dt.timezone.utc)).astimezone(tz)
    month = ref_now.month
    southern = (lat_f is not None and lat_f < 0.0)
    if month in (12, 1, 2):
        season = "Summer" if southern else "Winter"
    elif month in (3, 4, 5):
        season = "Autumn" if southern else "Spring"
    elif month in (6, 7, 8):
        season = "Winter" if southern else "Summer"
    else:
        season = "Spring" if southern else "Autumn"

    # Region label & currency
    region_label = _infer_us_region_label(lat_f, lon_f, tz_name) if country == "US" else (country or tz_name)
    currency = currency or _COUNTRY_CURRENCIES.get(country, "USD")

    # Electricity rate: explicit override > HA Energy Dashboard / tariff sensor > neutral fallback
    if kwh_rate_override is not None and math.isfinite(float(kwh_rate_override)) and float(kwh_rate_override) > 0.0:
        rate = float(kwh_rate_override)
        rate_source = rate_source_override or "user_override"
    else:
        ha_found = discover_ha_kwh_rate(states_by_id, energy_prefs)
        if ha_found is not None:
            rate, rate_source = ha_found
        else:
            rate = 0.20
            rate_source = "fallback_default"

    return {
        "time_zone": tz_name,
        "country": country or "Unknown",
        "region": region_label,
        "climate_zone": climate_zone,
        "season": season,
        "currency": currency,
        "currency_symbol": _CURRENCY_SYMBOLS.get(currency, f"{currency} "),
        "kwh_rate": round(rate, 4),
        "rate_source": rate_source,
    }


def _integrate_series_by_tod(
    pts: list[tuple[float, float]],
    t_start: float,
    t_end: float,
    tz: ZoneInfo,
) -> dict[str, float]:
    """Integrate a step-hold (LOCF) series over `[t_start, t_end]` into local time-of-day buckets.

    Returns total weighted hours (`sum(val * dt_hours)`), total active hours
    (`val > 0.05`), overnight hours (`00:00-06:00`), daytime hours (`08:00-17:00`),
    max continuous active streak (hours), and 4 time-of-day energy buckets.
    """
    if not pts or t_end <= t_start:
        return {
            "weighted_hours": 0.0,
            "active_hours": 0.0,
            "overnight_hours": 0.0,
            "daytime_hours": 0.0,
            "max_streak_hours": 0.0,
            "tod_weighted": {"overnight": 0.0, "morning": 0.0, "afternoon": 0.0, "evening": 0.0},
        }

    # Build clamped step intervals covering [t_start, t_end]
    weighted_h = 0.0
    active_h = 0.0
    overnight_h = 0.0
    daytime_h = 0.0
    tod_w = {"overnight": 0.0, "morning": 0.0, "afternoon": 0.0, "evening": 0.0}
    cur_streak_s = 0.0
    max_streak_s = 0.0

    # Find initial value at t_start
    cur_val = 0.0
    start_idx = 0
    for idx, (ts, v) in enumerate(pts):
        if ts <= t_start:
            cur_val = v
            start_idx = idx + 1
        else:
            break

    seg_t = t_start
    # Append sentinel at t_end
    events = [(ts, v) for ts, v in pts[start_idx:] if ts < t_end]
    events.append((t_end, cur_val))

    for next_t, next_v in events:
        if next_t > seg_t:
            dt_s = next_t - seg_t
            dt_h = dt_s / 3600.0
            is_on = cur_val > 0.05
            if is_on:
                cur_streak_s += dt_s
                if cur_streak_s > max_streak_s:
                    max_streak_s = cur_streak_s
            else:
                cur_streak_s = 0.0

            weighted_h += cur_val * dt_h
            if is_on:
                active_h += dt_h

            # Split long intervals into <= 1-hour chunks for accurate local TOD bucketing
            c_t = seg_t
            while c_t < next_t:
                c_end = min(next_t, c_t + 3600.0)
                c_h = (c_end - c_t) / 3600.0
                mid_dt = dt.datetime.fromtimestamp(0.5 * (c_t + c_end), tz=tz)
                hr = mid_dt.hour
                w_contrib = cur_val * c_h
                if hr < 6:
                    tod_w["overnight"] += w_contrib
                    if is_on:
                        overnight_h += c_h
                elif hr < 12:
                    tod_w["morning"] += w_contrib
                elif hr < 18:
                    tod_w["afternoon"] += w_contrib
                else:
                    tod_w["evening"] += w_contrib
                if 8 <= hr < 17 and is_on:
                    daytime_h += c_h
                c_t = c_end
            seg_t = next_t
        cur_val = next_v

    return {
        "weighted_hours": weighted_h,
        "active_hours": active_h,
        "overnight_hours": overnight_h,
        "daytime_hours": daytime_h,
        "max_streak_hours": max_streak_s / 3600.0,
        "tod_weighted": tod_w,
    }


def _friendly_entity_name(entity_id: str, states_by_id: dict[str, dict[str, Any]] | None) -> str:
    """Resolve a human-readable friendly name for an HA entity_id."""
    if states_by_id:
        st = states_by_id.get(entity_id)
        if st:
            fn = str((st.get("attributes") or {}).get("friendly_name") or "").strip()
            if fn:
                return fn
    obj = entity_id.split(".", 1)[-1]
    return obj.replace("_", " ").strip().title()


def _friendly_feature_label(
    feat: dict[str, Any],
    states_by_id: dict[str, dict[str, Any]] | None,
) -> str:
    """Format a model feature cleanly for end users.

    - 1 device: its friendly name (e.g. 'Kitchen Pendants')
    - 2-3 devices: comma-joined friendly names
    - 4+ devices: compact group summary (e.g. 'a group of 7 lights in Living Room')
    """
    members = [str(m) for m in (feat.get("members") or []) if m]
    area = str(feat.get("area") or "Unassigned").strip()
    if not members:
        raw = str(feat.get("name") or "")
        return raw.replace("_", " ").strip()
    if len(members) >= 4:
        kind = "lights" if all(m.startswith("light.") for m in members) else "devices"
        if area and area.lower() not in ("unassigned", "unknown", "none"):
            return f"a group of {len(members)} {kind} in {area}"
        return f"a group of {len(members)} {kind}"
    names = [_friendly_entity_name(m, states_by_id) for m in members]
    # Deduplicate identical friendly names while preserving order
    uniq = list(dict.fromkeys(names))
    if len(uniq) == 1:
        return uniq[0]
    if len(uniq) == 2:
        return f"{uniq[0]} and {uniq[1]}"
    return f"{', '.join(uniq[:-1])}, and {uniq[-1]}"


def build_energy_audit(
    model: dict[str, Any],
    history_by_entity: dict[str, list[dict[str, Any]]],
    *,
    ha_config: dict[str, Any] | None = None,
    states_by_id: dict[str, dict[str, Any]] | None = None,
    energy_prefs: dict[str, Any] | None = None,
    kwh_rate: float | None = None,
    rate_source: str | None = None,
    now: dt.datetime | None = None,
) -> dict[str, Any]:
    """Compute a deterministic, dollar-denominated energy audit from a fitted model and history."""
    loc = infer_location_context(
        ha_config,
        kwh_rate_override=kwh_rate,
        rate_source_override=rate_source,
        states_by_id=states_by_id,
        energy_prefs=energy_prefs,
        now=now,
    )
    tz = ZoneInfo(loc["time_zone"])
    rate = float(loc["kwh_rate"])

    total_sensor = str(model.get("total_sensor") or "")
    if total_sensor.startswith("virtual:") and total_sensor not in history_by_entity:
        v_channels = resolve_virtual_total_channels(
            model.get("phase_sensors"),
            model.get("parent_phase_sensors"),
            model.get("virtual_phase_residuals"),
        )
        tot_pts = _extract_watts_series(synthesize_virtual_total_series(history_by_entity, v_channels))
    else:
        tot_pts = _extract_watts_series(history_by_entity.get(total_sensor, []))
    if len(tot_pts) >= 2:
        t_start = tot_pts[0][0]
        t_end = tot_pts[-1][0]
    else:
        # Infer span from any available entity history
        all_ts = []
        for rows in history_by_entity.values():
            for p in _extract_series(rows, lambda r: 1.0):
                all_ts.append(p[0])
        if len(all_ts) < 2:
            raise ValueError("Not enough history samples to compute an energy audit.")
        t_start = min(all_ts)
        t_end = max(all_ts)

    span_hours = max(1e-3, (t_end - t_start) / 3600.0)
    span_days = span_hours / 24.0
    scale_to_month = 30.0 / span_days

    # 1. Whole-house total energy (kWh)
    tot_int = _integrate_series_by_tod(tot_pts, t_start, t_end, tz) if tot_pts else None
    total_kwh_obs = (tot_int["weighted_hours"] / 1000.0) if tot_int else 0.0
    total_kwh_mo = total_kwh_obs * scale_to_month
    tot_tod_kwh_mo = (
        {k: round((v / 1000.0) * scale_to_month, 2) for k, v in tot_int["tod_weighted"].items()}
        if tot_int
        else {"overnight": 0.0, "morning": 0.0, "afternoon": 0.0, "evening": 0.0}
    )

    # 2. Baseline (always-on phantom load)
    baseline_w = float(model.get("baseline_total") or 0.0)
    baseline_kwh_mo = (baseline_w * 24.0 * 30.0) / 1000.0

    # 3. Controllable features (devices & colinear groups)
    device_audits: list[dict[str, Any]] = []
    controllable_kwh_mo = 0.0
    for feat in model.get("features") or []:
        watts = float(feat.get("watts_total") or 0.0)
        if watts < 1.0:
            continue
        members = list(feat.get("members") or [feat.get("name", "")])
        # Use the member with the richest history as the representative schedule
        best_pts: list[tuple[float, float]] = []
        for m in members:
            pts = _extract_series(
                history_by_entity.get(m, []),
                lambda r, _m=m: _state_to_feature(_m, r),
            )
            if len(pts) > len(best_pts):
                best_pts = pts
        integ = _integrate_series_by_tod(best_pts, t_start, t_end, tz)
        kwh_obs = (watts * integ["weighted_hours"]) / 1000.0
        kwh_mo = kwh_obs * scale_to_month
        controllable_kwh_mo += kwh_mo
        h_per_day = integ["active_hours"] / span_days
        overnight_h_day = integ["overnight_hours"] / span_days
        daytime_h_day = integ["daytime_hours"] / span_days
        display_name = _friendly_feature_label(feat, states_by_id)
        device_audits.append({
            "name": display_name,
            "raw_name": feat.get("name", ""),
            "members": members,
            "area": feat.get("area", "Unassigned"),
            "model_type": feat.get("model_type", "binary"),
            "watts": round(watts, 1),
            "duty_cycle_pct": round(100.0 * integ["active_hours"] / span_hours, 1),
            "hours_per_day": round(h_per_day, 2),
            "overnight_hours_per_day": round(overnight_h_day, 2),
            "daytime_hours_per_day": round(daytime_h_day, 2),
            "max_streak_hours": round(integ["max_streak_hours"], 2),
            "kwh_per_month": round(kwh_mo, 2),
            "cost_per_month": round(kwh_mo * rate, 2),
            "cost_per_year": round(kwh_mo * 12.0 * rate, 2),
        })

    device_audits.sort(key=lambda x: -x["kwh_per_month"])

    # 4. Known metered consumers
    metered_audits: list[dict[str, Any]] = []
    metered_kwh_mo = 0.0
    for mc in model.get("metered_consumers") or []:
        eid = str(mc.get("entity_id") or "")
        pts = _extract_watts_series(history_by_entity.get(eid, []))
        if pts:
            integ = _integrate_series_by_tod(pts, t_start, t_end, tz)
            kwh_mo = (integ["weighted_hours"] / 1000.0) * scale_to_month
        else:
            mean_w = float(mc.get("mean_w") or 0.0)
            kwh_mo = (mean_w * 24.0 * 30.0) / 1000.0
        metered_kwh_mo += kwh_mo
        if kwh_mo >= 0.1:
            metered_audits.append({
                "entity_id": eid,
                "name": _friendly_entity_name(eid, states_by_id),
                "area": mc.get("area", "Unassigned"),
                "mean_w": round(float(mc.get("mean_w") or 0.0), 1),
                "max_w": round(float(mc.get("max_w") or 0.0), 1),
                "kwh_per_month": round(kwh_mo, 2),
                "cost_per_month": round(kwh_mo * rate, 2),
                "cost_per_year": round(kwh_mo * 12.0 * rate, 2),
            })
    metered_audits.sort(key=lambda x: -x["kwh_per_month"])

    accounted_kwh_mo = baseline_kwh_mo + controllable_kwh_mo + metered_kwh_mo
    unaccounted_kwh_mo = max(0.0, total_kwh_mo - accounted_kwh_mo) if total_kwh_mo > 0 else 0.0

    # 5. Deterministic waste findings (quantified, ranked by potential $/year savings)
    findings: list[dict[str, Any]] = []

    # (a) Overnight / left-on devices (00:00-06:00 local)
    for d in device_audits:
        area_l = d["area"].lower()
        name_l = d["name"].lower()
        is_transient = any(k in area_l or k in name_l for k in _TRANSIENT_ROOM_KEYWORDS)
        raw_l = str(d.get("raw_name") or "").lower()
        is_sleep_ok = (
            ("humidifier" in name_l)
            or ("grow light" in name_l)
            or ("grow_light" in raw_l)
            or ("fridge" in name_l)
        )
        if not is_sleep_ok and d["overnight_hours_per_day"] >= 1.0 and d["watts"] >= 10.0:
            est_save_kwh_yr = (d["watts"] * d["overnight_hours_per_day"] * 365.0) / 1000.0
            findings.append({
                "category": "overnight_on",
                "severity": "high" if est_save_kwh_yr * rate >= 25.0 else "medium",
                "entity": d["name"],
                "area": d["area"],
                "summary": (
                    f"{d['name']} ({d['watts']:.0f} W) is ON an average of "
                    f"{d['overnight_hours_per_day']:.1f} h/night between 00:00–06:00."
                ),
                "potential_kwh_year": round(est_save_kwh_yr, 1),
                "potential_savings_year": round(est_save_kwh_yr * rate, 2),
            })
        elif is_transient and d["max_streak_hours"] >= 4.0 and d["watts"] >= 15.0:
            est_save_kwh_yr = (d["watts"] * max(0.5, d["hours_per_day"] * 0.5) * 365.0) / 1000.0
            findings.append({
                "category": "long_transient_streak",
                "severity": "medium",
                "entity": d["name"],
                "area": d["area"],
                "summary": (
                    f"{d['name']} ({d['watts']:.0f} W) in {d['area']} stayed ON continuously "
                    f"for {d['max_streak_hours']:.1f} h (possible forgotten switch)."
                ),
                "potential_kwh_year": round(est_save_kwh_yr, 1),
                "potential_savings_year": round(est_save_kwh_yr * rate, 2),
            })

    # (b) High-draw daytime lighting (08:00-17:00 local)
    for d in device_audits:
        if d["members"] and all(m.startswith("light.") for m in d["members"]):
            if d["watts"] >= 40.0 and d["daytime_hours_per_day"] >= 2.0:
                est_save_kwh_yr = (d["watts"] * d["daytime_hours_per_day"] * 0.5 * 365.0) / 1000.0
                findings.append({
                    "category": "daytime_lighting",
                    "severity": "medium" if est_save_kwh_yr * rate >= 15.0 else "low",
                    "entity": d["name"],
                    "area": d["area"],
                    "summary": (
                        f"{d['name']} ({d['watts']:.0f} W) runs {d['daytime_hours_per_day']:.1f} h/day "
                        "during daylight hours (08:00–17:00)."
                    ),
                    "potential_kwh_year": round(est_save_kwh_yr, 1),
                    "potential_savings_year": round(est_save_kwh_yr * rate, 2),
                })

    # (c) Always-on phantom baseline
    if baseline_w >= 100.0:
        # Conservatively estimate 25% of phantom standby is trimmable
        est_save_kwh_yr = baseline_kwh_mo * 12.0 * 0.25
        findings.append({
            "category": "phantom_baseline",
            "severity": "high" if baseline_w >= 180.0 else "medium",
            "entity": "House Baseline",
            "area": "House",
            "summary": (
                f"Always-on baseline is {baseline_w:.0f} W ({baseline_kwh_mo:.0f} kWh/mo, "
                f"{loc['currency_symbol']}{baseline_kwh_mo * rate:.0f}/mo). Trimming 25% of standby "
                "loads saves ~25% of this cost."
            ),
            "potential_kwh_year": round(est_save_kwh_yr, 1),
            "potential_savings_year": round(est_save_kwh_yr * rate, 2),
        })

    # (d) High-wattage frequent fixtures (LED / dimmer candidates)
    for d in device_audits:
        if d["watts"] >= 90.0 and d["kwh_per_month"] >= 6.0 and any(m.startswith("light.") for m in d["members"]):
            # Dimming or LED upgrade typically saves ~40%
            est_save_kwh_yr = d["kwh_per_month"] * 12.0 * 0.40
            findings.append({
                "category": "high_draw_lighting",
                "severity": "medium",
                "entity": d["name"],
                "area": d["area"],
                "summary": (
                    f"{d['name']} draws {d['watts']:.0f} W for {d['hours_per_day']:.1f} h/day "
                    f"({d['kwh_per_month']:.1f} kWh/mo) — candidate for dimming schedules or LED retrofit."
                ),
                "potential_kwh_year": round(est_save_kwh_yr, 1),
                "potential_savings_year": round(est_save_kwh_yr * rate, 2),
            })

    findings.sort(key=lambda x: -x["potential_savings_year"])

    return {
        "location": loc,
        "span_hours": round(span_hours, 2),
        "span_days": round(span_days, 2),
        "summary": {
            "total_kwh_month": round(total_kwh_mo, 1),
            "total_cost_month": round(total_kwh_mo * rate, 2),
            "total_cost_year": round(total_kwh_mo * 12.0 * rate, 2),
            "baseline_w": round(baseline_w, 1),
            "baseline_kwh_month": round(baseline_kwh_mo, 1),
            "baseline_cost_month": round(baseline_kwh_mo * rate, 2),
            "controllable_kwh_month": round(controllable_kwh_mo, 1),
            "controllable_cost_month": round(controllable_kwh_mo * rate, 2),
            "metered_kwh_month": round(metered_kwh_mo, 1),
            "metered_cost_month": round(metered_kwh_mo * rate, 2),
            "unaccounted_kwh_month": round(unaccounted_kwh_mo, 1),
            "unaccounted_cost_month": round(unaccounted_kwh_mo * rate, 2),
            "total_by_tod_kwh_month": tot_tod_kwh_mo,
        },
        "top_devices": device_audits[:15],
        "metered_consumers": metered_audits[:10],
        "findings": findings[:12],
    }


def format_energy_audit_report(audit: dict[str, Any]) -> str:
    """Format a crisp terminal-ready summary of `build_energy_audit()`."""
    loc = audit["location"]
    sym = loc["currency_symbol"]
    s = audit["summary"]
    lines = [
        "=== Home Energy Audit ===",
        f"Location/Context: {loc['region']} | TZ: {loc['time_zone']} | Season: {loc['season']} | Climate: {loc['climate_zone']}",
        f"Electricity rate: {sym}{loc['kwh_rate']:.3f}/kWh ({loc['rate_source']}) | Analyzed span: {audit['span_hours']:.1f}h ({audit['span_days']:.1f}d)",
        "",
        "Monthly Projection:",
        f"  Whole House Total:   {s['total_kwh_month']:6.1f} kWh/mo  ({sym}{s['total_cost_month']:6.2f}/mo, {sym}{s['total_cost_year']:.0f}/yr)",
        f"  Always-On Baseline:  {s['baseline_kwh_month']:6.1f} kWh/mo  ({sym}{s['baseline_cost_month']:6.2f}/mo, {s['baseline_w']:.0f} W)",
        f"  Controllable Loads:  {s['controllable_kwh_month']:6.1f} kWh/mo  ({sym}{s['controllable_cost_month']:6.2f}/mo)",
        f"  Metered Appliances:  {s['metered_kwh_month']:6.1f} kWh/mo  ({sym}{s['metered_cost_month']:6.2f}/mo)",
        f"  Unaccounted Loads:   {s['unaccounted_kwh_month']:6.1f} kWh/mo  ({sym}{s['unaccounted_cost_month']:6.2f}/mo)",
        "",
        "Top Controllable Energy Consumers (projected monthly):",
    ]
    for d in audit["top_devices"][:10]:
        lines.append(
            f"  {d['kwh_per_month']:5.1f} kWh/mo ({sym}{d['cost_per_month']:5.2f}/mo)  "
            f"{d['watts']:5.0f} W × {d['hours_per_day']:4.1f} h/d  "
            f"[night {d['overnight_hours_per_day']:.1f}h]  ({d['area']}) {d['name']}"
        )
    if audit["metered_consumers"]:
        lines.append("")
        lines.append("Top Metered Appliances (projected monthly):")
        for m in audit["metered_consumers"][:6]:
            lines.append(
                f"  {m['kwh_per_month']:5.1f} kWh/mo ({sym}{m['cost_per_month']:5.2f}/mo)  "
                f"avg {m['mean_w']:5.1f} W (max {m['max_w']:6.1f} W)  ({m['area']}) {m['entity_id']}"
            )
    if audit["findings"]:
        lines.append("")
        lines.append("Actionable Findings (ranked by potential annual savings):")
        for idx, f in enumerate(audit["findings"][:8], 1):
            lines.append(
                f"  {idx}. [{f['severity'].upper():<6}] ~{sym}{f['potential_savings_year']:.0f}/yr "
                f"({f['potential_kwh_year']:.0f} kWh/yr) — {f['summary']}"
            )
    return "\n".join(lines)


def build_ai_audit_prompt(audit: dict[str, Any]) -> str:
    """Build a compact, privacy-safe prompt for an HA `ai_task` energy-saving coach."""
    compact = {
        "context": {
            "region": audit["location"]["region"],
            "climate_zone": audit["location"]["climate_zone"],
            "season": audit["location"]["season"],
            "currency": audit["location"]["currency"],
            "kwh_rate": audit["location"]["kwh_rate"],
            "analyzed_days": audit["span_days"],
        },
        "summary": audit["summary"],
        "top_devices": [
            {
                "name": d["name"],
                "members": d["members"][:4],
                "area": d["area"],
                "watts": d["watts"],
                "hours_per_day": d["hours_per_day"],
                "overnight_hours_per_day": d["overnight_hours_per_day"],
                "daytime_hours_per_day": d["daytime_hours_per_day"],
                "max_streak_hours": d["max_streak_hours"],
                "kwh_per_month": d["kwh_per_month"],
                "cost_per_year": d["cost_per_year"],
            }
            for d in audit["top_devices"][:10]
        ],
        "metered_consumers": [
            {
                "name": m.get("name") or m.get("entity_id"),
                "area": m.get("area"),
                "mean_w": m.get("mean_w"),
                "max_w": m.get("max_w"),
                "kwh_per_month": m.get("kwh_per_month"),
                "cost_per_year": m.get("cost_per_year"),
            }
            for m in audit["metered_consumers"][:6]
        ],
        "findings": audit["findings"][:8],
    }
    example_report = (
        "EXAMPLE OF A GREAT REPORT:\n"
        "### Top Ways to Cut Your Electricity Bill\n"
        "1. **Overnight Living Room lights (~$95/yr, 430 kWh/yr)** — A group of 7 lights in Living Room "
        "(145 W) stayed on an average of 3.2 hours per night after midnight. Add a midnight auto-off "
        "automation (or tie it to your Goodnight scene) so they never run until morning.\n"
        "2. **Always-on House Baseline (~$120/yr from trimming 25%, 540 kWh/yr)** — Your 24/7 standby draw averages 210 W "
        "(~$40/mo total). Trimming 25% by checking AV receivers, game consoles, and amplifiers for eco/standby "
        "settings or overnight smart-plug schedules saves ~$120/yr.\n"
        "3. **Daytime Kitchen Pendants (~$40/yr, 180 kWh/yr)** — Kitchen Pendants (85 W) run ~4.5 hours "
        "during bright daytime hours. Dimming to 50% or turning off when indoor lux is high trims usage "
        "with minimal notice.\n"
    )
    return (
        "You are a practical, concise home energy advisor writing directly for a homeowner.\n"
        "Below is a deterministic energy audit computed from measured power history "
        "(do NOT invent or re-estimate wattages; trust the provided numbers).\n\n"
        "Guidelines:\n"
        "- Give 3 to 5 specific, high-impact recommendations ranked by estimated annual savings "
        "in the user's currency.\n"
        "- Always use human-friendly device/group names from the data (e.g., 'Kitchen Pendants' or "
        "'a group of 7 lights in Living Room')—NEVER print raw entity IDs or long '+'-joined slugs.\n"
        "- Explain briefly why each item wastes energy in context (room, schedule, season/climate) "
        "and suggest a concrete fix (automation, dimmer schedule, standby setting, or hardware swap).\n"
        "- Keep it crisp, scannable, and grounded strictly in AUDIT_DATA.\n\n"
        f"{example_report}\n"
        f"AUDIT_DATA:\n{json.dumps(compact, indent=2)}"
    )
