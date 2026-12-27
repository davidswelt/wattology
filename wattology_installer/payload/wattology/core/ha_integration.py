"""Home Assistant REST client, Template helper sync, YAML/dashboard generators, and AI Task priors."""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import ssl
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .model import (
    _MEDIA_PLAYER_ACTIVE_STATES,
    _safe_float,
    _safe_float_watts,
    slugify_area,
)

DEFAULT_HA_URL = os.environ.get("HA_URL", "http://homeassistant.local:8123")
DEFAULT_TOTAL_SENSOR = "sensor.power_clamp_meter_power"
DEFAULT_PHASE_SENSORS = (
    "sensor.power_clamp_meter_power_a",
    "sensor.power_clamp_meter_power_b",
    "sensor.power_clamp_meter_power_c",
)

class HomeAssistantClient:
    def __init__(self, base_url: str, token: str, verify_ssl: bool = True, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self._ssl_ctx: ssl.SSLContext | None = None
        if not verify_ssl:
            self._ssl_ctx = ssl.create_default_context()
            self._ssl_ctx.check_hostname = False
            self._ssl_ctx.verify_mode = ssl.CERT_NONE

    def _request_text(self, method: str, path: str, payload: dict[str, Any] | None = None) -> str:
        url = f"{self.base_url}{path}"
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout, context=self._ssl_ctx) as resp:
                return resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HA API {method} {path} failed ({exc.code}): {detail}") from exc

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        body = self._request_text(method, path, payload)
        return json.loads(body) if body else None

    def get_states(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/states")

    def get_config(self) -> dict[str, Any]:
        """Return Home Assistant core config (`time_zone`, `country`, `currency`, `latitude`, `longitude`)."""
        try:
            res = self._request("GET", "/api/config")
            return res if isinstance(res, dict) else {}
        except Exception:
            return {}

    def get_area_map(self) -> dict[str, str]:
        tpl = (
            "{% set ns = namespace(items=[]) %}"
            "{% for s in states %}"
            "{% set a = area_name(s.entity_id) %}"
            "{% if a %}{% set ns.items = ns.items + [s.entity_id ~ '=' ~ a] %}{% endif %}"
            "{% endfor %}"
            "{{ ns.items | join('\\n') }}"
        )
        try:
            raw = self._request_text("POST", "/api/template", {"template": tpl})
        except Exception:
            return {}
        out: dict[str, str] = {}
        for line in raw.splitlines():
            if "=" in line:
                eid, area = line.split("=", 1)
                out[eid.strip()] = area.strip()
        return out

    def get_device_map(self) -> dict[str, str]:
        """Return `{entity_id: device_id}` from Home Assistant's device registry."""
        tpl = (
            "{% set ns = namespace(items=[]) %}"
            "{% for s in states %}"
            "{% set d = device_id(s.entity_id) %}"
            "{% if d %}{% set ns.items = ns.items + [s.entity_id ~ '=' ~ d] %}{% endif %}"
            "{% endfor %}"
            "{{ ns.items | join('\\n') }}"
        )
        try:
            raw = self._request_text("POST", "/api/template", {"template": tpl})
        except Exception:
            return {}
        out: dict[str, str] = {}
        for line in raw.splitlines():
            if "=" in line:
                eid, dev = line.split("=", 1)
                out[eid.strip()] = dev.strip()
        return out

    def get_history(
        self,
        entity_ids: list[str],
        start: dt.datetime,
        end: dt.datetime,
        include_attributes: bool | None = None,
    ) -> list[list[dict[str, Any]]]:
        """Fetch state history for `entity_ids`.

        In Home Assistant's REST API, `no_attributes` and `minimal_response` are
        presence flags (even `no_attributes=0` strips attributes!) and
        `significant_changes_only` defaults to enabled (`!= '0'`). Therefore:
        - When `include_attributes=True` (default whenever any `light.*` entity
          is present), omit both `minimal_response` and `no_attributes` and pass
          `significant_changes_only=0` so every dimmer brightness change and
          `attributes.brightness` value is returned.
        - When `include_attributes=False` (pure sensors/switches), pass
          `minimal_response=1&significant_changes_only=0` (still omitting
          `no_attributes` so row 0 keeps `unit_of_measurement`) for fast compact
          fetches.
        """
        if include_attributes is None:
            include_attributes = any(e.startswith("light.") for e in entity_ids)
        start_iso = urllib.parse.quote(start.astimezone(dt.timezone.utc).isoformat())
        end_iso = urllib.parse.quote(end.astimezone(dt.timezone.utc).isoformat())
        filter_ids = urllib.parse.quote(",".join(entity_ids))
        extra = "&significant_changes_only=0" if include_attributes else "&minimal_response=1&significant_changes_only=0"
        path = f"/api/history/period/{start_iso}?end_time={end_iso}&filter_entity_id={filter_ids}{extra}"
        return self._request("GET", path) or []

def fetch_history_chunked(
    client: HomeAssistantClient,
    entity_ids: list[str],
    start: dt.datetime,
    end: dt.datetime,
    chunk_size: int = 20,
    progress_cb: Any = None,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch history in chunks, keeping `light.*` separate from compact sensor/switch chunks."""
    light_ids = [e for e in entity_ids if e.startswith("light.")]
    other_ids = [e for e in entity_ids if not e.startswith("light.")]
    batches: list[tuple[list[str], bool]] = []
    for i in range(0, len(other_ids), chunk_size):
        batches.append((other_ids[i : i + chunk_size], False))
    for i in range(0, len(light_ids), chunk_size):
        batches.append((light_ids[i : i + chunk_size], True))

    history_by_entity: dict[str, list[dict[str, Any]]] = {}
    total_chunks = len(batches)
    for idx, (chunk, include_attrs) in enumerate(batches, 1):
        if progress_cb is not None:
            progress_cb(idx, total_chunks, include_attrs)
        for rows in client.get_history(chunk, start, end, include_attributes=include_attrs):
            if rows and rows[0].get("entity_id"):
                history_by_entity[rows[0]["entity_id"]] = rows
    return history_by_entity

def fetch_linked_automation_groups(
    client: HomeAssistantClient,
    states: list[dict[str, Any]],
) -> list[list[str]]:
    """Inspect enabled HA automations to find explicitly linked entity groups.

    Reads `/api/config/automation/config/<id>` for enabled automations and
    extracts `use_blueprint.input.linked_entities` (or similar multi-entity link
    inputs). Gracefully skips any automation whose config endpoint is unavailable.
    """
    groups: list[list[str]] = []
    for st in states:
        eid = st.get("entity_id", "")
        if not eid.startswith("automation.") or str(st.get("state", "")).lower() != "on":
            continue
        auto_id = (st.get("attributes") or {}).get("id")
        if not auto_id:
            continue
        try:
            cfg = client._request("GET", f"/api/config/automation/config/{urllib.parse.quote(str(auto_id))}")
        except Exception:
            continue
        if not isinstance(cfg, dict):
            continue
        bp_input = (cfg.get("use_blueprint") or {}).get("input") or {}
        if isinstance(bp_input, dict):
            for key in ("linked_entities", "entities", "switches", "lights"):
                val = bp_input.get(key)
                if isinstance(val, list) and len(val) >= 2 and all(isinstance(x, str) for x in val):
                    groups.append(sorted(set(val)))
    return groups

AI_TASK_FEATURE_GENERATE_DATA = 1
MAX_AI_TASK_ATTEMPTS = 3

_GEMINI_PLATFORMS = frozenset({
    "google_generative_ai_conversation",
    "google_ai_task",
    "gemini",
    "vertex_ai",
})
_CLAUDE_PLATFORMS = frozenset({
    "anthropic",
    "claude",
})
_OPENAI_PLATFORMS = frozenset({
    "openai_conversation",
    "openai",
    "azure_openai",
    "extended_openai_conversation",
})
_GEMINI_TEXT_RE = re.compile(r"\bgemini\b|google[_\s-]*ai|google[_\s-]*generative", re.IGNORECASE)
_CLAUDE_TEXT_RE = re.compile(r"\bclaude\b|\banthropic\b", re.IGNORECASE)
_OPENAI_TEXT_RE = re.compile(r"\bopenai\b|\bchatgpt\b|\bgpt[-_\s]?\d|\bo[134](?:[-_\s]|$)", re.IGNORECASE)


def ai_task_provider_tier(
    entity_id: str,
    *,
    platform: str = "",
    model: str = "",
    friendly_name: str = "",
) -> int:
    """Return quality priority tier for an `ai_task.*` entity (lower = higher priority).

    1 = Gemini, 2 = Claude, 3 = OpenAI, 4 = any other configured LLM.
    """
    plat = str(platform or "").strip().lower()
    if plat in _GEMINI_PLATFORMS:
        return 1
    if plat in _CLAUDE_PLATFORMS:
        return 2
    if plat in _OPENAI_PLATFORMS:
        return 3

    # For routers/proxies (e.g. open_router, litellm) or unknown platforms, inspect model/name/id
    for text in (str(model or ""), str(friendly_name or ""), str(entity_id or "")):
        if not text:
            continue
        if _GEMINI_TEXT_RE.search(text):
            return 1
        if _CLAUDE_TEXT_RE.search(text):
            return 2
        if _OPENAI_TEXT_RE.search(text):
            return 3
    return 4


def rank_ai_task_entities(
    states: list[Any],
    *,
    preferred_entity_id: str | None = None,
    metadata_by_id: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    """Return usable `ai_task.*` entity IDs ranked by HA default -> Gemini -> Claude -> OpenAI -> other.

    Filters out `unavailable`, disabled, unloaded-entry, and non-`GENERATE_DATA` entities.
    Note: HA keeps `ai_task.*` entities in state `unknown` before their first run, so
    only `unavailable` is excluded.
    """
    pref = str(preferred_entity_id or "").strip()
    meta_map = metadata_by_id or {}
    candidates: list[tuple[int, int, str]] = []
    seen: set[str] = set()

    for st in states:
        eid = str(getattr(st, "entity_id", st.get("entity_id", "") if isinstance(st, dict) else "")).strip()
        if not eid.startswith("ai_task.") or eid in seen:
            continue
        seen.add(eid)
        state_val = str(getattr(st, "state", st.get("state", "") if isinstance(st, dict) else "")).lower()
        if state_val == "unavailable":
            continue

        meta = meta_map.get(eid) or {}
        if meta.get("disabled"):
            continue
        if meta.get("entry_loaded") is False:
            continue

        attrs = getattr(st, "attributes", None) if not isinstance(st, dict) else st.get("attributes")
        attrs = attrs or {}
        sup = attrs.get("supported_features")
        if sup is not None:
            try:
                if (int(sup) & AI_TASK_FEATURE_GENERATE_DATA) == 0:
                    continue
            except (TypeError, ValueError):
                pass

        tier = ai_task_provider_tier(
            eid,
            platform=str(meta.get("platform") or ""),
            model=str(meta.get("model") or ""),
            friendly_name=str(attrs.get("friendly_name") or ""),
        )
        pref_rank = 0 if (pref and eid == pref) else 1
        candidates.append((pref_rank, tier, eid))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return [eid for _, _, eid in candidates]


def discover_ai_task_entity(states: list[dict[str, Any]]) -> str | None:
    """Find the highest-priority available HA `ai_task.*` entity, or None."""
    ranked = rank_ai_task_entities(states)
    return ranked[0] if ranked else None

def _unwrap_ai_task_items(resp: Any) -> list[dict[str, Any]]:
    """Extract a list of dicts from HA's `ai_task.generate_data` response."""
    if not isinstance(resp, dict):
        return []
    svc_resp = resp.get("service_response") or resp.get("data") or resp
    if not isinstance(svc_resp, dict):
        return []
    data_obj = svc_resp.get("data") if isinstance(svc_resp.get("data"), dict) else svc_resp
    if not isinstance(data_obj, dict):
        return []
    raw_items = data_obj.get("items")
    if isinstance(raw_items, list):
        return [x for x in raw_items if isinstance(x, dict)]
    raw_str: str | None = None
    if isinstance(raw_items, dict) and isinstance(raw_items.get("json"), str):
        raw_str = raw_items["json"]
    elif isinstance(raw_items, str):
        raw_str = raw_items
    if raw_str:
        try:
            parsed = json.loads(raw_str)
            if isinstance(parsed, list):
                return [x for x in parsed if isinstance(x, dict)]
            if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
                return [x for x in parsed["items"] if isinstance(x, dict)]
        except Exception:
            return []
    return []

def fetch_ai_task_priors(
    client: HomeAssistantClient,
    entities: list[tuple[str, str, str]],
    ai_task_entity: str,
) -> dict[str, dict[str, Any]]:
    """Optionally ask Home Assistant's own `ai_task.generate_data` for power priors.

    Returns a dict of `entity_id -> {prior_w, low_w, high_w, source: 'ha_ai_task'}`.
    Gracefully returns `{}` on any error or unsupported HA version so callers
    always fall back seamlessly to `estimate_local_prior`.
    """
    if not entities or not ai_task_entity:
        return {}
    lines = "\n".join(f"{area} | {eid} | {name}" for eid, name, area in entities)
    instructions = (
        "Precisely estimate the typical active power draw in Watts (to one decimal point) "
        "when ON for each device below (area | entity_id | friendly_name). Return JSON with "
        "key 'items' mapping to a list of objects {entity_id, prior_w, low_w, high_w}.\n\n"
        f"{lines}"
    )
    payload = {
        "entity_id": ai_task_entity,
        "task_name": "estimate_device_power_priors",
        "instructions": instructions,
        "structure": {
            "items": {
                "required": True,
                "selector": {"object": {}},
            }
        },
    }
    try:
        resp = client._request("POST", "/api/services/ai_task/generate_data?return_response=1", payload)
    except Exception:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for row in _unwrap_ai_task_items(resp):
        eid = str(row.get("entity_id") or "")
        pw = _safe_float(row.get("prior_w"))
        lw = _safe_float(row.get("low_w"))
        hw = _safe_float(row.get("high_w"))
        if eid and pw is not None and lw is not None and hw is not None:
            out[eid] = {
                "prior_w": round(max(0.0, pw), 1),
                "low_w": round(max(0.0, lw), 1),
                "high_w": round(max(lw, hw), 1),
                "source": "ha_ai_task",
            }
    return out


def fetch_ai_task_energy_audit(
    client: HomeAssistantClient,
    prompt: str,
    ai_task_entity: str,
) -> str:
    """Send a compact energy audit prompt to HA's `ai_task.generate_data` and return its advice text."""
    if not prompt or not ai_task_entity:
        return ""
    payload = {
        "entity_id": ai_task_entity,
        "task_name": "home_energy_audit_coach",
        "instructions": prompt,
    }
    try:
        resp = client._request("POST", "/api/services/ai_task/generate_data?return_response=1", payload)
    except Exception:
        return ""
    if not isinstance(resp, dict):
        return ""
    sr = resp.get("service_response", resp)
    if isinstance(sr, dict):
        data = sr.get("data", sr)
        if isinstance(data, str):
            return data.strip()
        if isinstance(data, dict):
            for k in ("text", "advice", "response", "content", "summary"):
                if isinstance(data.get(k), str):
                    return data[k].strip()
            return json.dumps(data, indent=2)
    return str(sr).strip() if sr else ""

def format_feature_load_line(g: dict[str, Any]) -> str:
    """Format one row of the Top Estimated Loads summary with explicit dimmer/binary tag."""
    ph = ",".join(g.get("dominant_phases") or []) or "-"
    mtype = g.get("model_type") or ("dimmer" if g.get("brightness_members") else "binary")
    members = g.get("members") or []
    tag = f" [group of {len(members)}]" if g.get("is_colinear_group") else ""
    if g.get("watts_avg_observed") is not None:
        tag += f" [@100%, avg {g['watts_avg_observed']:.1f}W]"
    return f"  {g['watts_total']:6.1f} W  [{ph:>5}]  [{mtype:<6}]  ({g['area']}) {g['name']}{tag}"

def build_room_sensor_specs(model: dict[str, Any]) -> list[dict[str, Any]]:
    """Build structured template-sensor definitions for rooms, baseline, total, and unaccounted."""
    by_area: dict[str, list[dict[str, Any]]] = {}
    for grp in model["features"]:
        if grp["watts_total"] <= 0.5:
            continue
        by_area.setdefault(grp["area"], []).append(grp)

    metered_by_area: dict[str, list[dict[str, Any]]] = {}
    for mc in model.get("metered_consumers", []):
        metered_by_area.setdefault(mc["area"], []).append(mc)

    all_areas = sorted(set(by_area.keys()) | set(metered_by_area.keys()))

    dimmer_gamma = float(model.get("dimmer_gamma", 1.0))
    if dimmer_gamma <= 0.0 or not math.isfinite(dimmer_gamma):
        dimmer_gamma = 1.0

    def _entity_level_jinja(eid: str, use_brightness: bool = True) -> str:
        if use_brightness and eid.startswith("light."):
            frac = f"(state_attr('{eid}', 'brightness') | float(255) / 255.0)"
            if abs(dimmer_gamma - 1.0) > 1e-6:
                frac = f"({frac} ** {round(dimmer_gamma, 4)})"
            return f"({frac} if is_state('{eid}', 'on') else 0)"
        if eid.startswith("media_player."):
            return f"(1 if states('{eid}') in ['on', 'playing', 'paused', 'buffering'] else 0)"
        return f"(1 if is_state('{eid}', 'on') else 0)"

    specs: list[dict[str, Any]] = []
    room_ids: list[str] = []
    for area in all_areas:
        slug = slugify_area(area)
        uid = f"{slug}_estimated_power"
        room_ids.append(f"sensor.{uid}")
        preamble: list[str] = []
        terms: list[str] = []
        for mc in metered_by_area.get(area, []):
            ms = mc["entity_id"]
            terms.append(f"  + (states('{ms}') | float(0))")
        for g_idx, grp in enumerate(by_area.get(area, [])):
            w = round(float(grp["watts_total"]), 2)
            members = grp["members"]
            has_b_key = "brightness_members" in grp
            b_members = [e for e in (grp.get("brightness_members") or []) if e in members]
            if len(members) == 1:
                eid = members[0]
                is_dim = (eid in b_members) if has_b_key else eid.startswith("light.")
                if is_dim:
                    frac = f"(state_attr('{eid}', 'brightness') | float(255) / 255.0)"
                    if abs(dimmer_gamma - 1.0) > 1e-6:
                        frac = f"({frac} ** {round(dimmer_gamma, 4)})"
                    terms.append(f"  + ({w} * {frac} if is_state('{eid}', 'on') else 0)")
                elif eid.startswith("media_player."):
                    terms.append(f"  + ({w} if states('{eid}') in ['on', 'playing', 'paused', 'buffering'] else 0)")
                else:
                    terms.append(f"  + ({w} if is_state('{eid}', 'on') else 0)")
            elif b_members:
                other_members = [e for e in members if e not in set(b_members)]
                dim_sum = " + ".join(_entity_level_jinja(e, use_brightness=True) for e in b_members)
                dim_avg = f"(({dim_sum}) / {len(b_members)})"
                if other_members:
                    var = f"g{g_idx}"
                    preamble.append(f"{{% set {var} = {dim_avg} %}}")
                    other_max = f"[{', '.join(_entity_level_jinja(e, use_brightness=False) for e in other_members)}] | max"
                    terms.append(f"  + ({w} * ({var} if {var} > 0 else ({other_max})))")
                else:
                    terms.append(f"  + ({w} * {dim_avg})")
            else:
                all_max = f"[{', '.join(_entity_level_jinja(e, use_brightness=not has_b_key) for e in members)}] | max"
                terms.append(f"  + ({w} * ({all_max}))")
        body = "\n  ".join(terms) if terms else "0"
        state_tpl = "\n".join(preamble + ["{{ (", f"  0 {body}", ") | round(1) }}"])
        specs.append({
            "name": f"{area} Estimated Power",
            "unique_id": uid,
            "area": area,
            "state": state_tpl,
            "unit_of_measurement": "W",
            "device_class": "power",
            "state_class": "measurement",
        })

    baseline_val = round(
        sum(model["baseline_by_phase"].values()) if model["baseline_by_phase"] else model["baseline_total"],
        2,
    )
    specs.append({
        "name": "House Baseline Power",
        "unique_id": "house_baseline_power",
        "area": None,
        "state": f"{baseline_val}",
        "unit_of_measurement": "W",
        "device_class": "power",
        "state_class": "measurement",
    })
    sum_expr = " + ".join(f"(states('{eid}') | float(0))" for eid in room_ids)
    total_expr = (
        f"(states('sensor.house_baseline_power') | float(0)) + {sum_expr}"
        if sum_expr
        else "states('sensor.house_baseline_power') | float(0)"
    )
    specs.append({
        "name": "Estimated Total Power",
        "unique_id": "estimated_total_power",
        "area": None,
        "state": f"{{{{ ({total_expr}) | round(1) }}}}",
        "unit_of_measurement": "W",
        "device_class": "power",
        "state_class": "measurement",
    })
    specs.append({
        "name": "Unaccounted Power",
        "unique_id": "unaccounted_power",
        "area": None,
        "state": f"{{{{ ((states('{model['total_sensor']}') | float(0)) - (states('sensor.estimated_total_power') | float(0))) | round(1) }}}}",
        "unit_of_measurement": "W",
        "device_class": "power",
        "state_class": "measurement",
    })
    return specs

def generate_room_yaml(model: dict[str, Any]) -> str:
    lines = [
        "# Auto-generated by Wattology",
        f"# Whole-house meter: {model['total_sensor']}",
        "",
        "template:",
        "  - sensor:",
    ]
    for spec in build_room_sensor_specs(model):
        state_str = spec["state"]
        if "\n" in state_str:
            state_lines = ["        state: >-", *[f"          {ln}" for ln in state_str.splitlines()]]
        else:
            state_lines = [f"        state: \"{state_str}\""]
        safe_name = str(spec["name"]).replace("\\", "\\\\").replace('"', '\\"')
        lines.extend([
            f"      - name: \"{safe_name}\"",
            f"        unique_id: {spec['unique_id']}",
            f"        unit_of_measurement: {spec['unit_of_measurement']}",
            f"        device_class: {spec['device_class']}",
            f"        state_class: {spec['state_class']}",
            *state_lines,
            "",
        ])
    return "\n".join(lines)

def sync_room_sensors_to_ha(
    client: HomeAssistantClient,
    model: dict[str, Any],
    dry_run: bool = False,
) -> dict[str, list[str]]:
    """Create or update UI-editable Template sensor helpers directly in Home Assistant.

    Uses HA's Template Helper config/options flow REST API so no `configuration.yaml`
    edits or restarts are required. Matches existing helpers by exact `title == name`
    among `domain=template` config entries and updates them in place; missing helpers
    are created via the config flow (`menu: sensor` -> form submit).
    """
    specs = build_room_sensor_specs(model)
    entries = client._request("GET", "/api/config/config_entries/entry?domain=template") or []
    existing_by_title: dict[str, str] = {}
    for entry in entries:
        title = entry.get("title")
        eid = entry.get("entry_id")
        if title and eid:
            existing_by_title[str(title)] = str(eid)

    created: list[str] = []
    updated: list[str] = []
    for spec in specs:
        name = spec["name"]
        payload = {
            "state": spec["state"],
            "device_class": spec["device_class"],
            "state_class": spec["state_class"],
            "unit_of_measurement": spec["unit_of_measurement"],
        }
        entry_id = existing_by_title.get(name)
        if entry_id:
            if not dry_run:
                flow = client._request("POST", "/api/config/config_entries/options/flow", {"handler": entry_id})
                flow_id = flow["flow_id"]
                if flow.get("type") == "menu":
                    flow = client._request("POST", f"/api/config/config_entries/options/flow/{flow_id}", {"next_step_id": "sensor"})
                client._request("POST", f"/api/config/config_entries/options/flow/{flow_id}", payload)
            updated.append(name)
        else:
            if not dry_run:
                flow = client._request("POST", "/api/config/config_entries/flow", {"handler": "template"})
                flow_id = flow["flow_id"]
                if flow.get("type") == "menu":
                    flow = client._request("POST", f"/api/config/config_entries/flow/{flow_id}", {"next_step_id": "sensor"})
                client._request(
                    "POST",
                    f"/api/config/config_entries/flow/{flow_id}",
                    {"name": name, **payload},
                )
            created.append(name)
    return {"created": created, "updated": updated}


_GENERATED_TEMPLATE_TITLES = frozenset({
    "House Baseline Power",
    "Estimated Total Power",
    "Unaccounted Power",
})


def remove_room_sensors_from_ha(
    client: HomeAssistantClient,
    model: dict[str, Any] | None = None,
    dry_run: bool = False,
) -> dict[str, list[str]]:
    """Delete UI Template sensor helpers previously created by `--apply-ha`.

    Matches `domain=template` config entries whose `title` matches either the
    exact titles from `model` (if supplied) or the standard Wattology
    naming convention (`* Estimated Power`, `House Baseline Power`,
    `Estimated Total Power`, `Unaccounted Power`). Never touches unrelated
    user Template helpers.
    """
    target_titles: set[str] = set(_GENERATED_TEMPLATE_TITLES)
    if model is not None:
        for spec in build_room_sensor_specs(model):
            target_titles.add(str(spec["name"]))

    entries = client._request("GET", "/api/config/config_entries/entry?domain=template") or []
    removed: list[str] = []
    skipped: list[str] = []
    for entry in entries:
        title = str(entry.get("title") or "")
        entry_id = str(entry.get("entry_id") or "")
        if not title or not entry_id:
            continue
        is_ours = (title in target_titles) or title.endswith(" Estimated Power")
        if is_ours:
            if not dry_run:
                client._request("DELETE", f"/api/config/config_entries/entry/{entry_id}")
            removed.append(title)
        else:
            skipped.append(title)
    return {"removed": removed, "skipped": skipped}


def build_power_dashboard_config(
    model: dict[str, Any],
    *,
    phase_toggle_entity: str = "input_boolean.show_ac_phases",
    reset_script_entity: str = "script.reset_room_energy_totals",
    title: str = "Power",
) -> dict[str, Any]:
    """Build a Lovelace dashboard configuration dict for the estimated power sensors.

    Generates a dynamic, zero-hardcoding sections view with:
      - Whole House summary tiles (actual meter, estimated total, unaccounted,
        plus an optional AC Phases toggle badge when multi-phase sensors exist).
      - A collapsible AC Phases / Circuits section gated by `phase_toggle_entity`.
      - Dynamic Markdown tables for Rooms and Metered Devices displaying live
        rounded Watts, cumulative kWh, active-device counts, and clickable
        history/area links.
    """
    total_sensor = str(model.get("total_sensor") or "")
    phase_sensors = [ps for ps in (model.get("phase_sensors") or []) if not str(ps).startswith("virtual:")]

    badges: list[dict[str, Any]] = []
    if phase_sensors:
        badges.append({
            "type": "entity",
            "entity": phase_toggle_entity,
            "name": "AC Phases",
            "show_name": True,
            "show_state": False,
            "tap_action": {"action": "toggle"},
        })

    whole_house_cards: list[dict[str, Any]] = [
        {"type": "heading", "heading": "Whole House", "heading_style": "title", "badges": badges},
    ]
    if total_sensor:
        whole_house_cards.append({"type": "tile", "entity": total_sensor, "name": "Actual Meter"})
    whole_house_cards.extend([
        {"type": "tile", "entity": "sensor.estimated_total_power", "name": "Estimated Total"},
        {"type": "tile", "entity": "sensor.unaccounted_power", "name": "Unaccounted"},
    ])
    if total_sensor:
        whole_house_cards.append({
            "type": "history-graph",
            "hours_to_show": 24,
            "entities": [
                {"entity": total_sensor, "name": "Actual"},
                {"entity": "sensor.estimated_total_power", "name": "Estimated"},
            ],
            "grid_options": {"columns": "full"},
        })
    whole_house_cards.append({
        "type": "picture-entity",
        "entity": "image.wattology_long_term_energy",
        "show_name": False,
        "show_state": False,
        "grid_options": {"columns": "full"},
    })

    sections: list[dict[str, Any]] = [
        {"type": "grid", "column_span": 2, "cards": whole_house_cards},
    ]

    if phase_sensors:
        phase_cards: list[dict[str, Any]] = [
            {"type": "heading", "heading": "AC Phases / Channels", "heading_style": "subtitle"},
        ]
        for ps in phase_sensors:
            phase_cards.append({"type": "tile", "entity": ps})
        sections.append({
            "type": "grid",
            "column_span": 2,
            "visibility": [{"condition": "state", "entity": phase_toggle_entity, "state": "on"}],
            "cards": phase_cards,
        })

    rooms_markdown = (
        "| Room | Power | Total |\n"
        "| :--- | ---: | ---: |\n"
        "{%- set rows = namespace(items=[]) -%}\n"
        "{%- for s in states.sensor if s.entity_id.endswith('_estimated_power') -%}\n"
        "  {%- set p = s.state | float(0) -%}\n"
        "  {%- set slug = s.entity_id.replace('sensor.', '').replace('_estimated_power', '') -%}\n"
        "  {%- set e_id = 'sensor.' ~ slug ~ '_energy_total' -%}\n"
        "  {%- set e_val = states(e_id) | float(0) if states(e_id) not in ['unknown', 'unavailable'] else none -%}\n"
        "  {%- set name = s.attributes.friendly_name | default(slug) | replace(' Estimated Power', '') -%}\n"
        "  {%- set rows.items = rows.items + [{'name': name, 'p': p, 'p_id': s.entity_id, 'e': e_val, 'e_id': e_id}] -%}\n"
        "{%- endfor -%}\n"
        "{%- for r in rows.items | sort(attribute='p', reverse=true) -%}\n"
        "| {{ r.name }} | {{ r.p | round(0) | int }} W [↗](#{{ r.p_id }}) "
        "| {% if r.e is not none %}{{ '%.2f' | format(r.e) }} kWh [↗](#{{ r.e_id }}){% else %}—{% endif %} |\n"
        "{%- endfor -%}\n"
        "{%- set bp = states('sensor.house_baseline_power') | float(0) -%}\n"
        "| Baseline | {{ bp | round(0) | int }} W [↗](#sensor.house_baseline_power) | — |\n"
        "{%- set tot = states('sensor.estimated_total_power') | float(0) -%}\n"
        "| **Total** | **{{ tot | round(0) | int }} W** [↗](#sensor.estimated_total_power) | — |"
    )

    sections.append({
        "type": "grid",
        "column_span": 2,
        "cards": [
            {
                "type": "heading",
                "heading": "Rooms",
                "heading_style": "title",
                "badges": [
                    {
                        "type": "entity",
                        "entity": reset_script_entity,
                        "name": "Reset All",
                        "show_name": True,
                        "show_state": False,
                        "tap_action": {
                            "action": "call-service",
                            "service": reset_script_entity,
                        },
                    }
                ],
            },
            {
                "type": "markdown",
                "content": rooms_markdown,
                "grid_options": {"columns": "full"},
            },
        ],
    })

    return {
        "views": [
            {
                "type": "sections",
                "title": title,
                "path": "overview",
                "max_columns": 2,
                "sections": sections,
            }
        ]
    }
