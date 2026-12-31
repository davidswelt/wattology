"""Privacy-safe Record, Anonymize, and Replay layer for Wattology (`HAInterface`).

Captures strictly the exact states, registry maps, and recorder history rows
read by `PowerEstimator.fit()` (nothing more), optionally anonymizes all entity
IDs, device IDs, friendly names, and room names while preserving physics & group
structure, and replays any saved `.json` / `.json.gz` bundle deterministically
in offline regression tests.
"""

from __future__ import annotations

import copy
import datetime as dt
import gzip
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from .backends import FitConfig, HAInterface
from .model import CompactSeries, _parse_ts

REPLAY_SCHEMA_VERSION = 2
_ENTITY_ID_RE = re.compile(r"\b[a-z][a-z0-9_]*\.[a-z0-9_]+\b")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_ISO_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")
_POWER_UNITS = frozenset({"W", "kW", "KW", "mW", "MW", "w", "kw", "mw"})
_SAFE_STATE_VALUES = frozenset({
    "",
    "on",
    "off",
    "unavailable",
    "unknown",
    "playing",
    "paused",
    "buffering",
    "idle",
    "standby",
    "heat",
    "cool",
    "heat_cool",
    "auto",
    "dry",
    "fan_only",
    "open",
    "closed",
    "opening",
    "closing",
    "active",
    "inactive",
    "true",
    "false",
})


def _sanitize_state_value(raw: Any) -> str:
    """Keep only numeric values, ISO timestamps, and known HA state keywords.

    Replaces arbitrary text states (IP addresses, person locations, to-do items,
    input_text values, media titles, etc.) with `"redacted"`.
    """
    s = str(raw or "").strip()
    if s.lower() in _SAFE_STATE_VALUES:
        return s
    try:
        v = float(s)
        if v == v and abs(v) != float("inf"):
            return s
    except ValueError:
        pass
    if _ISO_TS_RE.match(s):
        return s
    return "redacted"

# Strictly the attributes Wattology reads during topology detection & model fitting
_KEEP_STATE_ATTRS = frozenset({
    "device_class",
    "unit_of_measurement",
    "friendly_name",
    "entity_id",
    "group_entities",
    "supported_color_modes",
    "brightness",
    "hvac_action",
    "wattology_role",
    "integration",
    "calculation_mode",
})

_KEEP_HISTORY_ATTRS = frozenset({
    "unit_of_measurement",
    "brightness",
    "hvac_action",
})

# Strict allowlist of non-identifying HA core config fields
_KEEP_HA_CONFIG_KEYS = frozenset({
    "time_zone",
    "country",
    "currency",
    "unit_system",
})


def _json_safe_value(val: Any) -> Any:
    """Recursively convert HA runtime types (set, frozenset, tuple, StrEnum, datetime) into JSON-safe values."""
    if val is None or isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, str):
        return str(val)
    if isinstance(val, (set, frozenset)):
        items = [_json_safe_value(x) for x in val]
        try:
            return sorted(items, key=lambda x: str(x))
        except Exception:
            return items
    if isinstance(val, (list, tuple)):
        return [_json_safe_value(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _json_safe_value(v) for k, v in val.items()}
    if isinstance(val, (dt.datetime, dt.date)):
        return val.isoformat()
    item_fn = getattr(val, "item", None)
    if callable(item_fn):
        try:
            return item_fn()
        except Exception:
            pass
    return str(val)


def _json_default(obj: Any) -> Any:
    """Fallback `json.dumps(default=...)` handler so export never fails on HA runtime objects."""
    if isinstance(obj, (set, frozenset)):
        return sorted((_json_safe_value(x) for x in obj), key=lambda x: str(x))
    if isinstance(obj, (dt.datetime, dt.date)):
        return obj.isoformat()
    item_fn = getattr(obj, "item", None)
    if callable(item_fn):
        try:
            return item_fn()
        except Exception:
            pass
    return str(obj)


def _trim_state(st: dict[str, Any]) -> dict[str, Any]:
    attrs = st.get("attributes") or {}
    kept_attrs = {k: _json_safe_value(v) for k, v in attrs.items() if k in _KEEP_STATE_ATTRS}
    return {
        "entity_id": str(st.get("entity_id") or ""),
        "state": str(st.get("state") or ""),
        "last_changed": str(st.get("last_changed") or st.get("last_updated") or ""),
        "attributes": kept_attrs,
    }


def _trim_history_row(row: dict[str, Any]) -> dict[str, Any]:
    attrs = row.get("attributes") or {}
    kept_attrs = {k: v for k, v in attrs.items() if k in _KEEP_HISTORY_ATTRS and v is not None}
    out: dict[str, Any] = {
        "state": str(row.get("state") or ""),
        "last_changed": str(row.get("last_changed") or row.get("last_updated") or ""),
    }
    if kept_attrs:
        out["attributes"] = kept_attrs
    return out


class RecordingHAInterface(HAInterface):
    """Transparent `HAInterface` decorator that records only what `PowerEstimator` reads."""

    def __init__(self, inner: HAInterface) -> None:
        self._inner = inner
        self.recorded_states: list[dict[str, Any]] = []
        self.recorded_area_map: dict[str, str] = {}
        self.recorded_device_map: dict[str, str] = {}
        self.recorded_entity_category_map: dict[str, str] = {}
        self.recorded_platform_map: dict[str, str] = {}
        self.recorded_linked_groups: list[list[str]] = []
        self.recorded_history: dict[str, list[dict[str, Any]]] = {}
        self.recorded_config: dict[str, Any] = {}
        self.history_window: tuple[str, str] | None = None

    def get_states(self) -> list[dict[str, Any]]:
        states = self._inner.get_states()
        self.recorded_states = [_trim_state(s) for s in states]
        return states

    def get_area_map(self) -> dict[str, str]:
        amap = self._inner.get_area_map()
        self.recorded_area_map = {str(k): str(v) for k, v in amap.items()}
        return amap

    def get_device_map(self) -> dict[str, str]:
        dmap = self._inner.get_device_map()
        self.recorded_device_map = {str(k): str(v) for k, v in dmap.items()}
        return dmap

    def get_entity_category_map(self) -> dict[str, str]:
        cmap = self._inner.get_entity_category_map()
        self.recorded_entity_category_map = {str(k): str(v) for k, v in cmap.items()}
        return cmap

    def get_platform_map(self) -> dict[str, str]:
        pmap = self._inner.get_platform_map()
        self.recorded_platform_map = {str(k): str(v) for k, v in pmap.items()}
        return pmap

    def get_config(self) -> dict[str, Any]:
        cfg = self._inner.get_config()
        # Allowlist strictly non-identifying core config fields (never URLs, location_name, paths, GPS)
        self.recorded_config = {
            k: copy.deepcopy(v) for k, v in (cfg or {}).items() if k in _KEEP_HA_CONFIG_KEYS
        }
        return cfg

    def get_linked_automation_groups(self, states: list[dict[str, Any]]) -> list[list[str]]:
        groups = self._inner.get_linked_automation_groups(states)
        self.recorded_linked_groups = [[str(e) for e in g] for g in groups]
        return groups

    def get_history(
        self,
        entity_ids: list[str],
        start: dt.datetime,
        end: dt.datetime,
        progress_cb: Callable[[int, int, bool], None] | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        res = self._inner.get_history(entity_ids, start, end, progress_cb=progress_cb)
        self.history_window = (start.isoformat(), end.isoformat())
        for eid in entity_ids:
            rows = res.get(eid)
            if isinstance(rows, CompactSeries):
                if len(rows) > 0 or eid not in self.recorded_history:
                    self.recorded_history[str(eid)] = [
                        {
                            "state": f"{float(v):.2f}",
                            "last_changed": dt.datetime.fromtimestamp(float(t), tz=dt.timezone.utc).isoformat(),
                            "attributes": {"unit_of_measurement": rows.unit},
                        }
                        for t, v in zip(rows.ts.tolist(), rows.vals.tolist())
                    ]
                continue
            rows_list = rows or []
            if rows_list or eid not in self.recorded_history:
                self.recorded_history[str(eid)] = [_trim_history_row(r) for r in rows_list]
        return res

    def to_bundle(
        self,
        *,
        fit_config: FitConfig | dict[str, Any] | None = None,
        now: dt.datetime | None = None,
        fitted_model: dict[str, Any] | None = None,
        fit_error: str | None = None,
    ) -> dict[str, Any]:
        """Serialize only the fit-relevant recorded reads into a replay bundle.

        Unrelated Home Assistant entities (such as `person.*`, `todo.*`,
        `input_text.*`, IP address sensors, etc.) are excluded so they are never
        exported in debug snapshots.
        """
        cfg_dict: dict[str, Any] | None = None
        if isinstance(fit_config, FitConfig):
            cfg_dict = asdict(fit_config)
        elif isinstance(fit_config, dict):
            cfg_dict = copy.deepcopy(fit_config)

        relevant_eids: set[str] = {str(k) for k in self.recorded_history.keys() if k}
        for grp in self.recorded_linked_groups:
            relevant_eids.update(str(m) for m in grp if m)

        if isinstance(cfg_dict, dict):
            for key in ("total_sensor", "phase_sensors", "metered_sensors"):
                raw_val = str(cfg_dict.get(key) or "")
                for part in raw_val.split(","):
                    p = part.strip()
                    if p and p.lower() not in ("auto", "none") and "." in p:
                        relevant_eids.add(p)
            if isinstance(cfg_dict.get("circuit_sensors"), dict):
                for c, ps in cfg_dict["circuit_sensors"].items():
                    if "." in str(c):
                        relevant_eids.add(str(c))
                    for p in (ps or []):
                        if "." in str(p):
                            relevant_eids.add(str(p))
            if isinstance(cfg_dict.get("device_overrides"), dict):
                for k in cfg_dict["device_overrides"].keys():
                    if "." in str(k):
                        relevant_eids.add(str(k))

        if isinstance(fitted_model, dict):
            for key in ("total_sensor",):
                v = str(fitted_model.get(key) or "")
                if "." in v and not v.startswith("virtual:"):
                    relevant_eids.add(v)
            for key in ("phase_sensors", "parent_phase_sensors", "monitored_circuits", "metered_sensors", "unobserved_devices"):
                for item in (fitted_model.get(key) or []):
                    s_item = str(item or "")
                    if "." in s_item and not s_item.startswith("virtual:"):
                        relevant_eids.add(s_item)
            for feat in (fitted_model.get("features") or []):
                for m in (feat.get("members") or []):
                    if "." in str(m):
                        relevant_eids.add(str(m))
            for k in (fitted_model.get("member_areas") or {}).keys():
                if "." in str(k):
                    relevant_eids.add(str(k))

        # Fallback if fit failed before any history was fetched: keep only power sensors
        if not relevant_eids:
            for st in self.recorded_states:
                eid = str(st.get("entity_id") or "")
                attrs = st.get("attributes") or {}
                if eid.startswith("sensor.") and (
                    str(attrs.get("device_class") or "").lower() == "power"
                    or str(attrs.get("unit_of_measurement") or "").strip() in _POWER_UNITS
                ):
                    relevant_eids.add(eid)

        # Keep HA/ZHA group entities whose members overlap with fit-relevant entities
        for st in self.recorded_states:
            eid = str(st.get("entity_id") or "")
            if not eid or eid in relevant_eids:
                continue
            attrs = st.get("attributes") or {}
            for gk in ("entity_id", "group_entities"):
                members = attrs.get(gk)
                if isinstance(members, list) and any(str(m) in relevant_eids for m in members):
                    relevant_eids.add(eid)
                    break

        filtered_states = [
            copy.deepcopy(s) for s in self.recorded_states if s.get("entity_id") in relevant_eids
        ]

        bundle: dict[str, Any] = {
            "schema_version": REPLAY_SCHEMA_VERSION,
            "anonymized": False,
            "recorded_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "now": (now or dt.datetime.now(dt.timezone.utc)).isoformat(),
            "history_window": list(self.history_window) if self.history_window else None,
            "fit_config": cfg_dict,
            "ha_config": copy.deepcopy(self.recorded_config),
            "states": filtered_states,
            "area_map": {k: v for k, v in self.recorded_area_map.items() if k in relevant_eids},
            "device_map": {k: v for k, v in self.recorded_device_map.items() if k in relevant_eids},
            "entity_category_map": {
                k: v for k, v in self.recorded_entity_category_map.items() if k in relevant_eids
            },
            "platform_map": {
                k: v for k, v in self.recorded_platform_map.items() if k in relevant_eids
            },
            "linked_groups": copy.deepcopy(self.recorded_linked_groups),
            "history": copy.deepcopy(self.recorded_history),
        }
        if fitted_model is not None:
            bundle["fitted_model"] = {
                k: copy.deepcopy(v)
                for k, v in fitted_model.items()
                if not str(k).startswith("_")
            }
        if fit_error:
            bundle["fit_error"] = str(fit_error)
        return bundle


def anonymize_recording(bundle: dict[str, Any]) -> dict[str, Any]:
    """Deterministically strip all personal entity IDs, room names, device IDs, and friendly names.

    Preserves domain prefixes (`sensor.*`, `light.*`, `switch.*`, etc.), group
    memberships (`entity_id`, `group_entities`, `linked_groups`), `device_id`
    groupings, `device_class`, `unit_of_measurement`, `supported_color_modes`,
    `brightness`, timestamps, and all numeric/state history values so topology
    detection and NNLS fitting replay identically.
    """
    eid_map: dict[str, str] = {}
    domain_counters: dict[str, int] = {}
    dev_map: dict[str, str] = {}
    area_alias: dict[str, str] = {}
    virtual_alias: dict[str, str] = {}
    phase_label_alias: dict[str, str] = {}

    def _map_eid(raw: str) -> str:
        s = str(raw or "").strip()
        if not s or s.lower() in ("auto", "none"):
            return s
        if s.startswith("virtual:"):
            if s in ("virtual:sum_of_phases", "virtual:unmonitored"):
                return s
            if s not in virtual_alias:
                prefix = "virtual:unmonitored_" if s.startswith("virtual:unmonitored_") else "virtual:chan_"
                virtual_alias[s] = f"{prefix}{len(virtual_alias) + 1:02d}"
            return virtual_alias[s]
        if s not in eid_map:
            dom = s.split(".", 1)[0] if "." in s else "entity"
            domain_counters[dom] = domain_counters.get(dom, 0) + 1
            eid_map[s] = f"{dom}.ent_{domain_counters[dom]:03d}"
        return eid_map[s]

    def _map_phase_label(raw: str) -> str:
        s = str(raw or "").strip()
        if not s:
            return s
        if s not in phase_label_alias:
            phase_label_alias[s] = f"CH{len(phase_label_alias) + 1}"
        return phase_label_alias[s]

    def _friendly_alias(ref: str) -> str:
        mapped_ref = _map_eid(ref)
        dom = mapped_ref.split(".", 1)[0].replace("_", " ").title()
        num = mapped_ref.split("_")[-1]
        return f"{dom} {num}"

    def _map_dev(raw: str) -> str:
        s = str(raw or "").strip()
        if not s:
            return ""
        if s not in dev_map:
            dev_map[s] = f"dev_{len(dev_map) + 1:03d}"
        return dev_map[s]

    def _map_area(raw: str) -> str:
        s = str(raw or "").strip()
        if not s or s == "Unassigned":
            return "Unassigned"
        if s not in area_alias:
            area_alias[s] = f"Area {len(area_alias) + 1:02d}"
        return area_alias[s]

    # Seed aliases in deterministic sorted order
    all_eids: set[str] = set()
    for st in bundle.get("states") or []:
        if st.get("entity_id"):
            all_eids.add(str(st["entity_id"]))
        attrs = st.get("attributes") or {}
        for gk in ("entity_id", "group_entities"):
            members = attrs.get(gk)
            if isinstance(members, (list, tuple, set, frozenset)):
                all_eids.update(str(m) for m in members if isinstance(m, str))
    all_eids.update(str(k) for k in (bundle.get("history") or {}).keys())
    all_eids.update(str(k) for k in (bundle.get("area_map") or {}).keys())
    all_eids.update(str(k) for k in (bundle.get("device_map") or {}).keys())
    for grp in bundle.get("linked_groups") or []:
        all_eids.update(str(m) for m in grp)
    for eid in sorted(all_eids):
        _map_eid(eid)

    for did in sorted(set(str(v) for v in (bundle.get("device_map") or {}).values() if v)):
        _map_dev(did)
    for aname in sorted(set(str(v) for v in (bundle.get("area_map") or {}).values() if v)):
        _map_area(aname)

    anon_states: list[dict[str, Any]] = []
    for st in bundle.get("states") or []:
        new_eid = _map_eid(st.get("entity_id", ""))
        attrs = dict(st.get("attributes") or {})
        new_attrs: dict[str, Any] = {}
        for k, v in attrs.items():
            if k == "friendly_name":
                dom = new_eid.split(".", 1)[0].replace("_", " ").title()
                num = new_eid.split("_")[-1]
                new_attrs[k] = f"{dom} {num}"
            elif k in ("entity_id", "group_entities") and isinstance(v, (list, tuple, set, frozenset)):
                new_attrs[k] = [_map_eid(m) for m in v if isinstance(m, str)]
            elif k in _KEEP_STATE_ATTRS:
                new_attrs[k] = _json_safe_value(v)
        anon_states.append({
            "entity_id": new_eid,
            "state": _sanitize_state_value(st.get("state")),
            "last_changed": str(st.get("last_changed") or ""),
            "attributes": new_attrs,
        })

    anon_area_map = {_map_eid(k): _map_area(v) for k, v in (bundle.get("area_map") or {}).items()}
    anon_device_map = {_map_eid(k): _map_dev(v) for k, v in (bundle.get("device_map") or {}).items()}
    anon_entity_category_map = {
        _map_eid(k): str(v) for k, v in (bundle.get("entity_category_map") or {}).items()
    }
    anon_platform_map = {
        _map_eid(k): str(v) for k, v in (bundle.get("platform_map") or {}).items()
    }
    anon_linked = [[_map_eid(m) for m in g] for g in (bundle.get("linked_groups") or [])]
    anon_history: dict[str, list[dict[str, Any]]] = {}
    for k, rows in (bundle.get("history") or {}).items():
        sanitized_rows: list[dict[str, Any]] = []
        for r in rows or []:
            sr = copy.deepcopy(r)
            if isinstance(sr, dict) and "state" in sr:
                sr["state"] = _sanitize_state_value(sr.get("state"))
            sanitized_rows.append(sr)
        anon_history[_map_eid(k)] = sanitized_rows

    # Pre-index real `group:...` feature names -> deterministic anonymized aliases
    # so group names never leak real room/entity names anywhere inside `fitted_model`
    # or `fit_config["device_overrides"]`.
    group_name_map: dict[str, str] = {}
    fitted_raw = bundle.get("fitted_model")
    if isinstance(fitted_raw, dict):
        for feat in fitted_raw.get("features") or []:
            if not isinstance(feat, dict):
                continue
            fname = str(feat.get("name") or "")
            members = feat.get("members") or []
            if fname.startswith("group:") and isinstance(members, list) and members:
                anon_parts = [_map_eid(str(m)).split(".", 1)[-1] for m in members]
                group_name_map[fname] = "group:" + "+".join(anon_parts)

    def _map_group_name(raw_name: str, members: list[Any] | None = None) -> str:
        if raw_name in group_name_map:
            return group_name_map[raw_name]
        if isinstance(members, list) and members:
            anon = "group:" + "+".join(_map_eid(str(m)).split(".", 1)[-1] for m in members)
            group_name_map[raw_name] = anon
            return anon
        anon = f"group:grp_{len(group_name_map) + 1:03d}"
        group_name_map[raw_name] = anon
        return anon

    anon_cfg: dict[str, Any] | None = None
    if isinstance(bundle.get("fit_config"), dict):
        anon_cfg = copy.deepcopy(bundle["fit_config"])
        if anon_cfg.get("total_sensor"):
            anon_cfg["total_sensor"] = _map_eid(anon_cfg["total_sensor"])
        ph_raw = str(anon_cfg.get("phase_sensors") or "")
        if ph_raw and ph_raw.lower() not in ("auto", "none"):
            anon_cfg["phase_sensors"] = ",".join(_map_eid(x) for x in ph_raw.split(",") if x.strip())
        ms_raw = str(anon_cfg.get("metered_sensors") or "")
        if ms_raw and ms_raw.lower() not in ("auto", "none"):
            anon_cfg["metered_sensors"] = ",".join(_map_eid(x) for x in ms_raw.split(",") if x.strip())
        if isinstance(anon_cfg.get("circuit_sensors"), dict):
            anon_cfg["circuit_sensors"] = {
                _map_eid(c): [_map_eid(p) for p in (ps or [])]
                for c, ps in anon_cfg["circuit_sensors"].items()
            }
        if isinstance(anon_cfg.get("device_overrides"), dict):
            anon_ov: dict[str, Any] = {}
            for k, v in anon_cfg["device_overrides"].items():
                sk = str(k)
                if sk.startswith("group:"):
                    anon_ov[_map_group_name(sk)] = v
                elif " + " in sk:
                    anon_ov[" + ".join(_map_eid(p.strip()) for p in sk.split(" + "))] = v
                elif "." in sk:
                    anon_ov[_map_eid(sk)] = v
            anon_cfg["device_overrides"] = anon_ov
        if anon_cfg.get("areas"):
            anon_cfg["areas"] = ",".join(_map_area(a.strip()) for a in str(anon_cfg["areas"]).split(",") if a.strip())
        anon_cfg["ai_task_entity"] = ""

    anon_ha_cfg = {
        k: copy.deepcopy(v)
        for k, v in (bundle.get("ha_config") or {}).items()
        if k in _KEEP_HA_CONFIG_KEYS
    }

    def _redact_text(text: str) -> str:
        out = text
        for real_grp in sorted(group_name_map.keys(), key=len, reverse=True):
            if real_grp:
                out = out.replace(real_grp, group_name_map[real_grp])
        out = _ENTITY_ID_RE.sub(lambda m: _map_eid(m.group(0)), out)
        out = _IPV4_RE.sub("<ip>", out)
        for real_area in sorted(area_alias.keys(), key=len, reverse=True):
            if real_area and real_area != "Unassigned":
                out = out.replace(real_area, area_alias[real_area])
        return out

    def _anonymize_model_obj(obj: Any, parent_key: str = "") -> Any:
        if isinstance(obj, dict):
            if parent_key in ("circuit_areas", "member_areas"):
                return {_map_eid(str(k)): _map_area(str(v)) for k, v in obj.items()}
            res: dict[str, Any] = {}
            for k, v in obj.items():
                sk = str(k)
                # Never export private/cached keys (e.g. _last_audit AI advice text)
                if sk.startswith("_"):
                    continue
                if sk.startswith("group:"):
                    new_k = _map_group_name(sk)
                elif sk in eid_map or sk.startswith("virtual:") or _ENTITY_ID_RE.fullmatch(sk):
                    new_k = _map_eid(sk)
                else:
                    new_k = sk
                if sk == "area" and isinstance(v, str):
                    res[new_k] = _map_area(v)
                elif sk == "friendly_name" and isinstance(v, str):
                    eid_ref = obj.get("entity_id") or obj.get("key") or obj.get("name") or ""
                    res[new_k] = _friendly_alias(eid_ref) if (isinstance(eid_ref, str) and eid_ref) else "Entity"
                elif sk in ("description", "reason", "note", "error") and isinstance(v, str):
                    res[new_k] = _redact_text(v)
                elif sk == "name" and isinstance(v, str):
                    eid_ref = obj.get("entity_id") or obj.get("key") or ""
                    if v.startswith("group:"):
                        res[new_k] = _map_group_name(v, obj.get("members") if isinstance(obj.get("members"), list) else None)
                    elif isinstance(eid_ref, str) and eid_ref.startswith("group:"):
                        res[new_k] = _map_group_name(eid_ref, obj.get("members") if isinstance(obj.get("members"), list) else None)
                    elif isinstance(eid_ref, str) and eid_ref and ("." in eid_ref or eid_ref in eid_map):
                        res[new_k] = _friendly_alias(eid_ref)
                    elif " + " in v:
                        res[new_k] = " + ".join(_map_eid(p.strip()) for p in v.split(" + "))
                    elif v in eid_map or _ENTITY_ID_RE.fullmatch(v):
                        res[new_k] = _map_eid(v)
                    else:
                        res[new_k] = _redact_text(v)
                else:
                    res[new_k] = _anonymize_model_obj(v, parent_key=sk)
            return res
        if isinstance(obj, list):
            return [_anonymize_model_obj(item, parent_key=parent_key) for item in obj]
        if isinstance(obj, str):
            if parent_key == "warnings":
                return _redact_text(obj)
            if parent_key == "dominant_phases":
                return _map_phase_label(obj)
            if obj.startswith("group:"):
                return _map_group_name(obj)
            if obj in eid_map or obj.startswith("virtual:") or _ENTITY_ID_RE.fullmatch(obj):
                return _map_eid(obj)
            if obj in area_alias:
                return area_alias[obj]
            return obj
        return copy.deepcopy(obj)

    out_bundle: dict[str, Any] = {
        "schema_version": REPLAY_SCHEMA_VERSION,
        "anonymized": True,
        "recorded_at": bundle.get("recorded_at"),
        "now": bundle.get("now"),
        "history_window": bundle.get("history_window"),
        "fit_config": anon_cfg,
        "ha_config": anon_ha_cfg,
        "states": anon_states,
        "area_map": anon_area_map,
        "device_map": anon_device_map,
        "entity_category_map": anon_entity_category_map,
        "platform_map": anon_platform_map,
        "linked_groups": anon_linked,
        "history": anon_history,
    }
    if isinstance(bundle.get("fitted_model"), dict):
        out_bundle["fitted_model"] = _anonymize_model_obj(bundle["fitted_model"])
    if bundle.get("fit_error"):
        out_bundle["fit_error"] = _redact_text(str(bundle["fit_error"]))
    return out_bundle


def serialize_replay_bundle_gzip(bundle: dict[str, Any]) -> bytes:
    """Serialize a replay bundle dict to compact gzipped UTF-8 JSON bytes."""
    raw = json.dumps(
        bundle,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_json_default,
    ).encode("utf-8")
    return gzip.compress(raw, compresslevel=6)


def save_replay_bundle(bundle: dict[str, Any], path: str | Path) -> Path:
    """Write a replay bundle to `.json` or `.json.gz`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if str(p).lower().endswith(".gz"):
        p.write_bytes(serialize_replay_bundle_gzip(bundle))
    else:
        p.write_text(
            json.dumps(bundle, indent=2, default=_json_default),
            encoding="utf-8",
        )
    return p


def load_replay_bundle(path: str | Path) -> dict[str, Any]:
    """Load a replay bundle from `.json` or `.json.gz`."""
    p = Path(path)
    raw_bytes = p.read_bytes()
    if raw_bytes[:2] == b"\x1f\x8b" or str(p).lower().endswith(".gz"):
        text = gzip.decompress(raw_bytes).decode("utf-8")
    else:
        text = raw_bytes.decode("utf-8")
    return json.loads(text)


class ReplayHAInterface(HAInterface):
    """Offline `HAInterface` backed by a serialized replay bundle for deterministic tests."""

    def __init__(self, bundle: dict[str, Any]) -> None:
        self.bundle = bundle
        self._states = list(bundle.get("states") or [])
        self._area_map = dict(bundle.get("area_map") or {})
        self._device_map = dict(bundle.get("device_map") or {})
        self._entity_category_map = dict(bundle.get("entity_category_map") or {})
        self._platform_map = dict(bundle.get("platform_map") or {})
        self._linked_groups = [list(g) for g in (bundle.get("linked_groups") or [])]
        self._history = dict(bundle.get("history") or {})
        self._ha_config = dict(bundle.get("ha_config") or {})

    @classmethod
    def from_file(cls, path: str | Path) -> "ReplayHAInterface":
        return cls(load_replay_bundle(path))

    def get_fit_config(self) -> FitConfig:
        raw = self.bundle.get("fit_config")
        if isinstance(raw, dict):
            valid_fields = {f for f in FitConfig.__dataclass_fields__}
            return FitConfig(**{k: v for k, v in raw.items() if k in valid_fields})
        return FitConfig()

    def get_now(self) -> dt.datetime | None:
        raw = self.bundle.get("now")
        if not raw:
            return None
        try:
            return dt.datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        except ValueError:
            return None

    def get_states(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._states)

    def get_area_map(self) -> dict[str, str]:
        return dict(self._area_map)

    def get_device_map(self) -> dict[str, str]:
        return dict(self._device_map)

    def get_entity_category_map(self) -> dict[str, str]:
        return dict(self._entity_category_map)

    def get_platform_map(self) -> dict[str, str]:
        return dict(self._platform_map)

    def get_config(self) -> dict[str, Any]:
        return dict(self._ha_config)

    def get_linked_automation_groups(self, states: list[dict[str, Any]]) -> list[list[str]]:
        return [list(g) for g in self._linked_groups]

    def get_history(
        self,
        entity_ids: list[str],
        start: dt.datetime,
        end: dt.datetime,
        progress_cb: Callable[[int, int, bool], None] | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        start_utc = start if start.tzinfo is not None else start.replace(tzinfo=dt.timezone.utc)
        end_utc = end if end.tzinfo is not None else end.replace(tzinfo=dt.timezone.utc)
        start_ts = start_utc.timestamp()
        end_ts = end_utc.timestamp()
        out: dict[str, list[dict[str, Any]]] = {}
        for eid in entity_ids:
            rows = self._history.get(eid, [])
            if not rows:
                out[eid] = []
                continue
            last_before: tuple[float, dict[str, Any]] | None = None
            in_window: list[dict[str, Any]] = []
            has_exact_start = False
            for r in rows:
                ts_str = r.get("last_updated") or r.get("last_changed")
                t_val = _parse_ts(ts_str) if ts_str else None
                if t_val is None:
                    in_window.append(copy.deepcopy(r))
                elif t_val < start_ts:
                    if last_before is None or t_val >= last_before[0]:
                        last_before = (t_val, r)
                elif t_val <= end_ts:
                    if t_val == start_ts:
                        has_exact_start = True
                    in_window.append(copy.deepcopy(r))
            if last_before is not None and not has_exact_start:
                in_window.insert(0, copy.deepcopy(last_before[1]))
            out[eid] = in_window
        return out
