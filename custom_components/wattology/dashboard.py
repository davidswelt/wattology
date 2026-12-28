"""Auto-generated Lovelace dashboard builder and registrar for Wattology.

Builds a self-contained Home Assistant dashboard (`url_path: wattology-power`,
sidebar title `Wattology`) with two views:
- **Overview**: Whole House tiles + 1-day Power Profile + expandable AC Phases /
  Circuits, Rooms table, Top Consumers leaderboard, Long-Term Analysis SVG, and
  AI Energy Audit.
- **Settings**: Custom `wattology-settings-card` for multi-device wattage
  overrides, Re-learn Loads, and manual meter topology / tariff configuration.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from .const import (
    DASHBOARD_ICON,
    DASHBOARD_SCHEMA_VERSION,
    DASHBOARD_TITLE,
    DASHBOARD_URL_PATH,
    DOMAIN,
    INTEGRATION_VERSION,
    SETTINGS_CARD_URL,
)
from .core.model import slugify_area
from .ha_native import find_companion_energy_sensor, state_obj_to_dict
from .sensor import channel_residual_unique_id, short_channel_label

_LOGGER = logging.getLogger(__name__)


def _resolve_wattology_entities(hass: Any, entry_id: str) -> dict[str, str]:
    """Look up the actual registered entity_ids for this Wattology config entry."""
    roles = {
        "estimated_total": ("sensor", f"{entry_id}_estimated_total_power"),
        "baseline_power": ("sensor", f"{entry_id}_house_baseline_power"),
        "baseline_energy": ("sensor", f"{entry_id}_house_baseline_energy"),
        "unaccounted": ("sensor", f"{entry_id}_unaccounted_power"),
        "status": ("sensor", f"{entry_id}_status"),
        "long_term_image": ("image", f"{entry_id}_long_term_energy_chart"),
        "reset_energy": ("button", f"{entry_id}_reset_energy_totals"),
        "refit_model": ("button", f"{entry_id}_refit_model"),
        "run_audit": ("button", f"{entry_id}_run_energy_audit"),
        "show_phases": ("switch", f"{entry_id}_show_ac_phases"),
        "show_phase_residuals": ("switch", f"{entry_id}_show_phase_residuals"),
    }
    defaults = {
        "estimated_total": "sensor.wattology_estimated_total_power",
        "baseline_power": "sensor.wattology_house_baseline_power",
        "baseline_energy": "sensor.wattology_house_baseline_energy",
        "unaccounted": "sensor.wattology_unaccounted_power",
        "status": "sensor.wattology_status",
        "long_term_image": "image.wattology_long_term_energy",
        "reset_energy": "button.wattology_reset_cumulative_energy",
        "refit_model": "button.wattology_learn_power_loads",
        "run_audit": "button.wattology_run_ai_audit",
        "show_phases": "switch.wattology_show_ac_phases",
        "show_phase_residuals": "switch.wattology_show_phase_residuals",
    }
    resolved = dict(defaults)
    try:
        from homeassistant.helpers import entity_registry as er

        ent_reg = er.async_get(hass)
        for key, (platform, uid) in roles.items():
            eid = ent_reg.async_get_entity_id(platform, DOMAIN, uid)
            if eid:
                resolved[key] = eid
    except Exception:
        pass
    return resolved


def _short_phase_label(entity_id: str, index: int, is_per_circuit: bool) -> str:
    return short_channel_label(entity_id, index, is_per_circuit)


def _resolve_channel_residual_entities(
    hass: Any,
    entry_id: str,
    model: dict[str, Any] | None,
) -> dict[str, str]:
    """Map each real phase/circuit sensor entity_id to its Wattology residual sensor entity_id."""
    if not model:
        return {}
    topo = model.get("meter_topology") or {}
    is_per_circuit = str(topo.get("topology") or "") in ("per-circuit", "hybrid")
    channels = [
        str(p) for p in (model.get("phase_sensors") or []) if p and not str(p).startswith("virtual:")
    ]
    ent_reg = None
    try:
        from homeassistant.helpers import entity_registry as er

        ent_reg = er.async_get(hass)
    except Exception:
        ent_reg = None
    resolved: dict[str, str] = {}
    for idx, ps in enumerate(channels):
        lbl = _short_phase_label(ps, idx, is_per_circuit)
        fallback = f"sensor.{slugify_area(f'{lbl} Residual Power')}"
        eid = None
        if ent_reg is not None and hasattr(ent_reg, "async_get_entity_id"):
            try:
                eid = ent_reg.async_get_entity_id("sensor", DOMAIN, channel_residual_unique_id(entry_id, ps))
            except Exception:
                eid = None
        resolved[ps] = str(eid or fallback)
    return resolved


def build_wattology_dashboard_config(
    *,
    entities: dict[str, str],
    model: dict[str, Any] | None = None,
    metered_energy_map: dict[str, str] | None = None,
    channel_residual_entities: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build the full Lovelace Sections dashboard config dict for Wattology."""
    model = model or {}
    topo = model.get("meter_topology") or {}
    topo_kind = str(topo.get("topology") or "")
    is_per_circuit = topo_kind in ("per-circuit", "hybrid")

    total_sensor = str(model.get("total_sensor") or "")
    if total_sensor.startswith("virtual:"):
        total_sensor = ""
    phase_sensors = [
        str(p) for p in (model.get("phase_sensors") or []) if p and not str(p).startswith("virtual:")
    ]

    est_total = entities["estimated_total"]
    base_power = entities["baseline_power"]
    base_energy = entities["baseline_energy"]
    unaccounted = entities["unaccounted"]
    status_id = entities["status"]
    lt_image = entities["long_term_image"]
    reset_btn = entities["reset_energy"]
    refit_btn = entities["refit_model"]
    audit_btn = entities["run_audit"]
    show_phases = entities["show_phases"]
    show_residuals = entities.get("show_phase_residuals", "switch.wattology_show_phase_residuals")
    resid_map = channel_residual_entities or {}

    sections: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Whole House
    # ------------------------------------------------------------------
    wh_heading: dict[str, Any] = {
        "type": "heading",
        "heading": "Whole House",
        "heading_style": "title",
    }
    if len(phase_sensors) >= 2:
        wh_heading["badges"] = [
            {
                "type": "button",
                "text": "Circuits" if is_per_circuit else "AC Phases",
                "icon": "mdi:sine-wave",
                "tap_action": {
                    "action": "perform-action",
                    "perform_action": "switch.toggle",
                    "target": {"entity_id": show_phases},
                },
            }
        ]

    wh_cards: list[dict[str, Any]] = [wh_heading]
    if total_sensor:
        wh_cards.append({
            "type": "tile",
            "entity": total_sensor,
            "name": "Actual Total",
            "icon": "mdi:meter-electric",
            "grid_options": {"columns": 6},
        })
    wh_cards.extend([
        {
            "type": "tile",
            "entity": est_total,
            "name": "Estimated Total",
            "icon": "mdi:sigma",
            "grid_options": {"columns": 6},
        },
        {
            "type": "tile",
            "entity": base_power,
            "name": "Baseline",
            "icon": "mdi:home-lightning-bolt",
            "grid_options": {"columns": 6},
        },
        {
            "type": "tile",
            "entity": unaccounted,
            "name": "Unaccounted",
            "icon": "mdi:delta",
            "grid_options": {"columns": 6},
        },
    ])
    wh_cards.append({
        "type": "energy-date-selection",
        "collection_key": "energy_wattology",
        "disable_compare": True,
        "grid_options": {"columns": "full"},
    })
    graph_entities: list[dict[str, str]] = []
    if total_sensor:
        graph_entities.append({"entity": total_sensor, "name": "Actual Total"})
    graph_entities.append({"entity": est_total, "name": "Estimated Total"})
    wh_cards.append({
        "type": "statistics-graph",
        "title": "1-day Power Profile",
        "chart_type": "bar",
        "period": "5minute",
        "stat_types": ["mean"],
        "energy_date_selection": True,
        "collection_key": "energy_wattology",
        "entities": graph_entities,
        "grid_options": {"columns": "full", "rows": 5},
    })
    sections.append({"type": "grid", "cards": wh_cards})

    # ------------------------------------------------------------------
    # 2. Expandable AC Phases / Circuits (conditional visibility)
    # ------------------------------------------------------------------
    if len(phase_sensors) >= 2:
        phase_title = "Circuits" if is_per_circuit else "AC Phases"
        col_w = 4 if len(phase_sensors) == 3 else 6
        vis_measured = [{"condition": "state", "entity": show_residuals, "state_not": "on"}]
        vis_residuals = [{"condition": "state", "entity": show_residuals, "state": "on"}]
        phase_cards: list[dict[str, Any]] = [
            {
                "type": "heading",
                "heading": phase_title,
                "heading_style": "title",
                "badges": [
                    {
                        "type": "button",
                        "text": "Residuals",
                        "icon": "mdi:delta",
                        "visibility": vis_measured,
                        "tap_action": {
                            "action": "perform-action",
                            "perform_action": "switch.turn_on",
                            "target": {"entity_id": show_residuals},
                        },
                    },
                    {
                        "type": "button",
                        "text": "Measured",
                        "icon": "mdi:sine-wave",
                        "visibility": vis_residuals,
                        "tap_action": {
                            "action": "perform-action",
                            "perform_action": "switch.turn_off",
                            "target": {"entity_id": show_residuals},
                        },
                    },
                    {
                        "type": "button",
                        "text": "Hide",
                        "icon": "mdi:chevron-up",
                        "tap_action": {
                            "action": "perform-action",
                            "perform_action": "switch.turn_off",
                            "target": {"entity_id": show_phases},
                        },
                    },
                ],
            }
        ]
        phase_graph: list[dict[str, str]] = []
        resid_graph: list[dict[str, str]] = []
        resid_tiles: list[dict[str, Any]] = []
        for idx, ps in enumerate(phase_sensors):
            lbl = _short_phase_label(ps, idx, is_per_circuit)
            phase_cards.append({
                "type": "tile",
                "entity": ps,
                "name": lbl,
                "icon": "mdi:sine-wave",
                "visibility": vis_measured,
                "grid_options": {"columns": col_w},
            })
            phase_graph.append({"entity": ps, "name": lbl})
            res_eid = resid_map.get(ps) or f"sensor.{slugify_area(f'{lbl} Residual Power')}"
            resid_tiles.append({
                "type": "tile",
                "entity": res_eid,
                "name": f"{lbl} Residual",
                "icon": "mdi:delta",
                "visibility": vis_residuals,
                "grid_options": {"columns": col_w},
            })
            resid_graph.append({"entity": res_eid, "name": f"{lbl} Residual"})
        phase_cards.extend(resid_tiles)
        phase_cards.append({
            "type": "statistics-graph",
            "chart_type": "line",
            "period": "5minute",
            "stat_types": ["mean"],
            "energy_date_selection": True,
            "collection_key": "energy_wattology",
            "entities": phase_graph,
            "visibility": vis_measured,
            "grid_options": {"columns": "full", "rows": 5},
        })
        phase_cards.append({
            "type": "statistics-graph",
            "chart_type": "line",
            "period": "5minute",
            "stat_types": ["mean"],
            "energy_date_selection": True,
            "collection_key": "energy_wattology",
            "entities": resid_graph,
            "visibility": vis_residuals,
            "grid_options": {"columns": "full", "rows": 5},
        })
        sections.append({
            "type": "grid",
            "visibility": [{"condition": "state", "entity": show_phases, "state": "on"}],
            "cards": phase_cards,
        })

    # ------------------------------------------------------------------
    # 3. Rooms (custom table card matching Top Consumers styling)
    # ------------------------------------------------------------------
    sections.append({
        "type": "grid",
        "cards": [
            {
                "type": "heading",
                "heading": "Rooms",
                "heading_style": "title",
                "badges": [
                    {
                        "type": "button",
                        "text": "Learn Loads",
                        "icon": "mdi:auto-fix",
                        "tap_action": {
                            "action": "perform-action",
                            "perform_action": "button.press",
                            "target": {"entity_id": refit_btn},
                        },
                    },
                    {
                        "type": "button",
                        "text": "Reset All",
                        "icon": "mdi:restart",
                        "tap_action": {
                            "action": "perform-action",
                            "perform_action": "button.press",
                            "target": {"entity_id": reset_btn},
                            "confirmation": {
                                "text": "Reset all cumulative room and baseline energy totals to 0 kWh?"
                            },
                        },
                    },
                ],
            },
            {
                "type": "custom:wattology-rooms-card",
                "baseline_power": base_power,
                "baseline_energy": base_energy,
                "estimated_total": est_total,
                "status_entity": status_id,
                "grid_options": {"columns": "full"},
            },
        ],
    })

    # ------------------------------------------------------------------
    # 4. Top Consumers (live metered + estimated active loads, ranked by W)
    # ------------------------------------------------------------------
    sections.append({
        "type": "grid",
        "cards": [
            {
                "type": "heading",
                "heading": "Top Consumers",
                "heading_style": "title",
            },
            {
                "type": "custom:wattology-top-consumers-card",
                "entity": est_total,
                "grid_options": {"columns": "full"},
            },
        ],
    })

    # ------------------------------------------------------------------
    # 5. Long-Term Energy & Outside Temperature Analysis
    # ------------------------------------------------------------------
    lt_summary_md = (
        f"{{% set img = states['{lt_image}'] -%}}\n"
        "{% if img is not none and img.attributes.get('total_kwh') is not none -%}\n"
        "{% set pk = img.attributes.get('peak_month') -%}\n"
        "{% set lo = img.attributes.get('low_month') -%}\n"
        "**Total:** {{ '{:,.0f}'.format(img.attributes.get('total_kwh') | float(0)) }} kWh"
        "{% if pk %} · **Peak:** {{ pk.label if pk is mapping else pk }}{% if pk is mapping and pk.kwh is defined %} ({{ '{:,.0f}'.format(pk.kwh | float(0)) }} kWh){% endif %}{% endif %}"
        "{% if lo %} · **Low:** {{ lo.label if lo is mapping else lo }}{% if lo is mapping and lo.kwh is defined %} ({{ '{:,.0f}'.format(lo.kwh | float(0)) }} kWh){% endif %}{% endif %}\n"
        "{% else -%}\n"
        "_Waiting for long-term statistics from Home Assistant recorder..._\n"
        "{% endif -%}"
    )
    sections.append({
        "type": "grid",
        "cards": [
            {
                "type": "heading",
                "heading": "Long-Term Analysis",
                "heading_style": "title",
            },
            {
                "type": "picture-entity",
                "entity": lt_image,
                "show_name": False,
                "show_state": False,
                "camera_view": "auto",
                "grid_options": {"columns": "full"},
            },
            {
                "type": "markdown",
                "content": lt_summary_md,
                "grid_options": {"columns": "full"},
            },
        ],
    })

    # ------------------------------------------------------------------
    # 6. AI Energy Audit (sibling section so recommendations sit beside chart)
    # ------------------------------------------------------------------
    audit_md = (
        f"{{% set st = states['{status_id}'] -%}}\n"
        "{% if st is not none -%}\n"
        "{% if st.attributes.get('audit_running') -%}\n"
        "_⏳ Running AI energy audit..._\n"
        "{% else -%}\n"
        "{% set ai_rep = st.attributes.get('audit_ai_report') -%}\n"
        "{% set findings = st.attributes.get('audit_top_findings') or [] -%}\n"
        "{% set sym = st.attributes.get('audit_currency_symbol') or '$' -%}\n"
        "{% set aud_upd = st.attributes.get('audit_updated_at') -%}\n"
        "{% set aud_str = as_timestamp(aud_upd) | timestamp_custom('%b %-d, %-I:%M %p') if aud_upd else '' -%}\n"
        "{% if ai_rep -%}\n"
        "{{ ai_rep }}\n"
        "{% if aud_str %}\n_AI Audit · {{ aud_str }}_{% endif %}\n"
        "{% elif findings -%}\n"
        "**Energy Audit** ({{ st.attributes.get('audit_findings_count', findings | length) }} findings{% if aud_str %} · {{ aud_str }}{% endif %}):\n"
        "{% for f in findings -%}\n"
        "- {{ f.summary }}"
        "{% if f.potential_savings_year %} (**~{{ sym }}{{ f.potential_savings_year | round(0) | int }}/yr**{% if f.potential_kwh_year %}, {{ f.potential_kwh_year | round(0) | int }}\u00a0kWh/yr{% endif %}){% elif f.potential_kwh_year %} (~{{ f.potential_kwh_year | round(0) | int }}\u00a0kWh/yr){% endif %}\n"
        "{% endfor -%}\n"
        "{% elif aud_upd -%}\n"
        "**AI Energy Audit** ({{ aud_str }}): No notable waste detected.\n"
        "{% elif st.attributes.get('ai_task_available') -%}\n"
        "_Press **Run AI Audit** above to analyze recent consumption for potential savings._\n"
        "{% else -%}\n"
        "_Configure an AI Task integration (e.g. Google AI or OpenAI) in Home Assistant to enable **Run AI Audit**._\n"
        "{% endif -%}\n"
        "{% endif -%}\n"
        "{% endif -%}"
    )
    sections.append({
        "type": "grid",
        "column_span": 2,
        "cards": [
            {
                "type": "heading",
                "heading": "AI Energy Audit",
                "heading_style": "title",
                "badges": [
                    {
                        "type": "button",
                        "text": "Run AI Audit",
                        "icon": "mdi:creation",
                        "visibility": [
                            {
                                "condition": "state",
                                "entity": audit_btn,
                                "state_not": "unavailable",
                            }
                        ],
                        "tap_action": {
                            "action": "perform-action",
                            "perform_action": "button.press",
                            "target": {"entity_id": audit_btn},
                        },
                    },
                ],
            },
            {
                "type": "markdown",
                "content": audit_md,
                "grid_options": {"columns": "full"},
            },
        ],
    })

    return {
        "views": [
            {
                "title": "Overview",
                "path": "overview",
                "icon": "mdi:flash",
                "type": "sections",
                "max_columns": 3,
                "sections": sections,
            },
            {
                "title": "Settings",
                "path": "settings",
                "icon": "mdi:cog",
                "type": "panel",
                "cards": [
                    {
                        "type": "custom:wattology-settings-card",
                    }
                ],
            },
        ]
    }


def _remove_tracked_extra_js_urls(hass: Any) -> None:
    """Remove any previously registered Wattology extra_js_url entries."""
    prev_urls = hass.data.pop(f"{DOMAIN}_extra_js_urls", None)
    if not prev_urls:
        return
    try:
        from homeassistant.components.frontend import remove_extra_js_url

        for url in list(prev_urls):
            try:
                remove_extra_js_url(hass, url)
            except Exception:
                pass
    except Exception:
        pass


async def _async_register_storage_resource(hass: Any, versioned_url: str) -> bool:
    """Create or update a single Lovelace storage resource for `wattology-settings-card.js`."""
    lovelace_data = hass.data.get("lovelace")
    if lovelace_data is None:
        return False
    resources = (
        lovelace_data.get("resources")
        if isinstance(lovelace_data, dict)
        else getattr(lovelace_data, "resources", None)
    )
    if (
        resources is None
        or not hasattr(resources, "async_items")
        or not hasattr(resources, "async_create_item")
    ):
        return False
    if hasattr(resources, "loaded") and not resources.loaded and hasattr(resources, "async_load"):
        await resources.async_load()
    matches = [
        r
        for r in list(resources.async_items())
        if str(r.get("url") or "").startswith(SETTINGS_CARD_URL)
    ]
    if not matches:
        await resources.async_create_item({"res_type": "module", "url": versioned_url})
    else:
        primary = matches[0]
        if primary.get("url") != versioned_url and hasattr(resources, "async_update_item"):
            await resources.async_update_item(
                primary["id"], {"res_type": "module", "url": versioned_url}
            )
        # Prune any duplicate storage resource entries
        if hasattr(resources, "async_delete_item"):
            for dup in matches[1:]:
                await resources.async_delete_item(dup["id"])
    return True


def _stat_frontend_js(js_path: Path) -> tuple[bool, int]:
    """Check existence and mtime of the frontend JS file (run on executor thread)."""
    try:
        st = js_path.stat()
        return True, int(st.st_mtime)
    except OSError:
        return False, 0


async def async_register_settings_card_frontend(hass: Any) -> bool:
    """Serve `wattology-settings-card.js` statically and register it as a Lovelace module resource."""
    js_path = Path(__file__).parent / "frontend" / "wattology-settings-card.js"
    if hasattr(hass, "async_add_executor_job"):
        exists, js_mtime = await hass.async_add_executor_job(_stat_frontend_js, js_path)
    else:
        exists, js_mtime = _stat_frontend_js(js_path)
    if not exists:
        return False
    versioned_url = f"{SETTINGS_CARD_URL}?v={DASHBOARD_SCHEMA_VERSION}-{INTEGRATION_VERSION}-{js_mtime}"
    try:
        if not hass.data.get(f"{DOMAIN}_static_registered"):
            http = getattr(hass, "http", None)
            if http is not None:
                if hasattr(http, "async_register_static_paths"):
                    from homeassistant.components.http import StaticPathConfig

                    await http.async_register_static_paths(
                        [StaticPathConfig(SETTINGS_CARD_URL, str(js_path), cache_headers=False)]
                    )
                elif hasattr(http, "register_static_path"):
                    http.register_static_path(SETTINGS_CARD_URL, str(js_path), cache_headers=False)
            hass.data[f"{DOMAIN}_static_registered"] = True

        # Register as an official Lovelace storage resource (awaited by Lovelace before
        # rendering custom cards, eliminating race-condition "Custom element doesn't exist").
        registered_storage = False
        try:
            registered_storage = await _async_register_storage_resource(hass, versioned_url)
        except Exception as exc:
            _LOGGER.debug("Lovelace storage resource registration failed, falling back to extra JS: %s", exc)

        if registered_storage:
            # Remove any stale extra_js_url entries so Lovelace deterministically awaits storage
            _remove_tracked_extra_js_urls(hass)
        else:
            # Fallback for YAML-mode Lovelace or when Lovelace hasn't initialized yet
            _remove_tracked_extra_js_urls(hass)
            try:
                from homeassistant.components.frontend import add_extra_js_url

                add_extra_js_url(hass, versioned_url)
                hass.data.setdefault(f"{DOMAIN}_extra_js_urls", []).append(versioned_url)
            except Exception as exc:
                _LOGGER.debug("add_extra_js_url unavailable: %s", exc)

            # If Lovelace was not ready yet during boot, retry storage registration once HA starts
            if hass.data.get("lovelace") is None and hasattr(hass, "bus") and hasattr(hass.bus, "async_listen_once"):
                try:
                    from homeassistant.const import EVENT_HOMEASSISTANT_STARTED
                    from homeassistant.core import callback

                    @callback
                    def _retry_on_started(_event: object) -> None:
                        async def _do_retry() -> None:
                            try:
                                if await _async_register_storage_resource(hass, versioned_url):
                                    _remove_tracked_extra_js_urls(hass)
                            except Exception as retry_exc:
                                _LOGGER.debug("Deferred Lovelace storage registration skipped: %s", retry_exc)

                        hass.async_create_task(_do_retry())

                    hass.bus.async_listen_once(EVENT_HOMEASSISTANT_STARTED, _retry_on_started)
                except Exception:
                    pass

        _LOGGER.info("Registered Wattology Settings card resource at %s", versioned_url)
        return True
    except Exception as exc:
        _LOGGER.warning("Could not register Wattology Settings frontend JS: %s", exc)
        return False


def _discover_metered_energy_map(hass: Any, model: dict[str, Any] | None) -> dict[str, str]:
    """Pair each metered consumer power sensor with its companion energy sensor (if any)."""
    if not model:
        return {}
    states = [state_obj_to_dict(s) for s in hass.states.async_all()]
    device_map: dict[str, str] = {}
    try:
        from homeassistant.helpers import entity_registry as er

        ent_reg = er.async_get(hass)
        for ent in ent_reg.entities.values():
            if ent.device_id:
                device_map[ent.entity_id] = str(ent.device_id)
    except Exception:
        pass
    out: dict[str, str] = {}
    for mc in model.get("metered_consumers") or []:
        eid = str(mc.get("entity_id") or "")
        if not eid:
            continue
        comp = find_companion_energy_sensor(states, eid, device_map)
        if comp:
            out[eid] = comp
    return out


async def async_ensure_wattology_dashboard(
    hass: Any,
    coordinator: Any,
    entry_id: str,
    *,
    force_update: bool = False,
) -> bool:
    """Create (or optionally refresh) the storage-mode `Wattology` sidebar dashboard.

    Safe across Home Assistant 2024.6–2026.12+; returns False without raising if
    Lovelace is unavailable (e.g., headless tests or YAML-only Lovelace).
    """
    lovelace_data = hass.data.get("lovelace")
    if lovelace_data is None:
        return False

    dashboards = (
        lovelace_data.get("dashboards")
        if isinstance(lovelace_data, dict)
        else getattr(lovelace_data, "dashboards", None)
    )
    if dashboards is None:
        return False

    entities = _resolve_wattology_entities(hass, entry_id)
    channel_residuals = _resolve_channel_residual_entities(hass, entry_id, coordinator.model)
    config = build_wattology_dashboard_config(
        entities=entities,
        model=coordinator.model,
        channel_residual_entities=channel_residuals,
    )

    try:
        existing = dashboards.get(DASHBOARD_URL_PATH)
        if existing is not None:
            if not force_update:
                return True
            await existing.async_save(config)
            _LOGGER.info("Refreshed Wattology Lovelace dashboard (%s)", DASHBOARD_URL_PATH)
            return True

        from homeassistant.components import frontend
        from homeassistant.components.lovelace.const import (
            CONF_ICON,
            CONF_REQUIRE_ADMIN,
            CONF_SHOW_IN_SIDEBAR,
            CONF_TITLE,
            CONF_URL_PATH,
            MODE_STORAGE,
        )
        from homeassistant.components.lovelace.dashboard import (
            DashboardsCollection,
            LovelaceStorage,
        )

        collection = DashboardsCollection(hass)
        await collection.async_load()

        item = None
        for existing_item in collection.async_items():
            if existing_item.get(CONF_URL_PATH) == DASHBOARD_URL_PATH:
                item = existing_item
                break
        if item is None:
            item = await collection.async_create_item({
                CONF_URL_PATH: DASHBOARD_URL_PATH,
                CONF_TITLE: DASHBOARD_TITLE,
                CONF_ICON: DASHBOARD_ICON,
                CONF_SHOW_IN_SIDEBAR: True,
                CONF_REQUIRE_ADMIN: False,
            })

        store = LovelaceStorage(hass, item)
        dashboards[DASHBOARD_URL_PATH] = store
        frontend.async_register_built_in_panel(
            hass,
            "lovelace",
            frontend_url_path=DASHBOARD_URL_PATH,
            require_admin=False,
            sidebar_title=DASHBOARD_TITLE,
            sidebar_icon=DASHBOARD_ICON,
            config={"mode": MODE_STORAGE},
            update=True,
        )
        await store.async_save(config)
        _LOGGER.info("Created Wattology Lovelace dashboard at /%s", DASHBOARD_URL_PATH)
        return True
    except Exception as exc:
        _LOGGER.warning("Could not auto-create Wattology Lovelace dashboard: %s", exc)
        return False
