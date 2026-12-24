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
    SETTINGS_CARD_URL,
)
from .ha_native import find_companion_energy_sensor, state_obj_to_dict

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
    low = entity_id.lower()
    if not is_per_circuit:
        for suffix, label in (
            ("_a", "Phase A"),
            ("_b", "Phase B"),
            ("_c", "Phase C"),
            ("_l1", "Phase L1"),
            ("_l2", "Phase L2"),
            ("_l3", "Phase L3"),
        ):
            if low.endswith(suffix):
                return label
        return f"Phase {index + 1}"
    stem = entity_id.split(".", 1)[-1]
    for suf in ("_power", "_watts", "_watt"):
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
            break
    return stem.replace("_", " ").title()


def build_wattology_dashboard_config(
    *,
    entities: dict[str, str],
    model: dict[str, Any] | None = None,
    metered_energy_map: dict[str, str] | None = None,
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
        phase_cards: list[dict[str, Any]] = [
            {
                "type": "heading",
                "heading": phase_title,
                "heading_style": "title",
                "badges": [
                    {
                        "type": "button",
                        "text": "Hide",
                        "icon": "mdi:chevron-up",
                        "tap_action": {
                            "action": "perform-action",
                            "perform_action": "switch.turn_off",
                            "target": {"entity_id": show_phases},
                        },
                    }
                ],
            }
        ]
        phase_graph: list[dict[str, str]] = []
        for idx, ps in enumerate(phase_sensors):
            lbl = _short_phase_label(ps, idx, is_per_circuit)
            phase_cards.append({
                "type": "tile",
                "entity": ps,
                "name": lbl,
                "icon": "mdi:sine-wave",
                "grid_options": {"columns": col_w},
            })
            phase_graph.append({"entity": ps, "name": lbl})
        phase_cards.append({
            "type": "statistics-graph",
            "chart_type": "line",
            "period": "5minute",
            "stat_types": ["mean"],
            "energy_date_selection": True,
            "collection_key": "energy_wattology",
            "entities": phase_graph,
            "grid_options": {"columns": "full", "rows": 5},
        })
        sections.append({
            "type": "grid",
            "visibility": [{"condition": "state", "entity": show_phases, "state": "on"}],
            "cards": phase_cards,
        })

    # ------------------------------------------------------------------
    # 3. Rooms (dynamic markdown table with live W, cumulative kWh, lights)
    # ------------------------------------------------------------------
    rooms_md = (
        "| Room | Now | Total |\n"
        "|:---|---:|---:|\n"
        "{% set all_areas = areas() -%}\n"
        "{% set ns = namespace(rows=[], sum_p=0.0, sum_e=0.0) -%}\n"
        "{% for s in states.sensor if s.attributes.get('wattology_role') == 'room_power' -%}\n"
        "  {% set p = s.state | float(0) -%}\n"
        "  {% set ns.sum_p = ns.sum_p + p -%}\n"
        "  {% set e_id = s.entity_id | replace('_estimated_power', '_estimated_energy') -%}\n"
        "  {% set e_state = states(e_id) -%}\n"
        "  {% if is_number(e_state) -%}\n"
        "    {% set ns.sum_e = ns.sum_e + (e_state | float(0)) -%}\n"
        "    {% set e_str = ('%.2f' | format(e_state | float(0))) ~ '\u00a0kWh\u00a0[↗](/history?entity_id=' ~ e_id ~ ')' -%}\n"
        "  {% else -%}\n"
        "    {% set e_str = '—' -%}\n"
        "  {% endif -%}\n"
        "  {% set p_str = (p | round(0) | int | string) ~ '\u00a0W\u00a0[↗](/history?entity_id=' ~ s.entity_id ~ ')' -%}\n"
        "  {% set base_label = s.attributes.get('area') or (s.name | replace(' Estimated Power', '')) -%}\n"
        "  {% set slug = s.attributes.get('area_slug', '') -%}\n"
        "  {% if slug in all_areas -%}\n"
        "    {% set on_count = expand(area_entities(slug)) | selectattr('domain', 'eq', 'light') | selectattr('state', 'eq', 'on') | list | count -%}\n"
        "    {% set on_tag = ' (' ~ on_count ~ ' on)' if on_count > 0 else '' -%}\n"
        "    {% set label = base_label ~ on_tag ~ ' [↗](/config/areas/area/' ~ slug ~ ')' -%}\n"
        "  {% else -%}\n"
        "    {% set label = base_label -%}\n"
        "  {% endif -%}\n"
        "  {% set ns.rows = ns.rows + [(p, label, p_str, e_str)] -%}\n"
        "{% endfor -%}\n"
        "{% for p, label, p_str, e_str in ns.rows | sort(attribute=0, reverse=true) -%}\n"
        "| {{ label }} | {{ p_str }} | {{ e_str }} |\n"
        "{% endfor -%}\n"
        f"{{% set b_p = states('{base_power}') | float(0) -%}}\n"
        f"{{% set b_e = states('{base_energy}') -%}}\n"
        "{% set ns.sum_p = ns.sum_p + b_p -%}\n"
        "{% if is_number(b_e) -%}\n"
        "  {% set ns.sum_e = ns.sum_e + (b_e | float(0)) -%}\n"
        f"  {{% set b_e_str = ('%.2f' | format(b_e | float(0))) ~ '\u00a0kWh\u00a0[↗](/history?entity_id={base_energy})' -%}}\n"
        "{% else -%}\n"
        "  {% set b_e_str = '—' -%}\n"
        "{% endif -%}\n"
        f"{{% set b_p_str = (b_p | round(0) | int | string) ~ '\u00a0W\u00a0[↗](/history?entity_id={base_power})' -%}}\n"
        "| Baseline | {{ b_p_str }} | {{ b_e_str }} |\n"
        f"| **Total** | **{{{{ ns.sum_p | round(0) | int }}}}\u00a0W**\u00a0[↗](/history?entity_id={est_total}) | **{{{{ '%.2f' | format(ns.sum_e) }}}}\u00a0kWh** |\n\n"
        f"{{% set st = states['{status_id}'] -%}}\n"
        "{% if st is not none -%}\n"
        "{% if st.state == 'learning' -%}\n"
        "_⏳ Learning power loads from history..._\n"
        "{% elif st.state == 'warming_up' -%}\n"
        "_⏳ Waiting for enough history to estimate loads..._\n"
        "{% else -%}\n"
        "{% set upd = st.attributes.get('updated_at') -%}\n"
        "{% set upd_str = as_timestamp(upd) | timestamp_custom('%b %-d, %-I:%M %p') if upd else '' -%}\n"
        "Model"
        "{% if upd_str %} updated {{ upd_str }}{% endif %}"
        "{% if st.attributes.get('topology') %} · {{ st.attributes.get('topology') }}{% endif %}"
        "{% if st.attributes.get('active_features') %} · {{ st.attributes.get('active_features') }} loads{% endif %}"
        "{% if st.attributes.get('test_r2') is not none %} · R²\u00a0{{ st.attributes.get('test_r2') | round(2) }}{% endif %}"
        "{% if st.attributes.get('test_mae_w') is not none %} · ±{{ st.attributes.get('test_mae_w') | round(0) | int }}\u00a0W{% endif %}\n"
        "{% endif -%}\n"
        "{% endif -%}"
    )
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
                "type": "markdown",
                "content": rooms_md,
                "grid_options": {"columns": "full"},
            },
        ],
    })

    # ------------------------------------------------------------------
    # 4. Top Consumers (live metered + estimated active loads, ranked by W)
    # ------------------------------------------------------------------
    top_consumers_md = (
        f"{{% set tot = states['{est_total}'] -%}}\n"
        "{% set items = (tot.attributes.get('top_consumers') or []) if tot is not none else [] -%}\n"
        "{% if items -%}\n"
        "| Consumer | Area | Now |\n"
        "|:---|:---|---:|\n"
        "{% for c in items -%}\n"
        "  {% set w_txt = (c.watts | round(0) | int | string) ~ '\u00a0W' -%}\n"
        "  {% set eid = c.get('entity_id', '') -%}\n"
        "  {% if eid -%}\n"
        "    {% set w_cell = w_txt ~ '\u00a0[↗](/history?entity_id=' ~ eid ~ ')' -%}\n"
        "  {% else -%}\n"
        "    {% set w_cell = w_txt -%}\n"
        "  {% endif -%}\n"
        "  {% set details = c.get('group_details') or c.get('tooltip', '') -%}\n"
        "  {% if details -%}\n"
        "    {% set name_cell = '<span title=\"' ~ (details | replace('\"', '&quot;')) ~ '\" style=\"text-decoration:underline dotted;cursor:help\">' ~ c.name ~ '</span>' -%}\n"
        "  {% else -%}\n"
        "    {% set name_cell = c.name -%}\n"
        "  {% endif -%}\n"
        "  {% set area_nb = c.area | replace(' ', '\u00a0') -%}\n"
        "  {% set area_cell = (area_nb ~ '\u00a0[↗](/config/areas/area/' ~ c.area_slug ~ ')') if c.area_slug in areas() else area_nb -%}\n"
        "| {{ name_cell }} | {{ area_cell }} | {{ w_cell }} |\n"
        "{% endfor -%}\n"
        "{% else -%}\n"
        "_Only House Baseline is drawing power right now._\n"
        "{% endif -%}"
    )
    sections.append({
        "type": "grid",
        "cards": [
            {
                "type": "heading",
                "heading": "Top Consumers",
                "heading_style": "title",
            },
            {
                "type": "markdown",
                "content": top_consumers_md,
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


async def async_register_settings_card_frontend(hass: Any) -> bool:
    """Serve `wattology-settings-card.js` statically and register it as a Lovelace module resource."""
    js_path = Path(__file__).resolve().parent / "frontend" / "wattology-settings-card.js"
    if not js_path.exists():
        return False
    versioned_url = f"{SETTINGS_CARD_URL}?v={DASHBOARD_SCHEMA_VERSION}"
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
        # rendering custom cards, eliminating race-condition "Configuration error" on reload).
        # YAML-mode Lovelace uses ResourceYAMLCollection (no async_create_item), so fall back
        # to add_extra_js_url when storage-mode resource mutations are unavailable.
        registered_storage = False
        lovelace_data = hass.data.get("lovelace")
        resources = (
            lovelace_data.get("resources")
            if isinstance(lovelace_data, dict)
            else getattr(lovelace_data, "resources", None)
        )
        if (
            resources is not None
            and hasattr(resources, "async_items")
            and hasattr(resources, "async_create_item")
        ):
            try:
                if hasattr(resources, "loaded") and not resources.loaded and hasattr(resources, "async_load"):
                    await resources.async_load()
                existing = next(
                    (
                        r
                        for r in resources.async_items()
                        if str(r.get("url") or "").startswith(SETTINGS_CARD_URL)
                    ),
                    None,
                )
                if existing is None:
                    await resources.async_create_item({"res_type": "module", "url": versioned_url})
                elif existing.get("url") != versioned_url and hasattr(resources, "async_update_item"):
                    await resources.async_update_item(
                        existing["id"], {"res_type": "module", "url": versioned_url}
                    )
                registered_storage = True
            except Exception as exc:
                _LOGGER.debug("Lovelace storage resource registration failed, falling back to extra JS: %s", exc)

        if not registered_storage:
            from homeassistant.components.frontend import add_extra_js_url

            add_extra_js_url(hass, versioned_url)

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
    config = build_wattology_dashboard_config(
        entities=entities,
        model=coordinator.model,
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
