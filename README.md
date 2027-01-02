# Wattology

Passive whole-house power disaggregation, room-level power estimation, and energy auditing for Home Assistant—installable as a **zero-config Home Assistant Marketplace / HACS custom integration** or runnable directly from the **terminal CLI**.

## Marketplace / HACS Installation (Zero-Config)

1. In Home Assistant, open **Marketplace** *(or **HACS → Integrations**)* → **⋮ → Custom repositories**, add `https://github.com/davidswelt/wattology` as an **Integration**, and click **Download**.
2. Restart Home Assistant.
3. Go to **Settings → Devices & Services → Add Integration → Wattology**, confirm your detected meter topology, and click **Submit**.

*(Upgrading from the deprecated **Wattology Installer** app? Simply uninstall the Installer app first — your Wattology config and learned model remain intact — then add this repository in Marketplace / HACS above.)*

**Requirements:** Home Assistant `2025.1.0` or newer with the built-in `recorder` integration enabled and at least one whole-house or per-phase/per-circuit power meter (`W` or `kW`).

**Zero-config startup:**
- Automatically detects your meter topology (`single`, `2-phase` split-phase, `3-phase`, `hybrid` phases + partial circuits, or `per-circuit` full/partial panel) from recorder history and `device_registry`.
- Creates native live power (`W`) and cumulative energy (`kWh`, left-Riemann + `RestoreSensor`) sensors for every discovered room plus `House Baseline`, `Estimated Total`, `Unexplained Power`, `Wattology Status`, a dual-axis `Long-Term Energy` SVG entity, `Show Mains` and `Show Phase Residuals` switches, and **Learn Loads**, **Reset Cumulative Energy**, **Run Audit**, and **Create or Refresh Dashboard** buttons.
- Auto-creates and syncs a **Wattology** Lovelace sidebar dashboard (`/wattology-power`) with two tabs:
  - **Overview:** **Whole House** hero card (live total wattage, hourly cost, `% explained`, segmented breakdown bar, and clickable stat chips) + `1-day Power Profile`, expandable `Mains / Circuits` (with a temporary **Residuals / Measured** diagnostic toggle), `Rooms` (with proportional bars, click-to-inspect **More Info**, **Reset Totals**, and inline **Learn Loads**), `Top Consumers` (with domain icons, cumulative `kWh` + **Now / Total** sorting, and last-hour **Observed** loads with 1-click `+ Track`), theme-native `Long-Term Analysis` chart, and `AI Energy Audit` (**Run Audit**).
  - **Settings:** **Energy Sensors** configuration (with live topology validation, `↺ Reset Energy`, and optional **⚡ Add to Energy Dashboard** export for room & baseline kWh sensors), **Sensor & Fit Warnings** (recorder retention/exclusion checks, short-history alerts, phase-sum checks, net-solar meter warnings, and low-R² guidance), **Device Power** overrides (clamp known devices to fixed wattages and click **Learn Loads**), and **Unmetered Appliances** (multi-wattage live tracking of unswitched loads ≥ 300 W as virtual HA `binary_sensor` entities with optional HA start triggers).
- **HA Energy Dashboard awareness:** Automatically excludes `solar` and `battery` power sensors configured in Home Assistant's Energy Dashboard from meter/consumer discovery (along with virtual/forecast/statistical sensors like Powercalc, WattSplit, Forecast.Solar, Solcast, and `mobile_app` phone battery sensors), uses configured `grid` meters as setup hints when history is empty, and offers one-click opt-in export of Wattology's room & baseline kWh sensors to Energy Dashboard's Individual Devices list.
- Learns automatically on initial install, persists the model, per-consumer cumulative `kWh`, long-term chart, and audit in HA `.storage` for instant boot across restarts (manual **Learn Loads** afterwards), and automatically retries if a fresh install starts in `warming_up` (insufficient history yet).

**Optional features & privacy:**
- **AI Energy Audit:** The **Run Audit** button stays hidden/unavailable until an `ai_task.*` integration (e.g., Google AI Task or OpenAI) is configured in Home Assistant.
- **Outside temperature overlay (optional):** For the Long-Term Analysis chart, Wattology optionally fetches monthly mean outside temperatures from the free [Open-Meteo Archive API](https://open-meteo.com/) using your Home Assistant location **rounded to `0.1°` (~11 km)** for privacy. If offline or unreachable, the chart degrades cleanly to energy-only bars.
- **Solar & net-exporting grid meters:** Separate solar inverter and battery power sensors are automatically excluded from meter and consumer discovery. If your *only* meter is a net grid import/export meter that goes negative during solar export, PV swings add noise to modeled device wattages — Wattology detects this automatically in Settings and recommends selecting a whole-house consumption sensor if your setup provides one.
- **Feedback & diagnostics:** If you hit an issue, go to **Settings → Devices & Services → Wattology → ⋮ → Download Diagnostics** (or click **⬇ Export Debug Snapshot** in **Wattology → Settings** for a full anonymized replayable snapshot with fitted topology/model) and post it on the **[wattology-beta mailing list](https://groups.google.com/g/wattology-beta)**, open a **GitHub issue**, or email it to the maintainer. Both automatically strip all entity IDs, device IDs, group names, room names, and GPS coordinates.
- **Uninstalling:** Removing the integration from **Settings → Devices & Services → Wattology → ⋮ → Delete** automatically cleans up Wattology's `.storage` model, the `/wattology-power` dashboard, and the custom Settings card Lovelace resource.

## Project Layout

```text
wattology/
├── hacs.json                                   # HACS repository metadata (HA >= 2025.1.0)
├── LICENSE                                     # Apache License 2.0
├── cli.py                                      # Single terminal entry point
├── benchmark.py                                # Hybrid multi-day / multi-household simulation benchmark
├── README.md
├── custom_components/
│   └── wattology/                              # Installable HA integration (HACS root)
│       ├── manifest.json                       # Integration metadata (calculated, single_config_entry, numpy)
│       ├── icons.json & brand/                 # Entity/state MDI icons & light/dark brand PNGs
│       ├── const.py                            # Domain & zero-conf defaults
│       ├── __init__.py                         # Persisted boot, WS/frontend registration, uninstall cleanup
│       ├── config_flow.py                      # 1-click zero-conf ConfigFlow, Reconfigure & OptionsFlow
│       ├── websocket_api.py                    # Admin WebSocket API for the Settings tab
│       ├── energy_dashboard.py                 # HA Energy Dashboard hints & opt-in room energy export
│       ├── dashboard.py                        # Auto-created /wattology-power Overview & Settings views
│       ├── frontend/
│       │   └── wattology-settings-card.js      # Custom Lovelace cards (Settings, Whole House, Rooms, Top Consumers, Long-Term)
│       ├── ha_native.py                        # NativeHAInterface (recorder) & .storage bridge
│       ├── coordinator.py                      # Background refits, cold-start retries, live cache, consumer kWh, audits
│       ├── sensor.py                           # Native live power (W), residuals, & cumulative energy (kWh) sensors
│       ├── binary_sensor.py                    # Dynamic virtual ON/OFF sensors for Unmetered Appliances
│       ├── button.py                           # Learn Loads, Run Audit, Reset Energy & Refresh Dashboard
│       ├── switch.py                           # Show Mains / Circuits & temporary Residuals toggles
│       ├── image.py                            # Dual-axis Long-Term Energy & Outside Temp SVG entity
│       ├── repairs.py                          # Restart-required Repairs issue flow
│       ├── diagnostics.py                      # Anonymized Download Diagnostics
│       ├── strings.json & translations/en.json
│       └── core/                               # Pure stdlib + NumPy core (shared by HA & CLI)
│           ├── model.py                        # NNLS disaggregation, dimmers, thermostatic & delayed-start recovery
│           ├── topology.py                     # Physics/history + device_id meter topology detection
│           ├── dark_loads.py                   # Multi-wattage unmetered appliance matching, clustering & hints
│           ├── audit.py                        # Deterministic energy audit + location/rate + AI coach
│           ├── trends.py                       # Long-term monthly kWh + Open-Meteo SVG generator
│           ├── replay.py                       # Anonymized .json.gz debug snapshot recording & replay
│           ├── backends.py                     # Abstract HAInterface, ModelStore, RestHAInterface, PowerEstimator
│           ├── ha_integration.py               # REST client, multi-LLM failover, Template helper sync
│           ├── cli.py                          # CLI entry point
│           └── __main__.py
├── wattology/                                  # Compatibility shim re-exporting core (zero duplication)
└── tests/
    ├── test_model.py
    ├── test_topology.py
    ├── test_backends.py
    ├── test_ha_integration.py
    ├── test_audit.py
    ├── test_trends.py
    ├── test_replay.py
    └── test_ha_component.py                    # ConfigFlow, Coordinator, Sensor, WS, Diagnostics tests
```

## Quickstart (Terminal CLI)

Set your Home Assistant URL and long-lived access token:

```bash
export HA_URL="http://homeassistant.local:8123"
export HA_TOKEN="your_long_lived_access_token"
```

Run from inside `wattology/` using either `python3 cli.py` or `python3 -m wattology`:

```bash
# 1. Fit the model (auto-detects meter topology from history + device_id)
python3 cli.py --regression delta --hours 240 --half-life-hours 0

# 2. Show current live room power estimates from the saved model (no re-fitting)
python3 cli.py --show-rooms

# 3. Sync room/baseline/total Template sensors directly to Home Assistant (no re-fitting)
python3 cli.py --apply-ha

# 4. Fit AND sync to Home Assistant in one step
python3 cli.py --regression delta --hours 240 --half-life-hours 0 --apply-ha
```

### Key Capabilities
- **Physics-based meter topology auto-detection** (`topology.py`): Uses historical conservation of energy (`sum(channels) ≈ total`, upper-bound dominance, indoor device-toggle responsiveness, recursive nested sub-panel expansion) and HA `device_id` groupings to recognize single-meter, 2-phase split-phase (120/240 V), 3-phase (208/400 V), hybrid, and per-circuit breaker-panel monitors—even when circuits have arbitrary renamed entity IDs.
- **Non-negative disaggregation for real-world appliances** (`model.py`): Delta-mode Huber→Tukey IRLS NNLS with collinearity grouping, automation-linked group merging, adaptive sensor-rate timing (1 s local clamps through 60 s/120 s cloud/1-minute meters), `climate.*` `hvac_action` tracking (heating/cooling), dimmer upper-tail recovery, thermostatic duty-cycle averaging (e.g., espresso machines, towel warmers), and physics-based delayed-start / ramping recovery (e.g., inverter A/Cs and heat-pump compressors).
- **Unmetered Appliances ("Dark Loads")** (`dark_loads.py`): Tracks unswitched/hardwired loads ≥ 300 W via multi-wattage residual signatures with conservation clamping, pulse-train collapsing, duration-band splitting, running-device correlation hints, and optional HA start triggers—exposing live virtual `binary_sensor` entities in Home Assistant.
- **Direct HA integration, Energy Dashboard & Lovelace UI** (`dashboard.py`, `energy_dashboard.py`): Auto-creates the `/wattology-power` dashboard, reads HA Energy Dashboard hints, optionally exports room & baseline kWh sensors to Energy Dashboard, and supports anonymized `.json.gz` debug replay snapshots.

## Running Tests

From inside `wattology/`:

```bash
python3 -m unittest discover -s tests -v
```

## Benchmarks & How Much History Do I Need?

Measured with `benchmark.py` on an **80-device smart home** (mix of dimmers, switches, paired groups, and metered appliances) overlaid on **1–19 days of real 1-minute AMPds2 residential background noise** plus unmonitored 1,200–1,800 W appliance bursts (microwave, kettle, washer). Accuracy is the fraction of observed device groups recovered within **±15% (or ±5 W)** of true wattage:

| Meter Topology | ≥95% Accuracy (Days / Transitions) | ≥99% Accuracy (Days / Transitions) | 10-Day (HA Default) Acc & MAE | 19-Day Acc & MAE |
|---|---:|---:|---:|---:|
| **Per-circuit** (12 CTs + virtual residual) | **~3 days** (~600 trans.) | **~7 days** (~1,600 trans.) | 98.7% · 3.0 W | 97.4% · 1.0 W |
| **Hybrid** (2-phase + 6 CTs + per-phase residuals) | **~3 days** (~650 trans.) | **~14–19 days** (~3,200–4,200 trans.) | 97.4% · 1.9 W | 100.0% · 1.1 W |
| **3-phase** (208/400 V) | **~10–14 days** (~2,900 trans.) | **~19 days** (~4,500 trans.) | 90.8% · 3.2 W | 100.0% · 1.5 W |
| **2-phase** (120/240 V split-phase) | **~14–19 days** (~4,500 trans.) | **~21–30 days** (~5,000+ trans.)* | 92.1% · 3.2 W | 97.4% · 1.9 W |
| **Single meter** (1 channel) | >30 days (noise-limited) | Not practical on 1 channel | 80.3% · 9.2 W | 81.8% · 6.9 W |

*\**The local AMPds2 validation window spans 19 days (reaching 97.4% / 1.9 W MAE on 2-phase); 30-day synthetic runs reach 100.0% (~0.7 W MAE). Wattology automatically reads up to **30 days** of recorder history (capped at **20,000 transition events**); Home Assistant's default `recorder.purge_keep_days` is 10 days.*

> **Tip for 2-phase / 3-phase setups:** To reach ≥99% accuracy, simply raise `recorder: purge_keep_days: 21` (or `30`) in your Home Assistant `configuration.yaml` — Wattology will automatically use the longer history with no extra configuration needed.

### Additional Evaluations (Slow Meters & Lagging/Ramping Compressors)

| Evaluation Scenario | Configuration | Accuracy / Recovery | MAE | Median % Error |
|---|---|---|---:|---:|
| **Slow 60 s averaged meter** *(e.g., Emporia Vue `1MIN`)* | 20 devices, 3 days, arbitrary sub-minute toggles (adaptive `51 s` guard vs fixed `10 s` guard) | 20/20 (100% within ±15%/5 W) | **0.50 W** *(down from 3.20 W)* | **0.29%** *(down from 2.84%)* |
| **Lagging & ramping inverter A/C** *(3-phase house, 5 seeds)* | 340 W A/C with 7–60 s random compressor lag + 60 s half-power ramp (`~283.6 W` true running avg) on quiet phase while sibling phases carry 12 unrelated 300–1,800 W loads | 5/5 correct phase isolation | **11.8 W** *(down from 242.8 W)* | **4.2%** |
| **Multi-device joint disaggregation** *(80 devices, 7 days, synthetic background)* | Mix of 12–1,400 W loads + paired/collinear fixture groups across `single`, `3-phase`, and `per-circuit` meters | **97.3%–100.0%** across all observed groups (zero double-counting on paired fixtures) | **0.4–2.2 W** | **0.3%–2.1%** |

### Dataset Attribution

Offline topology-detection and multi-day disaggregation benchmarks (see `benchmark.py`) were validated using residential electricity traces from the **AMPds2** dataset (`doi:10.7910/DVN/FIE0S4`), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (no dataset files are bundled in this repository):

> Makonin, S., Ellert, B., Bajić, I. V., & Popowich, F. (2016). Electricity, water, and natural gas consumption of a residential house in Canada from 2012 to 2014. *Scientific Data*, 3, 160037. https://doi.org/10.1038/sdata.2016.37

