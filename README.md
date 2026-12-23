# Wattology

Passive whole-house power disaggregation, room-level power estimation, and energy auditing for Home Assistant—installable as a **zero-config HACS custom integration** or runnable directly from the **terminal CLI**.

## HACS / Home Assistant Installation (Zero-Config)

1. In Home Assistant, open **HACS → Integrations → ⋮ → Custom repositories**, add this repository URL as an **Integration**, and click **Download**.
2. Restart Home Assistant.
3. Go to **Settings → Devices & Services → Add Integration → Wattology** and click **Submit**.

**Zero-config startup:**
- Automatically detects your meter topology (`single`, `2-phase` split-phase, `3-phase`, `hybrid` phases + partial circuits, or `per-circuit` full/partial panel) from recorder history and `device_registry`.
- Creates native live power (`W`) and cumulative energy (`kWh`, trapezoidal + `RestoreSensor`) sensors for every discovered room plus `House Baseline`, `Estimated Total`, `Unaccounted Power`, `Wattology Status`, a dual-axis `Long-Term Energy` SVG chart (auto Light/Dark mode), `Show AC Phases` switch, and **Learn Power Loads**, **Reset Cumulative Energy**, **Run AI Audit**, and **Create or Refresh Dashboard** buttons.
- Auto-creates and syncs a **Wattology** Lovelace sidebar dashboard (`/wattology-power`) with `1-day Power Profile`, `Rooms`, `Top Consumers`, `Long-Term Analysis`, and `AI Energy Audit`.
- Learns automatically on initial install, persists the model, long-term chart, and audit in HA `.storage` for instant boot across restarts (manual **Learn Loads** afterwards), handles cold-start installs gracefully (`warming_up`), and includes anonymized **Download Diagnostics**.

## Project Layout

```text
wattology/
├── hacs.json                                   # HACS repository metadata
├── cli.py                                      # Single terminal entry point
├── benchmark.py                                # Hybrid multi-day / multi-household simulation benchmark
├── README.md
├── custom_components/
│   └── wattology/                        # Installable HA integration (HACS root)
│       ├── manifest.json                       # Integration metadata (numpy, recorder, config_flow)
│       ├── const.py                            # Domain & zero-conf defaults
│       ├── __init__.py                         # Persisted instant boot + background refit setup
│       ├── config_flow.py                      # 1-click zero-conf ConfigFlow + optional OptionsFlow
│       ├── ha_native.py                        # NativeHAInterface (recorder) & .storage bridge
│       ├── coordinator.py                      # Background executor refits + cold-start handling
│       ├── sensor.py                           # Native live room/baseline/total/status SensorEntities
│       ├── button.py                           # Manual Refit & Energy Audit ButtonEntities
│       ├── diagnostics.py                      # Anonymized Download Diagnostics
│       ├── strings.json & translations/en.json
│       └── core/                               # Pure stdlib + NumPy core (shared by HA & CLI)
│           ├── model.py                        # NNLS disaggregation, dimmers, Tukey IRLS, inference
│           ├── topology.py                     # Physics/history + device_id meter topology detection
│           ├── audit.py                        # Deterministic energy audit + location/rate + AI coach
│           ├── backends.py                     # Abstract HAInterface, ModelStore, RestHAInterface, PowerEstimator
│           ├── ha_integration.py               # REST client, Template helper sync, dashboard builder
│           └── cli.py                          # CLI entry point
├── wattology/                            # Compatibility shim re-exporting core (zero duplication)
└── tests/
    ├── test_model.py
    ├── test_topology.py
    ├── test_backends.py
    ├── test_ha_integration.py
    ├── test_audit.py
    └── test_ha_component.py                    # Zero-conf ConfigFlow, Coordinator, Sensor, Diagnostics tests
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
- **Physics-based meter topology auto-detection** (`topology.py`): Uses historical conservation of energy (`sum(channels) ≈ total`, upper-bound dominance, recursive nested sub-panel expansion) and HA `device_id` groupings to recognize single-meter, 2-phase split-phase (120/240 V), 3-phase (208/400 V), and per-circuit breaker-panel monitors—even when circuits have arbitrary renamed entity IDs.
- **Non-negative disaggregation with dimmer support** (`model.py`): Delta-mode Huber-robust NNLS with collinearity grouping, automation-linked group merging, momentary spike blackouts, single-phase sparsity, and upper-tail 100%-brightness estimation without requiring extra HA recorder logging.
- **Direct HA integration & dashboard generation** (`ha_integration.py`): Creates/updates UI-editable Template helpers in Home Assistant, exports YAML sensor definitions, and builds a dynamic Lovelace sections dashboard config (`build_power_dashboard_config`).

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

*\*The local AMPds2 validation window spans 19 days (reaching 97.4% / 1.9 W MAE on 2-phase); 30-day synthetic runs reach 100.0% (~0.7 W MAE). Home Assistant's default `recorder.purge_keep_days` is **10 days (240 h)**, which Wattology uses as its default lookback window.*

> **Tip for 2-phase / 3-phase setups:** To reach ≥99% accuracy, you can optionally raise `recorder: purge_keep_days: 21` in your Home Assistant `configuration.yaml` and increase Wattology's history lookback window (e.g., `504` hours) in **Settings → Devices & Services → Wattology → Configure**.

### Dataset Attribution

Offline topology-detection and multi-day disaggregation benchmarks (see `benchmark.py`) were validated using residential electricity traces from the **AMPds2** dataset (`doi:10.7910/DVN/FIE0S4`), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (no dataset files are bundled in this repository):

> Makonin, S., Ellert, B., Bajić, I. V., & Popowich, F. (2016). Electricity, water, and natural gas consumption of a residential house in Canada from 2012 to 2014. *Scientific Data*, 3, 160037. https://doi.org/10.1038/sdata.2016.37

