# Home Assistant Power Estimator

Passive whole-house power disaggregation, room-level power estimation, and energy auditing for Home Assistant—installable as a **zero-config HACS custom integration** or runnable directly from the **terminal CLI**.

## HACS / Home Assistant Installation (Zero-Config)

1. In Home Assistant, open **HACS → Integrations → ⋮ → Custom repositories**, add this repository URL as an **Integration**, and click **Download**.
2. Restart Home Assistant.
3. Go to **Settings → Devices & Services → Add Integration → Power Estimator** and click **Submit**.

**Zero-config startup:**
- Automatically detects your meter topology (`single`, `2-phase` split-phase, `3-phase`, or `per-circuit` full/partial panel) from recorder history and `device_registry`.
- Creates native live `SensorEntity` power sensors (`W`, `measurement`) for every discovered room, `House Baseline Power`, `Estimated Total Power`, `Unaccounted Power`, and a diagnostic `Power Estimator Status` sensor—plus **Refit Power Model Now** and **Run Energy Audit** buttons.
- Persists the learned model in HA `.storage` so room sensors work immediately after restarts, handles brand-new/cold-start HA installs gracefully (`warming_up`), and includes anonymized **Download Diagnostics**.

## Project Layout

```text
power_estimator/
├── hacs.json                                   # HACS repository metadata
├── cli.py                                      # Single terminal entry point
├── benchmark.py                                # Hybrid multi-day / multi-household simulation benchmark
├── README.md
├── custom_components/
│   └── power_estimator/                        # Installable HA integration (HACS root)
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
├── power_estimator/                            # Compatibility shim re-exporting core (zero duplication)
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

Run from inside `power_estimator/` using either `python3 cli.py` or `python3 -m power_estimator`:

```bash
# 1. Fit the model (auto-detects meter topology from history + device_id)
python3 cli.py --regression delta --hours 168 --half-life-hours 0

# 2. Show current live room power estimates from the saved model (no re-fitting)
python3 cli.py --show-rooms

# 3. Sync room/baseline/total Template sensors directly to Home Assistant (no re-fitting)
python3 cli.py --apply-ha

# 4. Fit AND sync to Home Assistant in one step
python3 cli.py --regression delta --hours 168 --half-life-hours 0 --apply-ha
```

### Key Capabilities
- **Physics-based meter topology auto-detection** (`topology.py`): Uses historical conservation of energy (`sum(channels) ≈ total`, upper-bound dominance, recursive nested sub-panel expansion) and HA `device_id` groupings to recognize single-meter, 2-phase split-phase (120/240 V), 3-phase (208/400 V), and per-circuit breaker-panel monitors—even when circuits have arbitrary renamed entity IDs.
- **Non-negative disaggregation with dimmer support** (`model.py`): Delta-mode Huber-robust NNLS with collinearity grouping, automation-linked group merging, momentary spike blackouts, single-phase sparsity, and upper-tail 100%-brightness estimation without requiring extra HA recorder logging.
- **Direct HA integration & dashboard generation** (`ha_integration.py`): Creates/updates UI-editable Template helpers in Home Assistant, exports YAML sensor definitions, and builds a dynamic Lovelace sections dashboard config (`build_power_dashboard_config`).

## Running Tests

From inside `power_estimator/`:

```bash
python3 -m unittest discover -s tests -v
```

## Benchmarks & Dataset Attribution

Offline topology-detection and multi-day disaggregation benchmarks (see `benchmark.py`) were validated using residential electricity traces from the **AMPds2** dataset (`doi:10.7910/DVN/FIE0S4`), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (no dataset files are bundled in this repository):

> Makonin, S., Ellert, B., Bajić, I. V., & Popowich, F. (2016). Electricity, water, and natural gas consumption of a residential house in Canada from 2012 to 2014. *Scientific Data*, 3, 160037. https://doi.org/10.1038/sdata.2016.37

