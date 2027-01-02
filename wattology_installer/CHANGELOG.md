# Changelog

## 0.1.20

- **Redesigned Overview dashboard cards**:
  - **Whole House hero card (`wattology-house-card`)**: Prominent live total wattage, live hourly cost readout, `% explained` indicator, segmented breakdown bar (`Rooms` · `Baseline` · `Unexplained`), and clickable stat chips.
  - **Rooms & Top Consumers polish**: Added proportional power bars, domain icons, dimmed `0 W` rows, hover-revealed `👎` reject buttons, and replaced `↗` links with direct click-to-inspect Home Assistant **More Info** dialogs. Moved **✨ Learn Loads** inline next to the model info in the Rooms footer while keeping **Reset Totals** on the far right of Rooms (and added `↺ Reset Energy` in Settings).
  - **Theme-native Long-Term Analysis (`wattology-long-term-card`)**: Replaced the double-bordered SVG image + duplicate summary card with a single theme-native SVG card using Home Assistant's live CSS theme variables and an integrated `Total` / `Peak` / `Low` KPI strip.
- **Cumulative `kWh` in Top Consumers (zero extra entities / zero Recorder bloat)**:
  - Integrates per-consumer `kWh` in memory inside the coordinator, persists it in Wattology's `.storage` file across restarts/refits, resets it together with **Reset Totals**, and adds a **Total** (`kWh`) column with clickable **Now ▾ / Total ▾** sorting in **Top Consumers**.

## 0.1.19

- **Thermostat (`climate.*`) `hvac_action` tracking**:
  - Preserves `hvac_action` from Home Assistant recorder history and live states so `climate.*` entities track actual active heating/cooling (`heating`, `cooling`, `drying`, `preheating`, `defrosting`, `fan`) instead of staying constant in `heat`/`cool` mode.
- **Delayed-start / ramping load recovery & noisy-meter robustness**:
  - Added physics-based recovery for loads that ramp up or start shortly after their HA switch toggles.
  - Scaled single-sample plateau uncertainty from each channel's observed multi-sample spread so unverified 1-sample rows no longer dominate slow or noisy meters.
- **Start triggers for Unmetered Appliances**:
  - Added optional HA start triggers (scripts, buttons, switches, relays) in Settings to softly disambiguate unmetered appliances with similar wattages while still detecting manual starts automatically.
- **Actionable health warnings & sensor hygiene**:
  - Surfaces Settings warnings for Home Assistant `recorder` configuration issues (`purge_keep_days < 7` or excluded meters/tracked entities, even while `warming_up`), short (`< 48 h`) history, negative net-solar total meters, and low held-out `R²`.
  - Excluded `mobile_app` phone/tablet battery power sensors from metered-consumer auto-discovery.
- **UI terminology consistency & Debug Snapshot privacy**:
  - Unified UI copy across Overview, Settings, config/options flows, and entities (`Modeled`, `Mains`, `Unexplained`, `Learn Loads`, `Observed in the last hour` / `+ Track`, `Run Audit` / `AI Energy Audit`).
  - Redacted real entity/room names inside `group:...` feature names and overrides when exporting anonymized Debug Snapshots.

## 0.1.18

- **Adaptive timing fix on downsampled fast meters (#1)**:
  - Fixed `build_event_dataset()` measuring meter reporting period *after* memory-safeguard downsampling, so 1–2 s meters with long histories retain their true reporting cadence, transient guard window, and 0.5 s phase skew instead of inflating with `downsample_stride`.
- **Home Assistant Marketplace & HACS polish**:
  - Added `single_config_entry: true`, `iot_class: calculated`, `categories: ["energy.meters_monitoring"]`, `icons.json`, dark-mode brand icons, and canonical Apache 2.0 `LICENSE` text for full HACS & hassfest validation.
- **Settings UI wording**:
  - Clarified the topology validation banner to say `"sum to"` instead of `"match"`.

## 0.1.17

- **Home Assistant Energy Dashboard integration**:
  - Automatically reads HA Energy Dashboard `solar` and `battery` power sensors to exclude them from whole-house meter dominance and metered-consumer discovery (even when renamed), and pre-fills configured `grid` power sensors as a fallback during setup/reconfigure.
  - Added opt-in export in **Settings** to append Wattology's room & baseline cumulative energy (`kWh`) sensors to HA's Energy Dashboard (`device_consumption`) without altering existing entries.
- **Adaptive sensor-rate timing & improved dark-load clustering**:
  - Adapts transition timing to the meter's reporting cadence (improving accuracy on slower 1-minute meters) and enhances unmetered-appliance plateau clustering.
- **Phase-only setup locking**:
  - Confirming a phase-only / circuit-only setup (blank `total_sensor` + explicit phases/circuits) now locks `total_sensor` to `virtual:sum_of_phases` instead of `"auto"` so later **Learn Loads** runs never re-detect or hijack `total_sensor`.
- **License**: Relicensed under **Apache License 2.0**.

## 0.1.16

- **Wattology Installer app deprecated (final installer release):**
  - Marked the Wattology Installer add-on as `stage: deprecated` and added a Home Assistant notification guiding existing users to switch to **Home Assistant Marketplace / HACS** (`https://github.com/davidswelt/wattology`). Uninstalling the Installer app preserves your Wattology integration, settings, and learned model.
- **Exclude virtual, forecast & statistical power sensors from discovery and pickers:**
  - Automatically excludes synthetic power estimators (**Powercalc**, **WattSplit**, and Wattology's own sensors including per-channel residuals), solar forecast integrations (**Forecast.Solar**, **Solcast**, **Open-Meteo Solar**), rolling **Statistics** / **Filter** helpers, and non-sum `min_max` sensors from meter topology detection, metered-consumer auto-discovery, and the setup/Settings meter pickers.
  - Excludes `group` and `min_max` helper sensors from auto-discovered metered consumers to prevent double-counting grouped smart plugs (while still allowing a `sum` group as a whole-house total meter).
  - Preserves entity registry `platform_map` and non-PII `integration` / `calculation_mode` attributes in anonymized Replay debug snapshots.
- **Fixed Debug Snapshot export crash (`Object of type set is not JSON serializable`):**
  - Converted Home Assistant runtime `set` / `frozenset` / `tuple` state attributes (such as `light.*` `supported_color_modes` sets and `group` member tuples) into JSON-safe lists during snapshot capture, anonymization, and gzip serialization, and ensured `tuple`-stored group member entity IDs are anonymized cleanly.
- **CI:** Updated GitHub Actions workflows (`hassfest`, `hacs/action`, unit tests) to native Node.js 24 (`actions/checkout@v7`, `actions/setup-python@v7`).

## 0.1.15

- **Multiple wattages per Unmetered Appliance**:
  - Each unmetered appliance can now hold a set of wattage signatures (with strict mutual exclusion so at most one wattage matches at a time — e.g., low/high heater settings or multi-stage cycles won't sum together or create duplicate entities).
  - Clicking **+ Track** under **Unidentified Loads (Last Hour)** on the main dashboard now lets you either create a **New appliance** or **Add to** an existing unmetered appliance in one click; **Settings → Device Power → Unmetered Appliances** lets you add, live-capture, or remove individual wattages.
- **More accurate live detection & one-click rejection**:
  - Tightened per-phase closeness guards (`max(250 W, 25%)`) and switched to symmetric closest-signature matching so a smaller appliance (e.g., an 800 W blender) won't falsely match a much larger unknown load (e.g., a 1,700 W microwave) on the same phase.
  - Added a **👎** button next to `Detected` appliances in **Top Consumers** to immediately reject a wrong match (suppressing it until the phase drops back to idle or 10 min elapses) and re-surface the unexplained load under **Unidentified Loads (Last Hour)**.
  - Filtered brief, low-energy completed surges (`< 30 s` or `< 5 Wh`, such as short shutdown rinses) out of **Unidentified Loads (Last Hour)** while keeping active loads responsive after 10 s.
  - Included configured unmetered appliances in post-fit held-out test `R²` and `MAE` evaluation without altering learned Home Assistant device weights or baseline.
- **Temporary per-channel Residuals view under Mains / Circuits**:
  - Renamed the expandable **AC Phases** dashboard button and section heading to **Mains** (keeping **Circuits** for per-circuit/hybrid panels).
  - Added a temporary **Residuals / Measured** toggle button next to **Hide** inside **Mains / Circuits** backed by diagnostic per-phase/per-circuit residual power sensors, showing both live signed residuals and a 1-day 5-minute residual graph synced to the date picker (auto-resetting to **Measured** when hidden).
- **Much leaner Home Assistant Recorder footprint**:
  - Marked large/UI-only entity attributes (`top_consumers`, `hypothesized_dark_loads`, `learned_devices`, `pre_dark_residual_w`, `audit_ai_report`, `signatures`, `months`, etc.) with `_unrecorded_attributes` so they stay live in `hass.states` without bloating Recorder's `state_attributes` table.
  - Rounded live power & residual sensors to whole Watts with write deadbands (`2 W` for room/aggregate power, `5 W` for unaccounted & per-channel residuals, preserving immediate `0 W ↔ non-zero` transitions and a 5-minute statistics heartbeat).
  - Quantized cumulative room & baseline energy sensor updates to **10 Wh** (`0.01 kWh`) while keeping full floating-point accumulation internally.
- **Brand assets & CI**: Added Home Assistant `brand/icon.png` (256×256) and `brand/icon@2x.png` (512×512) icons plus GitHub Actions workflows (`hassfest`, `hacs/action`, and unit tests).

## 0.1.14

- **Unmetered Appliances (loads not controlled by Home Assistant, ≥ 300 W)**:
  - **Unidentified Loads (Last Hour)** now appear directly on the main dashboard below Top Consumers with inline **+ Track** (name + room) and **✕** (24 h dismiss) actions, automatically backfilling the last 60 minutes from Home Assistant's Recorder on startup so recent runs survive restarts.
  - Added an **Unmetered Appliances** section at the bottom of **Settings → Device Power** to add, edit, or remove unmetered loads, assign rooms and AC phase(s), spot overlapping `(phase, watts)` collisions, or measure exact ΔW live via **🎯 Capture Live**.
  - Each configured unmetered appliance creates a native Home Assistant virtual `binary_sensor` switched on/off live via phase-aware, conservation-clamped residual matching (with turn-ON/stay-ON hysteresis), feeding directly into **Rooms**, **Top Consumers** (`Detected`), and cumulative room **kWh**.
- **Thermostatic / duty-cycled switch modeling**:
  - Automatically detects internally thermostated HA switches (e.g., coffee/espresso machines, towel warmers, heaters) via ON/OFF transition asymmetry or sustained intra-episode cycling — including recovery when Stage 1 robust regression collapses toward 0 W — and averages their true ON-duration power using local per-episode baselines and `dt`-weighted episode medians.
  - Shows a **Thermostatic** badge with average, peak wattage, and duty cycle in **Settings → Device Power**, and preserves learned thermostatic averages across quiet rolling windows during incremental warm-start.
- **Live topology validation & instant warning updates**:
  - **Settings → Energy Sensors → Configure** now checks phase/circuit compatibility against your whole-house meter live as you edit, showing warnings or a green match confirmation before you click Save.
  - Saving, resetting, or reconfiguring immediately clears or replaces stale warnings from the previous sensor setup instead of waiting for learning to finish.
- **Fresh-start Reconfigure & smart Settings refit mode**:
  - **Integration ⋮ → Reconfigure** now runs fresh 48 h topology detection, shows the editable confirmation screen (preserving device overrides and unmetered appliances), and starts a clean fresh-start refit.
  - Changing the whole-house total meter or resetting in Settings runs a fresh-start refit, while adjusting phases, circuits, metered devices, or domains on the same total meter keeps incremental Kalman warm-start so rarely used loads are preserved.
- **Settings UI polish**: Renamed **Device Wattage Overrides** → **Device Power** and **Inferred** → **Modeled**.

## 0.1.13

- **Editable meter topology confirmation on initial setup**: When adding Wattology, the setup dialog now runs 48 h history-verified topology & metered-consumer detection first and lets you review or adjust the whole-house total meter, phase sensors, and directly metered devices before initial power learning starts.
- **Better solar, Solcast & forecast sensor filtering**:
  - Excluded Solcast and forecast/predicted power sensors (`solcast`, `forecast`, `predicted`) from topology and metered-consumer discovery.
  - Added language-independent **indoor device-transition responsiveness** disambiguation so high-power non-load sensors (such as renamed `"Power Now"` solar forecasts or unlabeled PV production) cannot beat or mask the real whole-house consumption meter during auto-detection.
  - Fixed `filter_metered_consumers_from_history()` to evaluate the `> 25%` exceeds-total check on **active samples** of each metered sensor (matching the intended physics rule), preventing daytime-only solar/external sensors that sit at 0 W overnight from diluting the check and degrading fit R².
- **Multi-LLM priority & automatic failover**: When multiple Home Assistant `ai_task.*` entities are configured, Wattology now tries Home Assistant's configured Default AI Task first, followed by **Gemini → Claude → OpenAI → other configured LLMs** (inspecting integration platform and OpenRouter/LiteLLM model metadata, skipping disabled/unloaded/image-only entities), failing over across up to 3 LLMs on errors, timeouts, or unparseable output.
- **Native Home Assistant Repairs restart prompt**: After installing an update, Wattology now surfaces a native **Settings → System → Repairs** issue (*"Restart Home Assistant to finish updating Wattology"*) with an explicit confirmation button to restart when ready (falling back to a persistent notification on fresh installs or upgrades from `<= 0.1.12`).

## 0.1.12

- **Smarter Top Consumers card & AI group names**:
  - Groups whose full member names are already listed (2–3 unique device names) are no longer redundantly expandable.
  - Moved the expand triangle (`▸`/`▾`) to the end of group labels so all consumer names align cleanly on the left.
  - When a Home Assistant `ai_task.*` LLM is configured, Wattology proposes concise, distinguishable names for large (`4+` unique-name) groups in a single cached batch query with the device count appended (e.g. `Planets, Chandeliers & More (17) ▸`), falling back to `Group of N lights/devices` when no LLM is configured.
- **More accurate power modeling & topology detection**:
  - Fixed variable-power loads (heat pumps, EV chargers, variable dimmers) being collapsed toward 0 W by robust IRLS weighting, prevented anti-correlated devices from being merged into one group, preserved mid-session dimmer brightness timestamps, and applied `dimmer_gamma` consistently during training and live inference.
  - Fixed `virtual:sum_of_phases` (phase-only meters without a separate total sensor) across live tracking, hybrid totals, long-term trends, and audits; deducted metered smart plugs routed onto monitored circuits so they are never double-counted.
  - Hardened topology discovery: same-device mirror deduplication now evaluates active samples only (preserving low-duty appliances like microwaves/kettles), hybrid/partial-panel discovery excludes peak-demand and solar/export sensors cleanly, and short-history circuit pruning restores parent phases cleanly.
  - Improved 95% confidence intervals (centered level-mode variance and dimmer upper-tail SE scaling) and Kalman warm-start (preserves phase splits after 0 W collapses, avoids resurrecting clamped/excluded entities).
  - Capped high-load deadband thinning at 3 W so small LED loads remain detectable even during 4–10 kW HVAC/EV draw, and vectorized dataset alignment with NumPy for lower RAM and faster fits.
- **Dashboard, Settings & HA reliability fixes**:
  - Hardened custom card resource registration and uninstall cleanup (preventing *"Custom element doesn't exist"* errors), removed blocking filesystem I/O from the HA event loop, and reduced frontend redraws on live ticks.
  - Saving topology/domain changes in the Settings card now automatically triggers a refit, Reset uses history-verified topology detection, and Reconfigure allows clearing `total_sensor` back to `auto` and properly guards malformed options.
  - Fixed cumulative room energy integration (left-Riemann step integration and removed reserved `last_reset` attribute), normalized `kW`/`Wh`/`MWh` units in long-term energy trends, rejected CO₂/gas/export sensors in electricity price discovery, and supported non-ASCII room names without `unique_id` collisions.
- **Privacy & installer hardening**:
  - Eliminated remaining PII leaks in anonymized debug snapshots (`_last_audit`, free-text/IP states, uncertain/metered names, error strings).
  - Hardened the Wattology Installer add-on with atomic rollback on failed copy, semver no-downgrade guard, `curl` timeouts, and clean `SIGTERM` handling.

## 0.1.11

- **Exclude `config` & `diagnostic` entities automatically**: Skips Home Assistant `config` and `diagnostic` registry entities (camera notification switches, LED indicators, child locks, etc.) during load discovery to prevent overfitting and speed up history fetching.
- **Fixed `+ Add metered device` dropdown**: Resolved an immediate-close click-handler bug in the Settings card.
- **Fixed electricity price discovery**: Reads `number_energy_price` / `entity_energy_price` directly on HA Energy Dashboard `grid` sources (not only inside `flow_from`), converts sub-unit tariff sensors (`ct/kWh`, `¢/kWh`, `p/kWh`, etc.) by ÷100, and passes Energy Dashboard preferences in `config_flow.py`.
- **Short-history & phase-mismatch fit warnings**: Automatically skips phase/circuit channels that would truncate >70% of training events (warns at 25–70%), warns when configured phases don't sum to `total_sensor` (e.g., negative grid import/export phases with PV/battery), and displays a **Fit Warnings** banner in Settings.
- **Consistent setup preview**: Runs 48 h history-verified topology detection during the initial setup and Reconfigure dialogs so the preview matches the actual fit.

## 0.1.10

- **Fixed Reconfigure / reload failure (`failed_unload`)**: Corrected `async_unload_entry` in `__init__.py` to call `hass.config_entries.async_unload_platforms(entry, PLATFORMS)`.
- **Non-blocking initial setup**: Scheduled the first-run model fit in the background instead of awaiting it inside `async_setup_entry`, preventing Home Assistant's 2-minute setup timeout from cancelling initial learning on slower hardware (e.g., Home Assistant Green).

## 0.1.9

- **Removed automatic HA restart**: Wattology Installer now never restarts Home Assistant automatically; after installing or updating files, it always posts a Home Assistant notification prompting you to restart when ready.

## 0.1.8

- **Fixed Wattology Installer auto-restart**: switched to the `homeassistant/restart` Core service endpoint (compatible with `homeassistant_api: true`).
- **1-click Update support**: the installer add-on now stays running idly (~1 MB RAM) and skips re-copying on normal reboots, so clicking **Update** in Home Assistant automatically installs future releases and restarts HA Core. *(If your installer was previously stopped, click **Start** once after updating to `0.1.8`.)*

## 0.1.7

- **Major RAM reduction during history fetch & initial fit**: Queries recorder history one entity at a time with trimmed attributes, compacts power sensor histories into deadband-thinned float64 arrays (`CompactSeries`, collapsing chatty 1–2 W noise by >95%), prefetches topology over 48 h instead of the full window, releases raw history before NNLS fitting, and caps the first-run fit window to 5 days on ≤ 2.5 GB RAM hosts (e.g., Home Assistant Yellow).
- **Stricter debug snapshot privacy**: Exported debug snapshots now include only entities used by the fit (excluding `person.*`, `todo.*`, `input_text.*`, IP sensors, etc.) and redact any arbitrary free-text or IPv4 state values.
- **Reduced Home Assistant recorder writes**: Throttled live sensor updates to a 10-second minimum interval, suppressed no-op state writes, and matched cumulative energy sensors to 0.001 kWh precision.
- **Improved topology & duplicate-load handling**: Prevented PV/battery supply-side energy balances from being partitioned as load circuits, deduplicated cross-integration metered consumers reporting the same appliance/wallbox, and fixed failed recorder jobs from running twice.
- **Dashboard improvements**: Displayed the Wattology version in both the Overview footer and Settings header, added 95% confidence intervals (clamped at 0 W near zero) next to inferred device wattages in Settings, and included the integration version & JS mtime in the frontend resource URL for automatic cache busting.

## 0.1.6

- Added language-independent physics filtering to auto-exclude power suppliers (solar/PV/battery export), negative/bidirectional sensors, oversized aggregates, and static/monotonic derivative sensors from directly metered consumers.
- Added a **Directly metered consumer devices** picker in **Wattology → Settings → Energy Sensors & Settings** so users can add or remove any smart plug or appliance monitor, plus a summary count on the main Settings screen and a clearer explanation for tracked controllable domains (`DASHBOARD_SCHEMA_VERSION = 15`).

## 0.1.5

- Added matching `wattology-rooms-card` Web Component sharing table styles with `wattology-top-consumers-card` (`DASHBOARD_SCHEMA_VERSION = 14`).
- Language-independent physics filter and `device_id` sibling exclusion so P1/DSMR peak-demand and rolling-average statistic sensors (e.g., HomeWizard / Fluvius) are never chosen as the whole-house total meter or counted as metered consumers.
- Always register `wattology-settings-card.js` via `add_extra_js_url` alongside Lovelace storage resources so custom cards load reliably on fresh installs.
- Default `auto_restart: true` in Wattology Installer so HA Core restarts automatically after installing or updating.

## 0.1.4

- Replaced the Top Consumers Markdown card with a stateful `wattology-top-consumers-card` Web Component so expanded group details stay open across live wattage updates and also show native hover tooltips on desktop.
- Bumped `DASHBOARD_SCHEMA_VERSION` to `13` to auto-refresh dashboards and bust frontend JS cache.

## 0.1.3

- Fixed blank **Top Consumers** card when metered appliances, manual overrides, or circuit residuals were active (renamed `tooltip` to `group_details` across all consumer types and made template lookups safe under strict Jinja2).

## 0.1.2

- Direct bug reports to the [wattology-beta mailing list](https://groups.google.com/g/wattology-beta) (or GitHub issues for users with repository access).

## 0.1.1

- Added a privacy warning dialog before exporting a debug/bug-report snapshot.
- Included the anonymized fitted meter topology and learned wattage model in exported debug snapshots.

## 0.1.0

- Initial beta installer app for the Wattology custom integration.
