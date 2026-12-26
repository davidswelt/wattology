# Changelog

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
