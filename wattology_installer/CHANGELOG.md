# Changelog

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
