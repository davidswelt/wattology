# Changelog

## 0.1.3

- Fixed blank **Top Consumers** card when metered appliances, manual overrides, or circuit residuals were active (renamed `tooltip` to `group_details` across all consumer types and made template lookups safe under strict Jinja2).

## 0.1.2

- Direct bug reports to the [wattology-beta mailing list](https://groups.google.com/g/wattology-beta) (or GitHub issues for users with repository access).

## 0.1.1

- Added a privacy warning dialog before exporting a debug/bug-report snapshot.
- Included the anonymized fitted meter topology and learned wattage model in exported debug snapshots.

## 0.1.0

- Initial beta installer app for the Wattology custom integration.
