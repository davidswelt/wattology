# Wattology Installer (Deprecated)

> **Deprecated:** The Wattology Installer app is deprecated and will not receive updates after **v0.1.16**. Wattology is now installed and updated directly via **Home Assistant Marketplace / HACS**.

## How to Switch to Marketplace / HACS

Your Wattology integration, settings, overrides, and learned model will **not** be deleted when you switch:

1. **Uninstall** the **Wattology Installer** app from **Settings → Apps** *(or Add-ons)*. (You can also remove the add-on repository URL from the App Store.)
2. Open **Marketplace** *(or **HACS**)* → **⋮ → Custom repositories**, add `https://github.com/davidswelt/wattology` as an **Integration**, and click **Download**.
3. Restart Home Assistant whenever a new release is downloaded.

## Reporting Bugs & Feedback

If you run into an issue or inaccurate estimates:

1. In the Wattology dashboard, open **Settings** and click **⬇ Export Debug Snapshot** (downloads an anonymized `.json.gz` file with your power history and fitted topology/model — no entity names, room names, or GPS).
2. Post the file and a brief description on the **[wattology-beta mailing list](https://groups.google.com/g/wattology-beta)**, or attach it to a **GitHub issue**.
