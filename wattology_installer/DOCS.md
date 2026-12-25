# Wattology Installer

Installs and updates the **Wattology** custom integration (`custom_components/wattology`) directly from the Home Assistant UI without SSH.

## First-Time Setup

1. Install this app and click **Start**.
2. Wait ~10 seconds — it copies `custom_components/wattology` and posts a notification prompting you to restart Home Assistant.
3. Restart Home Assistant, then go to **Settings → Devices & Services → Add Integration** and search for **Wattology**.

## Updating

When a new beta release is published, Home Assistant will show an **Update** notification for this app:

1. Click **Update** — the new files are installed automatically and a Home Assistant notification prompts you to restart when ready.
2. Restart Home Assistant to load the new version.

## Reporting Bugs & Feedback

If you run into an issue or inaccurate estimates:

1. In the Wattology dashboard, open **Settings** and click **⬇ Export Debug Snapshot** (downloads an anonymized `.json.gz` file with your power history and fitted topology/model — no entity names, room names, or GPS).
2. Post the file and a brief description on the **[wattology-beta mailing list](https://groups.google.com/g/wattology-beta)**, or attach it to a **GitHub issue** (if you have access to the private repository).
