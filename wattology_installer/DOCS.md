# Wattology Installer

Installs and updates the **Wattology** custom integration (`custom_components/wattology`) directly from the Home Assistant UI without SSH.

## First-Time Setup

1. Install this app and click **Start**.
2. Wait a few seconds for it to finish (it runs once and exits cleanly).
3. **Restart Home Assistant** (**Settings → System → Restart**).
4. Go to **Settings → Devices & Services → Add Integration** and search for **Wattology**.

## Updating

When a new beta release is published, Home Assistant will show an **Update** notification for this app:

1. Click **Update**.
2. Click **Start** to copy the new integration files into `custom_components/wattology`.
3. **Restart Home Assistant**.

## Reporting Bugs & Feedback

If you run into an issue or inaccurate estimates:

1. In the Wattology dashboard, open **Settings** and click **⬇ Export Debug Snapshot** (downloads an anonymized `.json.gz` file with your power history and fitted topology/model — no entity names, room names, or GPS).
2. Post the file and a brief description on the **[wattology-beta mailing list](https://groups.google.com/g/wattology-beta)**, or attach it to a **GitHub issue** (if you have access to the private repository).

## Options

| Option | Default | Description |
|---|---|---|
| `auto_restart` | `false` | If `true`, automatically restarts Home Assistant Core after installing/updating Wattology. |
