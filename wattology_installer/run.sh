#!/usr/bin/with-contenv bashio
set -euo pipefail

SRC="/opt/wattology"
DEST_ROOT="/homeassistant/custom_components"
DEST="${DEST_ROOT}/wattology"
STAGING="${DEST_ROOT}/.wattology.staging"

if [ ! -f "${SRC}/manifest.json" ]; then
    bashio::log.error "Bundled Wattology payload missing at ${SRC}."
    exit 1
fi

NEW_VERSION="$(jq -r '.version // "unknown"' "${SRC}/manifest.json")"
OLD_VERSION="none"
if [ -f "${DEST}/manifest.json" ]; then
    OLD_VERSION="$(jq -r '.version // "unknown"' "${DEST}/manifest.json")"
fi

if [ "${OLD_VERSION}" = "${NEW_VERSION}" ]; then
    bashio::log.info "Wattology ${NEW_VERSION} is already installed; standing by for future updates."
else
    bashio::log.info "Installing Wattology ${NEW_VERSION} (previous: ${OLD_VERSION}) into ${DEST}..."

    mkdir -p "${DEST_ROOT}"
    rm -rf "${STAGING}"
    cp -a "${SRC}" "${STAGING}"

    # Clean any stray caches if present
    find "${STAGING}" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

    rm -rf "${DEST}"
    mv "${STAGING}" "${DEST}"

    bashio::log.info "Wattology ${NEW_VERSION} installed successfully."

    if [ -n "${SUPERVISOR_TOKEN:-}" ]; then
        RESTARTED=0
        if bashio::config.true 'auto_restart'; then
            bashio::log.info "auto_restart is enabled; restarting Home Assistant Core..."
            if curl -fsS -X POST \
                -H "Authorization: Bearer ${SUPERVISOR_TOKEN}" \
                -H "Content-Type: application/json" \
                -d '{}' \
                "http://supervisor/core/api/services/homeassistant/restart" >/dev/null; then
                RESTARTED=1
            else
                bashio::log.warning "Auto-restart request failed; posting manual restart notification."
            fi
        fi

        if [ "${RESTARTED}" -eq 0 ]; then
            if [ "${OLD_VERSION}" = "none" ]; then
                MSG="Wattology **v${NEW_VERSION}** has been installed to \`custom_components/wattology\`. Restart Home Assistant, then go to **Settings → Devices & Services → Add Integration → Wattology**."
            else
                MSG="Wattology has been updated from **v${OLD_VERSION}** to **v${NEW_VERSION}**. Restart Home Assistant to load the new version."
            fi

            PAYLOAD="$(jq -nc --arg title "Wattology ${NEW_VERSION} Ready" --arg msg "${MSG}" \
                '{notification_id: "wattology_installer", title: $title, message: $msg}')"

            curl -fsS -X POST \
                -H "Authorization: Bearer ${SUPERVISOR_TOKEN}" \
                -H "Content-Type: application/json" \
                -d "${PAYLOAD}" \
                "http://supervisor/core/api/services/persistent_notification/create" >/dev/null || \
                bashio::log.warning "Could not create Home Assistant notification (non-fatal)."
            bashio::log.info "Done. Please restart Home Assistant to load Wattology ${NEW_VERSION}."
        fi
    fi
fi

# Stay alive idly (~1 MB RAM) so future 1-click Updates in Home Assistant
# automatically start the new container and install the updated payload.
trap 'exit 0' TERM INT
while true; do
    sleep 3600 &
    wait $! || true
done
