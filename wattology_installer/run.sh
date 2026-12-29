#!/usr/bin/with-contenv bashio
set -euo pipefail

SRC="/opt/wattology"
DEST_ROOT="/homeassistant/custom_components"
DEST="${DEST_ROOT}/wattology"
STAGING="${DEST_ROOT}/.wattology.staging"
BACKUP="${DEST_ROOT}/.wattology.backup"

if [ ! -f "${SRC}/manifest.json" ]; then
    bashio::log.error "Bundled Wattology payload missing at ${SRC}."
    exit 1
fi

NEW_VERSION="$(jq -r '.version // "unknown"' "${SRC}/manifest.json")"
OLD_VERSION="none"
if [ -f "${DEST}/manifest.json" ]; then
    OLD_VERSION="$(jq -r '.version // "unknown"' "${DEST}/manifest.json")"
fi

IS_UP_TO_DATE="$(jq -rn --arg old "${OLD_VERSION}" --arg new "${NEW_VERSION}" '
    def ver: split(".") | map(tonumber? // 0);
    if ($old == "none" or $old == "unknown" or $new == "unknown") then "false"
    elif ($old | ver) >= ($new | ver) then "true"
    else "false"
    end
')"

if [ "${IS_UP_TO_DATE}" = "true" ]; then
    bashio::log.info "Wattology ${OLD_VERSION} (>= ${NEW_VERSION}) is already installed; standing by for future updates."
else
    bashio::log.info "Installing Wattology ${NEW_VERSION} (previous: ${OLD_VERSION}) into ${DEST}..."

    mkdir -p "${DEST_ROOT}"
    rm -rf "${STAGING}" "${BACKUP}"
    cp -a "${SRC}" "${STAGING}"

    # Clean any stray caches if present
    find "${STAGING}" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

    if [ -e "${DEST}" ]; then
        mv "${DEST}" "${BACKUP}"
    fi
    if mv "${STAGING}" "${DEST}"; then
        rm -rf "${BACKUP}"
    else
        bashio::log.error "Failed to swap staged Wattology payload into ${DEST}; rolling back."
        if [ -e "${BACKUP}" ]; then
            mv "${BACKUP}" "${DEST}" || true
        fi
        exit 1
    fi

    bashio::log.info "Wattology ${NEW_VERSION} installed successfully."

    if [ -n "${SUPERVISOR_TOKEN:-}" ]; then
        REPAIR_CREATED="false"
        if [ "${OLD_VERSION}" != "none" ]; then
            REPAIR_PAYLOAD="$(jq -nc --arg ver "${NEW_VERSION}" '{version: $ver}')"
            if curl -fsS --connect-timeout 5 --max-time 15 -X POST \
                -H "Authorization: Bearer ${SUPERVISOR_TOKEN}" \
                -H "Content-Type: application/json" \
                -d "${REPAIR_PAYLOAD}" \
                "http://supervisor/core/api/services/wattology/notify_restart_required" >/dev/null 2>&1; then
                REPAIR_CREATED="true"
                bashio::log.info "Created Home Assistant Repairs issue prompting restart for Wattology ${NEW_VERSION}."
            fi
        fi

        if [ "${REPAIR_CREATED}" != "true" ]; then
            if [ "${OLD_VERSION}" = "none" ]; then
                MSG="Wattology **v${NEW_VERSION}** has been installed to \`custom_components/wattology\`. Restart Home Assistant, then go to **Settings → Devices & Services → Add Integration → Wattology**."
            else
                MSG="Wattology has been updated from **v${OLD_VERSION}** to **v${NEW_VERSION}**. Restart Home Assistant to load the new version."
            fi

            PAYLOAD="$(jq -nc --arg title "Wattology ${NEW_VERSION} Ready" --arg msg "${MSG}" \
                '{notification_id: "wattology_installer", title: $title, message: $msg}')"

            curl -fsS --connect-timeout 5 --max-time 15 -X POST \
                -H "Authorization: Bearer ${SUPERVISOR_TOKEN}" \
                -H "Content-Type: application/json" \
                -d "${PAYLOAD}" \
                "http://supervisor/core/api/services/persistent_notification/create" >/dev/null || \
                bashio::log.warning "Could not create Home Assistant notification (non-fatal)."
        fi
        bashio::log.info "Done. Please restart Home Assistant to load Wattology ${NEW_VERSION}."
    fi
fi

# Notify existing Installer app users to migrate to Home Assistant Marketplace / HACS.
bashio::log.warning "Wattology Installer is deprecated and will not receive updates after v${NEW_VERSION}. Please switch to Home Assistant Marketplace / HACS (https://github.com/davidswelt/wattology)."
if [ -n "${SUPERVISOR_TOKEN:-}" ]; then
    DEP_MSG="The **Wattology Installer** app is deprecated and will not receive updates after **v${NEW_VERSION}**. Wattology can now be installed and updated directly through **Home Assistant Marketplace / HACS**:

1. **Uninstall** the **Wattology Installer** app (your Wattology integration, settings, and learned model will stay completely intact).
2. In **Marketplace / HACS → ⋮ → Custom repositories**, add \`https://github.com/davidswelt/wattology\` as an **Integration**, then click **Download** when future updates are released."

    DEP_PAYLOAD="$(jq -nc --arg title "Wattology Installer Deprecated — Switch to Marketplace / HACS" --arg msg "${DEP_MSG}" \
        '{notification_id: "wattology_installer_deprecated", title: $title, message: $msg}')"

    curl -fsS --connect-timeout 5 --max-time 15 -X POST \
        -H "Authorization: Bearer ${SUPERVISOR_TOKEN}" \
        -H "Content-Type: application/json" \
        -d "${DEP_PAYLOAD}" \
        "http://supervisor/core/api/services/persistent_notification/create" >/dev/null || \
        bashio::log.warning "Could not create deprecation notification (non-fatal)."
fi

# Stay alive idly (~1 MB RAM) so future 1-click Updates in Home Assistant
# automatically start the new container and install the updated payload.
SLEEP_PID=""
trap 'if [ -n "${SLEEP_PID}" ]; then kill "${SLEEP_PID}" 2>/dev/null || true; fi; exit 0' TERM INT
while true; do
    sleep 3600 &
    SLEEP_PID=$!
    wait "${SLEEP_PID}" || true
done
