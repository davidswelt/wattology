"""Home Assistant Repairs flow prompting the user to restart after Wattology updates."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import voluptuous as vol
from homeassistant.components.repairs import RepairsFlow
from homeassistant.core import HomeAssistant
from homeassistant.helpers import issue_registry as ir

from .const import DOMAIN, INTEGRATION_VERSION

_LOGGER = logging.getLogger(__name__)

RESTART_REQUIRED_ISSUE_ID = "restart_required"
SERVICE_NOTIFY_RESTART_REQUIRED = "notify_restart_required"


def _read_manifest_version(manifest_path: Path) -> str | None:
    """Read `version` from `manifest.json` on disk (run in executor)."""
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        ver = str(data.get("version") or "").strip()
        return ver or None
    except Exception:
        return None


def async_create_restart_required_issue(
    hass: HomeAssistant,
    *,
    installed_version: str,
    running_version: str = INTEGRATION_VERSION,
) -> None:
    """Create a fixable HA Repairs issue asking the user to confirm a Home Assistant restart."""
    new_v = str(installed_version or "").strip() or "new"
    cur_v = str(running_version or INTEGRATION_VERSION).strip()
    ir.async_create_issue(
        hass,
        DOMAIN,
        RESTART_REQUIRED_ISSUE_ID,
        is_fixable=True,
        is_persistent=False,
        severity=ir.IssueSeverity.WARNING,
        translation_key=RESTART_REQUIRED_ISSUE_ID,
        translation_placeholders={
            "running_version": cur_v,
            "installed_version": new_v,
        },
        data={
            "running_version": cur_v,
            "installed_version": new_v,
        },
    )


def async_clear_restart_required_issue(hass: HomeAssistant) -> None:
    """Clear any stale restart-required Repair issue once the updated version is running."""
    try:
        ir.async_delete_issue(hass, DOMAIN, RESTART_REQUIRED_ISSUE_ID)
    except Exception:
        pass


async def async_check_disk_version_mismatch(
    hass: HomeAssistant,
    *,
    manifest_path: Path | None = None,
    running_version: str = INTEGRATION_VERSION,
) -> bool:
    """Raise the restart-required Repair issue if on-disk `manifest.json` differs from loaded version."""
    mpath = manifest_path or (Path(__file__).resolve().parent / "manifest.json")
    disk_ver = await hass.async_add_executor_job(_read_manifest_version, mpath)
    if disk_ver and disk_ver != str(running_version):
        async_create_restart_required_issue(
            hass,
            installed_version=disk_ver,
            running_version=str(running_version),
        )
        return True
    return False


class RestartRequiredRepairFlow(RepairsFlow):
    """Interactive Repair flow: asks the user to confirm before restarting Home Assistant."""

    def __init__(self, data: dict[str, Any] | None = None) -> None:
        super().__init__()
        self._data: dict[str, Any] = dict(data or {})

    async def async_step_init(
        self, user_input: dict[str, str] | None = None
    ) -> Any:
        """Confirm restart with the user, then trigger `homeassistant.restart` only on Submit."""
        if user_input is not None:
            services = getattr(self.hass, "services", None)
            if services is not None and hasattr(services, "async_call"):
                await services.async_call("homeassistant", "restart", blocking=False)
            return self.async_create_entry(title="", data={})

        running_v = str(self._data.get("running_version") or INTEGRATION_VERSION)
        installed_v = str(self._data.get("installed_version") or "new")
        return self.async_show_form(
            step_id="init",
            data_schema=vol.Schema({}),
            description_placeholders={
                "running_version": running_v,
                "installed_version": installed_v,
            },
        )


async def async_create_fix_flow(
    hass: HomeAssistant,
    issue_id: str,
    data: dict[str, str | int | float | None] | None,
) -> RepairsFlow:
    """Create the Repairs fix flow for Wattology issues."""
    if issue_id == RESTART_REQUIRED_ISSUE_ID:
        return RestartRequiredRepairFlow(data)
    return RestartRequiredRepairFlow(data)
