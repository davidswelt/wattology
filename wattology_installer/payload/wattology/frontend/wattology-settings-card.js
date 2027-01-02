/* Wattology Dashboard Settings Card — native Web Component using HA theme variables. */

class WattologySettingsCard extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this._hass = null;
    this._data = null;
    this._loading = true;
    this._saving = false;
    this._relearning = false;
    this._exporting = false;
    this._exportingEnergy = false;
    this._confirmExport = false;
    this._error = null;
    this._toast = null;
    this._screen = "main"; // "main" | "topology"
    this._overrides = {};
    this._dirtyOverrides = false;
    this._topoDraft = null;
    this._expandedRooms = {};
    this._filterQuery = "";
    this._openDropdown = null;
    this._sensorSearch = "";
    this._pollTimer = null;
    this._topoWarnings = [];
    this._topoValidated = false;
    this._validatingTopo = false;
    this._validateSeq = 0;
    this._validateTimer = null;
    this._darkDraft = null; // {id, name, area, signatures: [{watts_total, phases, watts_by_phase}], dismiss_sig}
    this._darkCaptureIdx = null;
    this._darkCaptureMsg = null;
    this._onDocKeyDown = (e) => {
      if (e.key === "Escape" && (this._openDropdown || this._confirmExport)) {
        this._openDropdown = null;
        this._confirmExport = false;
        this._render();
      }
    };
    this._onDocClick = (e) => {
      if (!this._openDropdown) return;
      const path = e.composedPath ? e.composedPath() : [];
      const insidePicker = path.some(
        (el) =>
          el &&
          el.classList &&
          (el.classList.contains("dropdown") ||
            el.id === "dd-total-btn" ||
            el.id === "dd-phase-btn" ||
            el.id === "dd-circ-btn" ||
            el.id === "dd-metered-btn" ||
            el.id === "dd-dom-btn" ||
            el.id === "dd-dark-trig-btn")
      );
      if (!insidePicker) {
        this._openDropdown = null;
        this._render();
      }
    };
  }

  connectedCallback() {
    document.addEventListener("keydown", this._onDocKeyDown);
    document.addEventListener("click", this._onDocClick);
  }

  setConfig(config) {
    this._config = config || {};
  }

  set hass(hass) {
    const first = !this._hass;
    this._hass = hass;
    if (first && hass) {
      this._fetchConfig();
    }
  }

  disconnectedCallback() {
    document.removeEventListener("keydown", this._onDocKeyDown);
    document.removeEventListener("click", this._onDocClick);
    if (this._pollTimer) {
      clearInterval(this._pollTimer);
      this._pollTimer = null;
    }
    if (this._validateTimer) {
      clearTimeout(this._validateTimer);
      this._validateTimer = null;
    }
  }

  getCardSize() {
    return 10;
  }

  async _fetchConfig(preserveDraft = false) {
    if (!this._hass) return;
    this._loading = !this._data;
    this._error = null;
    this._render();
    try {
      const res = await this._hass.callWS({ type: "wattology/get_config" });
      this._data = res;
      if (!preserveDraft || !this._dirtyOverrides) {
        this._overrides = { ...(res.options.device_overrides || {}) };
        this._dirtyOverrides = false;
      }
      if (!preserveDraft || !this._topoDraft) {
        this._topoDraft = this._makeTopoDraft(res.options);
      }
      // Auto-expand rooms that have active overrides (or first 2 rooms if none)
      if (Object.keys(this._expandedRooms).length === 0) {
        const rooms = res.rooms || [];
        let anyOv = false;
        for (const r of rooms) {
          const hasOv = r.items.some((i) => this._overrides[i.key] !== undefined);
          if (hasOv) anyOv = true;
          this._expandedRooms[r.room] = hasOv;
        }
        if (!anyOv) {
          rooms.slice(0, 2).forEach((r) => {
            this._expandedRooms[r.room] = true;
          });
        }
      }
      this._loading = false;
      this._render();
    } catch (err) {
      this._loading = false;
      const msg = (err && err.message) || String(err);
      this._error =
        msg.toLowerCase().includes("unauthorized")
          ? "Administrator access is required to view or change Wattology settings."
          : msg;
      this._render();
    }
  }

  _makeTopoDraft(opts) {
    const o = opts || {};
    const rawCirc = o.circuit_sensors || {};
    const circuits = {};
    for (const [k, v] of Object.entries(rawCirc)) {
      circuits[k] = Array.isArray(v) ? [...v] : [];
    }
    return {
      total_sensor: o.total_sensor || "",
      phase_sensors: [...(o.phase_sensors || [])],
      circuit_sensors: circuits,
      metered_sensors: [...(o.metered_sensors || [])],
      domains: [...(o.domains || [])],
      kwh_rate: Number(o.kwh_rate ?? 0.2),
    };
  }

  _shortPhaseLabel(id, idx) {
    const low = String(id || "").toLowerCase();
    for (const [suf, lbl] of [
      ["_a", "Phase A"],
      ["_b", "Phase B"],
      ["_c", "Phase C"],
      ["_l1", "L1"],
      ["_l2", "L2"],
      ["_l3", "L3"],
    ]) {
      if (low.endsWith(suf)) return lbl;
    }
    return `Phase ${idx + 1}`;
  }

  async _exportReplayBundle() {
    if (!this._hass || this._exporting) return;
    this._exporting = true;
    this._error = null;
    this._render();
    try {
      const res = await this._hass.callWS({ type: "wattology/export_replay_bundle" });
      const bin = atob(res.content_b64 || "");
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
      const blob = new Blob([bytes], { type: "application/gzip" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = res.filename || "wattology-replay.json.gz";
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      this._exporting = false;
      const kb = ((res.stats?.bytes_gz || bytes.length) / 1024).toFixed(1);
      const ents = res.stats?.history_entities || 0;
      const rows = res.stats?.history_rows || 0;
      this._showToast(
        `Downloaded anonymized bug report (${kb} KB · ${ents} entities · ${rows.toLocaleString()} history rows). Post it to https://groups.google.com/g/wattology-beta or send it by email to the maintainer.`
      );
    } catch (err) {
      this._exporting = false;
      this._error = (err && err.message) || String(err);
      this._render();
    }
  }

  async _exportToEnergyDashboard() {
    if (!this._hass || this._exportingEnergy) return;
    this._exportingEnergy = true;
    this._error = null;
    this._render();
    try {
      const res = await this._hass.callWS({ type: "wattology/export_energy_dashboard" });
      this._data = res;
      this._exportingEnergy = false;
      const added = Array.isArray(res.exported_names) ? res.exported_names : [];
      if (added.length) {
        const preview = added.slice(0, 4).join(", ") + (added.length > 4 ? ` (+${added.length - 4} more)` : "");
        this._showToast(
          `Added ${added.length} sensor${added.length === 1 ? "" : "s"} to Home Assistant's Energy Dashboard: ${preview}.`
        );
      } else {
        this._showToast("All Wattology room & baseline energy sensors are already in the Energy Dashboard.");
      }
    } catch (err) {
      this._exportingEnergy = false;
      this._error = (err && err.message) || String(err);
      this._render();
    }
  }

  async _resetCumulativeEnergy() {
    if (!this._hass || this._saving) return;
    if (!window.confirm("Reset all cumulative room and baseline energy totals to 0 kWh?")) return;
    this._error = null;
    try {
      await this._hass.callWS({ type: "wattology/reset_energy" });
      this._showToast("Reset all cumulative room & baseline energy totals to 0 kWh.");
    } catch (err) {
      this._error = (err && err.message) || String(err);
      this._render();
    }
  }

  _showToast(msg) {
    this._toast = msg;
    this._render();
  }

  async _saveOverrides(relearn = false) {
    if (!this._hass || this._saving) return;
    this._saving = true;
    this._relearning = relearn;
    this._render();
    try {
      const res = await this._hass.callWS({
        type: "wattology/save_overrides",
        overrides: this._overrides,
        relearn,
      });
      this._data = res;
      this._overrides = { ...(res.options.device_overrides || {}) };
      this._dirtyOverrides = false;
      this._saving = false;
      const n = Object.keys(this._overrides).length;
      if (relearn) {
        this._showToast(
          `Saved ${n} clamped override${n === 1 ? "" : "s"} and started re-learning loads in the background…`
        );
        this._startRelearnPoll();
      } else {
        this._showToast(`Saved ${n} wattage override${n === 1 ? "" : "s"}.`);
      }
    } catch (err) {
      this._saving = false;
      this._relearning = false;
      this._error = (err && err.message) || String(err);
      this._render();
    }
  }

  _startRelearnPoll(prevUpdatedArg = null) {
    if (this._pollTimer) clearInterval(this._pollTimer);
    let ticks = 0;
    const prevUpdated = prevUpdatedArg !== null ? prevUpdatedArg : this._data?.topology?.updated_at;
    this._pollTimer = setInterval(async () => {
      ticks += 1;
      try {
        const res = await this._hass.callWS({ type: "wattology/get_config" });
        const curUpdated = res?.topology?.updated_at;
        const finished = (curUpdated && curUpdated !== prevUpdated) || (ticks >= 2 && !res?.learning);
        if (finished || ticks >= 40) {
          clearInterval(this._pollTimer);
          this._pollTimer = null;
          this._relearning = false;
          this._data = res;
          if (!this._dirtyOverrides) {
            this._overrides = { ...(res.options.device_overrides || {}) };
          }
          if (curUpdated && curUpdated !== prevUpdated) {
            this._showToast("Re-learning complete — modeled wattages updated.");
          } else if (res?.status === "error") {
            this._error = "Re-learning failed — check Home Assistant logs for details.";
            this._render();
          } else if (res?.status === "warming_up") {
            this._showToast("Still waiting for enough recorder history to learn loads.");
          } else {
            this._showToast("Re-learning is still running in the background — refresh shortly.");
          }
        }
      } catch (_e) {
        // ignore transient poll errors
      }
    }, 3000);
  }

  async _resetTopology(apply = true) {
    if (!this._hass || this._saving) return;
    const prevUpdated = this._data?.topology?.updated_at || null;
    this._error = null;
    this._saving = true;
    this._render();
    try {
      const res = await this._hass.callWS({
        type: "wattology/reset_topology",
        apply: Boolean(apply),
      });
      this._saving = false;
      const detObj = res.detected || {};
      if (apply) {
        this._data = res;
        this._topoDraft = this._makeTopoDraft(res.options);
      } else {
        this._topoDraft = this._makeTopoDraft({
          ...(this._topoDraft || res.options || {}),
          total_sensor: detObj.total_sensor || "",
          phase_sensors: detObj.phase_sensors || [],
          circuit_sensors: detObj.circuit_sensors || {},
          metered_sensors: detObj.metered_sensors || [],
        });
        this._scheduleValidateTopology(true);
      }
      const nPh = this._topoDraft.phase_sensors.length;
      const nCirc = Object.keys(this._topoDraft.circuit_sensors).length;
      const det = detObj.total_sensor || res.options?.total_sensor || "auto";
      if (apply && res.refit_started) {
        this._relearning = true;
        this._showToast(
          `Re-detected topology (${det}, ${nPh} phase${nPh === 1 ? "" : "s"}${
            nCirc ? ` + ${nCirc} circuit${nCirc === 1 ? "" : "s"}` : ""
          }) — re-learning loads in background…`
        );
        this._startRelearnPoll(prevUpdated);
      } else {
        this._showToast(
          `Re-detected topology (${det}, ${nPh} phase${nPh === 1 ? "" : "s"}${
            nCirc ? ` + ${nCirc} circuit${nCirc === 1 ? "" : "s"}` : ""
          })${apply ? "." : " — click Save to apply."}`
        );
      }
    } catch (err) {
      this._saving = false;
      this._error = (err && err.message) || String(err);
      this._render();
    }
  }

  async _saveTopology() {
    if (!this._hass || this._saving || !this._topoDraft) return;
    const prevUpdated = this._data?.topology?.updated_at || null;
    this._error = null;
    this._saving = true;
    this._render();
    try {
      const res = await this._hass.callWS({
        type: "wattology/save_topology",
        total_sensor: this._topoDraft.total_sensor || "auto",
        phase_sensors: this._topoDraft.phase_sensors || [],
        circuit_sensors: this._topoDraft.circuit_sensors || {},
        metered_sensors: this._topoDraft.metered_sensors || [],
        domains: this._topoDraft.domains || [],
        kwh_rate: Number(this._topoDraft.kwh_rate ?? 0),
      });
      this._data = res;
      this._topoDraft = this._makeTopoDraft(res.options);
      this._saving = false;
      this._screen = "main";
      this._openDropdown = null;
      if (res.refit_started) {
        this._relearning = true;
        this._showToast("Saved Energy Sensors & Settings — re-learning loads in background…");
        this._startRelearnPoll(prevUpdated);
      } else {
        this._showToast("Saved Energy Sensors & Settings (device overrides preserved).");
      }
    } catch (err) {
      this._saving = false;
      this._error = (err && err.message) || String(err);
      this._render();
    }
  }

  _scheduleValidateTopology(immediate = false) {
    if (this._validateTimer) {
      clearTimeout(this._validateTimer);
      this._validateTimer = null;
    }
    const seq = ++this._validateSeq;
    const draft = this._topoDraft;
    const hasChannels = Boolean(
      draft &&
      ((draft.phase_sensors && draft.phase_sensors.length > 0) ||
        Object.keys(draft.circuit_sensors || {}).length > 0)
    );
    if (!this._hass || !draft || !draft.total_sensor || !hasChannels) {
      this._topoWarnings = [];
      this._topoValidated = false;
      this._validatingTopo = false;
      return;
    }
    this._validatingTopo = true;
    this._topoValidated = false;
    const payload = {
      type: "wattology/validate_topology",
      total_sensor: draft.total_sensor,
      phase_sensors: [...(draft.phase_sensors || [])],
      circuit_sensors: draft.circuit_sensors || {},
    };
    this._validateTimer = setTimeout(async () => {
      this._validateTimer = null;
      try {
        const res = await this._hass.callWS(payload);
        if (seq !== this._validateSeq) return;
        this._topoWarnings = Array.isArray(res?.warnings) ? res.warnings.filter(Boolean) : [];
        this._validatingTopo = false;
        this._topoValidated = true;
        this._render();
      } catch (_err) {
        if (seq !== this._validateSeq) return;
        this._validatingTopo = false;
        this._topoValidated = false;
        this._render();
      }
    }, immediate ? 0 : 250);
  }

  _triggerName(eid) {
    if (!eid) return "";
    const found = (this._data?.trigger_entities || []).find((x) => x.entity_id === eid);
    return found ? found.name : eid;
  }

  _formatDarkLoadSigs(dl) {
    const rawSigs = Array.isArray(dl?.signatures) && dl.signatures.length
      ? dl.signatures
      : [{ watts_total: dl?.watts_total, phase_label: dl?.phase_label }];
    const labels = rawSigs.map((s) => String(s.phase_label || "").trim());
    const uniqLabels = Array.from(new Set(labels));
    if (uniqLabels.length <= 1) {
      const wStr = rawSigs.map((s) => `${Math.round(Number(s.watts_total || 0))} W`).join(", ");
      const ph = uniqLabels[0] || "";
      return ph ? `${wStr} · ${ph}` : wStr;
    }
    return rawSigs
      .map((s) => {
        const w = `${Math.round(Number(s.watts_total || 0))} W`;
        const ph = String(s.phase_label || "").trim();
        return ph ? `${w} (${ph})` : w;
      })
      .join(", ");
  }

  async _saveDarkLoad() {
    if (!this._hass || this._saving || !this._darkDraft) return;
    const dr = this._darkDraft;
    const name = String(dr.name || "").trim();
    const area = String(dr.area || "Unassigned").trim() || "Unassigned";
    const minW = Number(this._data?.min_dark_load_watts || 300);
    if (!name) {
      this._error = "Enter a name for the unmetered appliance.";
      this._render();
      return;
    }
    const rawSigs = Array.isArray(dr.signatures) ? dr.signatures : [];
    const cleanSigs = [];
    for (const s of rawSigs) {
      const wt = Number(s?.watts_total || 0);
      if (!Number.isFinite(wt) || wt < minW) {
        this._error = `Each wattage must be at least ${minW} W.`;
        this._render();
        return;
      }
      cleanSigs.push({
        watts_total: wt,
        phases: Array.isArray(s.phases) ? s.phases : [],
        watts_by_phase: s.watts_by_phase && Object.keys(s.watts_by_phase).length ? s.watts_by_phase : {},
      });
    }
    if (!cleanSigs.length) {
      this._error = `Add at least one wattage of ${minW} W or more.`;
      this._render();
      return;
    }
    this._saving = true;
    this._error = null;
    this._render();
    try {
      const primary = cleanSigs[0];
      const payload = {
        type: "wattology/save_dark_load",
        name,
        area,
        watts_total: primary.watts_total,
        phases: primary.phases,
        watts_by_phase: primary.watts_by_phase,
        signatures: cleanSigs,
        start_triggers: Array.isArray(dr.start_triggers) ? dr.start_triggers : [],
      };
      if (dr.id) payload.dark_load_id = dr.id;
      if (dr.dismiss_sig) payload.dismiss_sig = dr.dismiss_sig;
      const res = await this._hass.callWS(payload);
      this._data = res;
      this._darkDraft = null;
      this._darkCaptureIdx = null;
      this._darkCaptureMsg = null;
      this._saving = false;
      const wSummary = cleanSigs.map((s) => `${Math.round(s.watts_total)} W`).join(", ");
      this._showToast(`Saved unmetered appliance "${name}" (${wSummary} · ${area}).`);
    } catch (err) {
      this._saving = false;
      this._error = (err && err.message) || String(err);
      this._render();
    }
  }

  async _deleteDarkLoad(dlId, name) {
    if (!this._hass || this._saving || !dlId) return;
    this._saving = true;
    this._error = null;
    this._render();
    try {
      const res = await this._hass.callWS({
        type: "wattology/delete_dark_load",
        dark_load_id: dlId,
      });
      this._data = res;
      if (this._darkDraft && this._darkDraft.id === dlId) {
        this._darkDraft = null;
      }
      this._saving = false;
      this._showToast(`Removed unmetered appliance "${name || dlId}".`);
    } catch (err) {
      this._saving = false;
      this._error = (err && err.message) || String(err);
      this._render();
    }
  }

  async _dismissDarkHypothesis(sig) {
    if (!this._hass || !sig) return;
    try {
      const res = await this._hass.callWS({
        type: "wattology/dismiss_dark_hypothesis",
        sig,
      });
      this._data = res;
      this._render();
    } catch (err) {
      this._error = (err && err.message) || String(err);
      this._render();
    }
  }

  async _captureDarkLoad(action, idx = 0) {
    if (!this._hass || !this._darkDraft) return;
    const sigs = this._darkDraft.signatures || [];
    const targetIdx = action === "measure" && this._darkCaptureIdx !== null ? this._darkCaptureIdx : idx;
    if (!sigs[targetIdx]) return;
    this._error = null;
    try {
      const res = await this._hass.callWS({
        type: "wattology/capture_dark_load",
        action,
      });
      if (action === "start") {
        this._darkCaptureIdx = targetIdx;
        this._darkCaptureMsg = "Baseline captured. Turn the appliance ON now, wait ~10 s, then click Measure ΔW.";
      } else {
        this._darkCaptureIdx = null;
        if (res && res.ok) {
          sigs[targetIdx].watts_total = Math.round(Number(res.watts_total || 0));
          sigs[targetIdx].phases = Array.isArray(res.phases) ? [...res.phases] : [];
          sigs[targetIdx].watts_by_phase = res.watts_by_phase ? { ...res.watts_by_phase } : {};
          this._darkCaptureMsg = `Captured ${sigs[targetIdx].watts_total} W${res.phase_label ? ` (${res.phase_label})` : ""}.`;
        } else {
          this._darkCaptureMsg = null;
          this._error = (res && res.error) || "Could not measure power jump.";
        }
      }
      this._render();
    } catch (err) {
      this._darkCaptureIdx = null;
      this._error = (err && err.message) || String(err);
      this._render();
    }
  }

  _sensorName(id) {
    const found = (this._data?.power_sensors || []).find((s) => s.entity_id === id);
    return found ? found.name : id || "Auto-detect";
  }

  _esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  _render() {
    const root = this.shadowRoot;
    if (!root) return;

    const styles = `
      <style>
        :host {
          display: block;
          box-sizing: border-box;
          font-family: var(--paper-font-body1_-_font-family, Roboto, system-ui, -apple-system, sans-serif);
          color: var(--primary-text-color, #212121);
        }
        * { box-sizing: border-box; }
        .wrap {
          max-width: 860px;
          margin: 16px auto;
          padding: 0 12px 32px;
        }
        .card {
          background: var(--ha-card-background, var(--card-background-color, #fff));
          border: 1px solid var(--divider-color, rgba(127,127,127,0.22));
          border-radius: var(--ha-card-border-radius, 14px);
          overflow: visible;
          box-shadow: var(--ha-card-box-shadow, 0 2px 8px rgba(0,0,0,0.08));
        }
        .header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 12px;
          padding: 16px 20px;
          border-bottom: 1px solid var(--divider-color, rgba(127,127,127,0.22));
        }
        .header-left {
          display: flex;
          align-items: center;
          gap: 12px;
          min-width: 0;
        }
        .icon-badge {
          width: 34px;
          height: 34px;
          border-radius: 10px;
          background: rgba(var(--rgb-primary-color, 3, 169, 244), 0.14);
          color: var(--primary-color, #03a9f4);
          display: flex;
          align-items: center;
          justify-content: center;
          flex-shrink: 0;
          font-size: 18px;
        }
        .title {
          font-size: 17px;
          font-weight: 600;
          margin: 0;
          line-height: 1.25;
        }
        .subtitle {
          font-size: 12px;
          color: var(--secondary-text-color, #727272);
          margin-top: 2px;
        }
        .body {
          padding: 20px;
          display: flex;
          flex-direction: column;
          gap: 20px;
        }
        .footer {
          padding: 14px 20px;
          border-top: 1px solid var(--divider-color, rgba(127,127,127,0.22));
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 10px;
        }
        .banner {
          padding: 10px 16px;
          border-radius: 10px;
          font-size: 13px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 10px;
          margin-bottom: 14px;
        }
        .banner-info {
          background: rgba(var(--rgb-primary-color, 3, 169, 244), 0.12);
          color: var(--primary-color, #03a9f4);
          border: 1px solid rgba(var(--rgb-primary-color, 3, 169, 244), 0.28);
        }
        .banner-err {
          background: rgba(244, 67, 54, 0.12);
          color: var(--error-color, #db4437);
          border: 1px solid rgba(244, 67, 54, 0.3);
        }
        .topo-box {
          background: var(--secondary-background-color, rgba(127,127,127,0.06));
          border: 1px solid var(--divider-color, rgba(127,127,127,0.22));
          border-radius: 12px;
          padding: 14px 16px;
          display: flex;
          flex-wrap: wrap;
          align-items: flex-start;
          justify-content: space-between;
          gap: 12px;
        }
        .topo-meta {
          font-size: 13px;
          line-height: 1.55;
          min-width: 0;
        }
        .topo-meta code {
          font-family: var(--code-font-family, monospace);
          font-size: 12px;
          padding: 2px 6px;
          border-radius: 6px;
          background: var(--ha-card-background, rgba(127,127,127,0.12));
          border: 1px solid var(--divider-color, rgba(127,127,127,0.2));
        }
        .btn-row {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 8px;
        }
        button {
          font-family: inherit;
          cursor: pointer;
          border-radius: 8px;
          font-size: 13px;
          font-weight: 500;
          padding: 7px 13px;
          border: 1px solid transparent;
          transition: opacity 0.15s, background 0.15s;
        }
        button:disabled { opacity: 0.55; cursor: not-allowed; }
        .btn-primary {
          background: var(--primary-color, #03a9f4);
          color: var(--text-primary-color, #fff);
        }
        .btn-primary:hover:not(:disabled) { opacity: 0.9; }
        .btn-secondary {
          background: var(--secondary-background-color, rgba(127,127,127,0.12));
          color: var(--primary-text-color);
          border-color: var(--divider-color, rgba(127,127,127,0.28));
        }
        .btn-secondary:hover:not(:disabled) { background: rgba(127,127,127,0.2); }
        .btn-accent {
          background: rgba(var(--rgb-primary-color, 3, 169, 244), 0.14);
          color: var(--primary-color, #03a9f4);
          border-color: rgba(var(--rgb-primary-color, 3, 169, 244), 0.35);
        }
        .btn-accent:hover:not(:disabled) { background: rgba(var(--rgb-primary-color, 3, 169, 244), 0.22); }
        .btn-warn {
          background: transparent;
          color: var(--warning-color, #ff9800);
          border-color: rgba(255, 152, 0, 0.45);
        }
        .btn-warn:hover:not(:disabled) { background: rgba(255, 152, 0, 0.12); }
        .btn-ghost {
          background: transparent;
          color: var(--secondary-text-color);
          padding: 6px 10px;
        }
        .btn-ghost:hover { background: rgba(127,127,127,0.12); color: var(--primary-text-color); }
        .sec-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 10px;
        }
        .sec-title { font-size: 15px; font-weight: 600; }
        .sec-sub { font-size: 12px; color: var(--secondary-text-color); margin-top: 2px; }
        .input-box {
          display: flex;
          align-items: center;
          gap: 8px;
          border: 1px solid var(--divider-color, rgba(127,127,127,0.32));
          border-radius: 9px;
          padding: 8px 12px;
          background: var(--primary-background-color, transparent);
        }
        .input-box:focus-within {
          border-color: var(--primary-color, #03a9f4);
          box-shadow: 0 0 0 1px var(--primary-color, #03a9f4);
        }
        .input-box input {
          width: 100%;
          border: none;
          outline: none;
          background: transparent;
          color: var(--primary-text-color);
          font-size: 14px;
          font-family: inherit;
        }
        .room-card {
          border: 1px solid var(--divider-color, rgba(127,127,127,0.22));
          border-radius: 11px;
          overflow: hidden;
        }
        .room-hdr {
          width: 100%;
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 10px 14px;
          background: var(--secondary-background-color, rgba(127,127,127,0.06));
          border: none;
          border-radius: 0;
          color: var(--primary-text-color);
          text-align: left;
        }
        .room-hdr:hover { background: rgba(127,127,127,0.12); }
        .room-left { display: flex; align-items: center; gap: 8px; }
        .pill {
          font-size: 11px;
          padding: 2px 8px;
          border-radius: 999px;
          background: rgba(var(--rgb-primary-color, 3, 169, 244), 0.16);
          color: var(--primary-color, #03a9f4);
          font-weight: 600;
        }
        .dev-row {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 10px;
          padding: 10px 14px;
          border-top: 1px solid var(--divider-color, rgba(127,127,127,0.16));
        }
        .dev-name { font-size: 14px; font-weight: 500; }
        .dev-sub { font-size: 12px; color: var(--secondary-text-color); margin-top: 2px; }
        .dev-ctrl { display: flex; align-items: center; gap: 6px; }
        .w-input {
          width: 124px;
          padding: 5px 10px;
        }
        .w-input.clamped {
          border-color: var(--primary-color, #03a9f4);
          background: rgba(var(--rgb-primary-color, 3, 169, 244), 0.06);
        }
        .w-input input { text-align: right; font-variant-numeric: tabular-nums; }
        .unit { font-size: 12px; color: var(--secondary-text-color); flex-shrink: 0; }
        .clear-btn {
          width: 26px;
          height: 26px;
          padding: 0;
          display: inline-flex;
          align-items: center;
          justify-content: center;
          border-radius: 6px;
          background: transparent;
          color: var(--secondary-text-color);
        }
        .clear-btn:hover { background: rgba(127,127,127,0.16); color: var(--primary-text-color); }
        .field { display: flex; flex-direction: column; gap: 6px; position: relative; }
        .field label { font-size: 12px; font-weight: 500; color: var(--secondary-text-color); }
        .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; }
        .chips { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
        .chip {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          padding: 4px 8px 4px 10px;
          border-radius: 999px;
          font-size: 12px;
          background: var(--secondary-background-color, rgba(127,127,127,0.12));
          border: 1px solid var(--divider-color, rgba(127,127,127,0.24));
        }
        .chip button {
          padding: 0;
          width: 18px;
          height: 18px;
          border-radius: 999px;
          background: transparent;
          color: var(--secondary-text-color);
          font-size: 13px;
          line-height: 1;
        }
        .chip button:hover { background: rgba(127,127,127,0.24); }
        .dropdown {
          position: absolute;
          left: 0;
          right: 0;
          top: 100%;
          margin-top: 4px;
          z-index: 30;
          background: var(--ha-card-background, var(--card-background-color, #fff));
          border: 1px solid var(--divider-color, rgba(127,127,127,0.35));
          border-radius: 10px;
          box-shadow: 0 8px 24px rgba(0,0,0,0.22);
          max-height: 220px;
          overflow-y: auto;
        }
        .modal-backdrop {
          position: fixed;
          inset: 0;
          z-index: 999;
          background: rgba(0,0,0,0.55);
          display: flex;
          align-items: center;
          justify-content: center;
          padding: 16px;
        }
        .modal-box {
          width: 100%;
          max-width: 500px;
          background: var(--ha-card-background, var(--card-background-color, #fff));
          color: var(--primary-text-color);
          border: 1px solid var(--divider-color, rgba(127,127,127,0.3));
          border-radius: 14px;
          box-shadow: 0 16px 40px rgba(0,0,0,0.35);
          padding: 18px 20px;
          display: flex;
          flex-direction: column;
          gap: 12px;
        }
        .modal-title { font-size: 16px; font-weight: 600; display: flex; align-items: center; gap: 8px; }
        .modal-sec-hdr { font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: var(--secondary-text-color); margin-bottom: 4px; }
        .modal-list { margin: 0; padding-left: 18px; font-size: 13px; line-height: 1.5; }
        .modal-list li { margin-bottom: 3px; }
        .privacy-warn {
          font-size: 12.5px;
          line-height: 1.45;
          padding: 10px 12px;
          border-radius: 8px;
          background: rgba(255, 152, 0, 0.12);
          border: 1px solid rgba(255, 152, 0, 0.35);
        }
        .modal-actions {
          display: flex;
          justify-content: flex-end;
          gap: 8px;
          margin-top: 4px;
        }
        .dd-item {
          width: 100%;
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 10px;
          padding: 8px 12px;
          background: transparent;
          border: none;
          border-bottom: 1px solid var(--divider-color, rgba(127,127,127,0.12));
          border-radius: 0;
          text-align: left;
          color: var(--primary-text-color);
          font-size: 13px;
        }
        .dd-item:hover { background: rgba(127,127,127,0.12); }
        .dd-sub { font-size: 11px; font-family: monospace; color: var(--secondary-text-color); }
        .muted { color: var(--secondary-text-color); font-size: 13px; }
        .circ-row {
          width: 100%;
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 8px;
          padding: 8px 10px;
          border-radius: 8px;
          background: var(--secondary-background-color, rgba(127,127,127,0.08));
          border: 1px solid var(--divider-color, rgba(127,127,127,0.2));
        }
        .phase-pill {
          padding: 3px 9px;
          border-radius: 999px;
          font-size: 11px;
          font-weight: 500;
          border: 1px solid var(--divider-color, rgba(127,127,127,0.3));
          background: transparent;
          color: var(--secondary-text-color);
        }
        .phase-pill.active {
          background: rgba(var(--rgb-primary-color, 3, 169, 244), 0.18);
          border-color: var(--primary-color, #03a9f4);
          color: var(--primary-color, #03a9f4);
          font-weight: 600;
        }
      </style>
    `;

    if (this._loading) {
      root.innerHTML = `${styles}<div class="wrap"><div class="card"><div class="body"><div class="muted">Loading Wattology settings…</div></div></div></div>`;
      return;
    }

    if (!this._data) {
      root.innerHTML = `${styles}<div class="wrap"><div class="card"><div class="body" style="gap:12px">
        <div class="banner banner-err"><span>${this._esc(this._error || "Unable to load Wattology settings.")}</span></div>
        <div><button type="button" id="retry-load" class="btn-secondary">Retry</button></div>
      </div></div></div>`;
      root.getElementById("retry-load")?.addEventListener("click", () => this._fetchConfig());
      return;
    }

    const d = this._data || {};
    const topo = d.topology || {};
    const opts = d.options || {};
    const ovCount = Object.keys(this._overrides || {}).length;

    const curPhases = opts.phase_sensors || [];
    const curCircuits = Object.keys(opts.circuit_sensors || {});
    let channelsSummary = "Auto-detect";
    if (curPhases.length && curCircuits.length) {
      channelsSummary = `${curPhases.length} phase${curPhases.length === 1 ? "" : "s"} + ${curCircuits.length} circuit${curCircuits.length === 1 ? "" : "s"}`;
    } else if (curPhases.length) {
      const phLabels = curPhases.map((id, idx) => this._shortPhaseLabel(id, idx)).join(", ");
      channelsSummary = `${curPhases.length} phase${curPhases.length === 1 ? "" : "s"} (${phLabels})`;
    } else if (curCircuits.length) {
      channelsSummary = `${curCircuits.length} circuit${curCircuits.length === 1 ? "" : "s"}`;
    } else if (opts.total_sensor) {
      channelsSummary = "Single meter (1 channel)";
    }

    const toastHtml = this._toast
      ? `<div class="banner banner-info"><span>${this._esc(this._toast)}</span><button id="toast-x" class="btn-ghost" style="padding:2px 6px">✕</button></div>`
      : "";
    const errHtml = this._error
      ? `<div class="banner banner-err"><span>${this._esc(this._error)}</span><button id="err-x" class="btn-ghost" style="padding:2px 6px">✕</button></div>`
      : "";

    if (this._screen === "main") {
      const r2Text = topo.r2 !== null && topo.r2 !== undefined ? `R² ${topo.r2}` : "";
      const maeText = topo.mae !== null && topo.mae !== undefined ? `±${Math.round(topo.mae)} W` : "";
      const modelSub = [
        topo.active_loads ? `${topo.active_loads} learned loads` : null,
        topo.baseline_total ? `Baseline ${Math.round(topo.baseline_total)} W` : null,
        r2Text,
        maeText,
      ]
        .filter(Boolean)
        .join(" · ");

      const q = (this._filterQuery || "").trim().toLowerCase();
      const roomsHtml = (d.rooms || [])
        .map((r) => {
          const filtered = q
            ? r.items.filter(
                (i) =>
                  i.name.toLowerCase().includes(q) ||
                  r.room.toLowerCase().includes(q) ||
                  i.key.toLowerCase().includes(q)
              )
            : r.items;
          if (!filtered.length) return "";
          const open = q ? true : !!this._expandedRooms[r.room];
          const roomOv = r.items.filter((i) => this._overrides[i.key] !== undefined).length;
          return `
            <div class="room-card">
              <button type="button" class="room-hdr" data-room="${this._esc(r.room)}">
                <div class="room-left">
                  <span style="font-weight:600;font-size:14px">${this._esc(r.room)}</span>
                  <span class="muted" style="font-size:12px">(${filtered.length})</span>
                  ${roomOv ? `<span class="pill">${roomOv} clamped</span>` : ""}
                </div>
                <span style="font-size:12px;color:var(--secondary-text-color)">${open ? "▲" : "▼"}</span>
              </button>
              ${
                open
                  ? filtered
                      .map((item) => {
                        const ov = this._overrides[item.key];
                        const isClamped = ov !== undefined;
                        return `
                          <div class="dev-row">
                            <div style="min-width:0;flex:1">
                              <div class="dev-name">
                                ${this._esc(item.name)}
                                ${
                                  item.thermostatic
                                    ? `<span style="display:inline-block;font-size:11px;font-weight:500;padding:1px 7px;border-radius:999px;background:rgba(245,158,11,.15);color:var(--warning-color,#b45309);margin-left:6px;vertical-align:middle" title="Detected as a thermostatically cycling load (heats on turn-ON, then cycles ON/OFF while the switch stays ON)">Thermostatic</span>`
                                    : ""
                                }
                              </div>
                              ${
                                item.subtext
                                  ? `<div class="dev-sub" style="margin-top:2px;line-height:1.4;${item.subtext.includes(".") && !item.subtext.includes(",") ? "font-family:monospace;font-size:11px" : ""}">${this._esc(item.subtext)}</div>`
                                  : ""
                              }
                              <div class="dev-sub">
                                ${
                                  item.inferred > 0
                                    ? item.ci95 != null && item.ci95 > 0
                                      ? item.inferred < item.ci95
                                        ? `${item.thermostatic ? "Avg" : "Modeled"}: ${Math.round(item.inferred)} W <span title="95% confidence interval (clamped at 0 W)">(0–${Math.round(item.inferred + item.ci95)} W, 95% CI)</span>`
                                        : `${item.thermostatic ? "Avg" : "Modeled"}: ${Math.round(item.inferred)} ± ${item.ci95 < 1 ? "<1" : Math.round(item.ci95)} W <span title="95% confidence interval">(95% CI)</span>`
                                      : `${item.thermostatic ? "Avg" : "Modeled"}: ${Math.round(item.inferred)} W`
                                    : "Not yet observed"
                                }
                                ${
                                  item.thermostatic && item.peak_watts
                                    ? ` · <span title="Peak heating power observed at turn-ON and estimated average duty cycle">Peak: ~${Math.round(item.peak_watts)} W${item.duty_cycle ? ` (${Math.round(item.duty_cycle * 100)}% duty)` : ""}</span>`
                                    : ""
                                }
                                ${isClamped ? ` · <strong style="color:var(--primary-color)">Clamped</strong>` : ""}
                              </div>
                            </div>
                            <div class="dev-ctrl">
                              <div class="input-box w-input ${isClamped ? "clamped" : ""}" title="${item.thermostatic ? "Override effective average wattage used for energy and live estimates (leave blank for auto)" : "Override modeled wattage (leave blank for auto)"}">
                                <input type="number" min="0" max="20000" step="1"
                                  placeholder="Auto"
                                  value="${isClamped ? ov : ""}"
                                  data-ov="${this._esc(item.key)}" />
                                <span class="unit">W</span>
                              </div>
                              ${
                                isClamped
                                  ? `<button type="button" class="clear-btn" data-clear="${this._esc(item.key)}" title="Revert to modeled">✕</button>`
                                  : `<span style="width:26px"></span>`
                              }
                            </div>
                          </div>
                        `;
                      })
                      .join("")
                  : ""
              }
            </div>
          `;
        })
        .join("");

      const rateVal = Number(d.options?.kwh_rate ?? 0.2);
      const meteredCount = (opts.metered_sensors || []).length;
      const domainCount = (opts.domains || []).length;
      const meteredSummary = meteredCount
        ? `${meteredCount} directly metered consumer${meteredCount === 1 ? "" : "s"}`
        : "No directly metered consumers";
      const domainSummary = `${domainCount} tracked domain${domainCount === 1 ? "" : "s"}`;

      const warnings = Array.isArray(d.warnings) ? d.warnings.filter(Boolean) : [];
      const warningsHtml = warnings.length
        ? `<div style="border:1px solid rgba(245,158,11,.45);background:rgba(245,158,11,.10);border-radius:10px;padding:10px 14px;font-size:13px;line-height:1.45;display:flex;flex-direction:column;gap:6px">
            <div style="font-weight:600;color:var(--warning-color, #b45309)">⚠️ Sensor &amp; Fit Warnings</div>
            ${warnings.map((w) => `<div>• ${this._esc(w)}</div>`).join("")}
          </div>`
        : "";

      root.innerHTML = `
        ${styles}
        <div class="wrap">
          ${toastHtml}
          ${errHtml}
          <div class="card">
            <div class="header">
              <div class="header-left">
                <div class="icon-badge">⚡</div>
                <div>
                  <h1 class="title">Wattology Settings${d.version ? ` <span style="font-size:12px;font-weight:500;color:var(--secondary-text-color);margin-left:6px">v${this._esc(d.version)}</span>` : ""}</h1>
                  <div class="subtitle">${this._esc(modelSub || "Ready")}</div>
                </div>
              </div>
            </div>

            <div class="body">
              <div class="topo-box">
                <div class="topo-meta">
                  <div style="font-weight:600;margin-bottom:4px">Energy Sensors</div>
                  <div><strong>Channels:</strong> ${this._esc(channelsSummary)}</div>
                  <div style="display:flex;flex-wrap:wrap;gap:4px 14px;margin-top:2px">
                    <span><strong>Total:</strong> <code>${this._esc(opts.total_sensor || "auto")}</code></span>
                    <span><strong>Tariff:</strong> ${rateVal.toFixed(3)} ${this._esc(d.currency || "")}/kWh</span>
                  </div>
                  <div style="display:flex;flex-wrap:wrap;gap:4px 14px;margin-top:2px;color:var(--secondary-text-color)">
                    <span>${this._esc(meteredSummary)}</span>
                    <span>·</span>
                    <span>${this._esc(domainSummary)}</span>
                  </div>
                </div>
                <div class="btn-row">
                  <button type="button" id="open-topo" class="btn-secondary" title="Configure whole-house meter, phase/circuit sensors, tracked domains, and electricity tariff">Configure</button>
                  <button type="button" id="reset-topo" class="btn-warn" ${this._saving ? "disabled" : ""} title="Re-detect energy sensors &amp; defaults (keeps all device wattage overrides)">Reset &amp; Re-Detect</button>
                  <button type="button" id="reset-energy-btn" class="btn-secondary" ${this._saving ? "disabled" : ""} title="Reset all cumulative room and baseline kWh totals to 0">↺ Reset Energy</button>
                  ${
                    d.energy_dashboard && d.energy_dashboard.available && d.energy_dashboard.exportable_count > 0
                      ? d.energy_dashboard.remaining_count > 0
                        ? `<button type="button" id="export-energy-dash" class="btn-secondary" ${this._exportingEnergy ? "disabled" : ""} title="Append Wattology's room &amp; baseline kWh sensors to Home Assistant's Energy Dashboard (Individual Devices) without modifying existing entries">
                            ${this._exportingEnergy ? "⏳ Adding…" : `⚡ Add to Energy Dashboard (${d.energy_dashboard.remaining_count})`}
                          </button>`
                        : `<button type="button" class="btn-ghost" disabled title="All Wattology room &amp; baseline kWh sensors are already in Home Assistant's Energy Dashboard">✓ In Energy Dashboard</button>`
                      : ""
                  }
                </div>
              </div>
              ${warningsHtml}

              <div style="display:flex;flex-direction:column;gap:12px">
                <div class="sec-header">
                  <div>
                    <div class="sec-title">Device Power</div>
                    <div class="sec-sub">Clamp known devices to fixed wattages. Leave blank to use the modeled value.</div>
                    ${
                      (d.uncertain_devices || []).length
                        ? `<div class="sec-sub" style="margin-top:4px;color:var(--primary-color)">More data needed from: ${this._esc(
                            (d.uncertain_devices || []).join(", ")
                          )}</div>`
                        : ""
                    }
                  </div>
                  <button type="button" id="relearn-btn" class="btn-accent" ${this._saving || this._relearning ? "disabled" : ""} title="Save clamped wattages and re-fit the remaining loads from history (runs in background)">
                    ${this._relearning ? "⏳ Learning…" : "✨ Learn Loads"}
                  </button>
                </div>

                <div class="input-box">
                  <span class="muted">🔍</span>
                  <input id="filter-inp" type="text" value="${this._esc(this._filterQuery)}" placeholder="Filter devices or rooms…" />
                  ${this._filterQuery ? `<button type="button" id="clear-filter" class="clear-btn">✕</button>` : ""}
                </div>

                <div style="display:flex;flex-direction:column;gap:10px">
                  ${roomsHtml || `<div class="muted" style="text-align:center;padding:24px 0">No matching devices found.</div>`}
                </div>

                ${(() => {
                  const darkLoads = Array.isArray(d.dark_loads) ? d.dark_loads : [];
                  const collisions = Array.isArray(d.dark_load_collisions) ? d.dark_load_collisions : [];
                  const hyps = Array.isArray(d.hypothesized_dark_loads) ? d.hypothesized_dark_loads : [];
                  const availAreas = Array.isArray(d.available_areas) && d.available_areas.length ? d.available_areas : ["Unassigned"];
                  const mainPhases = (opts.phase_sensors || []).filter((p) => p && !String(p).startsWith("virtual:"));
                  const minW = Number(d.min_dark_load_watts || 300);
                  const dr = this._darkDraft;

                  const collHtml = collisions.length
                    ? `<div style="border:1px solid rgba(245,158,11,.45);background:rgba(245,158,11,.10);border-radius:8px;padding:8px 12px;font-size:12.5px;line-height:1.4">
                        ${collisions.map((c) => `<div>⚠️ ${this._esc(c.message)}</div>`).join("")}
                      </div>`
                    : "";

                  const listHtml = darkLoads.length
                    ? darkLoads
                        .map((dl) => {
                          const dotColor = dl.active ? "var(--success-color, #16a34a)" : "var(--secondary-text-color, #9e9e9e)";
                          const statusTxt = dl.active ? `Active · ${Math.round(dl.watts_live)} W` : "Idle";
                          const sigTxt = this._formatDarkLoadSigs(dl);
                          const trigList = Array.isArray(dl.start_triggers) ? dl.start_triggers : [];
                          const trigTxt = trigList.length
                            ? ` · Trigger: ${trigList.map((t) => this._triggerName(t)).join(", ")}`
                            : "";
                          return `
                            <div class="dev-row" style="border:1px solid var(--divider-color,rgba(127,127,127,0.22));border-radius:10px;padding:10px 12px">
                              <div style="min-width:0;flex:1">
                                <div class="dev-name" style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
                                  <span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${dotColor}" title="${this._esc(statusTxt)}"></span>
                                  <span>${this._esc(dl.name)}</span>
                                  <span class="muted" style="font-size:12px;font-weight:400">· ${this._esc(dl.area)}</span>
                                </div>
                                <div class="dev-sub" style="margin-top:2px">
                                  ${this._esc(sigTxt)} · ${this._esc(statusTxt)}${this._esc(trigTxt)}${dl.entity_id ? ` · <code>${this._esc(dl.entity_id)}</code>` : ""}
                                </div>
                              </div>
                              <div class="btn-row">
                                <button type="button" class="btn-secondary" style="padding:5px 10px;font-size:12px" data-edit-dark="${this._esc(dl.id)}">Edit</button>
                                <button type="button" class="clear-btn" data-del-dark="${this._esc(dl.id)}" data-del-dark-name="${this._esc(dl.name)}" title="Delete unmetered appliance">✕</button>
                              </div>
                            </div>
                          `;
                        })
                        .join("")
                    : `<div class="muted" style="font-size:13px">No unmetered appliances configured yet. Add loads not controlled by Home Assistant (e.g., Dishwasher, Oven, Kettle ≥ ${minW} W) so Wattology creates virtual on/off entities and attributes them to rooms.</div>`;

                  const hypHtml = hyps.length
                    ? `<div style="display:flex;flex-direction:column;gap:6px;padding-top:6px;border-top:1px dashed var(--divider-color,rgba(127,127,127,0.26))">
                        <div style="font-size:12.5px;font-weight:600;color:var(--secondary-text-color)">🔍 Observed in the last hour</div>
                        ${hyps
                          .map((h) => {
                            const durM = Math.max(1, Math.round(Number(h.duration_s || 0) / 60));
                            const agoM = Math.max(1, Math.round(Number(h.last_seen_ago_s || 0) / 60));
                            const whenTxt = h.active_now ? `Active now (${durM} min)` : `${agoM} min ago · ${durM} min`;
                            const occTxt = h.pulse_count
                              ? ` · ${h.pulse_count} pulses`
                              : h.occurrences > 1
                              ? ` · ${h.occurrences} pulses`
                              : "";
                            const assocHint = h.likely_device_name
                              ? `<div class="muted" style="font-size:11.5px;margin-top:2px">↳ Often runs while ${this._esc(h.likely_device_name)} is on</div>`
                              : "";
                            return `
                              <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:13px;padding:6px 10px;border-radius:8px;background:rgba(var(--rgb-primary-color,3,169,244),0.07)">
                                <div>
                                  <strong>~${Math.round(h.watts_total)} W</strong>${h.phase_label ? ` · ${this._esc(h.phase_label)}` : ""}
                                  <span class="muted" style="margin-left:6px">${this._esc(whenTxt)}${this._esc(occTxt)}</span>
                                  ${assocHint}
                                </div>
                                <div class="btn-row">
                                  <button type="button" class="btn-secondary" style="padding:4px 9px;font-size:12px" data-track-hyp="${this._esc(h.sig)}">+ Track</button>
                                  <button type="button" class="clear-btn" data-dismiss-hyp="${this._esc(h.sig)}" title="Dismiss for 24 h">✕</button>
                                </div>
                              </div>
                            `;
                          })
                          .join("")}
                      </div>`
                    : "";

                  const editorHtml = dr
                    ? `<div style="border:1px solid var(--primary-color,#03a9f4);border-radius:10px;padding:12px 14px;display:flex;flex-direction:column;gap:10px;background:rgba(var(--rgb-primary-color,3,169,244),0.04)">
                        <div style="font-weight:600;font-size:13.5px">${dr.id ? "Edit Unmetered Appliance" : "Add Unmetered Appliance"}</div>
                        ${
                          dr.dismiss_sig && darkLoads.length
                            ? `<div class="field">
                                <label>Track as</label>
                                <div class="input-box">
                                  <select id="dark-append-sel" style="width:100%;border:none;background:transparent;color:var(--primary-text-color);font-size:13px;outline:none">
                                    <option value="" ${!dr.id ? "selected" : ""}>New appliance</option>
                                    ${darkLoads
                                      .map(
                                        (dl) =>
                                          `<option value="${this._esc(dl.id)}" ${dr.id === dl.id ? "selected" : ""}>Add wattage to ${this._esc(dl.name)} (${this._esc(dl.area)})</option>`
                                      )
                                      .join("")}
                                  </select>
                                </div>
                              </div>`
                            : ""
                        }
                        <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px">
                          <div class="field">
                            <label>Name</label>
                            <div class="input-box"><input id="dark-inp-name" type="text" placeholder="e.g., Dishwasher, Oven" value="${this._esc(dr.name || "")}" /></div>
                          </div>
                          <div class="field">
                            <label>Room / Area</label>
                            <div class="input-box">
                              <input id="dark-inp-area" list="wattology-areas-list" type="text" placeholder="Kitchen" value="${this._esc(dr.area || "Unassigned")}" />
                              <datalist id="wattology-areas-list">
                                ${availAreas.map((a) => `<option value="${this._esc(a)}"></option>`).join("")}
                              </datalist>
                            </div>
                          </div>
                        </div>
                        <div style="display:flex;flex-direction:column;gap:8px">
                          <label style="font-size:12px;font-weight:500;color:var(--secondary-text-color)">${(dr.signatures || []).length > 1 ? `Wattages (min ${minW} W each)` : `Power (min ${minW} W)`}</label>
                          ${(dr.signatures || [])
                            .map((sig, sIdx) => {
                              const isCap = this._darkCaptureIdx === sIdx;
                              return `
                                <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:center">
                                  <div class="input-box" style="flex:0 0 140px">
                                    <input data-dark-watts="${sIdx}" type="number" min="${minW}" max="50000" step="10" value="${sig.watts_total ? Math.round(sig.watts_total) : ""}" placeholder="2000" />
                                    <span class="unit">W</span>
                                  </div>
                                  ${
                                    mainPhases.length
                                      ? `<div class="chips" style="flex:1;min-width:140px">
                                          ${mainPhases
                                            .map((pid, idx) => {
                                              const on = (sig.phases || []).includes(pid);
                                              return `<button type="button" class="phase-pill ${on ? "active" : ""}" data-dark-phase="${this._esc(pid)}" data-dark-sig-idx="${sIdx}" title="${this._esc(pid)}">${this._esc(this._shortPhaseLabel(pid, idx))}</button>`;
                                            })
                                            .join("")}
                                        </div>`
                                      : ""
                                  }
                                  <div style="display:flex;align-items:center;gap:6px">
                                    ${
                                      isCap
                                        ? `<button type="button" data-dark-cap-measure="${sIdx}" class="btn-accent" style="padding:6px 10px;font-size:12px">📏 Measure ΔW</button>`
                                        : `<button type="button" data-dark-cap-start="${sIdx}" class="btn-secondary" style="padding:6px 10px;font-size:12px" title="Snapshot current power, turn the appliance ON, and auto-measure its exact wattage and phase">🎯 Capture Live</button>`
                                    }
                                    ${
                                      (dr.signatures || []).length > 1
                                        ? `<button type="button" class="clear-btn" data-dark-rm-sig="${sIdx}" title="Remove wattage">✕</button>`
                                        : ""
                                    }
                                  </div>
                                </div>
                              `;
                            })
                            .join("")}
                          <div>
                            <button type="button" id="dark-add-sig" class="btn-ghost" style="color:var(--primary-color);padding:2px 4px;font-size:12.5px">+ Add wattage</button>
                          </div>
                        </div>
                        ${(() => {
                          const curTrigs = Array.isArray(dr.start_triggers) ? dr.start_triggers : [];
                          const allTrigs = Array.isArray(d.trigger_entities) ? d.trigger_entities : [];
                          const remTrigs = allTrigs.filter((x) => !curTrigs.includes(x.entity_id));
                          const tq = (this._sensorSearch || "").toLowerCase();
                          const filteredTrigs = (
                            tq
                              ? remTrigs.filter(
                                  (x) =>
                                    x.name.toLowerCase().includes(tq) ||
                                    x.entity_id.toLowerCase().includes(tq)
                                )
                              : remTrigs
                          ).slice(0, 40);
                          return `
                            <div class="field">
                              <label>Start trigger(s) (optional — script, button, relay, or switch)</label>
                              <div class="input-box" style="flex-direction:column;align-items:flex-start;gap:6px">
                                <div class="chips">
                                  ${
                                    curTrigs
                                      .map(
                                        (tid) => `
                                        <span class="chip">
                                          <span>⚡ ${this._esc(this._triggerName(tid))}</span>
                                          <button type="button" data-rm-dark-trig="${this._esc(tid)}">×</button>
                                        </span>
                                      `
                                      )
                                      .join("") || `<span class="muted" style="font-size:12px">None (detected purely from power; manual starts always work)</span>`
                                  }
                                </div>
                                ${
                                  remTrigs.length
                                    ? `<button type="button" id="dd-dark-trig-btn" class="btn-ghost" style="color:var(--primary-color);padding:2px 4px;font-size:12.5px">+ Add start trigger</button>`
                                    : ""
                                }
                              </div>
                              <div class="dev-sub">Helps disambiguate colliding wattages when started via HA. Appliance is still detected automatically if switched on manually.</div>
                              ${
                                this._openDropdown === "dark_trig"
                                  ? `
                                  <div class="dropdown">
                                    <div style="padding:8px;border-bottom:1px solid var(--divider-color,rgba(127,127,127,0.2))">
                                      <input id="dd-dark-trig-search" type="text" value="${this._esc(this._sensorSearch)}" placeholder="Search scripts, buttons, switches…"
                                        style="width:100%;padding:6px 8px;border-radius:6px;border:1px solid var(--divider-color,rgba(127,127,127,0.3));background:transparent;color:var(--primary-text-color);outline:none" />
                                    </div>
                                    ${
                                      filteredTrigs.length
                                        ? filteredTrigs
                                            .map(
                                              (t) => `
                                              <button type="button" class="dd-item" data-add-dark-trig="${this._esc(t.entity_id)}">
                                                <div><div>${this._esc(t.name)}</div><div class="dd-sub">${this._esc(t.entity_id)}</div></div>
                                                <span class="dd-sub">${this._esc(t.domain)}</span>
                                              </button>
                                            `
                                            )
                                            .join("")
                                        : `<div class="muted" style="padding:10px 12px;font-size:12px">No matching entities</div>`
                                    }
                                  </div>
                                `
                                  : ""
                              }
                            </div>
                          `;
                        })()}
                        ${this._darkCaptureMsg ? `<div style="font-size:12.5px;color:var(--primary-color)">${this._esc(this._darkCaptureMsg)}</div>` : ""}
                        <div class="btn-row" style="justify-content:flex-end">
                          <button type="button" id="dark-cancel" class="btn-ghost">Cancel</button>
                          <button type="button" id="dark-save" class="btn-primary" ${this._saving ? "disabled" : ""}>${this._saving ? "Saving…" : "Save Appliance"}</button>
                        </div>
                      </div>`
                    : "";

                  return `
                    <div style="display:flex;flex-direction:column;gap:10px;margin-top:6px;padding:12px 14px;border:1px solid var(--divider-color,rgba(127,127,127,0.22));border-radius:12px">
                      <div class="sec-header">
                        <div>
                          <div class="sec-title">Unmetered Appliances</div>
                          <div class="sec-sub">Loads not controlled by Home Assistant (≥ ${minW} W) tracked live from unexplained power as virtual HA sensors.</div>
                        </div>
                        ${
                          !dr
                            ? `<button type="button" id="add-dark-btn" class="btn-secondary">+ Add Appliance</button>`
                            : ""
                        }
                      </div>
                      ${collHtml}
                      ${editorHtml}
                      <div style="display:flex;flex-direction:column;gap:8px">${listHtml}</div>
                      ${hypHtml}
                    </div>
                  `;
                })()}
              </div>
            </div>

            <div class="footer">
              <div class="btn-row">
                <button type="button" id="export-replay" class="btn-secondary" ${this._exporting ? "disabled" : ""} title="Download an anonymized .json.gz snapshot of states, history, and fitted topology/model for bug reports (no names or GPS)">
                  ${this._exporting ? "⏳ Exporting…" : "⬇ Export Debug Snapshot"}
                </button>
                <span class="muted" id="ov-count-label">
                  ${ovCount} device${ovCount === 1 ? "" : "s"} clamped${this._dirtyOverrides ? " · unsaved changes" : ""}
                </span>
              </div>
              <div class="btn-row">
                <button type="button" id="save-ov" class="btn-primary" ${this._saving ? "disabled" : ""}>
                  ${this._saving ? "Saving…" : "Save Overrides"}
                </button>
              </div>
            </div>
          </div>
          ${this._confirmExport ? `
            <div class="modal-backdrop" id="export-modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="export-modal-title">
              <div class="modal-box">
                <div class="modal-title" id="export-modal-title">⚠️ Privacy Notice — Export Bug Report</div>
                <div>
                  <div class="modal-sec-hdr">Included in the file (.json.gz)</div>
                  <ul class="modal-list">
                    <li>Anonymized entity states, area/device groupings, and power history</li>
                    <li>Fitted meter topology, channel verification, regression metrics (R²/MAE), and learned wattage model</li>
                    <li>Wattology settings (meter roles, clamped overrides) and Home Assistant timezone/currency</li>
                  </ul>
                </div>
                <div>
                  <div class="modal-sec-hdr">Removed / Anonymized</div>
                  <ul class="modal-list">
                    <li>All real entity IDs, device IDs, friendly names, and room/area names (replaced with aliases like <code>light.ent_001</code>, <code>Area 01</code>)</li>
                    <li>GPS coordinates (latitude/longitude), IP addresses, tokens, and unrelated attributes</li>
                  </ul>
                </div>
                <div class="privacy-warn">
                  <strong>Heads up:</strong> Timestamps and on/off activity patterns remain in the snapshot so we can reproduce your power curve. Only share this file with people you trust to help debug Wattology. To report a bug, post it to the <a href="https://groups.google.com/g/wattology-beta" target="_blank" rel="noopener noreferrer" style="color:inherit;font-weight:600">wattology-beta mailing list</a> or send it by email to the maintainer.
                </div>
                <div class="modal-actions">
                  <button type="button" id="export-cancel" class="btn-secondary">Cancel</button>
                  <button type="button" id="export-confirm" class="btn-primary">Download Snapshot</button>
                </div>
              </div>
            </div>
          ` : ""}
        </div>
      `;

      this._bindMainEvents();
    } else {
      // Topology sub-screen
      const draft = this._topoDraft;
      const sensors = d.power_sensors || [];
      const circuitIds = Object.keys(draft.circuit_sensors || {});
      const remPhases = sensors.filter(
        (s) =>
          !draft.phase_sensors.includes(s.entity_id) &&
          !circuitIds.includes(s.entity_id) &&
          s.entity_id !== draft.total_sensor
      );
      const remCircuits = sensors.filter(
        (s) =>
          !circuitIds.includes(s.entity_id) &&
          !draft.phase_sensors.includes(s.entity_id) &&
          s.entity_id !== draft.total_sensor
      );
      const meteredIds = draft.metered_sensors || [];
      const remMetered = sensors.filter(
        (s) =>
          !meteredIds.includes(s.entity_id) &&
          !circuitIds.includes(s.entity_id) &&
          !draft.phase_sensors.includes(s.entity_id) &&
          s.entity_id !== draft.total_sensor
      );
      const remDomains = (d.all_domains || []).filter((dom) => !draft.domains.includes(dom));
      const sq = (this._sensorSearch || "").toLowerCase();
      const filteredTotal = sq
        ? sensors.filter((s) => s.name.toLowerCase().includes(sq) || s.entity_id.toLowerCase().includes(sq))
        : sensors;

      root.innerHTML = `
        ${styles}
        <div class="wrap">
          ${toastHtml}
          ${errHtml}
          <div class="card">
            <div class="header">
              <div class="header-left">
                <button type="button" id="back-main" class="btn-ghost" title="Back">←</button>
                <div class="icon-badge">⚡</div>
                <div>
                  <h1 class="title">Energy Sensors &amp; Settings</h1>
                  <div class="subtitle">Whole-house meter, phase/circuit sensors, tracked domains &amp; electricity tariff</div>
                </div>
              </div>
            </div>

            <div class="body">
              <div class="field">
                <label>Whole-house total power sensor</label>
                <button type="button" id="dd-total-btn" class="input-box" style="width:100%;justify-content:space-between;background:var(--primary-background-color,transparent);color:var(--primary-text-color)">
                  <div style="text-align:left;min-width:0">
                    <div style="font-weight:500">${this._esc(this._sensorName(draft.total_sensor))}</div>
                    <div class="dd-sub">${this._esc(draft.total_sensor || "auto")}</div>
                  </div>
                  <span class="muted">▼</span>
                </button>
                ${
                  this._openDropdown === "total"
                    ? `
                    <div class="dropdown">
                      <div style="padding:8px;border-bottom:1px solid var(--divider-color,rgba(127,127,127,0.2))">
                        <input id="dd-total-search" type="text" value="${this._esc(this._sensorSearch)}" placeholder="Search power sensors…"
                          style="width:100%;padding:6px 8px;border-radius:6px;border:1px solid var(--divider-color,rgba(127,127,127,0.3));background:transparent;color:var(--primary-text-color);outline:none" />
                      </div>
                      <button type="button" class="dd-item" data-pick-total="">
                        <div><div>Auto-detect</div><div class="dd-sub">auto</div></div>
                        <span class="dd-sub">recommended</span>
                      </button>
                      ${filteredTotal
                        .map(
                          (s) => `
                          <button type="button" class="dd-item" data-pick-total="${this._esc(s.entity_id)}">
                            <div><div>${this._esc(s.name)}</div><div class="dd-sub">${this._esc(s.entity_id)}</div></div>
                            <span class="dd-sub">${this._esc(s.state)}</span>
                          </button>
                        `
                        )
                        .join("")}
                    </div>
                  `
                    : ""
                }
              </div>

              <div class="field">
                <label>Main phase sensors (optional — e.g., Phase A/B/C or L1/L2)</label>
                <div class="input-box" style="flex-direction:column;align-items:flex-start;gap:8px">
                  <div class="chips">
                    ${
                      draft.phase_sensors
                        .map(
                          (id) => `
                          <span class="chip">
                            <span>⚡ ${this._esc(this._sensorName(id))}</span>
                            <button type="button" data-rm-phase="${this._esc(id)}">×</button>
                          </span>
                        `
                        )
                        .join("") || `<span class="muted">None (single whole-house meter or pure per-circuit)</span>`
                    }
                  </div>
                  ${remPhases.length ? `<button type="button" id="dd-phase-btn" class="btn-ghost" style="color:var(--primary-color);padding:2px 4px">+ Add phase sensor</button>` : ""}
                </div>
                ${
                  this._openDropdown === "phases"
                    ? `
                    <div class="dropdown">
                      <div style="padding:8px;border-bottom:1px solid var(--divider-color,rgba(127,127,127,0.2))">
                        <input id="dd-phase-search" type="text" value="${this._esc(this._sensorSearch)}" placeholder="Search power sensors…"
                          style="width:100%;padding:6px 8px;border-radius:6px;border:1px solid var(--divider-color,rgba(127,127,127,0.3));background:transparent;color:var(--primary-text-color);outline:none" />
                      </div>
                      ${remPhases
                        .filter((s) => !sq || s.name.toLowerCase().includes(sq) || s.entity_id.toLowerCase().includes(sq))
                        .map(
                          (s) => `
                          <button type="button" class="dd-item" data-add-phase="${this._esc(s.entity_id)}">
                            <div><div>${this._esc(s.name)}</div><div class="dd-sub">${this._esc(s.entity_id)}</div></div>
                            <span class="dd-sub">${this._esc(s.state)}</span>
                          </button>
                        `
                        )
                        .join("")}
                    </div>
                  `
                    : ""
                }
              </div>

              <div class="field">
                <label>Circuit / breaker power sensors (optional — assign parent phase(s) for hybrid panels)</label>
                <div class="input-box" style="flex-direction:column;align-items:stretch;gap:8px">
                  ${
                    circuitIds.length
                      ? circuitIds
                          .map((cid) => {
                            const parents = draft.circuit_sensors[cid] || [];
                            const phasePills = draft.phase_sensors.length
                              ? draft.phase_sensors
                                  .map((pid, idx) => {
                                    const on = parents.includes(pid);
                                    return `<button type="button" class="phase-pill ${on ? "active" : ""}" data-toggle-cp="${this._esc(cid)}" data-phase-id="${this._esc(pid)}" title="${this._esc(pid)}">${this._esc(this._shortPhaseLabel(pid, idx))}</button>`;
                                  })
                                  .join("")
                              : `<span class="dd-sub">under Whole-House Total</span>`;
                            return `
                              <div class="circ-row">
                                <div style="min-width:0;flex:1">
                                  <div style="font-size:13px;font-weight:500">⚡ ${this._esc(this._sensorName(cid))}</div>
                                  <div class="dd-sub">${this._esc(cid)}</div>
                                </div>
                                <div class="chips">
                                  ${phasePills}
                                  <button type="button" class="clear-btn" data-rm-circ="${this._esc(cid)}" title="Remove circuit">×</button>
                                </div>
                              </div>
                            `;
                          })
                          .join("")
                      : `<span class="muted">None configured</span>`
                  }
                  ${remCircuits.length ? `<div><button type="button" id="dd-circ-btn" class="btn-ghost" style="color:var(--primary-color);padding:2px 4px">+ Add circuit sensor</button></div>` : ""}
                </div>
                ${
                  this._openDropdown === "circuits"
                    ? `
                    <div class="dropdown">
                      <div style="padding:8px;border-bottom:1px solid var(--divider-color,rgba(127,127,127,0.2))">
                        <input id="dd-circ-search" type="text" value="${this._esc(this._sensorSearch)}" placeholder="Search power sensors…"
                          style="width:100%;padding:6px 8px;border-radius:6px;border:1px solid var(--divider-color,rgba(127,127,127,0.3));background:transparent;color:var(--primary-text-color);outline:none" />
                      </div>
                      ${remCircuits
                        .filter((s) => !sq || s.name.toLowerCase().includes(sq) || s.entity_id.toLowerCase().includes(sq))
                        .map(
                          (s) => `
                          <button type="button" class="dd-item" data-add-circ="${this._esc(s.entity_id)}">
                            <div><div>${this._esc(s.name)}</div><div class="dd-sub">${this._esc(s.entity_id)}</div></div>
                            <span class="dd-sub">${this._esc(s.state)}</span>
                          </button>
                        `
                        )
                        .join("")}
                    </div>
                  `
                    : ""
                }
              </div>

              ${
                this._validatingTopo
                  ? `<div style="border:1px solid var(--divider-color,rgba(127,127,127,0.28));background:rgba(127,127,127,0.06);border-radius:10px;padding:9px 14px;font-size:13px;color:var(--secondary-text-color)">⏳ Checking whether configured phases/circuits sum to whole-house meter…</div>`
                  : this._topoWarnings.length
                  ? `<div style="border:1px solid rgba(245,158,11,.45);background:rgba(245,158,11,.10);border-radius:10px;padding:10px 14px;font-size:13px;line-height:1.45;display:flex;flex-direction:column;gap:6px">
                      <div style="font-weight:600;color:var(--warning-color, #b45309)">⚠️ Sensor Configuration Warning</div>
                      ${this._topoWarnings.map((w) => `<div>• ${this._esc(w)}</div>`).join("")}
                    </div>`
                  : this._topoValidated && draft.total_sensor && (draft.phase_sensors.length > 0 || circuitIds.length > 0)
                  ? `<div style="border:1px solid rgba(34,197,94,.40);background:rgba(34,197,94,.08);border-radius:10px;padding:9px 14px;font-size:13px;color:var(--success-color, #15803d)">✓ Configured phase/circuit sensors sum to <code>${this._esc(draft.total_sensor)}</code>.</div>`
                  : ""
              }

              <div class="field">
                <label>Directly metered consumer devices (optional — smart plugs &amp; appliance monitors; exclude solar/suppliers &amp; peak/avg stats)</label>
                <div class="input-box" style="flex-direction:column;align-items:flex-start;gap:8px">
                  <div class="chips">
                    ${
                      meteredIds
                        .map(
                          (id) => `
                          <span class="chip">
                            <span>🔌 ${this._esc(this._sensorName(id))}</span>
                            <button type="button" data-rm-metered="${this._esc(id)}" title="Exclude from metered consumers">×</button>
                          </span>
                        `
                        )
                        .join("") || `<span class="muted">None (all loads estimated from whole-house meter)</span>`
                    }
                  </div>
                  ${remMetered.length ? `<button type="button" id="dd-metered-btn" class="btn-ghost" style="color:var(--primary-color);padding:2px 4px">+ Add metered device</button>` : ""}
                </div>
                ${
                  this._openDropdown === "metered"
                    ? `
                    <div class="dropdown">
                      <div style="padding:8px;border-bottom:1px solid var(--divider-color,rgba(127,127,127,0.2))">
                        <input id="dd-metered-search" type="text" value="${this._esc(this._sensorSearch)}" placeholder="Search power sensors…"
                          style="width:100%;padding:6px 8px;border-radius:6px;border:1px solid var(--divider-color,rgba(127,127,127,0.3));background:transparent;color:var(--primary-text-color);outline:none" />
                      </div>
                      ${remMetered
                        .filter((s) => !sq || s.name.toLowerCase().includes(sq) || s.entity_id.toLowerCase().includes(sq))
                        .map(
                          (s) => `
                          <button type="button" class="dd-item" data-add-metered="${this._esc(s.entity_id)}">
                            <div><div>${this._esc(s.name)}</div><div class="dd-sub">${this._esc(s.entity_id)}</div></div>
                            <span class="dd-sub">${this._esc(s.state)}</span>
                          </button>
                        `
                        )
                        .join("")}
                    </div>
                  `
                    : ""
                }
              </div>

              <div class="field">
                <label>Tracked controllable domains (unmetered HA device types whose wattages are modeled from your whole-house meter)</label>
                <div class="input-box" style="flex-direction:column;align-items:flex-start;gap:8px">
                  <div class="chips">
                    ${draft.domains
                      .map(
                        (dom) => `
                        <span class="chip" style="font-family:monospace">
                          <span>${this._esc(dom)}</span>
                          <button type="button" data-rm-dom="${this._esc(dom)}">×</button>
                        </span>
                      `
                      )
                      .join("")}
                  </div>
                  ${remDomains.length ? `<button type="button" id="dd-dom-btn" class="btn-ghost" style="color:var(--primary-color);padding:2px 4px">+ Add domain</button>` : ""}
                  ${
                    this._openDropdown === "domains" && remDomains.length
                      ? `
                      <div class="chips" style="padding-top:4px;border-top:1px solid var(--divider-color,rgba(127,127,127,0.18));width:100%">
                        ${remDomains
                          .map(
                            (dom) => `<button type="button" class="btn-secondary" style="font-family:monospace;padding:4px 10px" data-add-dom="${this._esc(dom)}">+ ${this._esc(dom)}</button>`
                          )
                          .join("")}
                      </div>
                    `
                      : ""
                  }
                </div>
              </div>

              <div class="field">
                <label>Electricity tariff (${this._esc(d.currency || "")}/kWh)</label>
                <div class="input-box">
                  <input id="inp-rate" type="number" min="0" max="10000" step="0.001" value="${draft.kwh_rate}" />
                  <span class="unit">/kWh</span>
                </div>
              </div>
            </div>

            <div class="footer">
              <button type="button" id="reset-topo-sub" class="btn-warn" ${this._saving ? "disabled" : ""}>Reset &amp; Re-Detect</button>
              <div class="btn-row">
                <button type="button" id="cancel-topo" class="btn-ghost">Back</button>
                <button type="button" id="save-topo" class="btn-primary" ${this._saving ? "disabled" : ""}>
                  ${this._saving ? "Saving…" : "Save"}
                </button>
              </div>
            </div>
          </div>
        </div>
      `;

      this._bindTopologyEvents();
    }

    const tx = root.getElementById("toast-x");
    if (tx) tx.addEventListener("click", () => { this._toast = null; this._render(); });
    const ex = root.getElementById("err-x");
    if (ex) ex.addEventListener("click", () => { this._error = null; this._render(); });
  }

  _bindMainEvents() {
    const root = this.shadowRoot;
    root.getElementById("open-topo")?.addEventListener("click", () => {
      if (!this._topoDraft) return;
      this._screen = "topology";
      this._openDropdown = null;
      this._scheduleValidateTopology(true);
      this._render();
    });
    root.getElementById("reset-topo")?.addEventListener("click", () => this._resetTopology());
    root.getElementById("reset-energy-btn")?.addEventListener("click", () => this._resetCumulativeEnergy());
    root.getElementById("export-energy-dash")?.addEventListener("click", () => this._exportToEnergyDashboard());
    root.getElementById("relearn-btn")?.addEventListener("click", () => this._saveOverrides(true));
    root.getElementById("save-ov")?.addEventListener("click", () => this._saveOverrides(false));
    root.getElementById("export-replay")?.addEventListener("click", () => {
      if (this._exporting) return;
      this._confirmExport = true;
      this._render();
    });
    root.getElementById("export-cancel")?.addEventListener("click", () => {
      this._confirmExport = false;
      this._render();
    });
    root.getElementById("export-modal-backdrop")?.addEventListener("click", (e) => {
      if (e.target && e.target.id === "export-modal-backdrop") {
        this._confirmExport = false;
        this._render();
      }
    });
    root.getElementById("export-confirm")?.addEventListener("click", () => {
      this._confirmExport = false;
      this._exportReplayBundle();
    });

    const filterInp = root.getElementById("filter-inp");
    if (filterInp) {
      filterInp.addEventListener("input", (e) => {
        this._filterQuery = e.target.value;
        this._render();
        const next = this.shadowRoot.getElementById("filter-inp");
        if (next) {
          next.focus();
          next.setSelectionRange(next.value.length, next.value.length);
        }
      });
    }
    root.getElementById("clear-filter")?.addEventListener("click", () => {
      this._filterQuery = "";
      this._render();
    });

    // Dark-load CRUD, live capture, and hypothesis actions
    root.getElementById("add-dark-btn")?.addEventListener("click", () => {
      this._darkDraft = {
        id: "",
        name: "",
        area: "Kitchen",
        signatures: [{ watts_total: "", phases: [], watts_by_phase: {} }],
        start_triggers: [],
      };
      this._darkCaptureIdx = null;
      this._darkCaptureMsg = null;
      this._render();
      this.shadowRoot.getElementById("dark-inp-name")?.focus();
    });
    root.querySelectorAll("[data-edit-dark]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const dl = (this._data?.dark_loads || []).find((x) => x.id === btn.dataset.editDark);
        if (!dl) return;
        const srcSigs = Array.isArray(dl.signatures) && dl.signatures.length
          ? dl.signatures
          : [{ watts_total: dl.watts_total, phases: dl.phases || [], watts_by_phase: dl.watts_by_phase || {} }];
        this._darkDraft = {
          id: dl.id,
          name: dl.name,
          area: dl.area || "Unassigned",
          signatures: srcSigs.map((s) => ({
            watts_total: s.watts_total,
            phases: [...(s.phases || [])],
            watts_by_phase: { ...(s.watts_by_phase || {}) },
          })),
          start_triggers: Array.isArray(dl.start_triggers) ? [...dl.start_triggers] : [],
        };
        this._darkCaptureIdx = null;
        this._darkCaptureMsg = null;
        this._render();
        this.shadowRoot.getElementById("dark-inp-name")?.focus();
      });
    });
    root.querySelectorAll("[data-del-dark]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this._deleteDarkLoad(btn.dataset.delDark, btn.dataset.delDarkName);
      });
    });
    root.querySelectorAll("[data-track-hyp]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const h = (this._data?.hypothesized_dark_loads || []).find((x) => x.sig === btn.dataset.trackHyp);
        if (!h) return;
        const hypSig = {
          watts_total: Math.round(Number(h.watts_total || 0)),
          phases: [...(h.phases || [])],
          watts_by_phase: { ...(h.watts_by_phase || {}) },
        };
        this._darkDraft = {
          id: "",
          name: "",
          area: "Kitchen",
          signatures: [hypSig],
          start_triggers: [],
          _hyp_sig_item: { ...hypSig, phases: [...hypSig.phases], watts_by_phase: { ...hypSig.watts_by_phase } },
          dismiss_sig: h.sig,
        };
        this._darkCaptureIdx = null;
        this._darkCaptureMsg = null;
        this._render();
        this.shadowRoot.getElementById("dark-inp-name")?.focus();
      });
    });
    root.getElementById("dark-append-sel")?.addEventListener("change", (e) => {
      if (!this._darkDraft) return;
      const targetId = e.target.value;
      const hypItem = this._darkDraft._hyp_sig_item || (this._darkDraft.signatures && this._darkDraft.signatures[0]) || { watts_total: "", phases: [], watts_by_phase: {} };
      const hypCopy = {
        watts_total: hypItem.watts_total,
        phases: [...(hypItem.phases || [])],
        watts_by_phase: { ...(hypItem.watts_by_phase || {}) },
      };
      if (!targetId) {
        this._darkDraft.id = "";
        this._darkDraft.name = "";
        this._darkDraft.area = "Kitchen";
        this._darkDraft.signatures = [hypCopy];
        this._darkDraft.start_triggers = [];
      } else {
        const dl = (this._data?.dark_loads || []).find((x) => x.id === targetId);
        if (dl) {
          const existingSigs = (Array.isArray(dl.signatures) && dl.signatures.length
            ? dl.signatures
            : [{ watts_total: dl.watts_total, phases: dl.phases || [], watts_by_phase: dl.watts_by_phase || {} }]
          ).map((s) => ({
            watts_total: s.watts_total,
            phases: [...(s.phases || [])],
            watts_by_phase: { ...(s.watts_by_phase || {}) },
          }));
          this._darkDraft.id = dl.id;
          this._darkDraft.name = dl.name;
          this._darkDraft.area = dl.area || "Unassigned";
          this._darkDraft.signatures = [...existingSigs, hypCopy];
          this._darkDraft.start_triggers = Array.isArray(dl.start_triggers) ? [...dl.start_triggers] : [];
        }
      }
      this._render();
    });
    root.querySelectorAll("[data-dismiss-hyp]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this._dismissDarkHypothesis(btn.dataset.dismissHyp);
      });
    });
    root.getElementById("dark-inp-name")?.addEventListener("input", (e) => {
      if (this._darkDraft) this._darkDraft.name = e.target.value;
    });
    root.getElementById("dark-inp-area")?.addEventListener("input", (e) => {
      if (this._darkDraft) this._darkDraft.area = e.target.value;
    });
    root.querySelectorAll("[data-dark-watts]").forEach((inp) => {
      inp.addEventListener("input", (e) => {
        const idx = Number(inp.dataset.darkWatts);
        const sig = this._darkDraft?.signatures?.[idx];
        if (sig) {
          sig.watts_total = Number(e.target.value);
          sig.watts_by_phase = {};
        }
      });
    });
    root.querySelectorAll("[data-dark-phase]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.darkSigIdx || 0);
        const sig = this._darkDraft?.signatures?.[idx];
        if (!sig) return;
        const pid = btn.dataset.darkPhase;
        const cur = sig.phases || [];
        sig.phases = cur.includes(pid) ? cur.filter((x) => x !== pid) : [...cur, pid];
        sig.watts_by_phase = {};
        this._render();
      });
    });
    root.querySelectorAll("[data-dark-cap-start]").forEach((btn) => {
      btn.addEventListener("click", () => this._captureDarkLoad("start", Number(btn.dataset.darkCapStart || 0)));
    });
    root.querySelectorAll("[data-dark-cap-measure]").forEach((btn) => {
      btn.addEventListener("click", () => this._captureDarkLoad("measure", Number(btn.dataset.darkCapMeasure || 0)));
    });
    root.querySelectorAll("[data-dark-rm-sig]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (!this._darkDraft || !Array.isArray(this._darkDraft.signatures)) return;
        const idx = Number(btn.dataset.darkRmSig);
        if (this._darkDraft.signatures.length <= 1) return;
        this._darkDraft.signatures.splice(idx, 1);
        if (this._darkCaptureIdx === idx) this._darkCaptureIdx = null;
        this._render();
      });
    });
    root.getElementById("dark-add-sig")?.addEventListener("click", () => {
      if (!this._darkDraft) return;
      const sigs = this._darkDraft.signatures || [];
      const lastPhases = sigs.length ? [...(sigs[sigs.length - 1].phases || [])] : [];
      sigs.push({ watts_total: "", phases: lastPhases, watts_by_phase: {} });
      this._darkDraft.signatures = sigs;
      this._render();
      const newInp = this.shadowRoot.querySelector(`[data-dark-watts="${sigs.length - 1}"]`);
      newInp?.focus();
    });
    root.getElementById("dd-dark-trig-btn")?.addEventListener("click", () => {
      this._openDropdown = this._openDropdown === "dark_trig" ? null : "dark_trig";
      this._sensorSearch = "";
      this._render();
      if (this._openDropdown === "dark_trig") {
        this.shadowRoot.getElementById("dd-dark-trig-search")?.focus();
      }
    });
    const darkTrigSearch = root.getElementById("dd-dark-trig-search");
    if (darkTrigSearch) {
      darkTrigSearch.addEventListener("input", (e) => {
        this._sensorSearch = e.target.value;
        this._render();
        const next = this.shadowRoot.getElementById("dd-dark-trig-search");
        if (next) {
          next.focus();
          next.setSelectionRange(next.value.length, next.value.length);
        }
      });
    }
    root.querySelectorAll("[data-add-dark-trig]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (!this._darkDraft) return;
        const tid = btn.dataset.addDarkTrig;
        const cur = Array.isArray(this._darkDraft.start_triggers) ? this._darkDraft.start_triggers : [];
        if (tid && !cur.includes(tid)) {
          this._darkDraft.start_triggers = [...cur, tid];
        }
        this._openDropdown = null;
        this._sensorSearch = "";
        this._render();
      });
    });
    root.querySelectorAll("[data-rm-dark-trig]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (!this._darkDraft) return;
        const tid = btn.dataset.rmDarkTrig;
        this._darkDraft.start_triggers = (this._darkDraft.start_triggers || []).filter((x) => x !== tid);
        this._render();
      });
    });
    root.getElementById("dark-cancel")?.addEventListener("click", () => {
      this._darkDraft = null;
      this._darkCaptureIdx = null;
      this._darkCaptureMsg = null;
      this._openDropdown = null;
      this._render();
    });
    root.getElementById("dark-save")?.addEventListener("click", () => this._saveDarkLoad());

    root.querySelectorAll("[data-room]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const r = btn.dataset.room;
        this._expandedRooms[r] = !this._expandedRooms[r];
        this._render();
      });
    });

    root.querySelectorAll("[data-ov]").forEach((inp) => {
      inp.addEventListener("input", (e) => {
        const k = inp.dataset.ov;
        const raw = e.target.value.trim();
        const box = inp.closest(".w-input");
        if (raw === "") {
          delete this._overrides[k];
          if (box) box.classList.remove("clamped");
        } else {
          const val = Number(raw);
          if (!isNaN(val) && val >= 0) {
            this._overrides[k] = Math.round(val * 10) / 10;
            if (box) box.classList.add("clamped");
          }
        }
        this._dirtyOverrides = true;
        const lbl = root.getElementById("ov-count-label");
        if (lbl) {
          const n = Object.keys(this._overrides).length;
          lbl.textContent = `${n} device${n === 1 ? "" : "s"} clamped · unsaved changes`;
        }
      });
    });

    root.querySelectorAll("[data-clear]").forEach((btn) => {
      btn.addEventListener("click", () => {
        delete this._overrides[btn.dataset.clear];
        this._dirtyOverrides = true;
        this._render();
      });
    });
  }

  _bindTopologyEvents() {
    const root = this.shadowRoot;
    const goBack = () => {
      this._topoDraft = this._makeTopoDraft(this._data?.options);
      this._screen = "main";
      this._openDropdown = null;
      this._render();
    };
    root.getElementById("back-main")?.addEventListener("click", goBack);
    root.getElementById("cancel-topo")?.addEventListener("click", goBack);
    root.getElementById("reset-topo-sub")?.addEventListener("click", () => this._resetTopology(false));
    root.getElementById("save-topo")?.addEventListener("click", () => {
      const r = Number(root.getElementById("inp-rate")?.value);
      if (!isNaN(r)) this._topoDraft.kwh_rate = r;
      this._saveTopology();
    });

    root.getElementById("dd-total-btn")?.addEventListener("click", () => {
      this._openDropdown = this._openDropdown === "total" ? null : "total";
      this._sensorSearch = "";
      this._render();
      root.getElementById("dd-total-search")?.focus();
    });
    const ts = root.getElementById("dd-total-search");
    if (ts) {
      ts.addEventListener("input", (e) => {
        this._sensorSearch = e.target.value;
        this._render();
        const next = this.shadowRoot.getElementById("dd-total-search");
        if (next) {
          next.focus();
          next.setSelectionRange(next.value.length, next.value.length);
        }
      });
    }
    root.querySelectorAll("[data-pick-total]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this._topoDraft.total_sensor = btn.dataset.pickTotal;
        this._openDropdown = null;
        this._scheduleValidateTopology();
        this._render();
      });
    });

    root.getElementById("dd-phase-btn")?.addEventListener("click", () => {
      this._openDropdown = this._openDropdown === "phases" ? null : "phases";
      this._sensorSearch = "";
      this._render();
      root.getElementById("dd-phase-search")?.focus();
    });
    const psInp = root.getElementById("dd-phase-search");
    if (psInp) {
      psInp.addEventListener("input", (e) => {
        this._sensorSearch = e.target.value;
        this._render();
        const next = this.shadowRoot.getElementById("dd-phase-search");
        if (next) { next.focus(); next.setSelectionRange(next.value.length, next.value.length); }
      });
    }
    root.querySelectorAll("[data-add-phase]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this._topoDraft.phase_sensors.push(btn.dataset.addPhase);
        this._openDropdown = null;
        this._scheduleValidateTopology();
        this._render();
      });
    });
    root.querySelectorAll("[data-rm-phase]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pid = btn.dataset.rmPhase;
        this._topoDraft.phase_sensors = this._topoDraft.phase_sensors.filter((x) => x !== pid);
        // Remove deleted phase from any circuit's parent-phase list
        for (const cid of Object.keys(this._topoDraft.circuit_sensors || {})) {
          this._topoDraft.circuit_sensors[cid] = (this._topoDraft.circuit_sensors[cid] || []).filter(
            (p) => p !== pid
          );
        }
        this._scheduleValidateTopology();
        this._render();
      });
    });

    root.getElementById("dd-circ-btn")?.addEventListener("click", () => {
      this._openDropdown = this._openDropdown === "circuits" ? null : "circuits";
      this._sensorSearch = "";
      this._render();
      root.getElementById("dd-circ-search")?.focus();
    });
    const csInp = root.getElementById("dd-circ-search");
    if (csInp) {
      csInp.addEventListener("input", (e) => {
        this._sensorSearch = e.target.value;
        this._render();
        const next = this.shadowRoot.getElementById("dd-circ-search");
        if (next) { next.focus(); next.setSelectionRange(next.value.length, next.value.length); }
      });
    }
    root.querySelectorAll("[data-add-circ]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cid = btn.dataset.addCirc;
        if (!this._topoDraft.circuit_sensors) this._topoDraft.circuit_sensors = {};
        // Default to first phase if main phases exist, so user can adjust with 1 click
        this._topoDraft.circuit_sensors[cid] = this._topoDraft.phase_sensors.length
          ? [this._topoDraft.phase_sensors[0]]
          : [];
        this._openDropdown = null;
        this._scheduleValidateTopology();
        this._render();
      });
    });
    root.querySelectorAll("[data-rm-circ]").forEach((btn) => {
      btn.addEventListener("click", () => {
        delete this._topoDraft.circuit_sensors[btn.dataset.rmCirc];
        this._scheduleValidateTopology();
        this._render();
      });
    });
    root.querySelectorAll("[data-toggle-cp]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cid = btn.dataset.toggleCp;
        const pid = btn.dataset.phaseId;
        const cur = this._topoDraft.circuit_sensors[cid] || [];
        if (cur.includes(pid)) {
          this._topoDraft.circuit_sensors[cid] = cur.filter((p) => p !== pid);
        } else {
          this._topoDraft.circuit_sensors[cid] = [...cur, pid];
        }
        this._scheduleValidateTopology();
        this._render();
      });
    });

    root.getElementById("dd-metered-btn")?.addEventListener("click", () => {
      this._openDropdown = this._openDropdown === "metered" ? null : "metered";
      this._sensorSearch = "";
      this._render();
      root.getElementById("dd-metered-search")?.focus();
    });
    const msInp = root.getElementById("dd-metered-search");
    if (msInp) {
      msInp.addEventListener("input", (e) => {
        this._sensorSearch = e.target.value;
        this._render();
        const next = this.shadowRoot.getElementById("dd-metered-search");
        if (next) { next.focus(); next.setSelectionRange(next.value.length, next.value.length); }
      });
    }
    root.querySelectorAll("[data-add-metered]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (!this._topoDraft.metered_sensors) this._topoDraft.metered_sensors = [];
        this._topoDraft.metered_sensors.push(btn.dataset.addMetered);
        this._openDropdown = null;
        this._render();
      });
    });
    root.querySelectorAll("[data-rm-metered]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mid = btn.dataset.rmMetered;
        this._topoDraft.metered_sensors = (this._topoDraft.metered_sensors || []).filter((x) => x !== mid);
        this._render();
      });
    });

    root.getElementById("dd-dom-btn")?.addEventListener("click", () => {
      this._openDropdown = this._openDropdown === "domains" ? null : "domains";
      this._render();
    });
    root.querySelectorAll("[data-add-dom]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this._topoDraft.domains.push(btn.dataset.addDom);
        this._openDropdown = null;
        this._render();
      });
    });
    root.querySelectorAll("[data-rm-dom]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this._topoDraft.domains = this._topoDraft.domains.filter((x) => x !== btn.dataset.rmDom);
        this._render();
      });
    });

    root.getElementById("inp-rate")?.addEventListener("change", (e) => {
      const v = Number(e.target.value);
      if (!isNaN(v)) this._topoDraft.kwh_rate = v;
    });
  }
}

if (!customElements.get("wattology-settings-card")) {
  customElements.define("wattology-settings-card", WattologySettingsCard);
}

/* Shared table & bar styles for Wattology Overview cards. */
const WATTOLOGY_TABLE_STYLES = `
  :host { display: block; }
  ha-card {
    padding: 14px 16px;
    color: var(--primary-text-color);
    font-size: 14px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
  }
  th {
    text-align: left;
    font-weight: 600;
    font-size: 11.5px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--secondary-text-color);
    padding: 2px 6px 8px;
    border-bottom: 1px solid var(--divider-color, rgba(127,127,127,0.22));
  }
  th.col-num, td.col-num {
    text-align: right;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }
  td {
    padding: 8px 6px;
    vertical-align: middle;
    border-bottom: 1px solid var(--divider-color, rgba(127,127,127,0.12));
  }
  tr:last-child td { border-bottom: none; }
  tr.row-idle td { opacity: 0.55; }
  tr.row-hover:hover td { background: rgba(127,127,127,0.05); }
  tr.row-summary td {
    font-weight: 600;
    padding-top: 10px;
    border-top: 1px solid var(--divider-color, rgba(127,127,127,0.24));
  }
  td.col-area {
    white-space: nowrap;
    color: var(--secondary-text-color);
    font-size: 13px;
  }
  a.plain-link {
    color: inherit;
    text-decoration: none;
  }
  a.plain-link:hover {
    color: var(--primary-color, #03a9f4);
    text-decoration: underline;
  }
  button.val-link {
    border: none;
    background: transparent;
    color: inherit;
    font: inherit;
    font-variant-numeric: tabular-nums;
    padding: 2px 4px;
    margin: -2px -4px;
    border-radius: 6px;
    cursor: pointer;
    transition: background 0.12s, color 0.12s;
  }
  button.val-link:hover {
    background: rgba(var(--rgb-primary-color, 3, 169, 244), 0.12);
    color: var(--primary-color, #03a9f4);
  }
  .bar-track {
    height: 3.5px;
    width: 100%;
    border-radius: 999px;
    background: rgba(127,127,127,0.13);
    overflow: hidden;
    margin-top: 5px;
  }
  .bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.35s ease;
  }
  .on-pill {
    display: inline-block;
    font-size: 11px;
    font-weight: 500;
    padding: 1px 6px;
    border-radius: 999px;
    margin-left: 6px;
    background: rgba(var(--rgb-primary-color, 3, 169, 244), 0.12);
    color: var(--primary-color, #03a9f4);
    vertical-align: middle;
  }
  .muted-tag {
    color: var(--secondary-text-color);
    font-size: 12px;
    font-weight: 400;
  }
  .sort-th {
    border: none;
    background: transparent;
    color: inherit;
    font: inherit;
    text-transform: inherit;
    letter-spacing: inherit;
    padding: 0;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 2px;
  }
  .sort-th:hover, .sort-th.active {
    color: var(--primary-color, #03a9f4);
  }
  .meta-foot {
    margin-top: 10px;
    padding-top: 9px;
    border-top: 1px solid var(--divider-color, rgba(127,127,127,0.14));
    font-size: 12px;
    color: var(--secondary-text-color);
  }
  .meta-foot-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
  }
  .foot-action {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    border: 1px solid var(--divider-color, rgba(127,127,127,0.32));
    background: transparent;
    color: var(--primary-color, #03a9f4);
    font-family: inherit;
    font-size: 11.5px;
    font-weight: 500;
    padding: 3px 9px;
    border-radius: 999px;
    cursor: pointer;
    white-space: nowrap;
    transition: background 0.15s, border-color 0.15s;
  }
  .foot-action:hover:not(:disabled) {
    background: rgba(var(--rgb-primary-color, 3, 169, 244), 0.12);
    border-color: var(--primary-color, #03a9f4);
  }
  .foot-action:disabled {
    opacity: 0.5;
    cursor: default;
  }
  .name-wrap {
    display: flex;
    align-items: center;
    gap: 8px;
    min-width: 0;
  }
  .dev-icon {
    --mdc-icon-size: 16px;
    color: var(--secondary-text-color);
    flex-shrink: 0;
    opacity: 0.85;
  }
  .dev-icon.detected { color: #f59e0b; opacity: 1; }
  .dev-icon.metered { color: #10b981; opacity: 0.95; }
  .reject-btn {
    border: none;
    background: transparent;
    cursor: pointer;
    padding: 0 4px;
    margin-left: 2px;
    font-size: 12px;
    opacity: 0.22;
    vertical-align: middle;
    transition: opacity 0.15s;
  }
  tr:hover .reject-btn, .reject-btn:focus { opacity: 0.95; }
  .grp-btn {
    display: inline;
    padding: 0;
    margin: 0;
    border: none;
    background: transparent;
    color: inherit;
    font: inherit;
    text-align: left;
    cursor: pointer;
  }
  .grp-btn:hover .grp-lbl { text-decoration: underline dotted; }
  .chev {
    display: inline;
    margin-left: 4px;
    color: var(--secondary-text-color);
    font-size: 12px;
    white-space: nowrap;
  }
  .grp-details {
    margin-top: 4px;
    font-size: 12px;
    line-height: 1.45;
    color: var(--secondary-text-color);
  }
  .empty {
    color: var(--secondary-text-color);
    font-style: italic;
    padding: 6px 2px;
  }
`;

function _wattologyEsc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function _wattologyMoreInfo(el, entityId) {
  if (!el || !entityId) return;
  el.dispatchEvent(
    new CustomEvent("hass-more-info", {
      detail: { entityId },
      bubbles: true,
      composed: true,
    })
  );
}

function _wattologyConsumerIcon(c) {
  if (!c) return { icon: "mdi:flash-outline", cls: "" };
  if (c.kind === "dark_load") return { icon: "mdi:radar", cls: "detected" };
  const eid = String(c.entity_id || "");
  if (c.kind === "metered" || eid.startsWith("sensor.")) return { icon: "mdi:power-plug-outline", cls: "metered" };
  if (eid.startsWith("light.")) return { icon: "mdi:lightbulb-outline", cls: "" };
  if (eid.startsWith("climate.")) return { icon: "mdi:fire", cls: "" };
  if (eid.startsWith("fan.")) return { icon: "mdi:fan", cls: "" };
  if (eid.startsWith("humidifier.")) return { icon: "mdi:air-humidifier", cls: "" };
  if (eid.startsWith("media_player.")) return { icon: "mdi:television", cls: "" };
  if (eid.startsWith("switch.")) return { icon: "mdi:toggle-switch-outline", cls: "" };
  return { icon: "mdi:flash-outline", cls: "" };
}

function _wattologyDetailsAddInfo(name, details) {
  const d = String(details || "").trim();
  if (!d) return false;
  const nLow = String(name || "").toLowerCase();
  const parts = d.split(",").map((p) => p.trim()).filter(Boolean);
  if (!parts.length) return false;
  return !parts.every((p) => nLow.includes(p.toLowerCase()));
}

/* Whole House hero summary card: big live power, cost/hr, explained pill, segmented bar, and clickable stat chips. */
class WattologyHouseCard extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this._hass = null;
    this._config = {};
    this._lastSig = null;
    this._lastRefs = null;
  }

  setConfig(config) {
    this._config = config || {};
    this._lastSig = null;
    this._lastRefs = null;
    this._render();
  }

  set hass(hass) {
    this._hass = hass;
    const states = hass && hass.states ? hass.states : {};
    const keys = ["total_sensor", "estimated_total", "baseline_power", "unaccounted", "status_entity"];
    if (this._lastRefs) {
      let changed = false;
      for (const k of keys) {
        const eid = this._config[k];
        if (eid && states[eid] !== this._lastRefs[k]) {
          changed = true;
          break;
        }
      }
      if (!changed) return;
    }
    const refs = {};
    for (const k of keys) {
      const eid = this._config[k];
      if (eid) refs[k] = states[eid];
    }
    this._lastRefs = refs;
    const d = this._collectData();
    const sig = JSON.stringify(d);
    if (sig !== this._lastSig) {
      this._lastSig = sig;
      this._render(d);
    }
  }

  getCardSize() {
    return 3;
  }

  _readWatts(eid) {
    const st = eid && this._hass && this._hass.states ? this._hass.states[eid] : null;
    if (!st) return null;
    const v = Number(st.state);
    if (!Number.isFinite(v)) return null;
    const unit = String((st.attributes && st.attributes.unit_of_measurement) || "W").trim().toLowerCase();
    if (unit === "kw") return v * 1000.0;
    if (unit === "mw") return v / 1000.0;
    return v;
  }

  _collectData() {
    const totId = this._config.total_sensor || "";
    const estId = this._config.estimated_total || "";
    const baseId = this._config.baseline_power || "";
    const unaccId = this._config.unaccounted || "";
    const stId = this._config.status_entity || "";

    const actualW = totId ? this._readWatts(totId) : null;
    const estW = this._readWatts(estId);
    const baseW = this._readWatts(baseId);
    const unaccW = this._readWatts(unaccId);

    const stObj = stId && this._hass && this._hass.states ? this._hass.states[stId] : null;
    const attrs = (stObj && stObj.attributes) || {};
    const rate = Number(attrs.kwh_rate || 0);
    const sym = String(attrs.currency_symbol || attrs.audit_currency_symbol || "$");

    return {
      totId,
      estId,
      baseId,
      unaccId,
      actualW: actualW !== null ? Math.round(actualW) : null,
      estW: estW !== null ? Math.round(estW) : null,
      baseW: baseW !== null ? Math.round(baseW) : null,
      unaccW: unaccW !== null ? Math.round(unaccW) : null,
      rate: Number.isFinite(rate) && rate > 0 ? rate : 0,
      sym,
    };
  }

  _fmtW(v) {
    if (v === null || v === undefined) return "—";
    return `${Math.round(v).toLocaleString()}\u00a0W`;
  }

  _render(dataArg) {
    const d = dataArg || this._collectData();
    const hasActual = d.actualW !== null;
    const heroW = hasActual ? d.actualW : d.estW;
    const heroEid = hasActual ? d.totId : d.estId;
    const heroLabel = hasActual ? "Actual Total" : "Estimated Total";

    const roomsW = Math.max(0, (d.estW || 0) - (d.baseW || 0));
    const basePos = Math.max(0, d.baseW || 0);
    const unaccPos = Math.max(0, d.unaccW || 0);
    const barDenom = Math.max(1, roomsW + basePos + unaccPos);
    const pRooms = (roomsW / barDenom) * 100;
    const pBase = (basePos / barDenom) * 100;
    const pUnacc = (unaccPos / barDenom) * 100;

    let explainedPill = "";
    if (hasActual && d.actualW > 15 && d.estW !== null) {
      const pct = Math.max(0, Math.min(100, Math.round((Math.min(d.estW, d.actualW) / d.actualW) * 100)));
      const tone = pct >= 75 ? "good" : pct >= 45 ? "mid" : "warn";
      explainedPill = `<span class="pill pill-${tone}" title="Share of live power accounted for by modeled rooms, metered devices, and baseline">${pct}% explained</span>`;
    }
    let costPill = "";
    if (heroW !== null && heroW > 0 && d.rate > 0) {
      const perHr = (heroW / 1000.0) * d.rate;
      costPill = `<span class="pill pill-neutral" title="Estimated hourly cost at current live draw">${_wattologyEsc(d.sym)}${perHr.toFixed(2)}/hr</span>`;
    }

    this.shadowRoot.innerHTML = `
      <style>
        :host { display: block; }
        ha-card {
          padding: 16px 18px 14px;
          color: var(--primary-text-color);
        }
        .hero-top {
          display: flex;
          align-items: flex-start;
          justify-content: space-between;
          gap: 12px;
        }
        .hero-lbl {
          font-size: 11.5px;
          font-weight: 600;
          text-transform: uppercase;
          letter-spacing: 0.05em;
          color: var(--secondary-text-color);
        }
        .hero-val {
          border: none;
          background: transparent;
          padding: 2px 6px 2px 0;
          margin: 2px 0 0;
          font-family: inherit;
          font-size: 32px;
          font-weight: 700;
          line-height: 1.1;
          letter-spacing: -0.02em;
          font-variant-numeric: tabular-nums;
          color: var(--primary-text-color);
          cursor: pointer;
          border-radius: 8px;
          text-align: left;
          transition: color 0.12s;
        }
        .hero-val:hover { color: var(--primary-color, #03a9f4); }
        .pills {
          display: flex;
          flex-direction: column;
          align-items: flex-end;
          gap: 5px;
          flex-shrink: 0;
        }
        .pill {
          font-size: 11.5px;
          font-weight: 600;
          padding: 3px 9px;
          border-radius: 999px;
          white-space: nowrap;
          font-variant-numeric: tabular-nums;
        }
        .pill-neutral {
          background: rgba(127,127,127,0.12);
          color: var(--secondary-text-color);
        }
        .pill-good {
          background: rgba(16, 185, 129, 0.15);
          color: #10b981;
        }
        .pill-mid {
          background: rgba(var(--rgb-primary-color, 3, 169, 244), 0.15);
          color: var(--primary-color, #03a9f4);
        }
        .pill-warn {
          background: rgba(245, 158, 11, 0.16);
          color: #d97706;
        }
        .seg-bar {
          display: flex;
          height: 9px;
          width: 100%;
          border-radius: 999px;
          overflow: hidden;
          background: rgba(127,127,127,0.14);
          margin: 14px 0 12px;
          gap: 2px;
        }
        .seg {
          height: 100%;
          transition: width 0.35s ease;
        }
        .seg-rooms { background: var(--primary-color, #03a9f4); }
        .seg-base { background: #6366f1; }
        .seg-unacc { background: #f59e0b; }
        .chips {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 8px;
        }
        .stat-chip {
          display: flex;
          flex-direction: column;
          gap: 2px;
          padding: 8px 10px;
          border-radius: 10px;
          border: 1px solid var(--divider-color, rgba(127,127,127,0.18));
          background: var(--secondary-background-color, rgba(127,127,127,0.05));
          color: var(--primary-text-color);
          font-family: inherit;
          text-align: left;
          cursor: pointer;
          transition: border-color 0.15s, background 0.15s;
        }
        .stat-chip:hover {
          border-color: var(--primary-color, #03a9f4);
          background: rgba(var(--rgb-primary-color, 3, 169, 244), 0.06);
        }
        .chip-lbl {
          display: flex;
          align-items: center;
          gap: 5px;
          font-size: 11.5px;
          color: var(--secondary-text-color);
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }
        .dot {
          width: 7px;
          height: 7px;
          border-radius: 50%;
          flex-shrink: 0;
        }
        .chip-val {
          font-size: 15px;
          font-weight: 600;
          font-variant-numeric: tabular-nums;
        }
      </style>
      <ha-card>
        <div class="hero-top">
          <div>
            <div class="hero-lbl">${_wattologyEsc(heroLabel)}</div>
            <button type="button" class="hero-val" data-more-info="${_wattologyEsc(heroEid)}" title="Click to inspect history">
              ${_wattologyEsc(this._fmtW(heroW))}
            </button>
          </div>
          <div class="pills">
            ${costPill}
            ${explainedPill}
          </div>
        </div>
        <div class="seg-bar" title="Rooms: ${roomsW} W · Baseline: ${basePos} W · Unexplained: ${unaccPos} W">
          ${pRooms > 0.5 ? `<div class="seg seg-rooms" style="width:${pRooms.toFixed(1)}%"></div>` : ""}
          ${pBase > 0.5 ? `<div class="seg seg-base" style="width:${pBase.toFixed(1)}%"></div>` : ""}
          ${pUnacc > 0.5 ? `<div class="seg seg-unacc" style="width:${pUnacc.toFixed(1)}%"></div>` : ""}
        </div>
        <div class="chips">
          <button type="button" class="stat-chip" data-more-info="${_wattologyEsc(d.estId)}" title="Estimated Total (Active Loads + Baseline)">
            <span class="chip-lbl"><span class="dot" style="background:var(--primary-color,#03a9f4)"></span>Estimated</span>
            <span class="chip-val">${_wattologyEsc(this._fmtW(d.estW))}</span>
          </button>
          <button type="button" class="stat-chip" data-more-info="${_wattologyEsc(d.baseId)}" title="Always-on House Baseline">
            <span class="chip-lbl"><span class="dot" style="background:#6366f1"></span>Baseline</span>
            <span class="chip-val">${_wattologyEsc(this._fmtW(d.baseW))}</span>
          </button>
          <button type="button" class="stat-chip" data-more-info="${_wattologyEsc(d.unaccId)}" title="Actual Total minus Estimated Total">
            <span class="chip-lbl"><span class="dot" style="background:#f59e0b"></span>Unexplained</span>
            <span class="chip-val">${_wattologyEsc(this._fmtW(d.unaccW))}</span>
          </button>
        </div>
      </ha-card>
    `;

    this.shadowRoot.querySelectorAll("[data-more-info]").forEach((btn) => {
      btn.addEventListener("click", () => _wattologyMoreInfo(this, btn.dataset.moreInfo));
    });
    this.shadowRoot.getElementById("rooms-relearn-btn")?.addEventListener("click", () => {
      const eid = this._config.refit_button;
      if (this._hass && eid) {
        this._hass.callService("button", "press", { entity_id: eid });
      }
    });
  }
}

if (!customElements.get("wattology-house-card")) {
  customElements.define("wattology-house-card", WattologyHouseCard);
}

/* Stateful Top Consumers table card — domain icons, proportional bars, click-to-inspect, and inline dark-load naming. */
class WattologyTopConsumersCard extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this._hass = null;
    this._config = {};
    this._expanded = new Set();
    this._sortBy = "now"; // "now" | "total"
    this._namingSig = null;
    this._namingTargetId = "";
    this._namingName = "";
    this._namingArea = "Kitchen";
    this._namingBusy = false;
    this._namingErr = null;
    this._lastSig = null;
    this._lastStateRef = undefined;
    this._lastAreasRef = undefined;
  }

  setConfig(config) {
    this._config = config || {};
    this._lastSig = null;
    this._lastStateRef = undefined;
    this._lastAreasRef = undefined;
    this._render();
  }

  set hass(hass) {
    this._hass = hass;
    const eid = this._config.entity;
    const st = eid && hass && hass.states ? hass.states[eid] : null;
    const areas = hass ? hass.areas : null;
    if (st === this._lastStateRef && areas === this._lastAreasRef) {
      return;
    }
    this._lastStateRef = st;
    this._lastAreasRef = areas;
    if (this._namingSig) return;
    const items = (st && st.attributes && Array.isArray(st.attributes.top_consumers))
      ? st.attributes.top_consumers
      : [];
    const itemsKwh = (st && st.attributes && Array.isArray(st.attributes.top_consumers_by_kwh))
      ? st.attributes.top_consumers_by_kwh
      : [];
    const hyps = (st && st.attributes && Array.isArray(st.attributes.hypothesized_dark_loads))
      ? st.attributes.hypothesized_dark_loads
      : [];
    const sig = JSON.stringify({ items, itemsKwh, hyps });
    if (sig !== this._lastSig) {
      this._lastSig = sig;
      this._render(items, hyps, itemsKwh);
    }
  }

  getCardSize() {
    return 4;
  }

  _existingDarkLoads(hypPhases) {
    const out = [];
    const states = (this._hass && this._hass.states) ? this._hass.states : {};
    const hSet = new Set(Array.isArray(hypPhases) ? hypPhases : []);
    for (const [seid, sst] of Object.entries(states)) {
      if (!seid.startsWith("binary_sensor.") || !sst || !sst.attributes) continue;
      if (sst.attributes.wattology_role !== "dark_load") continue;
      const dlId = String(sst.attributes.dark_load_id || "").trim();
      if (!dlId) continue;
      const allP = Array.isArray(sst.attributes.all_phases) ? sst.attributes.all_phases : [];
      const samePhase = hSet.size > 0 && allP.some((p) => hSet.has(p));
      out.push({
        id: dlId,
        name: String(sst.attributes.friendly_name || dlId),
        area: String(sst.attributes.area || "Unassigned"),
        samePhase,
      });
    }
    return out.sort((a, b) => {
      if (a.samePhase !== b.samePhase) return a.samePhase ? -1 : 1;
      return a.name.localeCompare(b.name);
    });
  }

  async _saveHypothesized(h) {
    if (!this._hass || this._namingBusy || !h) return;
    const targetId = String(this._namingTargetId || "").trim();
    const payload = {
      type: "wattology/save_dark_load",
      watts_total: Math.round(Number(h.watts_total || 0)),
      watts_by_phase: h.watts_by_phase || {},
      phases: h.phases || [],
      dismiss_sig: h.sig,
    };
    if (targetId) {
      payload.append_to_id = targetId;
    } else {
      const name = String(this._namingName || "").trim();
      const area = String(this._namingArea || "Unassigned").trim() || "Unassigned";
      if (!name) {
        this._namingErr = "Enter a name.";
        this._render();
        return;
      }
      payload.name = name;
      payload.area = area;
    }
    this._namingBusy = true;
    this._namingErr = null;
    this._render();
    try {
      await this._hass.callWS(payload);
      this._namingSig = null;
      this._namingTargetId = "";
      this._namingName = "";
      this._namingBusy = false;
      this._lastSig = null;
      this._render();
    } catch (err) {
      this._namingBusy = false;
      this._namingErr = (err && err.message) || String(err);
      this._render();
    }
  }

  async _dismissHypothesized(sig) {
    if (!this._hass || !sig) return;
    try {
      await this._hass.callWS({ type: "wattology/dismiss_dark_hypothesis", sig });
      if (this._namingSig === sig) this._namingSig = null;
      this._lastSig = null;
      this._render();
    } catch (_err) {
      // ignore
    }
  }

  async _rejectDarkLoad(dlId) {
    if (!this._hass || !dlId) return;
    try {
      await this._hass.callWS({ type: "wattology/reject_dark_load", dark_load_id: dlId });
      this._lastSig = null;
      this._render();
    } catch (_err) {
      // ignore
    }
  }

  _render(itemsArg, hypsArg, itemsKwhArg) {
    const eid = this._config.entity;
    const st = eid && this._hass && this._hass.states ? this._hass.states[eid] : null;
    const itemsNow = Array.isArray(itemsArg)
      ? itemsArg
      : ((st && st.attributes && Array.isArray(st.attributes.top_consumers)) ? st.attributes.top_consumers : []);
    const itemsKwh = Array.isArray(itemsKwhArg)
      ? itemsKwhArg
      : ((st && st.attributes && Array.isArray(st.attributes.top_consumers_by_kwh)) ? st.attributes.top_consumers_by_kwh : []);
    const items = this._sortBy === "total" && itemsKwh.length ? itemsKwh : itemsNow;
    const hyps = Array.isArray(hypsArg)
      ? hypsArg
      : ((st && st.attributes && Array.isArray(st.attributes.hypothesized_dark_loads)) ? st.attributes.hypothesized_dark_loads : []);
    const areasObj = (this._hass && this._hass.areas) ? this._hass.areas : {};
    const areaNames = Array.from(
      new Set(
        Object.values(areasObj)
          .map((a) => String((a && a.name) || "").trim())
          .filter(Boolean)
          .concat(["Unassigned"])
      )
    ).sort((a, b) => (a === "Unassigned" ? 1 : b === "Unassigned" ? -1 : a.localeCompare(b)));

    const sortTotal = this._sortBy === "total" && itemsKwh.length > 0;
    const maxScale = sortTotal
      ? Math.max(0.01, ...items.map((c) => Number(c.kwh || 0)))
      : Math.max(1, ...items.map((c) => Number(c.watts || 0)));

    const rowsHtml = items.map((c) => {
      const name = String(c.name || "");
      const details = String(c.group_details || c.tooltip || "");
      const key = `${c.area_slug || ""}:${name}`;
      const isOpen = this._expanded.has(key);
      const area = String(c.area || "");
      const areaSlug = String(c.area_slug || "");
      const hasAreaLink = Boolean(areaSlug && areasObj && Object.prototype.hasOwnProperty.call(areasObj, areaSlug));
      const areaCell = hasAreaLink
        ? `<a class="plain-link" href="/config/areas/area/${encodeURIComponent(areaSlug)}" title="Open area">${_wattologyEsc(area)}</a>`
        : _wattologyEsc(area);
      const watts = Math.round(Number(c.watts || 0));
      const kwhNum = Number(c.kwh);
      const hasKwh = Number.isFinite(kwhNum) && kwhNum >= 0;
      const metricVal = sortTotal ? (hasKwh ? kwhNum : 0) : watts;
      const pct = metricVal > 0 ? Math.max(3, Math.min(100, (metricVal / maxScale) * 100)) : 0;
      const barColor = c.kind === "dark_load" ? "#f59e0b" : c.kind === "metered" ? "#10b981" : "var(--primary-color, #03a9f4)";
      const cEid = String(c.entity_id || "");
      const nowCell = cEid
        ? `<button type="button" class="val-link" data-more-info="${_wattologyEsc(cEid)}" title="Click to inspect history">${watts.toLocaleString()}&nbsp;W</button>`
        : `${watts.toLocaleString()}&nbsp;W`;
      const kwhCell = hasKwh ? `${kwhNum.toFixed(2)}&nbsp;kWh` : "—";
      const isIdle = watts <= 0;

      const dlId = String(c.dark_load_id || "");
      const darkTag = c.kind === "dark_load"
        ? ` <span class="muted-tag" style="font-size:10.5px;padding:1px 6px;border-radius:999px;background:rgba(245,158,11,0.15);color:#d97706;font-weight:600" title="Unmetered appliance detected from unexplained power">Detected</span>${
            dlId
              ? `<button type="button" class="reject-btn" data-reject-dark="${_wattologyEsc(dlId)}" title="Wrong device — mark as unexplained so you can track a new appliance">👎</button>`
              : ""
          }`
        : "";
      const ico = _wattologyConsumerIcon(c);
      const isExpandable = _wattologyDetailsAddInfo(name, details);
      const labelHtml = isExpandable
        ? `<button type="button" class="grp-btn" data-grp-key="${_wattologyEsc(key)}" title="${_wattologyEsc(details)}" aria-expanded="${isOpen ? "true" : "false"}"><span class="grp-lbl">${_wattologyEsc(name)}</span><span class="chev">${isOpen ? "▾" : "▸"}</span></button>
           ${isOpen ? `<div class="grp-details">${_wattologyEsc(details)}</div>` : ""}`
        : `<span>${_wattologyEsc(name)}${darkTag}</span>`;

      return `<tr class="row-hover${isIdle && !sortTotal ? " row-idle" : ""}">
        <td class="col-name">
          <div class="name-wrap">
            <ha-icon class="dev-icon ${ico.cls}" icon="${ico.icon}"></ha-icon>
            <div style="flex:1;min-width:0">
              <div>${labelHtml}</div>
              ${pct > 0 ? `<div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${barColor}"></div></div>` : ""}
            </div>
          </div>
        </td>
        <td class="col-area">${areaCell}</td>
        <td class="col-num"${isIdle ? ' style="color:var(--secondary-text-color)"' : ""}>${nowCell}</td>
        <td class="col-num">${kwhCell}</td>
      </tr>`;
    }).join("");

    const hypsHtml = hyps.length
      ? `<div class="meta-foot" style="display:flex;flex-direction:column;gap:6px">
          <div style="font-weight:600;color:var(--primary-text-color);font-size:12.5px">🔍 Observed in the last hour</div>
          ${hyps
            .map((h) => {
              const durM = Math.max(1, Math.round(Number(h.duration_s || 0) / 60));
              const agoM = Math.max(1, Math.round(Number(h.last_seen_ago_s || 0) / 60));
              const whenTxt = h.active_now ? `Active now (${durM}m)` : `${agoM}m ago · ${durM}m`;
              const occTxt = h.pulse_count
                ? ` · ${h.pulse_count} pulses`
                : h.occurrences > 1
                ? ` · ${h.occurrences}×`
                : "";
              const assocHint = h.likely_device_name
                ? `<div class="muted-tag" style="font-size:11.5px;margin-top:1px">↳ Often runs while ${_wattologyEsc(h.likely_device_name)} is on</div>`
                : "";
              const isNaming = this._namingSig === h.sig;
              return `
                <div style="display:flex;flex-direction:column;gap:6px;padding:7px 9px;border-radius:8px;background:rgba(var(--rgb-primary-color,3,169,244),0.06);border:1px solid rgba(var(--rgb-primary-color,3,169,244),0.15)">
                  <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap">
                    <div style="color:var(--primary-text-color)">
                      <strong>~${Math.round(h.watts_total).toLocaleString()} W</strong>${h.phase_label ? ` · ${_wattologyEsc(h.phase_label)}` : ""}
                      <span class="muted-tag" style="margin-left:4px">${_wattologyEsc(whenTxt)}${_wattologyEsc(occTxt)}</span>
                      ${assocHint}
                    </div>
                    <div style="display:flex;align-items:center;gap:4px">
                      <button type="button" data-hyp-open="${_wattologyEsc(h.sig)}" style="border:1px solid var(--divider-color,rgba(127,127,127,0.35));background:transparent;color:var(--primary-color,#03a9f4);border-radius:6px;padding:2px 8px;font-size:12px;cursor:pointer">+ Track</button>
                      <button type="button" data-hyp-dismiss="${_wattologyEsc(h.sig)}" title="Dismiss for 24 h" style="border:none;background:transparent;color:var(--secondary-text-color);cursor:pointer;padding:2px 5px;font-size:12px">✕</button>
                    </div>
                  </div>
                  ${
                    isNaming
                      ? (() => {
                          const existingDark = this._existingDarkLoads(h.phases);
                          const addingToExisting = Boolean(this._namingTargetId);
                          return `<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center">
                            ${
                              existingDark.length
                                ? `<select id="hyp-target-sel" style="width:100%;padding:4px 6px;border-radius:6px;border:1px solid var(--divider-color,rgba(127,127,127,0.35));background:var(--card-background-color,#fff);color:var(--primary-text-color);font-size:12.5px">
                                    <option value="" ${!addingToExisting ? "selected" : ""}>New appliance</option>
                                    ${existingDark
                                      .map(
                                        (d) =>
                                          `<option value="${_wattologyEsc(d.id)}" ${d.id === this._namingTargetId ? "selected" : ""}>Add to ${_wattologyEsc(d.name)}${d.area && d.area !== "Unassigned" ? ` (${_wattologyEsc(d.area)})` : ""}</option>`
                                      )
                                      .join("")}
                                  </select>`
                                : ""
                            }
                            ${
                              !addingToExisting
                                ? `<input id="hyp-name-inp" type="text" placeholder="Appliance name (e.g., Oven)" value="${_wattologyEsc(this._namingName)}" style="flex:1;min-width:120px;padding:4px 8px;border-radius:6px;border:1px solid var(--divider-color,rgba(127,127,127,0.35));background:var(--card-background-color,#fff);color:var(--primary-text-color);font-size:12.5px" />
                                   <select id="hyp-area-sel" style="padding:4px 6px;border-radius:6px;border:1px solid var(--divider-color,rgba(127,127,127,0.35));background:var(--card-background-color,#fff);color:var(--primary-text-color);font-size:12.5px">
                                     ${areaNames.map((a) => `<option value="${_wattologyEsc(a)}" ${a === this._namingArea ? "selected" : ""}>${_wattologyEsc(a)}</option>`).join("")}
                                   </select>`
                                : ""
                            }
                            <button type="button" id="hyp-save-btn" ${this._namingBusy ? "disabled" : ""} style="border:none;background:var(--primary-color,#03a9f4);color:#fff;border-radius:6px;padding:4px 10px;font-size:12px;cursor:pointer">${this._namingBusy ? "…" : addingToExisting ? "Add wattage" : "Save"}</button>
                            <button type="button" id="hyp-cancel-btn" style="border:none;background:transparent;color:var(--secondary-text-color);font-size:12px;cursor:pointer;padding:4px 6px">Cancel</button>
                            ${this._namingErr ? `<div style="width:100%;color:var(--error-color,#db4437);font-size:12px">${_wattologyEsc(this._namingErr)}</div>` : ""}
                          </div>`;
                        })()
                      : ""
                  }
                </div>
              `;
            })
            .join("")}
        </div>`
      : "";

    this.shadowRoot.innerHTML = `
      <style>${WATTOLOGY_TABLE_STYLES}</style>
      <ha-card>
        ${items.length
          ? `<table>
               <thead>
                 <tr>
                   <th>Consumer</th>
                   <th>Area</th>
                   <th class="col-num"><button type="button" class="sort-th ${!sortTotal ? "active" : ""}" data-sort="now" title="Sort by live power (W)">Now${!sortTotal ? " ▾" : ""}</button></th>
                   <th class="col-num"><button type="button" class="sort-th ${sortTotal ? "active" : ""}" data-sort="total" title="Sort by cumulative energy (kWh)">Total${sortTotal ? " ▾" : ""}</button></th>
                 </tr>
               </thead>
               <tbody>${rowsHtml}</tbody>
             </table>`
          : `<div class="empty">Only House Baseline is drawing power right now.</div>`}
        ${hypsHtml}
      </ha-card>
    `;

    this.shadowRoot.querySelectorAll("[data-sort]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const next = btn.dataset.sort === "total" ? "total" : "now";
        if (this._sortBy !== next) {
          this._sortBy = next;
          this._render(itemsNow, hyps, itemsKwh);
        }
      });
    });
    this.shadowRoot.querySelectorAll("[data-more-info]").forEach((btn) => {
      btn.addEventListener("click", () => _wattologyMoreInfo(this, btn.dataset.moreInfo));
    });
    this.shadowRoot.querySelectorAll(".grp-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.grpKey;
        if (!k) return;
        if (this._expanded.has(k)) this._expanded.delete(k);
        else this._expanded.add(k);
        this._render(itemsNow, hyps, itemsKwh);
      });
    });
    this.shadowRoot.querySelectorAll("[data-hyp-open]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sig = btn.dataset.hypOpen;
        this._namingSig = this._namingSig === sig ? null : sig;
        this._namingTargetId = "";
        this._namingName = "";
        this._namingArea = areaNames.includes("Kitchen") ? "Kitchen" : (areaNames[0] || "Unassigned");
        this._namingErr = null;
        this._render(itemsNow, hyps, itemsKwh);
        this.shadowRoot.getElementById("hyp-name-inp")?.focus();
      });
    });
    this.shadowRoot.querySelectorAll("[data-hyp-dismiss]").forEach((btn) => {
      btn.addEventListener("click", () => this._dismissHypothesized(btn.dataset.hypDismiss));
    });
    this.shadowRoot.querySelectorAll("[data-reject-dark]").forEach((btn) => {
      btn.addEventListener("click", () => this._rejectDarkLoad(btn.dataset.rejectDark));
    });
    this.shadowRoot.getElementById("hyp-target-sel")?.addEventListener("change", (e) => {
      this._namingTargetId = e.target.value;
      this._namingErr = null;
      this._render(itemsNow, hyps, itemsKwh);
      if (!this._namingTargetId) {
        this.shadowRoot.getElementById("hyp-name-inp")?.focus();
      }
    });
    this.shadowRoot.getElementById("hyp-name-inp")?.addEventListener("input", (e) => {
      this._namingName = e.target.value;
    });
    this.shadowRoot.getElementById("hyp-area-sel")?.addEventListener("change", (e) => {
      this._namingArea = e.target.value;
    });
    this.shadowRoot.getElementById("hyp-cancel-btn")?.addEventListener("click", () => {
      this._namingSig = null;
      this._namingTargetId = "";
      this._namingErr = null;
      this._lastSig = null;
      this._render();
    });
    this.shadowRoot.getElementById("hyp-save-btn")?.addEventListener("click", () => {
      const target = hyps.find((x) => x.sig === this._namingSig);
      this._saveHypothesized(target);
    });
  }
}

if (!customElements.get("wattology-top-consumers-card")) {
  customElements.define("wattology-top-consumers-card", WattologyTopConsumersCard);
}

/* Rooms live power + cumulative energy table card with proportional power bars and click-to-inspect. */
class WattologyRoomsCard extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this._hass = null;
    this._config = {};
    this._lastSig = null;
    this._trackedRefs = null;
    this._lastAreasRef = undefined;
    this._lastFullScanTs = 0;
  }

  setConfig(config) {
    this._config = config || {};
    this._lastSig = null;
    this._trackedRefs = null;
    this._lastAreasRef = undefined;
    this._lastFullScanTs = 0;
    this._render();
  }

  _collectData() {
    const hass = this._hass;
    const states = (hass && hass.states) ? hass.states : {};
    const areasObj = (hass && hass.areas) ? hass.areas : {};
    const entitiesObj = (hass && hass.entities) ? hass.entities : {};
    const devicesObj = (hass && hass.devices) ? hass.devices : {};

    const lightsOnByArea = {};
    for (const [eid, st] of Object.entries(states)) {
      if (!eid.startsWith("light.") || !st || st.state !== "on") continue;
      const ent = entitiesObj[eid];
      let areaId = ent && ent.area_id ? ent.area_id : null;
      if (!areaId && ent && ent.device_id && devicesObj[ent.device_id]) {
        areaId = devicesObj[ent.device_id].area_id || null;
      }
      if (areaId) {
        lightsOnByArea[areaId] = (lightsOnByArea[areaId] || 0) + 1;
      }
    }

    const rows = [];
    let sumP = 0;
    let sumE = 0;
    for (const [eid, st] of Object.entries(states)) {
      if (!eid.startsWith("sensor.") || !st || !st.attributes) continue;
      if (st.attributes.wattology_role !== "room_power") continue;
      const p = Number(st.state);
      const pVal = Number.isFinite(p) ? p : 0;
      sumP += pVal;

      const eId = eid.replace("_estimated_power", "_estimated_energy");
      const eSt = states[eId];
      const eNum = eSt ? Number(eSt.state) : NaN;
      const hasE = Number.isFinite(eNum);
      if (hasE) sumE += eNum;

      const areaName = String(
        st.attributes.area ||
        String(st.attributes.friendly_name || eid).replace(/\s*Estimated Power$/i, "")
      );
      const slug = String(st.attributes.area_slug || "");
      const hasArea = Boolean(slug && Object.prototype.hasOwnProperty.call(areasObj, slug));
      const onCount = hasArea ? (lightsOnByArea[slug] || 0) : 0;

      rows.push({
        eid,
        eId,
        pVal,
        eVal: hasE ? eNum : null,
        areaName,
        slug,
        hasArea,
        onCount,
      });
    }
    rows.sort((a, b) => b.pVal - a.pVal || a.areaName.localeCompare(b.areaName));

    const basePId = this._config.baseline_power || "";
    const baseEId = this._config.baseline_energy || "";
    const estTotId = this._config.estimated_total || "";
    const statusId = this._config.status_entity || "";

    const bPNum = basePId && states[basePId] ? Number(states[basePId].state) : 0;
    const bP = Number.isFinite(bPNum) ? bPNum : 0;
    sumP += bP;

    const bENum = baseEId && states[baseEId] ? Number(states[baseEId].state) : NaN;
    const hasBE = Number.isFinite(bENum);
    if (hasBE) sumE += bENum;

    const stObj = statusId && states[statusId] ? states[statusId] : null;
    const stSummary = stObj
      ? {
          state: stObj.state,
          version: stObj.attributes && stObj.attributes.version,
          updated_at: stObj.attributes && stObj.attributes.updated_at,
          topology: stObj.attributes && stObj.attributes.topology,
          active_features: stObj.attributes && stObj.attributes.active_features,
          test_r2: stObj.attributes && stObj.attributes.test_r2,
          test_mae_w: stObj.attributes && stObj.attributes.test_mae_w,
        }
      : null;

    return {
      rows,
      bP,
      bE: hasBE ? bENum : null,
      basePId,
      baseEId,
      estTotId,
      sumP,
      sumE,
      status: stSummary,
    };
  }

  set hass(hass) {
    this._hass = hass;
    const states = hass && hass.states ? hass.states : null;
    const areas = hass ? hass.areas : null;
    const now = Date.now();
    if (
      states &&
      this._trackedRefs &&
      areas === this._lastAreasRef &&
      now - this._lastFullScanTs < 30000
    ) {
      let changed = false;
      for (const [eid, prevRef] of this._trackedRefs) {
        if (states[eid] !== prevRef) {
          changed = true;
          break;
        }
      }
      if (!changed) return;
    }

    const data = this._collectData();
    if (states) {
      const refs = new Map();
      for (const [eid, st] of Object.entries(states)) {
        if (
          eid.startsWith("light.") ||
          (st && st.attributes && (st.attributes.wattology_role === "room_power" || st.attributes.wattology_role === "room_energy"))
        ) {
          refs.set(eid, st);
        }
      }
      for (const cfgKey of ["baseline_power", "baseline_energy", "estimated_total", "status_entity"]) {
        const cid = this._config[cfgKey];
        if (cid) refs.set(cid, states[cid]);
      }
      this._trackedRefs = refs;
      this._lastAreasRef = areas;
      this._lastFullScanTs = now;
    }
    const sig = JSON.stringify(data);
    if (sig !== this._lastSig) {
      this._lastSig = sig;
      this._render(data);
    }
  }

  getCardSize() {
    return 6;
  }

  _formatUpdated(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "";
    try {
      return d.toLocaleString(undefined, {
        month: "short",
        day: "numeric",
        hour: "numeric",
        minute: "2-digit",
      });
    } catch (_err) {
      return "";
    }
  }

  _render(dataArg) {
    const data = dataArg || this._collectData();
    const maxP = Math.max(1, data.bP, ...data.rows.map((r) => r.pVal));

    const rowsHtml = data.rows.map((r) => {
      const onTag = r.onCount > 0 ? `<span class="on-pill">${r.onCount} on</span>` : "";
      const roomLbl = r.hasArea
        ? `<a class="plain-link" href="/config/areas/area/${encodeURIComponent(r.slug)}" title="Open area">${_wattologyEsc(r.areaName)}</a>${onTag}`
        : `${_wattologyEsc(r.areaName)}${onTag}`;
      const isIdle = Math.round(r.pVal) <= 0;
      const barPct = isIdle ? 0 : Math.max(3, Math.min(100, (r.pVal / maxP) * 100));
      const pCell = `<button type="button" class="val-link" data-more-info="${_wattologyEsc(r.eid)}" title="Click to inspect power history">${Math.round(r.pVal).toLocaleString()}&nbsp;W</button>`;
      const eCell = r.eVal !== null
        ? `<button type="button" class="val-link" data-more-info="${_wattologyEsc(r.eId)}" title="Click to inspect energy history">${r.eVal.toFixed(2)}&nbsp;kWh</button>`
        : "—";
      return `<tr class="row-hover${isIdle ? " row-idle" : ""}">
        <td>
          <div>${roomLbl}</div>
          ${!isIdle ? `<div class="bar-track"><div class="bar-fill" style="width:${barPct.toFixed(1)}%;background:var(--primary-color,#03a9f4)"></div></div>` : ""}
        </td>
        <td class="col-num">${pCell}</td>
        <td class="col-num">${eCell}</td>
      </tr>`;
    }).join("");

    const basePct = data.bP > 0 ? Math.max(3, Math.min(100, (data.bP / maxP) * 100)) : 0;
    const basePCell = data.basePId
      ? `<button type="button" class="val-link" data-more-info="${_wattologyEsc(data.basePId)}" title="Click to inspect baseline history">${Math.round(data.bP).toLocaleString()}&nbsp;W</button>`
      : `${Math.round(data.bP).toLocaleString()}&nbsp;W`;
    const baseECell = data.bE !== null && data.baseEId
      ? `<button type="button" class="val-link" data-more-info="${_wattologyEsc(data.baseEId)}" title="Click to inspect baseline energy">${data.bE.toFixed(2)}&nbsp;kWh</button>`
      : "—";
    const totPCell = data.estTotId
      ? `<button type="button" class="val-link" data-more-info="${_wattologyEsc(data.estTotId)}" title="Click to inspect estimated total">${Math.round(data.sumP).toLocaleString()}&nbsp;W</button>`
      : `${Math.round(data.sumP).toLocaleString()}&nbsp;W`;

    let footHtml = "";
    const st = data.status;
    const refitBtnId = this._config.refit_button || "";
    if (st) {
      const verTag = st.version ? `v${st.version}` : "";
      const isLearning = st.state === "learning";
      let footTxt = "";
      if (isLearning) {
        footTxt = `<em>⏳ Learning power loads from history…</em>${verTag ? ` · ${_wattologyEsc(verTag)}` : ""}`;
      } else if (st.state === "warming_up") {
        footTxt = `<em>⏳ Waiting for enough history to estimate loads…</em>${verTag ? ` · ${_wattologyEsc(verTag)}` : ""}`;
      } else {
        const parts = [];
        const updStr = this._formatUpdated(st.updated_at);
        parts.push(updStr ? `Updated ${updStr}` : "Model");
        if (st.topology) parts.push(String(st.topology));
        if (st.active_features) parts.push(`${st.active_features} loads`);
        if (st.test_r2 !== null && st.test_r2 !== undefined) parts.push(`R²\u00a0${Number(st.test_r2).toFixed(2)}`);
        if (st.test_mae_w !== null && st.test_mae_w !== undefined) parts.push(`±${Math.round(Number(st.test_mae_w))}\u00a0W`);
        if (verTag) parts.push(verTag);
        footTxt = _wattologyEsc(parts.join(" · "));
      }
      const refitBtnHtml = refitBtnId
        ? `<button type="button" id="rooms-relearn-btn" class="foot-action" ${isLearning ? "disabled" : ""} title="Re-learn power loads from Home Assistant history">${isLearning ? "⏳ Learning…" : "✨ Learn Loads"}</button>`
        : "";
      footHtml = `<div class="meta-foot meta-foot-row"><span>${footTxt}</span>${refitBtnHtml}</div>`;
    }

    this.shadowRoot.innerHTML = `
      <style>${WATTOLOGY_TABLE_STYLES}</style>
      <ha-card>
        <table>
          <thead>
            <tr>
              <th>Room</th>
              <th class="col-num">Now</th>
              <th class="col-num">Total</th>
            </tr>
          </thead>
          <tbody>
            ${rowsHtml}
            <tr class="row-hover">
              <td>
                <div>Baseline</div>
                ${basePct > 0 ? `<div class="bar-track"><div class="bar-fill" style="width:${basePct.toFixed(1)}%;background:#6366f1"></div></div>` : ""}
              </td>
              <td class="col-num">${basePCell}</td>
              <td class="col-num">${baseECell}</td>
            </tr>
            <tr class="row-summary">
              <td>Estimated Total</td>
              <td class="col-num">${totPCell}</td>
              <td class="col-num">${data.sumE.toFixed(2)}&nbsp;kWh</td>
            </tr>
          </tbody>
        </table>
        ${footHtml}
      </ha-card>
    `;

    this.shadowRoot.querySelectorAll("[data-more-info]").forEach((btn) => {
      btn.addEventListener("click", () => _wattologyMoreInfo(this, btn.dataset.moreInfo));
    });
    this.shadowRoot.getElementById("rooms-relearn-btn")?.addEventListener("click", () => {
      const eid = this._config.refit_button;
      if (this._hass && eid) {
        this._hass.callService("button", "press", { entity_id: eid });
      }
    });
  }
}

if (!customElements.get("wattology-rooms-card")) {
  customElements.define("wattology-rooms-card", WattologyRoomsCard);
}

/* Theme-native Long-Term Energy & Outside Temperature card (single ha-card, no double border, live HA theme colors). */
class WattologyLongTermCard extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this._hass = null;
    this._config = {};
    this._lastSig = null;
    this._lastStateRef = undefined;
  }

  setConfig(config) {
    this._config = config || {};
    this._lastSig = null;
    this._lastStateRef = undefined;
    this._render();
  }

  set hass(hass) {
    this._hass = hass;
    const eid = this._config.entity;
    const st = eid && hass && hass.states ? hass.states[eid] : null;
    if (st === this._lastStateRef) return;
    this._lastStateRef = st;
    const attrs = (st && st.attributes) || {};
    const sig = JSON.stringify({
      months: attrs.months || [],
      total_kwh: attrs.total_kwh,
      peak_month: attrs.peak_month,
      low_month: attrs.low_month,
      temp_unit: attrs.temp_unit,
    });
    if (sig !== this._lastSig) {
      this._lastSig = sig;
      this._render(attrs);
    }
  }

  getCardSize() {
    return 5;
  }

  _catmullRom(pts, tension = 0.25) {
    if (!pts.length) return "";
    if (pts.length === 1) return `M ${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)}`;
    if (pts.length === 2) return `M ${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)} L ${pts[1][0].toFixed(1)} ${pts[1][1].toFixed(1)}`;
    const parts = [`M ${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)}`];
    for (let i = 0; i < pts.length - 1; i += 1) {
      const p0 = pts[Math.max(0, i - 1)];
      const p1 = pts[i];
      const p2 = pts[i + 1];
      const p3 = pts[Math.min(pts.length - 1, i + 2)];
      const cp1x = p1[0] + (p2[0] - p0[0]) * tension;
      const cp1y = p1[1] + (p2[1] - p0[1]) * tension;
      const cp2x = p2[0] - (p3[0] - p1[0]) * tension;
      const cp2y = p2[1] - (p3[1] - p1[1]) * tension;
      parts.push(`C ${cp1x.toFixed(1)} ${cp1y.toFixed(1)}, ${cp2x.toFixed(1)} ${cp2y.toFixed(1)}, ${p2[0].toFixed(1)} ${p2[1].toFixed(1)}`);
    }
    return parts.join(" ");
  }

  _render(attrsArg) {
    const eid = this._config.entity;
    const st = eid && this._hass && this._hass.states ? this._hass.states[eid] : null;
    const attrs = attrsArg || (st && st.attributes) || {};
    const months = (Array.isArray(attrs.months) ? attrs.months : []).slice(-24);
    const tempUnit = String(attrs.temp_unit || "°F");

    if (!months.length) {
      this.shadowRoot.innerHTML = `
        <style>
          :host { display: block; }
          ha-card { padding: 18px; color: var(--secondary-text-color); font-size: 13.5px; font-style: italic; }
        </style>
        <ha-card>Waiting for long-term statistics from Home Assistant recorder…</ha-card>
      `;
      return;
    }

    const totalKwh = Number(attrs.total_kwh ?? months.reduce((s, m) => s + Number(m.kwh || 0), 0));
    const peak = attrs.peak_month;
    const low = attrs.low_month;
    const peakTxt = peak && typeof peak === "object"
      ? `${peak.label} (${Math.round(Number(peak.kwh || 0)).toLocaleString()} kWh)`
      : peak ? String(peak) : "—";
    const lowTxt = low && typeof low === "object"
      ? `${low.label} (${Math.round(Number(low.kwh || 0)).toLocaleString()} kWh)`
      : low ? String(low) : "—";

    const W = 640;
    const H = 236;
    const hasTemp = months.some((m) => m.avg_temp !== null && m.avg_temp !== undefined);
    const padL = 46;
    const padR = hasTemp ? 44 : 14;
    const padT = 18;
    const padB = 34;
    const cw = W - padL - padR;
    const ch = H - padT - padB;

    const maxKwh = Math.max(1, ...months.map((m) => Number(m.kwh || 0)));
    const stepKwh = maxKwh <= 500 ? 100 : maxKwh <= 1200 ? 200 : 500;
    const yMax = Math.max(stepKwh, (Math.floor(maxKwh / stepKwh) + 1) * stepKwh);

    const tempVals = months.map((m) => m.avg_temp).filter((v) => v !== null && v !== undefined).map(Number);
    let tLo = 0;
    let tHi = 100;
    if (tempVals.length) {
      tLo = Math.min(...tempVals) - 5;
      tHi = Math.max(...tempVals) + 5;
      if (tHi - tLo < 10) tHi = tLo + 10;
    }

    const slotW = cw / months.length;
    const barW = Math.max(6, Math.min(34, slotW * 0.62));
    const labelEvery = months.length > 14 ? 2 : 1;

    const gridSvg = [];
    for (let i = 0; i <= 4; i += 1) {
      const val = (yMax / 4) * i;
      const y = padT + ch - (val / yMax) * ch;
      gridSvg.push(
        `<line x1="${padL}" x2="${W - padR}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="var(--divider-color, rgba(127,127,127,0.22))" ${i > 0 ? 'stroke-dasharray="3,3"' : ""} />`
      );
      gridSvg.push(
        `<text x="${padL - 7}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="var(--secondary-text-color)" font-size="11">${Math.round(val)}</text>`
      );
      if (hasTemp && (i === 0 || i === 2 || i === 4)) {
        const tv = tLo + ((tHi - tLo) * i) / 4;
        gridSvg.push(
          `<text x="${W - padR + 7}" y="${(y + 4).toFixed(1)}" text-anchor="start" fill="#f59e0b" font-size="11">${Math.round(tv)}${_wattologyEsc(tempUnit)}</text>`
        );
      }
    }

    const barsSvg = [];
    const tempPts = [];
    months.forEach((m, idx) => {
      const kwh = Math.max(0, Number(m.kwh || 0));
      const cx = padL + slotW * (idx + 0.5);
      const bh = (kwh / yMax) * ch;
      const by = padT + ch - bh;
      const bx = cx - barW / 2;
      const partial = Boolean(m.partial);
      const tip = `${m.label}: ${Math.round(kwh).toLocaleString()} kWh${m.avg_temp != null ? ` · ${Number(m.avg_temp).toFixed(1)}${tempUnit}` : ""}${partial ? " (month to date)" : ""}`;
      barsSvg.push(
        `<g class="bar-g"><title>${_wattologyEsc(tip)}</title><rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(1, bh).toFixed(1)}" rx="4" fill="url(#wtBarGrad)" opacity="${partial ? "0.48" : "0.92"}" /></g>`
      );
      if (idx % labelEvery === 0 || idx === months.length - 1) {
        const shortLbl = String(m.label || "").replace(/\s+20(\d\d)$/, " '$1");
        barsSvg.push(
          `<text x="${cx.toFixed(1)}" y="${(padT + ch + 18).toFixed(1)}" text-anchor="middle" fill="var(--secondary-text-color)" font-size="11">${_wattologyEsc(shortLbl)}</text>`
        );
      }
      if (hasTemp && m.avg_temp !== null && m.avg_temp !== undefined) {
        const ty = padT + ch - ((Number(m.avg_temp) - tLo) / (tHi - tLo)) * ch;
        tempPts.push([cx, ty, m]);
      }
    });

    const tempSvg = [];
    if (tempPts.length >= 2) {
      tempSvg.push(
        `<path d="${this._catmullRom(tempPts)}" fill="none" stroke="#f59e0b" stroke-width="2.5" stroke-linecap="round" />`
      );
    }
    tempPts.forEach(([cx, ty, m]) => {
      tempSvg.push(
        `<circle cx="${cx.toFixed(1)}" cy="${ty.toFixed(1)}" r="3.5" fill="#f59e0b" stroke="var(--ha-card-background, var(--card-background-color, #fff))" stroke-width="1.5"><title>${_wattologyEsc(m.label)}: ${Number(m.avg_temp).toFixed(1)}${_wattologyEsc(tempUnit)}</title></circle>`
      );
    });

    this.shadowRoot.innerHTML = `
      <style>
        :host { display: block; }
        ha-card {
          padding: 14px 16px 12px;
          color: var(--primary-text-color);
        }
        .kpis {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 8px 16px;
          margin-bottom: 10px;
          padding-bottom: 10px;
          border-bottom: 1px solid var(--divider-color, rgba(127,127,127,0.16));
        }
        .kpi-row {
          display: flex;
          flex-wrap: wrap;
          gap: 8px 18px;
          font-size: 12.5px;
        }
        .kpi-lbl {
          color: var(--secondary-text-color);
          margin-right: 4px;
        }
        .kpi-val {
          font-weight: 600;
          font-variant-numeric: tabular-nums;
        }
        .legend {
          display: flex;
          align-items: center;
          gap: 12px;
          font-size: 11.5px;
          color: var(--secondary-text-color);
        }
        .leg-dot {
          display: inline-block;
          width: 8px;
          height: 8px;
          border-radius: 2px;
          margin-right: 4px;
          vertical-align: middle;
        }
        svg {
          width: 100%;
          height: auto;
          display: block;
          font-family: inherit;
        }
        .bar-g rect { transition: opacity 0.15s; }
        .bar-g:hover rect { opacity: 1 !important; filter: brightness(1.08); }
      </style>
      <ha-card>
        <div class="kpis">
          <div class="kpi-row">
            <span><span class="kpi-lbl">Total</span><span class="kpi-val">${Math.round(totalKwh).toLocaleString()}\u00a0kWh</span></span>
            <span><span class="kpi-lbl">Peak</span><span class="kpi-val">${_wattologyEsc(peakTxt)}</span></span>
            <span><span class="kpi-lbl">Low</span><span class="kpi-val">${_wattologyEsc(lowTxt)}</span></span>
          </div>
          <div class="legend">
            <span><span class="leg-dot" style="background:var(--primary-color,#03a9f4)"></span>kWh</span>
            ${hasTemp ? `<span><span class="leg-dot" style="background:#f59e0b;border-radius:50%"></span>Temp (${_wattologyEsc(tempUnit)})</span>` : ""}
          </div>
        </div>
        <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">
          <defs>
            <linearGradient id="wtBarGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="var(--primary-color, #03a9f4)" stop-opacity="0.95" />
              <stop offset="100%" stop-color="var(--primary-color, #03a9f4)" stop-opacity="0.45" />
            </linearGradient>
          </defs>
          ${gridSvg.join("")}
          ${barsSvg.join("")}
          ${tempSvg.join("")}
        </svg>
      </ha-card>
    `;
  }
}

if (!customElements.get("wattology-long-term-card")) {
  customElements.define("wattology-long-term-card", WattologyLongTermCard);
}
