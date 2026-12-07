'use client';

import { useState, useEffect } from 'react';
import { DetectionSettings } from '../types';

interface SettingsViewProps {
  serverSettings: DetectionSettings;
  connected: boolean;
  lastSavedMessage: string | null;
  onApplySettings: (next: DetectionSettings) => void;
}

const DEFAULT_SETTINGS: DetectionSettings = {
  confidence_threshold: 0.35,
  cooldown_seconds: 10,
  require_helmet: true,
  require_vest: true,
  require_goggles: false,
  require_gloves: false,
  require_boots: false,
  enable_red_zone: true,
  enable_machinery_proxy: true,
  machinery_proximity_px: 60,
  privacy_blur: false,
  show_debug_classes: false,
};

export default function SettingsView({
  serverSettings,
  connected,
  lastSavedMessage,
  onApplySettings,
}: SettingsViewProps) {
  const [draft, setDraft] = useState<DetectionSettings>(serverSettings);

  useEffect(() => {
    setDraft(serverSettings);
  }, [serverSettings]);

  const hasUnsavedChanges =
    Math.abs(draft.confidence_threshold - serverSettings.confidence_threshold) > 0.001 ||
    Math.abs(draft.cooldown_seconds - serverSettings.cooldown_seconds) > 0.1 ||
    draft.require_helmet !== serverSettings.require_helmet ||
    draft.require_vest !== serverSettings.require_vest ||
    draft.require_goggles !== serverSettings.require_goggles ||
    draft.require_gloves !== serverSettings.require_gloves ||
    draft.require_boots !== serverSettings.require_boots ||
    draft.enable_red_zone !== serverSettings.enable_red_zone ||
    draft.enable_machinery_proxy !== serverSettings.enable_machinery_proxy ||
    draft.machinery_proximity_px !== serverSettings.machinery_proximity_px ||
    draft.privacy_blur !== serverSettings.privacy_blur ||
    draft.show_debug_classes !== serverSettings.show_debug_classes;

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onApplySettings(draft);
  };

  const handleResetDefaults = () => {
    setDraft(DEFAULT_SETTINGS);
    onApplySettings(DEFAULT_SETTINGS);
  };

  return (
    <section className="view-panel settings-layout">
      <form className="settings-card" onSubmit={handleSubmit}>
        <div className="settings-card-header">
          <div>
            <h2 className="panel-title">Live Detection, Privacy &amp; Hazard Parameters</h2>
            <p className="panel-subtitle">
              Updates apply immediately to the active inference pipeline without restarting the server.
            </p>
          </div>
          {hasUnsavedChanges ? (
            <span className="status-tag pending">UNSAVED CHANGES</span>
          ) : (
            <span className="status-tag resolved">SYNCED WITH SERVER</span>
          )}
        </div>

        <div className="setting-row">
          <div className="setting-info">
            <label htmlFor="conf-slider" className="setting-label">
              YOLO Confidence Threshold
            </label>
            <p className="setting-desc">
              Minimum detection score required to retain person and PPE bounding boxes (range 0.15 &ndash; 0.85).
            </p>
          </div>
          <div className="setting-control-wide">
            <input
              id="conf-slider"
              type="range"
              min={0.15}
              max={0.85}
              step={0.05}
              value={draft.confidence_threshold}
              onChange={(e) =>
                setDraft((prev) => ({ ...prev, confidence_threshold: parseFloat(e.target.value) }))
              }
              className="industrial-slider"
            />
            <span className="slider-readout">
              {draft.confidence_threshold.toFixed(2)} ({Math.round(draft.confidence_threshold * 100)}%)
            </span>
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-info">
            <label htmlFor="cooldown-slider" className="setting-label">
              Violation Alert Cooldown (Seconds)
            </label>
            <p className="setting-desc">
              Minimum interval between consecutive SQLite inserts and JPEG snapshots of the same violation type (3s &ndash; 60s).
            </p>
          </div>
          <div className="setting-control-wide">
            <input
              id="cooldown-slider"
              type="range"
              min={3}
              max={60}
              step={1}
              value={draft.cooldown_seconds}
              onChange={(e) =>
                setDraft((prev) => ({ ...prev, cooldown_seconds: parseInt(e.target.value, 10) }))
              }
              className="industrial-slider"
            />
            <span className="slider-readout">{draft.cooldown_seconds}s</span>
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-info">
            <span className="setting-label">Enforce Safety Helmet Rule (NO_HELMET)</span>
            <p className="setting-desc">
              Evaluate anatomical Head ROI (top 40% + crown margin) for hard-hat presence on every detected worker.
            </p>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={draft.require_helmet}
            className={`toggle-switch ${draft.require_helmet ? 'on' : 'off'}`}
            onClick={() => setDraft((prev) => ({ ...prev, require_helmet: !prev.require_helmet }))}
          >
            <span className="toggle-knob" />
            <span className="toggle-text">{draft.require_helmet ? 'ENABLED' : 'DISABLED'}</span>
          </button>
        </div>

        <div className="setting-row">
          <div className="setting-info">
            <span className="setting-label">Enforce High-Visibility Vest Rule (NO_VEST)</span>
            <p className="setting-desc">
              Evaluate anatomical Torso ROI (20% &ndash; 80% height) for high-visibility vest containment on every detected worker.
            </p>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={draft.require_vest}
            className={`toggle-switch ${draft.require_vest ? 'on' : 'off'}`}
            onClick={() => setDraft((prev) => ({ ...prev, require_vest: !prev.require_vest }))}
          >
            <span className="toggle-knob" />
            <span className="toggle-text">{draft.require_vest ? 'ENABLED' : 'DISABLED'}</span>
          </button>
        </div>

        <div className="setting-row">
          <div className="setting-info">
            <span className="setting-label">Enforce Goggles Rule (NO_GOGGLES)</span>
            <p className="setting-desc">
              Evaluate anatomical Head ROI (top 40% height) for safety goggles presence or explicit no_goggle detections.
            </p>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={draft.require_goggles}
            className={`toggle-switch ${draft.require_goggles ? 'on' : 'off'}`}
            onClick={() => setDraft((prev) => ({ ...prev, require_goggles: !prev.require_goggles }))}
          >
            <span className="toggle-knob" />
            <span className="toggle-text">{draft.require_goggles ? 'ENABLED' : 'DISABLED'}</span>
          </button>
        </div>

        <div className="setting-row">
          <div className="setting-info">
            <span className="setting-label">Enforce Gloves Rule (NO_GLOVES)</span>
            <p className="setting-desc">
              Evaluate anatomical Hands/Mid-Body ROI (25% &ndash; 85% height) for protective gloves or explicit no_gloves detections.
            </p>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={draft.require_gloves}
            className={`toggle-switch ${draft.require_gloves ? 'on' : 'off'}`}
            onClick={() => setDraft((prev) => ({ ...prev, require_gloves: !prev.require_gloves }))}
          >
            <span className="toggle-knob" />
            <span className="toggle-text">{draft.require_gloves ? 'ENABLED' : 'DISABLED'}</span>
          </button>
        </div>

        <div className="setting-row">
          <div className="setting-info">
            <span className="setting-label">Enforce Boots Rule (NO_BOOTS)</span>
            <p className="setting-desc">
              Evaluate anatomical Feet/Lower-Body ROI (70% &ndash; 100% height) for safety boots or explicit no_boots detections.
            </p>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={draft.require_boots}
            className={`toggle-switch ${draft.require_boots ? 'on' : 'off'}`}
            onClick={() => setDraft((prev) => ({ ...prev, require_boots: !prev.require_boots }))}
          >
            <span className="toggle-knob" />
            <span className="toggle-text">{draft.require_boots ? 'ENABLED' : 'DISABLED'}</span>
          </button>
        </div>

        <div className="setting-row">
          <div className="setting-info">
            <span className="setting-label">Enable Red Zone Polygon (RED_ZONE_BREACH)</span>
            <p className="setting-desc">
              Overlay interactive restricted polygon ROI and flag workers on footpoint entry, torso-center entry, or &ge;15% bounding-box overlap.
            </p>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={draft.enable_red_zone}
            className={`toggle-switch ${draft.enable_red_zone ? 'on' : 'off'}`}
            onClick={() => setDraft((prev) => ({ ...prev, enable_red_zone: !prev.enable_red_zone }))}
          >
            <span className="toggle-knob" />
            <span className="toggle-text">{draft.enable_red_zone ? 'ENABLED' : 'DISABLED'}</span>
          </button>
        </div>

        <div className="setting-row">
          <div className="setting-info">
            <span className="setting-label">Enable Machinery Proximity (COCO Proxy)</span>
            <p className="setting-desc">
              Run secondary pretrained COCO yolo11n.pt pass on heavy vehicle classes (bus/truck) and flag nearby workers as RED_ZONE_BREACH.
            </p>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={draft.enable_machinery_proxy}
            className={`toggle-switch ${draft.enable_machinery_proxy ? 'on' : 'off'}`}
            onClick={() =>
              setDraft((prev) => ({ ...prev, enable_machinery_proxy: !prev.enable_machinery_proxy }))
            }
          >
            <span className="toggle-knob" />
            <span className="toggle-text">{draft.enable_machinery_proxy ? 'ENABLED' : 'DISABLED'}</span>
          </button>
        </div>

        <div className="setting-row">
          <div className="setting-info">
            <label htmlFor="machinery-margin-slider" className="setting-label">
              Machinery Proximity Margin (px)
            </label>
            <p className="setting-desc">
              Minimum clearance buffer around detected MACHINERY boxes before triggering a RED_ZONE_BREACH alert (20 &ndash; 150 px).
            </p>
          </div>
          <div className="setting-control-wide">
            <input
              id="machinery-margin-slider"
              type="range"
              min={20}
              max={150}
              step={5}
              disabled={!draft.enable_machinery_proxy}
              value={draft.machinery_proximity_px}
              onChange={(e) =>
                setDraft((prev) => ({ ...prev, machinery_proximity_px: parseInt(e.target.value, 10) }))
              }
              className="industrial-slider"
            />
            <span className="slider-readout">{draft.machinery_proximity_px} px</span>
          </div>
        </div>

        <div className="setting-row">
          <div className="setting-info">
            <span className="setting-label">Saudi PDPL Worker Face Blur</span>
            <p className="setting-desc">
              Apply post-inference Gaussian anonymization to each worker&apos;s face region (10% &ndash; 35% height, 25% &ndash; 75% width) on live streams and saved evidence snapshots without affecting PPE accuracy.
            </p>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={draft.privacy_blur}
            className={`toggle-switch ${draft.privacy_blur ? 'on' : 'off'}`}
            onClick={() => setDraft((prev) => ({ ...prev, privacy_blur: !prev.privacy_blur }))}
          >
            <span className="toggle-knob" />
            <span className="toggle-text">{draft.privacy_blur ? 'ENABLED' : 'DISABLED'}</span>
          </button>
        </div>

        <div className="setting-row">
          <div className="setting-info">
            <span className="setting-label">Show All 11 Raw Classes (Debug Overlay)</span>
            <p className="setting-desc">
              When disabled (default), suppress auxiliary classes (none, no_goggle, no_gloves, no_boots) so only workers, active PPE classes, machinery, and triggered violations render.
            </p>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={draft.show_debug_classes}
            className={`toggle-switch ${draft.show_debug_classes ? 'on' : 'off'}`}
            onClick={() =>
              setDraft((prev) => ({ ...prev, show_debug_classes: !prev.show_debug_classes }))
            }
          >
            <span className="toggle-knob" />
            <span className="toggle-text">{draft.show_debug_classes ? 'ENABLED' : 'DISABLED'}</span>
          </button>
        </div>

        <div className="settings-actions">
          <div className="settings-feedback">
            {lastSavedMessage && <span className="saved-banner">{lastSavedMessage}</span>}
          </div>
          <div className="toolbar-actions">
            <button
              type="button"
              className="ctrl-btn"
              disabled={!connected}
              onClick={handleResetDefaults}
            >
              Reset Defaults
            </button>
            <button
              type="submit"
              className="ctrl-btn primary"
              disabled={!connected}
            >
              Apply Settings
            </button>
          </div>
        </div>
      </form>
    </section>
  );
}
