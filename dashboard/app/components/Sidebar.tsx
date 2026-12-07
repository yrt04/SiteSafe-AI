'use client';

import { ActiveView, DetectionSettings } from '../types';

interface SidebarProps {
  activeView: ActiveView;
  onSelectView: (view: ActiveView) => void;
  connected: boolean;
  wsLatencyMs: number | null;
  unacknowledgedCount: number;
  settings: DetectionSettings;
  redZoneVertexCount: number;
  onReconnect: () => void;
}

const NAV_ITEMS: ReadonlyArray<{ id: ActiveView; label: string; code: string }> = [
  { id: 'monitor', label: 'Live Monitor', code: '01' },
  { id: 'audit', label: 'Violation Audit Log', code: '02' },
  { id: 'settings', label: 'Detection Rules', code: '03' },
];

export default function Sidebar({
  activeView,
  onSelectView,
  connected,
  wsLatencyMs,
  unacknowledgedCount,
  settings,
  redZoneVertexCount,
  onReconnect,
}: SidebarProps) {
  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <div className="brand-mark" aria-hidden="true">SS</div>
        <div>
          <div className="brand-title">SiteSafe AI</div>
          <div className="brand-subtitle">PPE &amp; Hazard Command</div>
        </div>
      </div>

      <div className="sidebar-section-label">OPERATIONS</div>
      <nav className="sidebar-nav" aria-label="Primary views">
        {NAV_ITEMS.map((item) => {
          const isActive = activeView === item.id;
          return (
            <button
              key={item.id}
              type="button"
              className={`nav-btn ${isActive ? 'active' : ''}`}
              onClick={() => onSelectView(item.id)}
            >
              <span className="nav-code">{item.code}</span>
              <span className="nav-label">{item.label}</span>
              {item.id === 'audit' && unacknowledgedCount > 0 && (
                <span className="nav-badge" title={`${unacknowledgedCount} unacknowledged violations`}>
                  {unacknowledgedCount}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      <div className="sidebar-footer">
        <div className="telemetry-box">
          <div className="telemetry-row">
            <span className={`conn-dot ${connected ? 'online' : 'offline'}`} />
            <span className="telemetry-status-label">
              {connected ? 'ENGINE CONNECTED' : 'ENGINE OFFLINE'}
            </span>
          </div>
          <div className="telemetry-meta">
            <span>WS: {connected && wsLatencyMs !== null ? `${wsLatencyMs} ms` : '--'}</span>
            <span>CONF: {Math.round(settings.confidence_threshold * 100)}%</span>
            <span>CD: {settings.cooldown_seconds}s</span>
          </div>
          <div className="telemetry-rules">
            <span className={`rule-chip ${settings.require_helmet ? 'enabled' : 'disabled'}`}>
              HELMET {settings.require_helmet ? 'ON' : 'OFF'}
            </span>
            <span className={`rule-chip ${settings.require_vest ? 'enabled' : 'disabled'}`}>
              VEST {settings.require_vest ? 'ON' : 'OFF'}
            </span>
          </div>
          <div className="telemetry-rules">
            <span className={`rule-chip ${settings.require_goggles ? 'enabled' : 'disabled'}`}>
              GOG {settings.require_goggles ? 'ON' : 'OFF'}
            </span>
            <span className={`rule-chip ${settings.require_gloves ? 'enabled' : 'disabled'}`}>
              GLV {settings.require_gloves ? 'ON' : 'OFF'}
            </span>
            <span className={`rule-chip ${settings.require_boots ? 'enabled' : 'disabled'}`}>
              BTS {settings.require_boots ? 'ON' : 'OFF'}
            </span>
          </div>
          <div className="telemetry-rules">
            <span className={`rule-chip ${settings.enable_red_zone && redZoneVertexCount >= 3 ? 'hazard' : 'disabled'}`}>
              ROI {settings.enable_red_zone ? (redZoneVertexCount >= 3 ? `${redZoneVertexCount}PT` : 'READY') : 'OFF'}
            </span>
            <span className={`rule-chip ${settings.enable_machinery_proxy ? 'enabled' : 'disabled'}`}>
              MACH {settings.enable_machinery_proxy ? `${settings.machinery_proximity_px}PX` : 'OFF'}
            </span>
          </div>
          <div className="telemetry-rules">
            <span className={`rule-chip ${settings.privacy_blur ? 'pdpl' : 'disabled'}`}>
              PDPL {settings.privacy_blur ? 'BLUR' : 'OFF'}
            </span>
            <span className={`rule-chip ${settings.show_debug_classes ? 'enabled' : 'disabled'}`}>
              DBG {settings.show_debug_classes ? '11-CLS' : 'CORE'}
            </span>
          </div>
          {!connected && (
            <button type="button" className="btn-reconnect" onClick={onReconnect}>
              Reconnect Server
            </button>
          )}
        </div>
      </div>
    </aside>
  );
}
