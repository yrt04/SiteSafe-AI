'use client';

import { AuditAnalytics, AuditFilter, ViolationRecord } from '../types';

interface AuditLogViewProps {
  records: ViolationRecord[];
  analytics: AuditAnalytics;
  totalCount: number;
  unacknowledgedCount: number;
  activeFilter: AuditFilter;
  connected: boolean;
  onSelectFilter: (filter: AuditFilter) => void;
  onRefresh: () => void;
  onExportCsv: () => void;
  onAcknowledgeAll: () => void;
  onInspect: (record: ViolationRecord) => void;
  onAcknowledge: (id: number) => void;
}

const FILTERS: ReadonlyArray<{ id: AuditFilter; label: string }> = [
  { id: 'ALL', label: 'ALL' },
  { id: 'NO_HELMET', label: 'NO_HELMET' },
  { id: 'NO_VEST', label: 'NO_VEST' },
  { id: 'RED_ZONE_BREACH', label: 'RED_ZONE_BREACH' },
  { id: 'NO_GOGGLES', label: 'NO_GOGGLES' },
  { id: 'NO_GLOVES', label: 'NO_GLOVES' },
  { id: 'NO_BOOTS', label: 'NO_BOOTS' },
  { id: 'UNACKNOWLEDGED', label: 'UNACKNOWLEDGED' },
];

const HAZARD_LABELS: Record<string, string> = {
  NO_HELMET: 'Missing Safety Helmet (NO_HELMET)',
  NO_VEST: 'Missing High-Vis Vest (NO_VEST)',
  RED_ZONE_BREACH: 'Red Zone / Machinery Breach',
  NO_GOGGLES: 'Missing Safety Goggles (NO_GOGGLES)',
  NO_GLOVES: 'Missing Safety Gloves (NO_GLOVES)',
  NO_BOOTS: 'Missing Safety Boots (NO_BOOTS)',
};

function getBadgeVariant(type: string): string {
  if (type === 'NO_HELMET') return 'helmet';
  if (type === 'NO_VEST') return 'vest';
  if (type === 'RED_ZONE_BREACH') return 'redzone';
  if (type === 'NO_GOGGLES') return 'goggles';
  if (type === 'NO_GLOVES') return 'gloves';
  if (type === 'NO_BOOTS') return 'boots';
  return 'helmet';
}

export default function AuditLogView({
  records,
  analytics,
  totalCount,
  unacknowledgedCount,
  activeFilter,
  connected,
  onSelectFilter,
  onRefresh,
  onExportCsv,
  onAcknowledgeAll,
  onInspect,
  onAcknowledge,
}: AuditLogViewProps) {
  const total = analytics.total;
  const ackCount = analytics.acknowledged;
  const pendingCount = analytics.unacknowledged;
  const ackPct = total > 0 ? Math.round((ackCount / total) * 100) : 100;
  const pendingPct = total > 0 ? 100 - ackPct : 0;

  const typeRows = [
    { key: 'NO_HELMET', label: 'NO_HELMET', count: analytics.by_type.NO_HELMET || 0, barClass: 'bar-helmet' },
    { key: 'NO_VEST', label: 'NO_VEST', count: analytics.by_type.NO_VEST || 0, barClass: 'bar-vest' },
    { key: 'RED_ZONE_BREACH', label: 'RED_ZONE_BREACH', count: analytics.by_type.RED_ZONE_BREACH || 0, barClass: 'bar-redzone' },
    { key: 'NO_GOGGLES', label: 'NO_GOGGLES', count: analytics.by_type.NO_GOGGLES || 0, barClass: 'bar-goggles' },
    { key: 'NO_GLOVES', label: 'NO_GLOVES', count: analytics.by_type.NO_GLOVES || 0, barClass: 'bar-gloves' },
    { key: 'NO_BOOTS', label: 'NO_BOOTS', count: analytics.by_type.NO_BOOTS || 0, barClass: 'bar-boots' },
  ];

  const topHazardRow = [...typeRows].sort((a, b) => b.count - a.count)[0];
  const topHazardLabel =
    total > 0 && topHazardRow && topHazardRow.count > 0
      ? `${HAZARD_LABELS[topHazardRow.key] || topHazardRow.key} (${topHazardRow.count})`
      : 'No incidents logged';

  return (
    <div className="audit-page-stack">
      <section className="analytics-strip" aria-label="Safety audit analytics summary">
        <div className="analytics-card">
          <div className="analytics-card-head">
            <h2 className="panel-title">Violations by Hazard Type</h2>
            <span className="mono-muted">{total} total incidents</span>
          </div>
          <div className="hazard-bars">
            {typeRows.map((item) => {
              const pct = total > 0 ? Math.round((item.count / total) * 100) : 0;
              return (
                <div key={item.key} className="hazard-bar-row">
                  <div className="hazard-bar-meta">
                    <span className={`vtype-badge ${getBadgeVariant(item.key)}`}>{item.label}</span>
                    <span className="hazard-bar-stat">
                      {item.count} ({pct}%)
                    </span>
                  </div>
                  <div className="progress-track">
                    <div
                      className={`progress-fill ${item.barClass}`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="analytics-card">
          <div className="analytics-card-head">
            <h2 className="panel-title">Incident Triage Status</h2>
            <span className="mono-muted">{ackPct}% resolved</span>
          </div>

          <div className="triage-metrics-row">
            <div className="triage-metric-box resolved">
              <span className="triage-metric-label">ACKNOWLEDGED / RESOLVED</span>
              <span className="triage-metric-val">{ackCount}</span>
            </div>
            <div className="triage-metric-box pending">
              <span className="triage-metric-label">PENDING REVIEW</span>
              <span className="triage-metric-val">{pendingCount}</span>
            </div>
          </div>

          <div className="triage-segmented-track" aria-label="Triage resolution progress">
            <div
              className="triage-seg-ack"
              style={{ width: `${total > 0 ? ackPct : 100}%` }}
            />
            {pendingPct > 0 && (
              <div
                className="triage-seg-pending"
                style={{ width: `${pendingPct}%` }}
              />
            )}
          </div>

          <div className="top-hazard-footer">
            <span className="meta-label">TOP RECURRING HAZARD</span>
            <span className="top-hazard-value">{topHazardLabel}</span>
          </div>
        </div>
      </section>

      <section className="view-panel">
        <div className="audit-toolbar">
          <div className="filter-pills" role="tablist" aria-label="Violation filters">
            {FILTERS.map((f) => (
              <button
                key={f.id}
                type="button"
                className={`filter-pill ${f.id === 'RED_ZONE_BREACH' ? 'pill-redzone' : ''} ${activeFilter === f.id ? 'active' : ''}`}
                onClick={() => onSelectFilter(f.id)}
              >
                {f.label}
                {f.id === 'ALL' && <span className="pill-count">{totalCount}</span>}
                {f.id === 'UNACKNOWLEDGED' && (
                  <span className="pill-count">{unacknowledgedCount}</span>
                )}
              </button>
            ))}
          </div>

          <div className="toolbar-actions">
            <button
              type="button"
              className="ctrl-btn ack-all"
              disabled={!connected || unacknowledgedCount === 0}
              onClick={onAcknowledgeAll}
              title={
                unacknowledgedCount > 0
                  ? `Mark all ${unacknowledgedCount} pending violations as acknowledged`
                  : 'No pending violations to acknowledge'
              }
            >
              Acknowledge All{unacknowledgedCount > 0 ? ` (${unacknowledgedCount})` : ''}
            </button>
            <button
              type="button"
              className="ctrl-btn"
              disabled={!connected}
              onClick={onRefresh}
            >
              Refresh
            </button>
            <button
              type="button"
              className="ctrl-btn primary"
              disabled={!connected}
              onClick={onExportCsv}
            >
              Export CSV
            </button>
          </div>
        </div>

        <div className="audit-table-wrap">
          <table className="audit-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>Evidence</th>
                <th>Timestamp</th>
                <th>Source</th>
                <th>Violation Type</th>
                <th>Confidence</th>
                <th>Workers</th>
                <th>Status</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {records.length === 0 ? (
                <tr>
                  <td colSpan={9} className="table-empty-cell">
                    No violation records match filter <strong>{activeFilter}</strong>.
                  </td>
                </tr>
              ) : (
                records.map((row) => {
                  const thumb = row.thumbnail_b64 || row.snapshot_b64;
                  const isAck = row.acknowledged === 1;
                  return (
                    <tr key={row.id} className={isAck ? 'row-ack' : 'row-unack'}>
                      <td className="mono-cell">#{row.id}</td>
                      <td>
                        <button
                          type="button"
                          className="thumb-btn"
                          onClick={() => onInspect(row)}
                          title="Click to preview saved JPEG snapshot"
                        >
                          {thumb ? (
                            // eslint-disable-next-line @next/next/no-img-element
                            <img
                              src={`data:image/jpeg;base64,${thumb}`}
                              alt={`Snapshot #${row.id}`}
                              className="table-thumb"
                            />
                          ) : (
                            <span className="table-thumb-missing">Missing file</span>
                          )}
                        </button>
                      </td>
                      <td className="mono-cell">{row.timestamp}</td>
                      <td className="mono-cell">{row.camera_id.toUpperCase()}</td>
                      <td>
                        <span className={`vtype-badge ${getBadgeVariant(row.violation_type)}`}>
                          {row.violation_type}
                        </span>
                      </td>
                      <td className="mono-cell">{(row.confidence * 100).toFixed(1)}%</td>
                      <td className="mono-cell">{row.worker_count}</td>
                      <td>
                        <span className={`status-tag ${isAck ? 'resolved' : 'pending'}`}>
                          {isAck ? 'ACKNOWLEDGED' : 'UNACKNOWLEDGED'}
                        </span>
                      </td>
                      <td>
                        <div className="row-actions">
                          <button
                            type="button"
                            className="btn-xs-ghost"
                            onClick={() => onInspect(row)}
                          >
                            Preview
                          </button>
                          {!isAck && (
                            <button
                              type="button"
                              className="btn-xs-ack"
                              disabled={!connected}
                              onClick={() => onAcknowledge(row.id)}
                            >
                              Acknowledge
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
