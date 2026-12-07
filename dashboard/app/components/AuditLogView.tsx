'use client';

import { AuditFilter, ViolationRecord } from '../types';

interface AuditLogViewProps {
  records: ViolationRecord[];
  totalCount: number;
  unacknowledgedCount: number;
  activeFilter: AuditFilter;
  connected: boolean;
  onSelectFilter: (filter: AuditFilter) => void;
  onRefresh: () => void;
  onExportCsv: () => void;
  onInspect: (record: ViolationRecord) => void;
  onAcknowledge: (id: number) => void;
}

const FILTERS: ReadonlyArray<{ id: AuditFilter; label: string }> = [
  { id: 'ALL', label: 'ALL' },
  { id: 'NO_HELMET', label: 'NO_HELMET' },
  { id: 'NO_VEST', label: 'NO_VEST' },
  { id: 'RED_ZONE_BREACH', label: 'RED_ZONE_BREACH' },
  { id: 'UNACKNOWLEDGED', label: 'UNACKNOWLEDGED' },
];

function getBadgeVariant(type: string): string {
  if (type === 'NO_HELMET') return 'helmet';
  if (type === 'NO_VEST') return 'vest';
  if (type === 'RED_ZONE_BREACH') return 'redzone';
  return 'helmet';
}

export default function AuditLogView({
  records,
  totalCount,
  unacknowledgedCount,
  activeFilter,
  connected,
  onSelectFilter,
  onRefresh,
  onExportCsv,
  onInspect,
  onAcknowledge,
}: AuditLogViewProps) {
  return (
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
  );
}
