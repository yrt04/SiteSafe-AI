'use client';

import { ViolationRecord } from '../types';

interface AlertsListProps {
  violations: ViolationRecord[];
  onInspect: (record: ViolationRecord) => void;
  onAcknowledge: (id: number) => void;
  onOpenAuditLog: () => void;
}

function formatViolationLabel(type: string): string {
  if (type === 'NO_HELMET') return 'Missing Safety Helmet';
  if (type === 'NO_VEST') return 'Missing High-Vis Vest';
  if (type === 'RED_ZONE_BREACH') return 'Red Zone / Machinery Breach';
  if (type === 'NO_GOGGLES') return 'Missing Safety Goggles';
  if (type === 'NO_GLOVES') return 'Missing Safety Gloves';
  if (type === 'NO_BOOTS') return 'Missing Safety Boots';
  return type;
}

function getBadgeVariant(type: string): string {
  if (type === 'NO_HELMET') return 'helmet';
  if (type === 'NO_VEST') return 'vest';
  if (type === 'RED_ZONE_BREACH') return 'redzone';
  if (type === 'NO_GOGGLES') return 'goggles';
  if (type === 'NO_GLOVES') return 'gloves';
  if (type === 'NO_BOOTS') return 'boots';
  return 'helmet';
}

export default function AlertsList({
  violations,
  onInspect,
  onAcknowledge,
  onOpenAuditLog,
}: AlertsListProps) {
  return (
    <section className="alerts-panel">
      <div className="panel-header">
        <div>
          <h2 className="panel-title">Recent Violation Alerts</h2>
          <p className="panel-subtitle">Click an alert to inspect evidence</p>
        </div>
        <button type="button" className="btn-link-action" onClick={onOpenAuditLog}>
          Audit Log ({violations.length}) &rarr;
        </button>
      </div>

      <div className="alerts-scroll">
        {violations.length === 0 ? (
          <div className="empty-state">
            <div className="empty-title">No Violations Logged</div>
            <p className="empty-desc">
              Triggered PPE and Red Zone violations appear here automatically with saved JPEG snapshots.
            </p>
          </div>
        ) : (
          violations.slice(0, 12).map((item) => {
            const thumbSrc = item.thumbnail_b64 || item.snapshot_b64;
            const isAck = item.acknowledged === 1;
            return (
              <div
                key={item.id}
                className={`alert-card ${isAck ? 'acknowledged' : 'unacknowledged'}`}
              >
                <button
                  type="button"
                  className="alert-card-main"
                  onClick={() => onInspect(item)}
                  title="Open saved JPEG snapshot preview"
                >
                  {thumbSrc ? (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img
                      src={`data:image/jpeg;base64,${thumbSrc}`}
                      alt={`Violation #${item.id}`}
                      className="alert-thumb"
                    />
                  ) : (
                    <div className="alert-thumb placeholder">NO IMG</div>
                  )}
                  <div className="alert-body">
                    <div className="alert-top-line">
                      <span className={`vtype-badge ${getBadgeVariant(item.violation_type)}`}>
                        {item.violation_type}
                      </span>
                      <span className="alert-id-tag">#{item.id}</span>
                    </div>
                    <div className="alert-headline">{formatViolationLabel(item.violation_type)}</div>
                    <div className="alert-meta-line">
                      <span>{item.timestamp}</span>
                      <span>&middot;</span>
                      <span>{item.worker_count} worker{item.worker_count > 1 ? 's' : ''}</span>
                      <span>&middot;</span>
                      <span>{Math.round(item.confidence * 100)}% conf</span>
                    </div>
                  </div>
                </button>

                <div className="alert-card-footer">
                  <button
                    type="button"
                    className="btn-xs-ghost"
                    onClick={() => onInspect(item)}
                  >
                    View Snapshot
                  </button>
                  {isAck ? (
                    <span className="ack-status-tag">ACKNOWLEDGED</span>
                  ) : (
                    <button
                      type="button"
                      className="btn-xs-ack"
                      onClick={() => onAcknowledge(item.id)}
                    >
                      Acknowledge
                    </button>
                  )}
                </div>
              </div>
            );
          })
        )}
      </div>
    </section>
  );
}
