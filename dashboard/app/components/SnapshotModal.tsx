'use client';

import { useEffect } from 'react';
import { ViolationRecord } from '../types';

interface SnapshotModalProps {
  record: ViolationRecord | null;
  connected: boolean;
  onClose: () => void;
  onAcknowledge: (id: number) => void;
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

export default function SnapshotModal({
  record,
  connected,
  onClose,
  onAcknowledge,
}: SnapshotModalProps) {
  useEffect(() => {
    if (!record) return;
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [record, onClose]);

  if (!record) return null;

  const imgB64 = record.snapshot_b64 || record.thumbnail_b64 || '';
  const isAck = record.acknowledged === 1;

  const handleDownload = () => {
    if (!imgB64) return;
    const link = document.createElement('a');
    link.href = `data:image/jpeg;base64,${imgB64}`;
    link.download = `violation_${record.id}_${record.violation_type}.jpg`;
    link.click();
  };

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true">
      <div className="modal-dialog" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div className="modal-title-group">
            <span className={`vtype-badge ${getBadgeVariant(record.violation_type)}`}>
              {record.violation_type}
            </span>
            <h3>Violation Evidence #{record.id}</h3>
            <span className={`status-tag ${isAck ? 'resolved' : 'pending'}`}>
              {isAck ? 'ACKNOWLEDGED' : 'UNACKNOWLEDGED'}
            </span>
          </div>
          <button type="button" className="ctrl-btn" onClick={onClose}>
            Close
          </button>
        </div>

        <div className="modal-image-stage">
          {imgB64 ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              src={`data:image/jpeg;base64,${imgB64}`}
              alt={`Violation evidence #${record.id}`}
              className="modal-evidence-img"
            />
          ) : (
            <div className="empty-state">Snapshot file unavailable on disk ({record.snapshot_path})</div>
          )}
        </div>

        <div className="modal-meta-grid">
          <div>
            <span className="meta-label">TIMESTAMP</span>
            <div className="meta-val">{record.timestamp}</div>
          </div>
          <div>
            <span className="meta-label">SOURCE</span>
            <div className="meta-val">{record.camera_id.toUpperCase()}</div>
          </div>
          <div>
            <span className="meta-label">PEAK CONFIDENCE</span>
            <div className="meta-val">{(record.confidence * 100).toFixed(1)}%</div>
          </div>
          <div>
            <span className="meta-label">WORKERS FLAGGED</span>
            <div className="meta-val">{record.worker_count}</div>
          </div>
          <div className="meta-span-2">
            <span className="meta-label">SNAPSHOT PATH</span>
            <div className="meta-val">{record.snapshot_path}</div>
          </div>
        </div>

        <div className="modal-footer">
          <button
            type="button"
            className="ctrl-btn"
            disabled={!imgB64}
            onClick={handleDownload}
          >
            Download JPEG
          </button>
          {!isAck && (
            <button
              type="button"
              className="ctrl-btn primary"
              disabled={!connected}
              onClick={() => onAcknowledge(record.id)}
            >
              Acknowledge Violation
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
