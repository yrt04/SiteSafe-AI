'use client';

import { useState, useEffect, useRef, useCallback } from 'react';
import Sidebar from './components/Sidebar';
import StatCard, { KpiTone } from './components/StatCard';
import VideoFeed from './components/VideoFeed';
import AlertsList from './components/AlertsList';
import AuditLogView from './components/AuditLogView';
import SettingsView from './components/SettingsView';
import SnapshotModal from './components/SnapshotModal';
import { ActiveView, AuditAnalytics, AuditFilter, DetectionSettings, SourceType, ViolationRecord } from './types';

const WS_URL = 'ws://localhost:8765';
const RECONNECT_DELAY_MS = 3000;
const PING_INTERVAL_MS = 2500;

const INITIAL_SETTINGS: DetectionSettings = {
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

const INITIAL_ANALYTICS: AuditAnalytics = {
  total: 0,
  acknowledged: 0,
  unacknowledged: 0,
  by_type: {
    NO_HELMET: 0,
    NO_VEST: 0,
    RED_ZONE_BREACH: 0,
    NO_GOGGLES: 0,
    NO_GLOVES: 0,
    NO_BOOTS: 0,
  },
};

export default function Dashboard() {
  const [activeView, setActiveView] = useState<ActiveView>('monitor');
  const [connected, setConnected] = useState(false);
  const [wsLatencyMs, setWsLatencyMs] = useState<number | null>(null);

  const [isStreaming, setIsStreaming] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [frameSrc, setFrameSrc] = useState<string | null>(null);
  const [liveFps, setLiveFps] = useState(0);

  const [sourceType, setSourceType] = useState<SourceType>('webcam');
  const [sourcePath, setSourcePath] = useState<string>('');
  const [availableVideos, setAvailableVideos] = useState<string[]>([]);
  const [redZonePolygon, setRedZonePolygon] = useState<number[][]>([]);
  const [cameraError, setCameraError] = useState<string | null>(null);

  const [activeWorkers, setActiveWorkers] = useState(0);
  const [compliantWorkers, setCompliantWorkers] = useState(0);
  const [machineryCount, setMachineryCount] = useState(0);
  const [activeViolationCount, setActiveViolationCount] = useState(0);
  const [complianceRate, setComplianceRate] = useState(100);

  const [recentViolations, setRecentViolations] = useState<ViolationRecord[]>([]);
  const [auditRecords, setAuditRecords] = useState<ViolationRecord[]>([]);
  const [auditAnalytics, setAuditAnalytics] = useState<AuditAnalytics>(INITIAL_ANALYTICS);
  const [auditFilter, setAuditFilter] = useState<AuditFilter>('ALL');
  const [totalViolationsLogged, setTotalViolationsLogged] = useState(0);
  const [unacknowledgedCount, setUnacknowledgedCount] = useState(0);

  const [serverSettings, setServerSettings] = useState<DetectionSettings>(INITIAL_SETTINGS);
  const [settingsSavedMsg, setSettingsSavedMsg] = useState<string | null>(null);
  const [statusBanner, setStatusBanner] = useState<string | null>(null);

  const [audioEnabled, setAudioEnabled] = useState(false);
  const [selectedRecord, setSelectedRecord] = useState<ViolationRecord | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const audioEnabledRef = useRef(false);
  const auditFilterRef = useRef<AuditFilter>('ALL');
  const seenDbIdsRef = useRef<Set<number>>(new Set());

  useEffect(() => {
    audioEnabledRef.current = audioEnabled;
  }, [audioEnabled]);

  useEffect(() => {
    auditFilterRef.current = auditFilter;
  }, [auditFilter]);

  const showTransientBanner = useCallback((msg: string) => {
    setStatusBanner(msg);
    setTimeout(() => {
      setStatusBanner((current) => (current === msg ? null : current));
    }, 3500);
  }, []);

  // Synthesize a two-tone industrial safety alert beep using the Web Audio API.
  const playViolationAlarm = useCallback(() => {
    if (!audioEnabledRef.current) return;
    try {
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!audioCtxRef.current) {
        audioCtxRef.current = new AudioCtx();
      }
      const ctx = audioCtxRef.current;
      if (ctx.state === 'suspended') {
        void ctx.resume();
      }

      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'square';
      osc.frequency.setValueAtTime(880, now);
      osc.frequency.setValueAtTime(660, now + 0.12);

      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.exponentialRampToValueAtTime(0.12, now + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.26);

      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.27);
    } catch {
      return;
    }
  }, []);

  useEffect(() => {
    if (!isRecording) {
      setRecordingSeconds(0);
      return;
    }
    const timer = setInterval(() => {
      setRecordingSeconds((prev) => prev + 1);
    }, 1000);
    return () => clearInterval(timer);
  }, [isRecording]);

  const sendJson = useCallback((payload: Record<string, unknown>) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(payload));
    }
  }, []);

  const ingestLiveViolation = useCallback((msg: Record<string, unknown>) => {
    const dbId = typeof msg.db_id === 'number' ? msg.db_id : Number(msg.db_id || Date.now());
    if (seenDbIdsRef.current.has(dbId)) return;
    seenDbIdsRef.current.add(dbId);

    const record: ViolationRecord = {
      id: dbId,
      timestamp: String(msg.audit_timestamp || msg.timestamp || ''),
      camera_id: String(msg.camera_id || 'cam-1'),
      violation_type: String(msg.violation_type || 'VIOLATION'),
      confidence: Number(msg.confidence ?? 0),
      worker_count: Number(msg.worker_count ?? msg.count ?? 1),
      snapshot_path: String(msg.snapshot_path || ''),
      acknowledged: 0,
      snapshot_b64: typeof msg.snapshot_b64 === 'string' ? msg.snapshot_b64 : '',
      thumbnail_b64: typeof msg.snapshot_b64 === 'string' ? msg.snapshot_b64 : '',
    };

    setRecentViolations((prev) => [record, ...prev.filter((r) => r.id !== dbId)].slice(0, 25));
    setAuditRecords((prev) => {
      const f = auditFilterRef.current;
      if (f !== 'ALL' && f !== 'UNACKNOWLEDGED' && record.violation_type !== f) {
        return prev;
      }
      return [record, ...prev.filter((r) => r.id !== dbId)];
    });
    if (msg.analytics && typeof msg.analytics === 'object') {
      setAuditAnalytics(msg.analytics as AuditAnalytics);
    } else {
      setAuditAnalytics((prev) => ({
        total: prev.total + 1,
        acknowledged: prev.acknowledged,
        unacknowledged: prev.unacknowledged + 1,
        by_type: {
          ...prev.by_type,
          [record.violation_type]: (prev.by_type[record.violation_type] || 0) + 1,
        },
      }));
    }
    setTotalViolationsLogged((prev) => prev + 1);
    setUnacknowledgedCount((prev) => prev + 1);
    playViolationAlarm();
  }, [playViolationAlarm]);

  const connectWebSocket = useCallback(() => {
    if (reconnectTimerRef.current) {
      clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      return;
    }
    if (wsRef.current) {
      wsRef.current.onclose = null;
      wsRef.current.close();
    }

    const ws = new WebSocket(WS_URL);
    wsRef.current = ws;

    ws.onopen = () => {
      setConnected(true);
      ws.send(JSON.stringify({ type: 'ping', client_ts: performance.now() }));
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);

        if (msg.type === 'pong' && typeof msg.client_ts === 'number') {
          const rtt = Math.max(1, Math.round(performance.now() - msg.client_ts));
          setWsLatencyMs(rtt);
        } else if (msg.type === 'camera_offline') {
          const errText = String(msg.message || 'Camera offline or unavailable.');
          setIsStreaming(false);
          setIsRecording(false);
          setFrameSrc(null);
          setLiveFps(0);
          setCameraError(errText);
          showTransientBanner(errText);
        } else if (msg.type === 'feed_status') {
          setIsStreaming(Boolean(msg.streaming));
          if (msg.streaming) {
            setCameraError(null);
          } else if (typeof msg.camera_error === 'string' && msg.camera_error) {
            setCameraError(msg.camera_error);
          }
          if (typeof msg.is_recording === 'boolean') {
            setIsRecording(msg.is_recording);
          }
          if (typeof msg.recording_seconds === 'number') {
            setRecordingSeconds(msg.recording_seconds);
          }
          if (!msg.streaming) {
            setFrameSrc(null);
            setLiveFps(0);
            setActiveWorkers(0);
            setCompliantWorkers(0);
            setMachineryCount(0);
            setActiveViolationCount(0);
            setComplianceRate(100);
          }
          if (msg.message) {
            showTransientBanner(String(msg.message));
          }
        } else if (msg.type === 'source_status') {
          if (msg.success === false && msg.message) {
            setCameraError(String(msg.message));
            showTransientBanner(String(msg.message));
          } else if (msg.success) {
            setCameraError(null);
          }
          if (msg.source_type === 'webcam' || msg.source_type === 'video') {
            setSourceType(msg.source_type);
          }
          if (typeof msg.source_path === 'string') {
            setSourcePath(msg.source_path);
          }
          if (Array.isArray(msg.available_videos)) {
            setAvailableVideos(msg.available_videos as string[]);
          }
          if (typeof msg.streaming === 'boolean') {
            setIsStreaming(msg.streaming);
          }
          if (msg.message && !msg.initial) {
            showTransientBanner(String(msg.message));
          }
        } else if (msg.type === 'red_zone_updated') {
          if (Array.isArray(msg.points)) {
            setRedZonePolygon(msg.points as number[][]);
          }
          if (msg.message && !msg.initial) {
            showTransientBanner(String(msg.message));
          }
        } else if (msg.type === 'frame') {
          setFrameSrc(`data:image/jpeg;base64,${msg.data}`);
          setIsStreaming(true);
          setCameraError(null);
          setLiveFps(Number(msg.fps ?? 0));
          setIsRecording(Boolean(msg.is_recording));
          if (typeof msg.recording_seconds === 'number') {
            setRecordingSeconds(msg.recording_seconds);
          }
          if (msg.source_type === 'webcam' || msg.source_type === 'video') {
            setSourceType(msg.source_type);
          }
          if (typeof msg.source_path === 'string') {
            setSourcePath(msg.source_path);
          }
          setActiveWorkers(Number(msg.worker_count ?? 0));
          setCompliantWorkers(Number(msg.compliant_worker_count ?? 0));
          setMachineryCount(Number(msg.machinery_count ?? 0));
          setActiveViolationCount(Number(msg.active_violation_count ?? 0));
          setComplianceRate(Number(msg.compliance_rate ?? 100));
          if (typeof msg.total_violations_logged === 'number') {
            setTotalViolationsLogged(msg.total_violations_logged);
          }
          if (typeof msg.unacknowledged_violations === 'number') {
            setUnacknowledgedCount(msg.unacknowledged_violations);
          }
          if (Array.isArray(msg.violations)) {
            msg.violations.forEach((v: Record<string, unknown>) => ingestLiveViolation(v));
          }
        } else if (msg.type === 'violation_alert') {
          ingestLiveViolation(msg);
        } else if (msg.type === 'violations_history') {
          const records = Array.isArray(msg.records) ? (msg.records as ViolationRecord[]) : [];
          records.forEach((r) => seenDbIdsRef.current.add(r.id));
          setAuditRecords(records);
          if (msg.filter_type === 'ALL') {
            setRecentViolations(records.slice(0, 25));
          }
          if (typeof msg.total_count === 'number') {
            setTotalViolationsLogged(msg.total_count);
          }
          if (typeof msg.unacknowledged_count === 'number') {
            setUnacknowledgedCount(msg.unacknowledged_count);
          }
          if (msg.analytics && typeof msg.analytics === 'object') {
            setAuditAnalytics(msg.analytics as AuditAnalytics);
          }
        } else if (msg.type === 'violation_acknowledged') {
          const ackId = Number(msg.id);
          setRecentViolations((prev) =>
            prev.map((r) => (r.id === ackId ? { ...r, acknowledged: 1 } : r))
          );
          setAuditRecords((prev) => {
            if (auditFilterRef.current === 'UNACKNOWLEDGED') {
              return prev.filter((r) => r.id !== ackId);
            }
            return prev.map((r) => (r.id === ackId ? { ...r, acknowledged: 1 } : r));
          });
          setSelectedRecord((prev) =>
            prev && prev.id === ackId ? { ...prev, acknowledged: 1 } : prev
          );
          if (typeof msg.total_count === 'number') {
            setTotalViolationsLogged(msg.total_count);
          }
          if (typeof msg.unacknowledged_count === 'number') {
            setUnacknowledgedCount(msg.unacknowledged_count);
          }
          if (msg.analytics && typeof msg.analytics === 'object') {
            setAuditAnalytics(msg.analytics as AuditAnalytics);
          }
          showTransientBanner(`Violation #${ackId} marked acknowledged`);
        } else if (msg.type === 'all_violations_acknowledged') {
          const updatedCount = Number(msg.updated_count ?? 0);
          setRecentViolations((prev) => prev.map((r) => ({ ...r, acknowledged: 1 })));
          setAuditRecords((prev) => {
            if (auditFilterRef.current === 'UNACKNOWLEDGED') {
              return [];
            }
            return prev.map((r) => ({ ...r, acknowledged: 1 }));
          });
          setSelectedRecord((prev) => (prev ? { ...prev, acknowledged: 1 } : prev));
          if (typeof msg.total_count === 'number') {
            setTotalViolationsLogged(msg.total_count);
          }
          if (typeof msg.unacknowledged_count === 'number') {
            setUnacknowledgedCount(msg.unacknowledged_count);
          } else {
            setUnacknowledgedCount(0);
          }
          if (msg.analytics && typeof msg.analytics === 'object') {
            setAuditAnalytics(msg.analytics as AuditAnalytics);
          }
          showTransientBanner(
            updatedCount > 0
              ? `Marked ${updatedCount} pending violation${updatedCount > 1 ? 's' : ''} as acknowledged`
              : 'All violations are already acknowledged'
          );
        } else if (msg.type === 'recording_status') {
          setIsRecording(Boolean(msg.recording));
          if (typeof msg.recording_seconds === 'number') {
            setRecordingSeconds(msg.recording_seconds);
          }
          if (msg.message) {
            showTransientBanner(String(msg.message));
          }
        } else if (msg.type === 'snapshot_saved') {
          if (msg.message) {
            showTransientBanner(String(msg.message));
          }
          if (msg.success && msg.data) {
            const link = document.createElement('a');
            link.href = `data:image/jpeg;base64,${msg.data}`;
            link.download = String(msg.filename || 'snapshot.jpg');
            link.click();
          }
        } else if (msg.type === 'csv_exported') {
          if (msg.success && typeof msg.csv_content === 'string') {
            const blob = new Blob([msg.csv_content], { type: 'text/csv;charset=utf-8;' });
            const url = URL.createObjectURL(blob);
            const link = document.createElement('a');
            link.href = url;
            link.download = String(msg.filename || 'violations_report.csv');
            link.click();
            URL.revokeObjectURL(url);
            showTransientBanner(`Exported ${msg.row_count ?? 0} violation rows to ${msg.filename}`);
          }
        } else if (msg.type === 'settings_updated' && msg.settings) {
          setServerSettings(msg.settings as DetectionSettings);
          if (!msg.initial) {
            const ts = new Date().toLocaleTimeString([], { hour12: false });
            setSettingsSavedMsg(`Applied to live server at ${ts}`);
            showTransientBanner('Detection rules updated');
          }
        }
      } catch {
        return;
      }
    };

    ws.onclose = () => {
      setConnected(false);
      setWsLatencyMs(null);
      setIsStreaming(false);
      setIsRecording(false);
      setFrameSrc(null);
      setLiveFps(0);
      reconnectTimerRef.current = setTimeout(connectWebSocket, RECONNECT_DELAY_MS);
    };

    ws.onerror = () => ws.close();
  }, [ingestLiveViolation, showTransientBanner]);

  useEffect(() => {
    connectWebSocket();
    return () => {
      if (reconnectTimerRef.current) clearTimeout(reconnectTimerRef.current);
      if (wsRef.current) {
        wsRef.current.onclose = null;
        wsRef.current.close();
      }
    };
  }, [connectWebSocket]);

  useEffect(() => {
    if (!connected) return;
    const interval = setInterval(() => {
      sendJson({ type: 'ping', client_ts: performance.now() });
    }, PING_INTERVAL_MS);
    return () => clearInterval(interval);
  }, [connected, sendJson]);

  const handleSelectView = (view: ActiveView) => {
    setActiveView(view);
    if (view === 'audit') {
      sendJson({ type: 'get_violations', limit: 100, filter_type: auditFilter });
    }
  };

  const handleToggleFeed = () => {
    sendJson({ type: isStreaming ? 'stop_feed' : 'start_feed' });
  };

  const handleSnapshot = () => {
    if (isStreaming) {
      sendJson({ type: 'snapshot' });
    }
  };

  const handleToggleRecording = () => {
    if (isStreaming) {
      sendJson({ type: isRecording ? 'stop_recording' : 'start_recording' });
    }
  };

  const handleToggleAudio = () => {
    const next = !audioEnabled;
    setAudioEnabled(next);
    if (next) {
      try {
        const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        if (!audioCtxRef.current) {
          audioCtxRef.current = new AudioCtx();
        }
        if (audioCtxRef.current.state === 'suspended') {
          void audioCtxRef.current.resume();
        }
      } catch {
        // Ignore audio context errors on unsupported devices
      }
      showTransientBanner('Audio violation alarm enabled');
    } else {
      showTransientBanner('Audio violation alarm muted');
    }
  };

  const handleTogglePrivacyBlur = () => {
    const nextBlur = !serverSettings.privacy_blur;
    sendJson({
      type: 'update_settings',
      privacy_blur: nextBlur,
    });
  };

  const handleSetSource = (nextType: SourceType, path: string) => {
    sendJson({ type: 'set_source', source_type: nextType, path });
  };

  const handleRefreshVideos = () => {
    sendJson({ type: 'get_demo_videos' });
  };

  const handleSetRedZone = (points: number[][]) => {
    sendJson({ type: 'set_red_zone', points });
  };

  const handleAcknowledge = (id: number) => {
    sendJson({ type: 'acknowledge_violation', id });
  };

  const handleAcknowledgeAll = () => {
    sendJson({ type: 'acknowledge_all_violations', filter_type: auditFilter, limit: 100 });
  };

  const handleSelectFilter = (filter: AuditFilter) => {
    setAuditFilter(filter);
    sendJson({ type: 'get_violations', limit: 100, filter_type: filter });
  };

  const handleRefreshAudit = () => {
    sendJson({ type: 'get_violations', limit: 100, filter_type: auditFilter });
  };

  const handleExportCsv = () => {
    sendJson({ type: 'export_csv' });
  };

  const handleApplySettings = (next: DetectionSettings) => {
    sendJson({
      type: 'update_settings',
      confidence_threshold: next.confidence_threshold,
      cooldown_seconds: next.cooldown_seconds,
      require_helmet: next.require_helmet,
      require_vest: next.require_vest,
      require_goggles: next.require_goggles,
      require_gloves: next.require_gloves,
      require_boots: next.require_boots,
      enable_red_zone: next.enable_red_zone,
      enable_machinery_proxy: next.enable_machinery_proxy,
      machinery_proximity_px: next.machinery_proximity_px,
      privacy_blur: next.privacy_blur,
      show_debug_classes: next.show_debug_classes,
    });
  };

  const siteStatusValue = activeViolationCount > 0 ? 'VIOLATION' : 'SAFE';
  const siteStatusTone: KpiTone = !connected
    ? 'warning'
    : activeViolationCount > 0
      ? 'violation'
      : isStreaming
        ? 'safe'
        : 'neutral';
  const siteStatusSub = !connected
    ? 'Backend disconnected'
    : !isStreaming
      ? 'Feed on standby · 0 active violations'
      : activeViolationCount > 0
        ? `${activeViolationCount} active PPE / Red Zone breach${activeViolationCount > 1 ? 'es' : ''}`
        : 'All monitored zones compliant';

  const complianceTone: KpiTone = !isStreaming
    ? 'neutral'
    : complianceRate >= 100
      ? 'safe'
      : complianceRate >= 50
        ? 'warning'
        : 'violation';

  const viewHeadings: Record<ActiveView, { title: string; subtitle: string }> = {
    monitor: {
      title: 'Live Safety Monitor',
      subtitle: 'Real-time YOLOv11n PPE enforcement, interactive Red Zone polygons, and heavy-machinery proximity tracking',
    },
    audit: {
      title: 'Violation Audit Log',
      subtitle: 'SQLite incident history (sitesafe_audit.db), snapshot verification, and CSV compliance reporting',
    },
    settings: {
      title: 'Detection Rules & Settings',
      subtitle: 'Runtime inference thresholds, PPE rules, Red Zone polygon enforcement, and COCO machinery proximity controls',
    },
  };

  return (
    <div className="dashboard-layout">
      <Sidebar
        activeView={activeView}
        onSelectView={handleSelectView}
        connected={connected}
        wsLatencyMs={wsLatencyMs}
        unacknowledgedCount={unacknowledgedCount}
        settings={serverSettings}
        redZoneVertexCount={redZonePolygon.length}
        onReconnect={connectWebSocket}
      />

      <main className="main-content">
        <header className="topbar">
          <div>
            <h1 className="topbar-title">{viewHeadings[activeView].title}</h1>
            <p className="topbar-subtitle">{viewHeadings[activeView].subtitle}</p>
          </div>
          <div className="topbar-right">
            {statusBanner && <span className="toast-pill">{statusBanner}</span>}
            <span className={`engine-badge ${connected ? (activeViolationCount > 0 ? 'violation' : 'online') : 'offline'}`}>
              <span className="engine-dot" />
              {!connected
                ? 'SERVER OFFLINE'
                : activeViolationCount > 0
                  ? 'ACTIVE VIOLATION'
                  : isStreaming
                    ? 'MONITORING ACTIVE'
                    : 'READY / STANDBY'}
            </span>
          </div>
        </header>

        {activeView === 'monitor' && (
          <>
            <section className="kpi-strip" aria-label="Key safety performance indicators">
              <StatCard
                label="Site Status"
                value={siteStatusValue}
                subtext={siteStatusSub}
                tone={siteStatusTone}
              />
              <StatCard
                label="Active Workers"
                value={activeWorkers}
                subtext={
                  isStreaming
                    ? `${compliantWorkers} compliant · ${machineryCount} machinery`
                    : 'Start video feed to count workers'
                }
                tone="neutral"
              />
              <StatCard
                label="Compliance Rate"
                value={`${complianceRate.toFixed(0)}%`}
                subtext={
                  isStreaming
                    ? activeWorkers > 0
                      ? `${compliantWorkers} of ${activeWorkers} workers safe & compliant`
                      : 'No workers currently in frame'
                    : 'Awaiting live video telemetry'
                }
                tone={complianceTone}
              />
              <StatCard
                label="Violations Logged"
                value={totalViolationsLogged}
                subtext={`${unacknowledgedCount} unacknowledged in SQLite`}
                tone={unacknowledgedCount > 0 ? 'warning' : 'safe'}
              />
              <StatCard
                label="Stream Health"
                value={isStreaming ? `${liveFps.toFixed(1)} FPS` : '0.0 FPS'}
                subtext={
                  connected
                    ? `WS latency: ${wsLatencyMs !== null ? `${wsLatencyMs} ms` : 'measuring...'}`
                    : 'WebSocket disconnected'
                }
                tone={connected ? (isStreaming ? 'safe' : 'neutral') : 'violation'}
              />
            </section>

            <div className="monitor-grid">
              <VideoFeed
                name="Primary Construction Zone Camera"
                cameraId="cam-1"
                resolution="1280x720 HD"
                connected={connected}
                isStreaming={isStreaming}
                isRecording={isRecording}
                recordingSeconds={recordingSeconds}
                liveFps={liveFps}
                activeWorkers={activeWorkers}
                machineryCount={machineryCount}
                activeViolationCount={activeViolationCount}
                frameSrc={frameSrc}
                audioEnabled={audioEnabled}
                privacyBlur={serverSettings.privacy_blur}
                sourceType={sourceType}
                sourcePath={sourcePath}
                availableVideos={availableVideos}
                cameraError={cameraError}
                redZonePolygon={redZonePolygon}
                enableRedZone={serverSettings.enable_red_zone}
                onToggleFeed={handleToggleFeed}
                onSnapshot={handleSnapshot}
                onToggleRecording={handleToggleRecording}
                onToggleAudio={handleToggleAudio}
                onTogglePrivacyBlur={handleTogglePrivacyBlur}
                onSetSource={handleSetSource}
                onRefreshVideos={handleRefreshVideos}
                onSetRedZone={handleSetRedZone}
              />

              <AlertsList
                violations={recentViolations}
                onInspect={(rec) => setSelectedRecord(rec)}
                onAcknowledge={handleAcknowledge}
                onOpenAuditLog={() => handleSelectView('audit')}
              />
            </div>
          </>
        )}

        {activeView === 'audit' && (
          <AuditLogView
            records={auditRecords}
            analytics={auditAnalytics}
            totalCount={totalViolationsLogged}
            unacknowledgedCount={unacknowledgedCount}
            activeFilter={auditFilter}
            connected={connected}
            onSelectFilter={handleSelectFilter}
            onRefresh={handleRefreshAudit}
            onExportCsv={handleExportCsv}
            onAcknowledgeAll={handleAcknowledgeAll}
            onInspect={(rec) => setSelectedRecord(rec)}
            onAcknowledge={handleAcknowledge}
          />
        )}

        {activeView === 'settings' && (
          <SettingsView
            serverSettings={serverSettings}
            connected={connected}
            lastSavedMessage={settingsSavedMsg}
            onApplySettings={handleApplySettings}
          />
        )}
      </main>

      <SnapshotModal
        record={selectedRecord}
        connected={connected}
        onClose={() => setSelectedRecord(null)}
        onAcknowledge={handleAcknowledge}
      />
    </div>
  );
}
