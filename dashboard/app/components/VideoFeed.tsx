'use client';

import { useState, useEffect, useRef } from 'react';
import { SourceType } from '../types';

interface VideoFeedProps {
  name: string;
  cameraId: string;
  resolution: string;
  connected: boolean;
  isStreaming: boolean;
  isRecording: boolean;
  recordingSeconds: number;
  liveFps: number;
  activeWorkers: number;
  machineryCount: number;
  activeViolationCount: number;
  frameSrc: string | null;
  audioEnabled: boolean;
  privacyBlur: boolean;
  sourceType: SourceType;
  sourcePath: string;
  availableVideos: string[];
  cameraError: string | null;
  redZonePolygon: number[][];
  enableRedZone: boolean;
  onToggleFeed: () => void;
  onSnapshot: () => void;
  onToggleRecording: () => void;
  onToggleAudio: () => void;
  onTogglePrivacyBlur: () => void;
  onSetSource: (sourceType: SourceType, path: string) => void;
  onRefreshVideos: () => void;
  onSetRedZone: (points: number[][]) => void;
}

function formatDuration(totalSeconds: number): string {
  const mins = Math.floor(totalSeconds / 60);
  const secs = totalSeconds % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

export default function VideoFeed({
  name,
  cameraId,
  resolution,
  connected,
  isStreaming,
  isRecording,
  recordingSeconds,
  liveFps,
  activeWorkers,
  machineryCount,
  activeViolationCount,
  frameSrc,
  audioEnabled,
  privacyBlur,
  sourceType,
  sourcePath,
  availableVideos,
  cameraError,
  redZonePolygon,
  enableRedZone,
  onToggleFeed,
  onSnapshot,
  onToggleRecording,
  onToggleAudio,
  onTogglePrivacyBlur,
  onSetSource,
  onRefreshVideos,
  onSetRedZone,
}: VideoFeedProps) {
  const [clockText, setClockText] = useState<string>('');
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [isDrawingZone, setIsDrawingZone] = useState(false);
  const [draftPoints, setDraftPoints] = useState<number[][]>([]);
  const [cursorPt, setCursorPt] = useState<[number, number] | null>(null);

  const [videoTab, setVideoTab] = useState<SourceType>(sourceType);
  const [selectedVideo, setSelectedVideo] = useState<string>('');
  const [customVideoPath, setCustomVideoPath] = useState<string>('');

  const viewportRef = useRef<HTMLDivElement | null>(null);
  const frameLockRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setVideoTab(sourceType);
    if (sourceType === 'video' && sourcePath) {
      if (availableVideos.includes(sourcePath)) {
        setSelectedVideo(sourcePath);
      } else {
        setSelectedVideo('__custom__');
        setCustomVideoPath(sourcePath);
      }
    } else if (!selectedVideo && availableVideos.length > 0) {
      setSelectedVideo(availableVideos[0]);
    }
  }, [sourceType, sourcePath, availableVideos, selectedVideo]);

  useEffect(() => {
    const updateClock = () => setClockText(new Date().toLocaleTimeString([], { hour12: false }));
    updateClock();
    const timer = setInterval(updateClock, 1000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    const onFsChange = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener('fullscreenchange', onFsChange);
    return () => document.removeEventListener('fullscreenchange', onFsChange);
  }, []);

  const handleFullscreen = async () => {
    if (!viewportRef.current) return;
    try {
      if (!document.fullscreenElement) {
        await viewportRef.current.requestFullscreen();
      } else {
        await document.exitFullscreen();
      }
    } catch {
      return;
    }
  };

  // Measure strictly against the locked 16:9 inner stage (.video-frame-lock), which bounds both
  // the 1280x720 <img> and the <svg> 1:1 in normal and fullscreen modes without stretching.
  const getNormalizedCoords = (e: React.MouseEvent<SVGSVGElement>): [number, number] | null => {
    const targetEl = frameLockRef.current;
    if (!targetEl) return null;
    const rect = targetEl.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    return [Number(nx.toFixed(4)), Number(ny.toFixed(4))];
  };

  const handleStageClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!isDrawingZone) return;
    const coords = getNormalizedCoords(e);
    if (!coords) return;

    setDraftPoints((prev) => {
      if (prev.length > 0) {
        const [lx, ly] = prev[prev.length - 1];
        if (Math.hypot(coords[0] - lx, coords[1] - ly) < 0.008) {
          return prev;
        }
      }
      const next = [...prev, coords];
      if (next.length >= 3) {
        onSetRedZone(next);
      }
      return next;
    });
  };

  const handleStageDoubleClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!isDrawingZone) return;
    e.preventDefault();
    if (draftPoints.length >= 3) {
      onSetRedZone(draftPoints);
      setIsDrawingZone(false);
      setCursorPt(null);
    }
  };

  const handleStageMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!isDrawingZone) return;
    const coords = getNormalizedCoords(e);
    if (coords) setCursorPt(coords);
  };

  const handleToggleDrawZone = () => {
    if (!isDrawingZone) {
      setDraftPoints([]);
      setCursorPt(null);
      setIsDrawingZone(true);
    } else {
      if (draftPoints.length >= 3) {
        onSetRedZone(draftPoints);
      }
      setIsDrawingZone(false);
      setCursorPt(null);
    }
  };

  const handleClearZone = () => {
    setDraftPoints([]);
    setCursorPt(null);
    setIsDrawingZone(false);
    onSetRedZone([]);
  };

  const handleSwitchWebcam = () => {
    setVideoTab('webcam');
    if (sourceType !== 'webcam') {
      onSetSource('webcam', '');
    }
  };

  const handleSelectDemoTab = () => {
    setVideoTab('video');
    onRefreshVideos();
    const target = selectedVideo && selectedVideo !== '__custom__'
      ? selectedVideo
      : availableVideos[0] || '';
    if (target) {
      setSelectedVideo(target);
      onSetSource('video', target);
    } else {
      setSelectedVideo('__custom__');
    }
  };

  const handleVideoDropdownChange = (val: string) => {
    setSelectedVideo(val);
    if (val && val !== '__custom__') {
      onSetSource('video', val);
    }
  };

  const handleLoadCustomVideo = () => {
    const trimmed = customVideoPath.trim();
    if (trimmed) {
      onSetSource('video', trimmed);
    }
  };

  const streamState = !connected
    ? 'OFFLINE'
    : !isStreaming
      ? 'STANDBY'
      : isRecording
        ? `REC ${formatDuration(recordingSeconds)}`
        : 'LIVE';

  const streamStateClass = !connected
    ? 'offline'
    : !isStreaming
      ? 'idle'
      : isRecording
        ? 'recording'
        : 'live';

  const displayedPolygon = isDrawingZone
    ? draftPoints
    : !isStreaming && enableRedZone
      ? redZonePolygon
      : [];

  const svgPointsAttr = displayedPolygon
    .map(([x, y]) => `${(x * 1280).toFixed(1)},${(y * 720).toFixed(1)}`)
    .join(' ');

  const displayTitle =
    sourceType === 'video' && sourcePath
      ? `Demo Feed: ${sourcePath.split('/').pop()}`
      : name;

  return (
    <section className="monitor-card" ref={viewportRef}>
      <div className="monitor-card-header">
        <div className="camera-meta-group">
          <span className="camera-tag">
            {sourceType === 'video' ? 'DEMO MP4' : cameraId.toUpperCase()}
          </span>
          <h2 className="camera-title">{displayTitle}</h2>
          <span className="camera-res">{resolution}</span>
        </div>

        <div className="camera-hud-right">
          {privacyBlur && (
            <span className="hud-pill pdpl">PDPL PRIVACY BLUR</span>
          )}
          {redZonePolygon.length >= 3 && (
            <span className={`hud-pill ${enableRedZone ? 'redzone-active' : 'idle'}`}>
              {enableRedZone
                ? `Red Zone Active (${redZonePolygon.length} pts)`
                : `Red Zone Paused (${redZonePolygon.length} pts)`}
            </span>
          )}
          {isStreaming && machineryCount > 0 && (
            <span className="hud-pill warn">
              {machineryCount} MACHINERY
            </span>
          )}
          {isStreaming && (
            <span className={`hud-pill ${activeViolationCount > 0 ? 'danger' : 'safe'}`}>
              {activeViolationCount > 0
                ? `${activeViolationCount} ACTIVE VIOLATION${activeViolationCount > 1 ? 'S' : ''}`
                : `${activeWorkers} WORKER${activeWorkers === 1 ? '' : 'S'} IN FRAME`}
            </span>
          )}
          <span className="hud-clock">{clockText}</span>
          <span className={`stream-pill ${streamStateClass}`}>
            <span className="stream-dot" />
            {streamState}
          </span>
        </div>
      </div>

      <div className="source-switcher-bar">
        <div className="source-seg-group" role="group" aria-label="Video input source">
          <button
            type="button"
            className={`seg-btn ${videoTab === 'webcam' ? 'active' : ''}`}
            disabled={!connected}
            onClick={handleSwitchWebcam}
          >
            Webcam (Cam 0)
          </button>
          <button
            type="button"
            className={`seg-btn ${videoTab === 'video' ? 'active' : ''}`}
            disabled={!connected}
            onClick={handleSelectDemoTab}
          >
            Demo Video
          </button>
        </div>

        {videoTab === 'video' && (
          <div className="video-file-controls">
            <select
              aria-label="Select local demo video"
              className="industrial-select"
              value={selectedVideo}
              disabled={!connected}
              onChange={(e) => handleVideoDropdownChange(e.target.value)}
            >
              {availableVideos.map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
              <option value="__custom__">Custom .mp4 path...</option>
            </select>

            {selectedVideo === '__custom__' && (
              <div className="custom-path-group">
                <input
                  type="text"
                  className="industrial-input"
                  placeholder="demo_videos/sample.mp4"
                  value={customVideoPath}
                  onChange={(e) => setCustomVideoPath(e.target.value)}
                />
                <button
                  type="button"
                  className="ctrl-btn primary"
                  disabled={!connected || !customVideoPath.trim()}
                  onClick={handleLoadCustomVideo}
                >
                  Load
                </button>
              </div>
            )}

            <button
              type="button"
              className="btn-xs-ghost"
              disabled={!connected}
              onClick={onRefreshVideos}
              title="Rescan demo_videos/ folder for .mp4 files"
            >
              Rescan Folder
            </button>
          </div>
        )}
      </div>

      <div className={`video-stage ${isDrawingZone ? 'drawing-cursor' : ''}`}>
        <div className="video-frame-lock" ref={frameLockRef}>
          {frameSrc && isStreaming && (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              src={frameSrc}
              alt={`${displayTitle} annotated feed`}
              className="video-frame-img"
            />
          )}

          {connected && !isStreaming && !isDrawingZone && (
            <div className="stage-placeholder">
              {cameraError ? (
                <>
                  <div className="outage-pill">CAMERA OFFLINE</div>
                  <div className="placeholder-title">Capture Source Unavailable</div>
                  <p className="placeholder-sub">{cameraError}</p>
                  <div className="placeholder-actions">
                    <button type="button" className="btn-primary-lg" onClick={onToggleFeed}>
                      Retry {sourceType === 'video' ? 'Video Stream' : 'Camera Feed'}
                    </button>
                    {sourceType === 'webcam' && availableVideos.length > 0 && (
                      <button type="button" className="ctrl-btn" onClick={handleSelectDemoTab}>
                        Switch to Demo Video
                      </button>
                    )}
                  </div>
                </>
              ) : (
                <>
                  <div className="placeholder-title">
                    {sourceType === 'video' ? 'Demo Video Ready' : 'Camera Feed on Standby'}
                  </div>
                  <p className="placeholder-sub">
                    Start the stream to run YOLOv11n PPE compliance, Red Zone polygon checks, and COCO machinery proximity detection.
                  </p>
                  <button type="button" className="btn-primary-lg" onClick={onToggleFeed}>
                    Start {sourceType === 'video' ? 'Video Stream' : 'Camera Feed'}
                  </button>
                </>
              )}
            </div>
          )}

          {!connected && (
            <div className="stage-placeholder">
              <div className="connecting-spinner" />
              <div className="placeholder-title">Waiting for Inference Server</div>
              <p className="placeholder-sub">Connecting to ws://localhost:8765...</p>
            </div>
          )}

          {(isDrawingZone || displayedPolygon.length >= 3) && (
            <svg
              className={`redzone-svg-layer ${isDrawingZone ? 'interactive' : ''}`}
              viewBox="0 0 1280 720"
              preserveAspectRatio="none"
              onClick={handleStageClick}
              onDoubleClick={handleStageDoubleClick}
              onMouseMove={handleStageMouseMove}
            >
              {displayedPolygon.length >= 3 && (
                <polygon
                  points={svgPointsAttr}
                  fill="rgba(239, 68, 68, 0.22)"
                  stroke="#ef4444"
                  strokeWidth="3"
                />
              )}
              {isDrawingZone && displayedPolygon.length > 0 && displayedPolygon.length < 3 && (
                <polyline
                  points={svgPointsAttr}
                  fill="none"
                  stroke="#ef4444"
                  strokeWidth="3"
                />
              )}
              {isDrawingZone && displayedPolygon.length > 0 && cursorPt && (
                <line
                  x1={displayedPolygon[displayedPolygon.length - 1][0] * 1280}
                  y1={displayedPolygon[displayedPolygon.length - 1][1] * 720}
                  x2={cursorPt[0] * 1280}
                  y2={cursorPt[1] * 720}
                  stroke="#f59e0b"
                  strokeWidth="2.5"
                  strokeDasharray="8 5"
                />
              )}
              {displayedPolygon.map(([nx, ny], idx) => (
                <circle
                  key={idx}
                  cx={nx * 1280}
                  cy={ny * 720}
                  r="6.5"
                  fill="#f59e0b"
                  stroke="#0b0f17"
                  strokeWidth="2"
                />
              ))}
            </svg>
          )}

          {isDrawingZone && (
            <div className="draw-zone-banner">
              RED ZONE EDITOR: Click video to place polygon vertices ({draftPoints.length} placed, min 3) &middot; Double-click or click Finish Zone to lock
            </div>
          )}

          {isStreaming && liveFps > 0 && (
            <div className="stage-fps-overlay">{liveFps.toFixed(1)} FPS</div>
          )}
        </div>
      </div>

      <div className="video-control-bar">
        <div className="control-group">
          <button
            type="button"
            className={`ctrl-btn ${isStreaming ? 'danger-outline' : 'primary'}`}
            disabled={!connected}
            onClick={onToggleFeed}
          >
            {isStreaming ? 'Stop Feed' : 'Start Feed'}
          </button>

          <button
            type="button"
            className="ctrl-btn"
            disabled={!connected || !isStreaming}
            onClick={onSnapshot}
            title="Capture and download high-resolution JPEG snapshot"
          >
            Snapshot
          </button>

          <button
            type="button"
            className={`ctrl-btn ${isRecording ? 'recording-active' : ''}`}
            disabled={!connected || !isStreaming}
            onClick={onToggleRecording}
          >
            <span className={`rec-dot ${isRecording ? 'active' : ''}`} />
            {isRecording ? `Stop Recording (REC ${formatDuration(recordingSeconds)})` : 'Record'}
          </button>

          <button
            type="button"
            className={`ctrl-btn ${isDrawingZone ? 'zone-drawing' : redZonePolygon.length >= 3 ? 'danger-outline' : ''}`}
            disabled={!connected}
            onClick={handleToggleDrawZone}
            title="Click vertices on the video frame to define a restricted Red Zone polygon"
          >
            {isDrawingZone
              ? draftPoints.length >= 3
                ? `Finish Zone (${draftPoints.length} pts)`
                : `Cancel Draw (${draftPoints.length}/3)`
              : redZonePolygon.length >= 3
                ? `Redraw Zone (${redZonePolygon.length} pts)`
                : 'Draw Red Zone'}
          </button>

          <button
            type="button"
            className="ctrl-btn"
            disabled={!connected || (!isDrawingZone && redZonePolygon.length === 0 && draftPoints.length === 0)}
            onClick={handleClearZone}
            title="Remove active Red Zone polygon"
          >
            Clear Zone
          </button>
        </div>

        <div className="control-group">
          <button
            type="button"
            className={`ctrl-btn ${privacyBlur ? 'privacy-on' : ''}`}
            disabled={!connected}
            onClick={onTogglePrivacyBlur}
            title="Anonymize worker faces via post-inference Gaussian blur (Saudi PDPL compliance)"
          >
            {privacyBlur ? 'PDPL Blur: ON' : 'PDPL Blur: OFF'}
          </button>

          <button
            type="button"
            className={`ctrl-btn ${audioEnabled ? 'audio-on' : ''}`}
            onClick={onToggleAudio}
            title="Toggle Web Audio alarm beep when high-severity violations occur"
          >
            {audioEnabled ? 'Audio Alert: ON' : 'Audio Alert: MUTED'}
          </button>

          <button
            type="button"
            className="ctrl-btn"
            onClick={handleFullscreen}
            title="Toggle fullscreen monitor view"
          >
            {isFullscreen ? 'Exit Fullscreen' : 'Fullscreen'}
          </button>
        </div>
      </div>
    </section>
  );
}
