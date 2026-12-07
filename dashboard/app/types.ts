export type ActiveView = 'monitor' | 'audit' | 'settings';

export type AuditFilter =
  | 'ALL'
  | 'NO_HELMET'
  | 'NO_VEST'
  | 'RED_ZONE_BREACH'
  | 'NO_GOGGLES'
  | 'NO_GLOVES'
  | 'NO_BOOTS'
  | 'UNACKNOWLEDGED';

export type SourceType = 'webcam' | 'video';

export interface ViolationRecord {
  id: number;
  timestamp: string;
  camera_id: string;
  violation_type: string;
  confidence: number;
  worker_count: number;
  snapshot_path: string;
  acknowledged: number;
  thumbnail_b64?: string;
  snapshot_b64?: string;
}

export interface AuditAnalytics {
  total: number;
  acknowledged: number;
  unacknowledged: number;
  by_type: {
    NO_HELMET: number;
    NO_VEST: number;
    RED_ZONE_BREACH: number;
    NO_GOGGLES: number;
    NO_GLOVES: number;
    NO_BOOTS: number;
    [key: string]: number;
  };
}

export interface DetectionSettings {
  confidence_threshold: number;
  cooldown_seconds: number;
  require_helmet: boolean;
  require_vest: boolean;
  require_goggles: boolean;
  require_gloves: boolean;
  require_boots: boolean;
  enable_red_zone: boolean;
  enable_machinery_proxy: boolean;
  machinery_proximity_px: number;
  privacy_blur: boolean;
  show_debug_classes: boolean;
}
