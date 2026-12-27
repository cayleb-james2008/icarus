export type SkydiveMode = 'smart' | 'guide' | 'ask';
export type SpeedTier = 'balanced' | 'turbo' | 'guide';
export type AgentPhase = 'idle' | 'listening' | 'thinking' | 'acting' | 'paused' | 'confirm' | 'offline';

export interface TelemetryData {
  tier?: SpeedTier;
  latencyMs?: number;
  activeTier?: string;
}

export interface HostBridgeMessage {
  type:
    | 'resize'
    | 'submit'
    | 'stop'
    | 'clear'
    | 'toggle_mic'
    | 'toggle_desktop_audio'
    | 'set_mode'
    | 'set_speed_tier'
    | 'approval'
    | 'toggle_tts'
    | 'set_voice'
    | 'quit';
  [key: string]: unknown;
}

export interface HostEvent {
  type:
    | 'state'
    | 'transcript'
    | 'reply'
    | 'approval'
    | 'mode'
    | 'speed_tier'
    | 'telemetry'
    | 'mic'
    | 'desktop_audio'
    | 'tts'
    | 'voice'
    | 'toggle_expand'
    | 'clear_approval';
  phase?: AgentPhase;
  label?: string;
  text?: string;
  reason?: string;
  mode?: SkydiveMode;
  tier?: SpeedTier;
  latencyMs?: number;
  activeTier?: string;
  voice?: string;
  enabled?: boolean;
}

declare global {
  interface Window {
    webkit?: {
      messageHandlers?: {
        skydive?: {
          postMessage: (msg: string) => void;
        };
      };
    };
    __skydiveEvent?: (ev: HostEvent) => void;
  }
}

export function postToHost(msg: HostBridgeMessage): void {
  try {
    window.webkit?.messageHandlers?.skydive?.postMessage(JSON.stringify(msg));
  } catch {
    // Browser preview / offline demo mode
  }
}
