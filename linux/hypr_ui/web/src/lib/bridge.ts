export type SkydiveMode = 'smart' | 'guide' | 'ask';
export type AgentPhase = 'idle' | 'listening' | 'thinking' | 'acting' | 'paused' | 'confirm' | 'offline';

export interface HostBridgeMessage {
  type: 'resize' | 'submit' | 'stop' | 'clear' | 'toggle_mic' | 'set_mode' | 'approval' | 'toggle_tts' | 'set_voice' | 'quit';
  [key: string]: unknown;
}

export interface HostEvent {
  type: 'state' | 'transcript' | 'reply' | 'approval' | 'mode' | 'mic' | 'tts' | 'voice' | 'toggle_expand' | 'clear_approval';
  phase?: AgentPhase;
  label?: string;
  text?: string;
  reason?: string;
  mode?: SkydiveMode;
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
