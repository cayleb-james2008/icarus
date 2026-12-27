import { Popover } from '@base-ui/react/popover';
import {
  SlidersHorizontal,
  Trash2,
  Volume2,
  VolumeX,
  Power,
  MousePointer2,
  Eye,
  ShieldCheck,
  MonitorSpeaker,
  Zap,
  Scale,
} from 'lucide-react';
import { cn } from '@/lib/utils';
import type { SkydiveMode, SpeedTier } from '@/lib/bridge';

interface SettingsMenuProps {
  mode: SkydiveMode;
  speedTier: SpeedTier;
  ttsEnabled: boolean;
  desktopAudioEnabled: boolean;
  voice: string;
  onMode: (mode: SkydiveMode) => void;
  onSpeedTier: (tier: SpeedTier) => void;
  onClear: () => void;
  onToggleTts: () => void;
  onToggleDesktopAudio: () => void;
  onVoice: (voice: string) => void;
  onQuit: () => void;
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
}

const VOICES: { id: string; label: string }[] = [
  { id: 'af_heart', label: 'Heart' },
  { id: 'af_bella', label: 'Bella' },
  { id: 'af_sky', label: 'Sky' },
  { id: 'am_fenrir', label: 'Fenrir' },
  { id: 'am_michael', label: 'Michael' },
  { id: 'bm_george', label: 'George' },
];

const MODES: { id: SkydiveMode; label: string; icon: typeof MousePointer2 }[] = [
  { id: 'smart', label: 'Drive', icon: MousePointer2 },
  { id: 'guide', label: 'Guide', icon: Eye },
  { id: 'ask', label: 'Ask', icon: ShieldCheck },
];

const TIERS: { id: SpeedTier; label: string; icon: typeof Zap }[] = [
  { id: 'balanced', label: 'Balanced', icon: Scale },
  { id: 'turbo', label: 'Turbo', icon: Zap },
  { id: 'guide', label: 'Guide', icon: Eye },
];

export function SettingsMenu({
  mode,
  speedTier,
  ttsEnabled,
  desktopAudioEnabled,
  voice,
  onMode,
  onSpeedTier,
  onClear,
  onToggleTts,
  onToggleDesktopAudio,
  onVoice,
  onQuit,
  open,
  onOpenChange,
}: SettingsMenuProps) {
  return (
    <Popover.Root open={open} onOpenChange={onOpenChange}>
      <Popover.Trigger
        aria-label="Settings"
        className={cn(
          'flex h-8 w-8 items-center justify-center rounded-full text-ink-2 transition-colors',
          'hover:bg-white/10 hover:text-ink active:scale-[0.95] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue'
        )}
      >
        <SlidersHorizontal className="h-[15px] w-[15px]" strokeWidth={1.6} />
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Positioner side="top" align="end" sideOffset={10}>
          <Popover.Popup className="skydive-glass w-[248px] rounded-[18px] p-2.5 text-ink outline-none">
            <div className="mb-1.5 flex items-center gap-1 rounded-full bg-white/[0.06] p-1">
              {MODES.map(({ id, label, icon: Icon }) => {
                const active = mode === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => onMode(id)}
                    className={cn(
                      'flex flex-1 items-center justify-center gap-1.5 rounded-full py-1.5 text-[12px] font-medium transition-all active:scale-[0.97]',
                      active ? 'bg-ink text-[#111318]' : 'text-ink-2 hover:text-ink'
                    )}
                  >
                    <Icon className="h-3.5 w-3.5" strokeWidth={1.6} />
                    <span>{label}</span>
                  </button>
                );
              })}
            </div>

            <div className="mb-2 px-0.5">
              <div className="mb-1 px-2 text-[10px] font-medium uppercase tracking-wider text-ink-3">Speed tier</div>
              <div className="flex items-center gap-1 rounded-full bg-white/[0.05] p-1">
                {TIERS.map(({ id, label, icon: Icon }) => {
                  const active = speedTier === id;
                  return (
                    <button
                      key={id}
                      type="button"
                      onClick={() => onSpeedTier(id)}
                      className={cn(
                        'flex flex-1 items-center justify-center gap-1 rounded-full py-1 text-[11px] font-medium transition-all active:scale-[0.97]',
                        active
                          ? id === 'turbo'
                            ? 'bg-dot-amber/90 text-[#111318]'
                            : id === 'guide'
                              ? 'bg-blue/90 text-[#111318]'
                              : 'bg-ink text-[#111318]'
                          : 'text-ink-2 hover:text-ink'
                      )}
                    >
                      <Icon className="h-3 w-3" strokeWidth={1.8} />
                      <span>{label}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="flex flex-col gap-0.5 border-t border-white/10 pt-1.5">
              <button
                type="button"
                onClick={onToggleDesktopAudio}
                className="flex items-center justify-between rounded-[10px] px-2.5 py-2 text-[13px] text-ink transition-colors hover:bg-white/[0.08]"
              >
                <span className="flex items-center gap-2">
                  <MonitorSpeaker
                    className={cn('h-4 w-4', desktopAudioEnabled ? 'text-blue' : 'text-ink-3')}
                    strokeWidth={1.6}
                  />
                  Desktop audio
                </span>
                <span className={cn('text-[12px] font-mono', desktopAudioEnabled ? 'text-blue' : 'text-ink-3')}>
                  {desktopAudioEnabled ? 'On' : 'Off'}
                </span>
              </button>

              <button
                type="button"
                onClick={onToggleTts}
                className="flex items-center justify-between rounded-[10px] px-2.5 py-2 text-[13px] text-ink transition-colors hover:bg-white/[0.08]"
              >
                <span className="flex items-center gap-2">
                  {ttsEnabled ? (
                    <Volume2 className="h-4 w-4 text-ink-2" strokeWidth={1.6} />
                  ) : (
                    <VolumeX className="h-4 w-4 text-ink-3" strokeWidth={1.6} />
                  )}
                  Voice replies
                </span>
                <span className={cn('text-[12px] font-mono', ttsEnabled ? 'text-dot-green' : 'text-ink-3')}>
                  {ttsEnabled ? 'On' : 'Off'}
                </span>
              </button>

              {ttsEnabled && (
                <div className="grid grid-cols-3 gap-1 px-1.5 py-1.5">
                  {VOICES.map((v) => {
                    const active = voice === v.id;
                    return (
                      <button
                        key={v.id}
                        type="button"
                        onClick={() => onVoice(v.id)}
                        className={cn(
                          'rounded-[8px] px-1.5 py-1 text-[11px] font-medium transition-colors',
                          active ? 'bg-ink text-[#111318]' : 'bg-white/[0.06] text-ink-2 hover:bg-white/[0.12] hover:text-ink'
                        )}
                      >
                        {v.label}
                      </button>
                    );
                  })}
                </div>
              )}

              <button
                type="button"
                onClick={onClear}
                className="flex items-center gap-2 rounded-[10px] px-2.5 py-2 text-[13px] text-ink transition-colors hover:bg-white/[0.08]"
              >
                <Trash2 className="h-4 w-4 text-ink-2" strokeWidth={1.6} />
                Clear annotations
              </button>

              <button
                type="button"
                onClick={onQuit}
                className="flex items-center gap-2 rounded-[10px] px-2.5 py-2 text-[13px] text-unread transition-colors hover:bg-white/[0.08]"
              >
                <Power className="h-4 w-4" strokeWidth={1.6} />
                Quit Icarus
              </button>
            </div>

            <div className="mt-1.5 border-t border-white/10 px-2.5 pt-2 text-[11px] font-mono text-ink-3 tabular-nums">
              qwen4-35b-a3b-vision
            </div>
          </Popover.Popup>
        </Popover.Positioner>
      </Popover.Portal>
    </Popover.Root>
  );
}
