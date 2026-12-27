import { AnimatePresence, motion } from 'motion/react';
import { ArrowUp, Eye, Mic, MousePointer2, Square } from 'lucide-react';
import { Tooltip } from '@base-ui/react/tooltip';
import { BorderTrail } from '@/components/ui/border-trail';
import { TextShimmer } from '@/components/ui/text-shimmer';
import { cn } from '@/lib/utils';
import type { AgentPhase, SkydiveMode, SpeedTier, TelemetryData } from '@/lib/bridge';
import { SettingsMenu } from './SettingsMenu';
import { SkydiveEmblem, VoiceWave } from './SkydiveIcon';

const SPRING = { type: 'spring' as const, stiffness: 450, damping: 35, mass: 0.7 };

interface DockViewsProps {
  expanded: boolean;
  isWorking: boolean;
  isListening: boolean;
  phase: AgentPhase;
  statusLabel: string;
  mode: SkydiveMode;
  speedTier: SpeedTier;
  telemetry: TelemetryData;
  ttsOn: boolean;
  desktopAudioOn: boolean;
  voice: string;
  text: string;
  inputRef: React.RefObject<HTMLInputElement | null>;
  onText: (v: string) => void;
  onSubmit: () => void;
  onStop: () => void;
  onExpand: (v: boolean) => void;
  onToggleMic: () => void;
  onToggleDesktopAudio: () => void;
  onMode: (m: SkydiveMode) => void;
  onSpeedTier: (t: SpeedTier) => void;
  onClear: () => void;
  onToggleTts: () => void;
  onVoice: (v: string) => void;
  onQuit: () => void;
  menuOpen: boolean;
  onMenuOpen: (open: boolean) => void;
}

export function DockViews(p: DockViewsProps) {
  const dotColor =
    p.phase === 'confirm' || p.phase === 'paused'
      ? 'bg-dot-amber'
      : p.isListening
        ? 'bg-dot-green'
        : p.mode === 'guide' || p.isWorking
          ? 'bg-blue'
          : null;

  return (
    <AnimatePresence mode="wait">
      {p.expanded ? (
        <motion.div
          key="expanded"
          layout
          initial={{ opacity: 0.8, scale: 0.96 }}
          animate={{ opacity: 1, scale: 1 }}
          exit={{ opacity: 0.7, scale: 0.96 }}
          transition={SPRING}
          className="skydive-glass relative flex h-[48px] w-[460px] items-center gap-1.5 rounded-full pl-2 pr-2"
        >
          {p.isWorking && <BorderTrail className="bg-blue/80" size={44} />}
          <Tooltip.Root>
            <Tooltip.Trigger
              type="button"
              aria-label={p.isListening ? 'Mute microphone' : 'Start voice'}
              onClick={p.onToggleMic}
              className={cn(
                'flex h-8 w-8 shrink-0 items-center justify-center rounded-full transition-colors active:scale-[0.95]',
                p.isListening ? 'bg-dot-green/20 text-dot-green' : 'text-ink-2 hover:bg-white/10 hover:text-ink'
              )}
            >
              {p.isListening ? <VoiceWave active /> : <Mic className="h-[16px] w-[16px]" strokeWidth={1.6} />}
            </Tooltip.Trigger>
            <Tooltip.Portal>
              <Tooltip.Positioner side="top" sideOffset={8}>
                <Tooltip.Popup className="skydive-glass rounded-md px-2 py-1 text-[12px] text-ink">Voice</Tooltip.Popup>
              </Tooltip.Positioner>
            </Tooltip.Portal>
          </Tooltip.Root>

          <input
            ref={p.inputRef}
            value={p.text}
            onChange={(e) => p.onText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') p.onSubmit();
              if (e.key === 'Escape') {
                if (p.isWorking || p.isListening) p.onStop();
                p.onExpand(false);
              }
            }}
            placeholder="Ask or tell Icarus…"
            className="h-full min-w-0 flex-1 bg-transparent px-1 text-[14px] text-ink placeholder:text-ink-3 outline-none"
          />

          <span
            aria-label="Speed tier telemetry"
            className={cn(
              'shrink-0 rounded-full border px-2 py-0.5 font-mono text-[10px] font-medium uppercase tracking-wide tabular-nums',
              p.speedTier === 'turbo'
                ? 'border-dot-amber/30 bg-dot-amber/15 text-dot-amber'
                : p.speedTier === 'guide'
                  ? 'border-blue/30 bg-blue/15 text-blue'
                  : 'border-white/10 bg-white/[0.06] text-ink-2'
            )}
          >
            {p.speedTier === 'turbo' ? 'TURBO' : p.speedTier === 'guide' ? 'GUIDE' : 'BAL'}
            {typeof p.telemetry.latencyMs === 'number' ? ` · ${Math.round(p.telemetry.latencyMs)}ms` : ''}
          </span>

          {p.text.trim() ? (
            <button
              type="button"
              aria-label="Send"
              onClick={p.onSubmit}
              className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-ink text-[#111318] transition-opacity hover:opacity-90 active:scale-[0.95]"
            >
              <ArrowUp className="h-4 w-4" strokeWidth={1.8} />
            </button>
          ) : (
            <Tooltip.Root>
              <Tooltip.Trigger
                type="button"
                aria-label={p.mode === 'guide' ? 'Switch to Drive mode' : 'Switch to Guide mode'}
                onClick={() => p.onMode(p.mode === 'guide' ? 'smart' : 'guide')}
                className={cn(
                  'flex h-8 w-8 shrink-0 items-center justify-center rounded-full transition-colors active:scale-[0.95]',
                  p.mode === 'guide' ? 'bg-blue/20 text-blue' : 'text-ink-2 hover:bg-white/10 hover:text-ink'
                )}
              >
                {p.mode === 'guide' ? (
                  <Eye className="h-[15px] w-[15px]" strokeWidth={1.6} />
                ) : (
                  <MousePointer2 className="h-[15px] w-[15px]" strokeWidth={1.6} />
                )}
              </Tooltip.Trigger>
              <Tooltip.Portal>
                <Tooltip.Positioner side="top" sideOffset={8}>
                  <Tooltip.Popup className="skydive-glass rounded-md px-2 py-1 text-[12px] text-ink">
                    {p.mode === 'guide' ? 'Guide (read-only)' : 'Drive mode'}
                  </Tooltip.Popup>
                </Tooltip.Positioner>
              </Tooltip.Portal>
            </Tooltip.Root>
          )}

          <SettingsMenu
            mode={p.mode}
            speedTier={p.speedTier}
            ttsEnabled={p.ttsOn}
            desktopAudioEnabled={p.desktopAudioOn}
            voice={p.voice}
            onMode={p.onMode}
            onSpeedTier={p.onSpeedTier}
            onClear={p.onClear}
            onToggleTts={p.onToggleTts}
            onToggleDesktopAudio={p.onToggleDesktopAudio}
            onVoice={p.onVoice}
            onQuit={p.onQuit}
            open={p.menuOpen}
            onOpenChange={p.onMenuOpen}
          />
        </motion.div>
      ) : p.isWorking ? (
        <motion.div
          key="working"
          layout
          className="skydive-glass relative flex h-[46px] items-center gap-2.5 overflow-hidden rounded-full pl-3.5 pr-2"
        >
          <BorderTrail className="bg-blue" size={38} />
          <button type="button" onClick={() => p.onExpand(true)} className="flex items-center gap-2 outline-none">
            <SkydiveEmblem className="h-4 w-4 text-ink" />
            <TextShimmer as="span" className="max-w-[168px] truncate text-[13px] font-medium">
              {p.statusLabel || 'Working…'}
            </TextShimmer>
          </button>
          <button
            type="button"
            aria-label="Stop"
            onClick={p.onStop}
            className="flex h-7 w-7 items-center justify-center rounded-full bg-white/10 text-ink transition-colors hover:bg-unread/25 hover:text-unread active:scale-[0.95]"
          >
            <Square className="h-3 w-3 fill-current" />
          </button>
        </motion.div>
      ) : p.isListening ? (
        <motion.div
          key="listening"
          layout
          className="skydive-glass flex h-[46px] items-center gap-2.5 rounded-full pl-3.5 pr-2"
        >
          <button type="button" onClick={() => p.onExpand(true)} className="flex items-center gap-2 outline-none">
            <VoiceWave active />
          </button>
          <button
            type="button"
            aria-label="Stop listening"
            onClick={p.onStop}
            className="flex h-7 w-7 items-center justify-center rounded-full bg-white/10 text-ink transition-colors hover:bg-white/20 active:scale-[0.95]"
          >
            <Square className="h-3 w-3 fill-current" />
          </button>
        </motion.div>
      ) : (
        <motion.button
          key="orb"
          layout
          type="button"
          aria-label="Open Icarus"
          onClick={() => p.onExpand(true)}
          onContextMenu={(e) => {
            e.preventDefault();
            p.onToggleMic();
          }}
          whileHover={{ scale: 1.05 }}
          whileTap={{ scale: 0.94 }}
          transition={SPRING}
          className="skydive-glass relative flex h-[48px] w-[48px] items-center justify-center rounded-full text-ink outline-none focus-visible:ring-2 focus-visible:ring-blue"
        >
          <SkydiveEmblem className="h-[21px] w-[21px]" />
          {dotColor && (
            <span className={cn('absolute right-[7px] top-[7px] h-[7px] w-[7px] rounded-full ring-2 ring-[#0f1117]', dotColor)} />
          )}
        </motion.button>
      )}
    </AnimatePresence>
  );
}
