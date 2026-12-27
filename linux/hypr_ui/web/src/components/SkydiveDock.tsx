import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { Tooltip } from '@base-ui/react/tooltip';
import { postToHost, type AgentPhase, type HostEvent, type SkydiveMode, type SpeedTier, type TelemetryData } from '@/lib/bridge';
import { ApprovalCard } from './ApprovalCard';
import { DockViews } from './DockViews';

function getInitialDemo(): {
  expanded: boolean;
  phase: AgentPhase;
  statusLabel: string;
  mode: SkydiveMode;
  approval: string | null;
  whisper: string;
} {
  const demo = new URLSearchParams(window.location.search).get('demo');
  if (demo === 'expanded') return { expanded: true, phase: 'idle', statusLabel: '', mode: 'smart', approval: null, whisper: '' };
  if (demo === 'working') return { expanded: false, phase: 'acting', statusLabel: 'Clicking Export CSV', mode: 'guide', approval: null, whisper: 'Showing Export CSV without clicking' };
  if (demo === 'listening') return { expanded: false, phase: 'listening', statusLabel: 'Listening', mode: 'smart', approval: null, whisper: 'Click the Export CSV button' };
  if (demo === 'approval') return { expanded: false, phase: 'confirm', statusLabel: 'Confirm', mode: 'smart', approval: 'Sensitive window active (Vest Account 02).', whisper: '' };
  return { expanded: false, phase: 'idle', statusLabel: '', mode: 'smart', approval: null, whisper: '' };
}

export function SkydiveDock() {
  const init = getInitialDemo();
  const [expanded, setExpanded] = useState(init.expanded);
  const [phase, setPhase] = useState<AgentPhase>(init.phase);
  const [statusLabel, setStatusLabel] = useState(init.statusLabel);
  const [mode, setMode] = useState<SkydiveMode>(init.mode);
  const [speedTier, setSpeedTier] = useState<SpeedTier>(init.mode === 'guide' ? 'guide' : 'balanced');
  const [telemetry, setTelemetry] = useState<TelemetryData>({});
  const [micOn, setMicOn] = useState(init.phase === 'listening');
  const [desktopAudioOn, setDesktopAudioOn] = useState(false);
  const [ttsOn, setTtsOn] = useState(true);
  const [voice, setVoice] = useState('af_heart');
  const [text, setText] = useState('');
  const [whisper, setWhisper] = useState(init.whisper);
  const [approval, setApproval] = useState<string | null>(init.approval);
  const [menuOpen, setMenuOpen] = useState(false);

  const rootRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const whisperTimer = useRef<number | null>(null);

  const showWhisper = (msg: string, ttlMs = 4500) => {
    setWhisper(msg);
    if (whisperTimer.current) window.clearTimeout(whisperTimer.current);
    if (msg && ttlMs > 0) {
      whisperTimer.current = window.setTimeout(() => setWhisper(''), ttlMs);
    }
  };

  useEffect(() => {
    window.__skydiveEvent = (ev: HostEvent) => {
      if (ev.type === 'state') {
        if (ev.phase) setPhase(ev.phase);
        setStatusLabel(ev.label || '');
        if (ev.phase === 'paused' && ev.label) showWhisper(ev.label, 4000);
      } else if (ev.type === 'transcript' && ev.text) {
        showWhisper(ev.text, 5000);
      } else if (ev.type === 'reply' && ev.text) {
        showWhisper(ev.text, 5500);
      } else if (ev.type === 'approval') {
        setPhase('confirm');
        setApproval(ev.reason || 'Action requires confirmation.');
      } else if (ev.type === 'clear_approval') {
        setApproval(null);
      } else if (ev.type === 'mode' && ev.mode) {
        setMode(ev.mode);
        if (ev.mode === 'guide') setSpeedTier('guide');
      } else if (ev.type === 'speed_tier' && ev.tier) {
        setSpeedTier(ev.tier);
      } else if (ev.type === 'telemetry') {
        if (ev.tier) setSpeedTier(ev.tier);
        setTelemetry({
          tier: ev.tier,
          latencyMs: typeof ev.latencyMs === 'number' ? ev.latencyMs : undefined,
          activeTier: ev.activeTier,
        });
      } else if (ev.type === 'mic' && typeof ev.enabled === 'boolean') {
        setMicOn(ev.enabled);
        setPhase(ev.enabled ? 'listening' : 'idle');
      } else if (ev.type === 'desktop_audio' && typeof ev.enabled === 'boolean') {
        setDesktopAudioOn(ev.enabled);
      } else if (ev.type === 'tts' && typeof ev.enabled === 'boolean') {
        setTtsOn(ev.enabled);
      } else if (ev.type === 'voice' && ev.voice) {
        setVoice(ev.voice);
      } else if (ev.type === 'toggle_expand') {
        setExpanded((v) => !v);
      }
    };
    return () => {
      delete window.__skydiveEvent;
      if (whisperTimer.current) window.clearTimeout(whisperTimer.current);
    };
  }, []);

  useEffect(() => {
    if (expanded) window.setTimeout(() => inputRef.current?.focus(), 30);
    else setMenuOpen(false);
  }, [expanded]);

  useLayoutEffect(() => {
    const el = rootRef.current;
    if (!el) return;
    const report = () => {
      const rect = el.getBoundingClientRect();
      const extraH = menuOpen ? 360 : 0;
      postToHost({
        type: 'resize',
        w: Math.max(84, Math.ceil(rect.width) + 40),
        h: Math.max(84, Math.ceil(rect.height) + 40 + extraH),
        wants_keyboard: expanded,
      });
    };
    report();
    const ro = new ResizeObserver(report);
    ro.observe(el);
    return () => ro.disconnect();
  }, [expanded, phase, approval, whisper, menuOpen]);

  const submit = () => {
    const clean = text.trim();
    if (!clean) return;
    setText('');
    setExpanded(false);
    setPhase('thinking');
    setStatusLabel('Working…');
    postToHost({ type: 'submit', text: clean });
  };

  const stop = () => {
    setApproval(null);
    setPhase('idle');
    setStatusLabel('');
    setWhisper('');
    if (micOn) setMicOn(false);
    if (desktopAudioOn) setDesktopAudioOn(false);
    postToHost({ type: 'stop' });
  };

  const toggleMic = () => {
    const next = !micOn;
    setMicOn(next);
    setPhase(next ? 'listening' : 'idle');
    postToHost({ type: 'toggle_mic', enabled: next });
  };

  const toggleDesktopAudio = () => {
    const next = !desktopAudioOn;
    setDesktopAudioOn(next);
    postToHost({ type: 'toggle_desktop_audio', enabled: next });
    showWhisper(next ? 'Desktop audio listening' : 'Desktop audio off', 2200);
  };

  const changeMode = (next: SkydiveMode) => {
    setMode(next);
    if (next === 'guide') setSpeedTier('guide');
    else if (speedTier === 'guide') setSpeedTier('balanced');
    postToHost({ type: 'set_mode', mode: next });
    showWhisper(next === 'guide' ? 'Guide mode (read-only)' : next === 'ask' ? 'Ask before every action' : 'Drive mode', 2400);
  };

  const changeSpeedTier = (next: SpeedTier) => {
    setSpeedTier(next);
    if (next === 'guide') setMode('guide');
    else if (mode === 'guide') setMode('smart');
    postToHost({ type: 'set_speed_tier', tier: next });
    showWhisper(`Speed tier: ${next}`, 2200);
  };

  const resolveApproval = (approved: boolean) => {
    setApproval(null);
    setPhase('idle');
    postToHost({ type: 'approval', approved });
  };

  return (
    <Tooltip.Provider delay={260}>
      <div className="flex h-screen w-screen flex-col items-center justify-end pb-[14px]">
        <div ref={rootRef} className="flex flex-col items-center">
          <AnimatePresence>
            {approval && <ApprovalCard key="approval" reason={approval} onResolve={resolveApproval} />}
          </AnimatePresence>
          <AnimatePresence>
            {!approval && whisper && (
              <motion.div
                key="whisper"
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: 4 }}
                transition={{ duration: 0.16, ease: [0.23, 1, 0.32, 1] }}
                className="skydive-glass mb-2 max-w-[360px] truncate rounded-full px-3.5 py-1.5 text-[13px] text-ink-2"
              >
                {whisper}
              </motion.div>
            )}
          </AnimatePresence>
          <DockViews
            expanded={expanded}
            isWorking={phase === 'thinking' || phase === 'acting'}
            isListening={phase === 'listening' || micOn}
            phase={phase}
            statusLabel={statusLabel}
            mode={mode}
            speedTier={speedTier}
            telemetry={telemetry}
            ttsOn={ttsOn}
            desktopAudioOn={desktopAudioOn}
            voice={voice}
            text={text}
            inputRef={inputRef}
            onText={setText}
            onSubmit={submit}
            onStop={stop}
            onExpand={setExpanded}
            onToggleMic={toggleMic}
            onToggleDesktopAudio={toggleDesktopAudio}
            onMode={changeMode}
            onSpeedTier={changeSpeedTier}
            onClear={() => postToHost({ type: 'clear' })}
            onToggleTts={() => {
              const next = !ttsOn;
              setTtsOn(next);
              postToHost({ type: 'toggle_tts', enabled: next });
            }}
            onVoice={(v) => {
              setVoice(v);
              postToHost({ type: 'set_voice', voice: v });
            }}
            onQuit={() => postToHost({ type: 'quit' })}
            menuOpen={menuOpen}
            onMenuOpen={setMenuOpen}
          />
        </div>
      </div>
    </Tooltip.Provider>
  );
}
