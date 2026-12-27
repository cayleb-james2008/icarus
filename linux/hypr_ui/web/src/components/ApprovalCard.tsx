import { motion } from 'motion/react';
import { ShieldAlert } from 'lucide-react';

interface ApprovalCardProps {
  reason: string;
  onResolve: (approved: boolean) => void;
}

export function ApprovalCard({ reason, onResolve }: ApprovalCardProps) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: 6 }}
      transition={{ duration: 0.18, ease: [0.23, 1, 0.32, 1] }}
      className="skydive-glass mb-2.5 w-[380px] rounded-[18px] p-3.5"
    >
      <div className="flex items-start gap-2.5">
        <span className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-dot-amber/15 text-dot-amber">
          <ShieldAlert className="h-4 w-4" strokeWidth={1.6} />
        </span>
        <div className="min-w-0 flex-1">
          <p className="text-[13.5px] font-medium leading-snug text-ink">Confirm action</p>
          <p className="mt-0.5 text-[12.5px] leading-snug text-ink-2 break-words">{reason}</p>
        </div>
      </div>
      <div className="mt-3 flex items-center justify-end gap-2">
        <button
          type="button"
          onClick={() => onResolve(false)}
          className="rounded-full bg-white/[0.08] px-3.5 py-1.5 text-[12.5px] font-medium text-ink transition-colors hover:bg-white/[0.14] active:scale-[0.97]"
        >
          Deny
        </button>
        <button
          type="button"
          onClick={() => onResolve(true)}
          className="rounded-full bg-ink px-3.5 py-1.5 text-[12.5px] font-medium text-[#111318] transition-opacity hover:opacity-90 active:scale-[0.97]"
        >
          Allow
        </button>
      </div>
    </motion.div>
  );
}
