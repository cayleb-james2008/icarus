import { motion } from 'motion/react';
import { cn } from '@/lib/utils';

export function SkydiveEmblem({ className }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      className={cn('h-5 w-5', className)}
      aria-hidden="true"
    >
      {/* Clean geometric Skydive chevron/wing emblem */}
      <path
        d="M12 3.5L19.5 16.5L12 13L4.5 16.5L12 3.5Z"
        fill="currentColor"
        fillOpacity="0.95"
      />
      <path
        d="M8.5 19L12 17.2L15.5 19"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
        strokeOpacity="0.55"
      />
    </svg>
  );
}

export function VoiceWave({ active, className }: { active: boolean; className?: string }) {
  const heights = [0.45, 0.9, 0.65, 1.0, 0.5];
  return (
    <div className={cn('flex h-4 items-center gap-[2.5px]', className)} aria-hidden="true">
      {heights.map((peak, i) => (
        <motion.span
          key={i}
          className="w-[2.5px] rounded-full bg-dot-green"
          animate={
            active
              ? { height: ['4px', `${Math.round(peak * 14)}px`, '5px'] }
              : { height: '4px' }
          }
          transition={
            active
              ? {
                  duration: 0.65 + (i % 3) * 0.14,
                  repeat: Infinity,
                  ease: 'easeInOut',
                  delay: i * 0.08,
                }
              : { duration: 0.18 }
          }
        />
      ))}
    </div>
  );
}
