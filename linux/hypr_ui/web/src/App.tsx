import { MotionConfig } from 'motion/react';
import { Toaster } from 'sonner';
import { SkydiveDock } from '@/components/SkydiveDock';

export function App() {
  return (
    <MotionConfig reducedMotion="user">
      <SkydiveDock />
      <Toaster theme="dark" position="top-center" />
    </MotionConfig>
  );
}
