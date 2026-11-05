import type {ReactNode} from 'react';
import {AbsoluteFill, interpolate, spring, useCurrentFrame, useVideoConfig} from 'remotion';
import {C, mono, STEPS} from './theme';

// Fond quadrille discret, commun a toutes les scenes.
export const Grid = () => (
  <svg width={1920} height={1080} style={{position: 'absolute', inset: 0}}>
    <defs>
      <pattern id="grid" width={64} height={64} patternUnits="userSpaceOnUse">
        <path d="M64 0H0V64" fill="none" stroke={C.line} strokeWidth={1} opacity={0.45} />
      </pattern>
    </defs>
    <rect width={1920} height={1080} fill="url(#grid)" />
  </svg>
);

// Barre d'etapes en haut : ou l'on en est dans le pipeline, d'un coup d'oeil.
const StepBar = ({step}: {step: number}) => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const grow = spring({frame, fps, config: {damping: 200}});
  return (
    <div style={{position: 'absolute', left: 100, right: 100, top: 54, display: 'flex', gap: 28}}>
      {STEPS.map((s, i) => (
        <div key={s} style={{flex: 1}}>
          <div style={{fontFamily: mono, fontSize: 20, color: i === step ? C.text : C.faint}}>
            <span style={{color: i === step ? C.blue : C.faint}}>0{i + 1}</span>&nbsp;&nbsp;{s}
          </div>
          <div style={{height: 3, marginTop: 12, background: C.line, borderRadius: 2}}>
            <div style={{
              height: 3, borderRadius: 2, background: C.blue,
              width: i < step ? '100%' : i === step ? `${grow * 100}%` : '0%',
              opacity: i < step ? 0.45 : 1,
            }} />
          </div>
        </div>
      ))}
    </div>
  );
};

// Message court a gauche, visuel a droite : une idee par scene.
export const Scene = ({step, kicker, title, note, children}: {
  step: number; kicker: string; title: ReactNode; note?: ReactNode; children: ReactNode;
}) => {
  const frame = useCurrentFrame();
  const {fps, durationInFrames} = useVideoConfig();
  const fade = interpolate(frame, [0, 8, durationInFrames - 8, durationInFrames], [0, 1, 1, 0], {
    extrapolateLeft: 'clamp', extrapolateRight: 'clamp',
  });
  const head = spring({frame: frame - 3, fps, config: {damping: 200}});
  const sub = spring({frame: frame - 20, fps, config: {damping: 200}});
  return (
    <AbsoluteFill style={{opacity: fade}}>
      <Grid />
      <StepBar step={step} />
      <div style={{position: 'absolute', left: 100, top: 0, bottom: 0, width: 560, display: 'flex', flexDirection: 'column', justifyContent: 'center'}}>
        <div style={{fontFamily: mono, fontSize: 21, color: C.blue, opacity: head, letterSpacing: 1}}>{kicker}</div>
        <div style={{
          fontSize: 62, fontWeight: 800, lineHeight: 1.08, letterSpacing: -1.5, marginTop: 16,
          opacity: head, transform: `translateY(${(1 - head) * 24}px)`,
        }}>{title}</div>
        {note && <div style={{fontSize: 24, color: C.dim, lineHeight: 1.45, marginTop: 28, opacity: sub}}>{note}</div>}
      </div>
      <div style={{
        position: 'absolute', left: 720, right: 100, top: 160, bottom: 90, borderRadius: 20,
        background: C.card, border: `1px solid ${C.line}`, padding: 40,
        opacity: sub, transform: `translateY(${(1 - sub) * 20}px)`,
      }}>{children}</div>
    </AbsoluteFill>
  );
};
