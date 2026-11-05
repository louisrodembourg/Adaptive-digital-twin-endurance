import {AbsoluteFill, interpolate, spring, useCurrentFrame, useVideoConfig} from 'remotion';
import {Grid} from '../Layout';
import {C, mono} from '../theme';
import type {Data} from '../types';

export const Title = ({data}: {data: Data}) => {
  const frame = useCurrentFrame();
  const {fps, durationInFrames} = useVideoConfig();
  const out = interpolate(frame, [durationInFrames - 10, durationInFrames], [1, 0], {extrapolateLeft: 'clamp'});
  const head = spring({frame: frame - 4, fps, config: {damping: 200}});
  const sub = spring({frame: frame - 18, fps, config: {damping: 200}});
  // En fond, la vraie enveloppe de puissance de l'athlete, tracee une fois.
  const env = data.signal.envelope_w;
  const min = Math.min(...env);
  const max = Math.max(...env);
  const n = Math.max(2, Math.round(interpolate(frame, [0, 80], [0, 1], {extrapolateRight: 'clamp'}) * env.length));
  const pts = env.slice(0, n).map((v, i) => `${(i / (env.length - 1)) * 1920},${1010 - ((v - min) / (max - min)) * 170}`).join(' ');
  const chips = [`${data.cohort.athletes} athletes`, 'public data', 'validated out of sample'];
  return (
    <AbsoluteFill style={{opacity: out, justifyContent: 'center', alignItems: 'center'}}>
      <Grid />
      <svg width={1920} height={1080} style={{position: 'absolute', inset: 0}}>
        <polyline points={pts} fill="none" stroke={C.blue} strokeWidth={3} opacity={0.3} />
      </svg>
      <div style={{fontFamily: mono, fontSize: 24, color: C.blue, letterSpacing: 4, opacity: head}}>ENDURANCE TRAINING</div>
      <div style={{fontSize: 118, fontWeight: 800, letterSpacing: -4, marginTop: 10, opacity: head, transform: `translateY(${(1 - head) * 30}px)`}}>
        Adaptive Digital Twin
      </div>
      <div style={{fontSize: 36, color: C.dim, marginTop: 18, textAlign: 'center', lineHeight: 1.35, opacity: sub}}>
        Learns how each athlete responds to training load,<br />and says when it can&apos;t tell.
      </div>
      <div style={{display: 'flex', gap: 16, marginTop: 44}}>
        {chips.map((c, i) => {
          const s = spring({frame: frame - 34 - i * 5, fps, config: {damping: 200}});
          return (
            <div key={c} style={{
              fontFamily: mono, fontSize: 23, padding: '10px 22px', borderRadius: 999, opacity: s,
              border: `1.5px solid ${i === 0 ? C.blue : C.line}`, color: i === 0 ? C.blue : C.text,
            }}>{c}</div>
          );
        })}
      </div>
    </AbsoluteFill>
  );
};
