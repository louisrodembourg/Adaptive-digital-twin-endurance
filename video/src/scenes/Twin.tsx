import {interpolate, useCurrentFrame} from 'remotion';
import {Scene} from '../Layout';
import {C, mono} from '../theme';
import type {Data} from '../types';

const W = 1000;
const H = 600;

export const Twin = ({data}: {data: Data}) => {
  const frame = useCurrentFrame();
  const t = data.twin;
  const draw = interpolate(frame, [12, 85], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  const max = Math.max(...t.fitness, ...t.fatigue);
  const n = Math.max(2, Math.round(draw * t.weeks.length));
  const x = (i: number) => (i / (t.weeks.length - 1)) * W;
  const y = (v: number) => H - (v / max) * H * 0.92;
  const line = (vals: number[]) => vals.slice(0, n).map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' ');
  return (
    <Scene step={1} kicker="02 · TWIN" title={<>Model fitness and fatigue from the load.</>}
      note={<>Fitness builds slowly (τ = {t.tau1} days), fatigue fades fast (τ = {t.tau2} days). The twin predicts performance from the gap between them.</>}>
      <div style={{display: 'flex', gap: 28, fontSize: 22, marginBottom: 18}}>
        <span><span style={{color: C.blue}}>━</span> fitness</span>
        <span><span style={{color: C.red}}>━</span> fatigue</span>
        <span style={{color: C.dim, fontFamily: mono, fontSize: 18}}>from this athlete&apos;s real bike load</span>
      </div>
      <svg width={W} height={H}>
        <polyline points={line(t.fatigue)} fill="none" stroke={C.red} strokeWidth={2.5} opacity={0.9} />
        <polyline points={line(t.fitness)} fill="none" stroke={C.blue} strokeWidth={4} />
      </svg>
    </Scene>
  );
};
