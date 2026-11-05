import {interpolate, spring, useCurrentFrame, useVideoConfig} from 'remotion';
import {Scene} from '../Layout';
import {C, mono} from '../theme';
import type {Data} from '../types';

const W = 1000;
const H = 470;
// Meme coupe que la figure du README : un seul athlete (intervalle jusqu'a -18)
// ecraserait les autres. Les marques coupees sont signalees, jamais tronquees en silence.
const Y_LOW = -1.6;
const Y_HIGH = 1.05;

export const Cohort = ({data}: {data: Data}) => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const c = data.cohort;
  const n = c.skill.length;
  const shown = Math.round(interpolate(frame, [15, 95], [0, n], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'}));
  const y = (v: number) => ((Y_HIGH - Math.min(Math.max(v, Y_LOW), Y_HIGH)) / (Y_HIGH - Y_LOW)) * H;
  const step = W / n;
  const neutral = n - c.helps - c.hurts;
  const counters = spring({frame: frame - 100, fps, config: {damping: 200}});
  const stats = [
    {label: 'load helps', value: c.helps, color: C.blue},
    {label: 'inconclusive', value: neutral, color: C.neutral},
    {label: 'load hurts', value: c.hurts, color: C.red},
  ];
  return (
    <Scene step={2} kicker="03 · EVALUATE" title={<>Matched to its discipline, load <span style={{color: C.blue}}>does</span> predict.</>}
      note={<>Bike load against bike power, each of {c.athletes} athletes tested on the future only. The effect replicates (sign test p = {c.p_sign.toFixed(3)}), and it is individual.</>}>
      <div style={{fontSize: 20, color: C.dim, marginBottom: 14}}>Out-of-sample skill vs &quot;predict the mean&quot;, 95 % interval, one line per athlete</div>
      <svg width={W} height={H + 10}>
        <line x1={0} x2={W} y1={y(0)} y2={y(0)} stroke={C.dim} strokeWidth={1.5} />
        <text x={W} y={y(0) - 8} fill={C.faint} fontSize={16} fontFamily={mono} textAnchor="end">0</text>
        {c.skill.slice(0, shown).map((s, i) => {
          const color = c.ci_low[i] > 0 ? C.blue : c.ci_high[i] < 0 ? C.red : C.neutral;
          const cx = i * step + step / 2;
          const cut = c.ci_low[i] < Y_LOW;
          return (
            <g key={i}>
              <line x1={cx} x2={cx} y1={y(c.ci_low[i])} y2={y(c.ci_high[i])} stroke={color} strokeWidth={3.5} strokeLinecap="round" />
              <circle cx={cx} cy={y(s)} r={5} fill={color} />
              {cut && <path d={`M${cx - 6} ${H - 8} L${cx} ${H} L${cx + 6} ${H - 8}`} fill="none" stroke={color} strokeWidth={2} />}
            </g>
          );
        })}
      </svg>
      <div style={{display: 'flex', gap: 54, marginTop: 22, opacity: counters, transform: `translateY(${(1 - counters) * 14}px)`}}>
        {stats.map((st) => (
          <div key={st.label} style={{display: 'flex', alignItems: 'baseline', gap: 12}}>
            <span style={{fontFamily: mono, fontSize: 52, fontWeight: 600, color: st.color}}>{st.value}</span>
            <span style={{fontSize: 22, color: C.dim}}>{st.label}</span>
          </div>
        ))}
      </div>
    </Scene>
  );
};
