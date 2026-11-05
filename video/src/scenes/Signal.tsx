import {interpolate, useCurrentFrame} from 'remotion';
import {Scene} from '../Layout';
import {C, mono} from '../theme';
import type {Data} from '../types';

const W = 1000;
const H = 560;

export const Signal = ({data}: {data: Data}) => {
  const frame = useCurrentFrame();
  const s = data.signal;
  const totals = s.bike.map((b, i) => b + s.run[i] + s.other[i]);
  const maxLoad = Math.max(...totals);
  const bars = interpolate(frame, [15, 85], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  const line = interpolate(frame, [80, 140], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  const bw = W / s.weeks.length;
  const t0 = new Date(s.weeks[0]).getTime();
  const t1 = new Date(s.weeks[s.weeks.length - 1]).getTime();
  const x = (iso: string) => ((new Date(iso).getTime() - t0) / (t1 - t0)) * W;
  const eMin = Math.min(...s.envelope_w);
  const eMax = Math.max(...s.envelope_w);
  const ey = (v: number) => 30 + (1 - (v - eMin) / (eMax - eMin)) * (H * 0.45);
  const n = Math.max(2, Math.round(line * s.envelope_w.length));
  const pts = s.envelope_w.slice(0, n).map((v, i) => `${x(s.envelope_dates[i]).toFixed(1)},${ey(v).toFixed(1)}`).join(' ');
  const shown = Math.round(bars * s.weeks.length);
  const years = [...new Set(s.weeks.map((w) => w.slice(0, 4)))].filter((y) => `${y}-01-01` >= s.weeks[0]);
  return (
    <Scene step={0} kicker="01 · SIGNAL" title={<>Turn {s.n_sessions} real sessions into load and performance.</>}
      note={<>Public GoldenCheetah data. Our training load (TRIMP) matches GoldenCheetah&apos;s own: r = {s.trimp_check.r.toFixed(2)} on {s.trimp_check.n} sessions.</>}>
      <div style={{display: 'flex', gap: 26, fontSize: 21, marginBottom: 18}}>
        <span><span style={{color: C.blue}}>■</span> bike load</span>
        <span><span style={{color: C.gold}}>■</span> running load</span>
        <span><span style={{color: C.neutral}}>■</span> other</span>
        <span style={{opacity: line}}><span style={{color: C.text}}>━</span> bike power, best of 42 days (W)</span>
      </div>
      <svg width={W} height={H + 30}>
        {s.weeks.slice(0, shown).map((w, i) => {
          const h = (v: number) => (v / maxLoad) * H * 0.5;
          const yb = H;
          const hb = h(s.bike[i]);
          const hr = h(s.run[i]);
          const ho = h(s.other[i]);
          return (
            <g key={w}>
              <rect x={i * bw} y={yb - hb} width={bw * 0.8} height={hb} fill={C.blue} />
              <rect x={i * bw} y={yb - hb - hr} width={bw * 0.8} height={hr} fill={C.gold} />
              <rect x={i * bw} y={yb - hb - hr - ho} width={bw * 0.8} height={ho} fill={C.neutral} />
            </g>
          );
        })}
        <polyline points={pts} fill="none" stroke={C.text} strokeWidth={3} strokeLinejoin="round" />
        <text x={W} y={ey(eMax) - 8} fill={C.dim} fontSize={18} fontFamily={mono} textAnchor="end" opacity={line}>{eMax.toFixed(0)} W</text>
        <text x={W} y={ey(eMin) + 22} fill={C.dim} fontSize={18} fontFamily={mono} textAnchor="end" opacity={line}>{eMin.toFixed(0)} W</text>
        {years.map((y) => (
          <text key={y} x={x(`${y}-01-01`)} y={H + 26} fill={C.faint} fontSize={18} fontFamily={mono}>{y}</text>
        ))}
      </svg>
    </Scene>
  );
};
