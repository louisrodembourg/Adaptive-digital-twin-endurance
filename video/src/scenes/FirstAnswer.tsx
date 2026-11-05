import {Easing, interpolate, useCurrentFrame} from 'remotion';
import {Scene} from '../Layout';
import {C, mono} from '../theme';
import type {Data} from '../types';

const PX = 1400; // pixels par unite de R²
const ZERO = 400; // abscisse de R² = 0

export const FirstAnswer = ({data}: {data: Data}) => {
  const frame = useCurrentFrame();
  const grow = interpolate(frame, [18, 60], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: Easing.out(Easing.cubic)});
  const verdict = interpolate(frame, [70, 85], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  const bar = (v: number, y: number, color: string, opacity: number) => {
    const w = Math.abs(v) * PX * grow;
    return <rect x={v >= 0 ? ZERO : ZERO - w} y={y} width={w} height={30} rx={4} fill={color} opacity={opacity} />;
  };
  return (
    <Scene step={2} kicker="03 · EVALUATE" title={<>First answer: <span style={{color: C.red}}>no</span>.</>}
      note={<>Banister fits the past best and predicts the future worst: it memorised. Simply repeating the last value wins.</>}>
      <div style={{display: 'flex', gap: 28, fontSize: 22, marginBottom: 34}}>
        <span><span style={{color: C.neutral}}>■</span> fit on the past (in-sample R²)</span>
        <span><span style={{color: C.blue}}>■</span> forecast of the future (out-of-sample R²)</span>
      </div>
      <svg width={1000} height={520}>
        <line x1={ZERO} x2={ZERO} y1={0} y2={500} stroke={C.dim} strokeWidth={1.5} />
        {data.first_answer.variants.map((v, i) => {
          const y = 30 + i * 160;
          const banister = v.label === 'Banister';
          return (
            <g key={v.label}>
              <text x={0} y={y + 44} fill={banister ? C.text : C.dim} fontSize={28} fontWeight={banister ? 700 : 500}>{v.label}</text>
              {bar(v.r2_in, y, C.neutral, 1)}
              {bar(v.r2_out, y + 38, banister ? C.red : C.blue, 1)}
              <text x={ZERO + Math.max(v.r2_in, 0) * PX * grow + 10} y={y + 23} fill={C.dim} fontSize={19} fontFamily={mono} opacity={grow}>{v.r2_in.toFixed(3)}</text>
              <text x={ZERO + Math.max(v.r2_out, 0) * PX * grow + 10} y={y + 61} fill={banister ? C.red : C.text} fontSize={21} fontFamily={mono} fontWeight={600} opacity={grow}>{v.r2_out.toFixed(3)}</text>
              {banister && (
                <text x={ZERO + 260} y={y + 61} fill={C.red} fontSize={22} opacity={verdict}>← best fit, worst forecast</text>
              )}
            </g>
          );
        })}
      </svg>
    </Scene>
  );
};
