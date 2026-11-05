import {AbsoluteFill, interpolate, spring, useCurrentFrame, useVideoConfig} from 'remotion';
import {Grid} from '../Layout';
import {C, mono} from '../theme';
import type {Data} from '../types';

const STACK = ['PyMC / ArviZ', 'hierarchical Bayes', 'OR-Tools CP-SAT', 'Chronos-2', 'Streamlit', '400+ tests'];

export const Outro = ({data}: {data: Data}) => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const fadeIn = interpolate(frame, [0, 8], [0, 1], {extrapolateRight: 'clamp'});
  const v = data.plan.verdict;
  const numbers = [
    {value: `${v.skill >= 0 ? '+' : ''}${v.skill.toFixed(3)}`, label: 'bike load vs "predict the mean"'},
    {value: `${data.cohort.helps} / ${data.cohort.athletes}`, label: `athletes, replicated (p = ${data.cohort.p_sign.toFixed(3)})`},
    {value: data.dispersion.sigma.toFixed(3), label: 'between-athlete dispersion'},
  ];
  const brand = spring({frame: frame - 40, fps, config: {damping: 200}});
  return (
    <AbsoluteFill style={{opacity: fadeIn, justifyContent: 'center', alignItems: 'center'}}>
      <Grid />
      <div style={{display: 'flex', gap: 90}}>
        {numbers.map((n, i) => {
          const s = spring({frame: frame - 2 - i * 7, fps, config: {damping: 200}});
          return (
            <div key={n.label} style={{textAlign: 'center', opacity: s, transform: `translateY(${(1 - s) * 20}px)`}}>
              <div style={{fontFamily: mono, fontSize: 72, fontWeight: 600, color: C.blue}}>{n.value}</div>
              <div style={{fontSize: 22, color: C.dim, marginTop: 6}}>{n.label}</div>
            </div>
          );
        })}
      </div>
      <div style={{opacity: brand, transform: `translateY(${(1 - brand) * 16}px)`, textAlign: 'center', marginTop: 90}}>
        <div style={{fontSize: 64, fontWeight: 800, letterSpacing: -2}}>Adaptive Digital Twin</div>
        <div style={{fontFamily: mono, fontSize: 28, marginTop: 12}}>github.com/louisrodembourg/Adaptive-digital-twin-endurance</div>
        <div style={{display: 'flex', gap: 12, justifyContent: 'center', marginTop: 28}}>
          {STACK.map((t) => (
            <div key={t} style={{fontSize: 21, padding: '7px 18px', borderRadius: 999, border: `1.5px solid ${C.line}`}}>{t}</div>
          ))}
        </div>
        <div style={{fontSize: 21, color: C.dim, marginTop: 26}}>Louis Rodembourg · public data: GoldenCheetah OpenData</div>
      </div>
    </AbsoluteFill>
  );
};
