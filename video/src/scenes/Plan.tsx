import {Easing, interpolate, spring, useCurrentFrame, useVideoConfig} from 'remotion';
import {Scene} from '../Layout';
import {C, mono} from '../theme';
import type {Data} from '../types';

// Le planificateur parle francais : la video traduit seulement les noms de jours.
const DAYS: Record<string, string> = {
  Lundi: 'Mon', Mardi: 'Tue', Mercredi: 'Wed', Jeudi: 'Thu', Vendredi: 'Fri', Samedi: 'Sat', Dimanche: 'Sun',
};
// VMA (vitesse maximale aerobie) n'a pas d'equivalent court en anglais : VO2max.
const TYPES: Record<string, string> = {VMA: 'vo2max'};
const H = 300;

export const Plan = ({data}: {data: Data}) => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const p = data.plan;
  const v = p.verdict;
  const max = Math.max(...p.days.map((d) => d.trimp));
  const cut = 1 - p.total / p.previous;
  const box = spring({frame: frame - 70, fps, config: {damping: 200}});
  return (
    <Scene step={3} kicker="04 · PLAN" title={<>Plan the <span style={{color: C.blue}}>lowest</span> load that still delivers the stimulus.</>}
      note={<>Because the response is individual, the planner measures it for the athlete in front of it, and never promises more than that measure allows.</>}>
      <div style={{display: 'flex', alignItems: 'flex-end', gap: 22, height: H + 90}}>
        {p.days.map((d, i) => {
          const g = interpolate(frame, [12 + i * 5, 36 + i * 5], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: Easing.out(Easing.cubic)});
          const h = Math.max(4, (d.trimp / max) * H) * g;
          const rest = d.type === 'REST';
          return (
            <div key={d.day} style={{flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center'}}>
              <div style={{fontFamily: mono, fontSize: 18, color: C.dim, opacity: g}}>{rest ? '–' : d.trimp.toFixed(0)}</div>
              <div style={{width: '100%', height: h, marginTop: 8, borderRadius: 8, background: rest ? C.line : d.trimp >= 75 ? C.blue : 'rgba(57,135,229,0.45)'}} />
              <div style={{fontSize: 22, fontWeight: 600, marginTop: 12}}>{DAYS[d.day] ?? d.day}</div>
              <div style={{fontFamily: mono, fontSize: 14, color: C.dim, marginTop: 4}}>{TYPES[d.type] ?? d.type.toLowerCase()}</div>
            </div>
          );
        })}
      </div>
      <div style={{display: 'flex', gap: 24, marginTop: 30, opacity: box, transform: `translateY(${(1 - box) * 14}px)`}}>
        <div style={{flex: 1, padding: '18px 22px', borderRadius: 14, border: `1px solid ${C.line}`}}>
          <div style={{fontFamily: mono, fontSize: 36, fontWeight: 600}}>{p.total.toFixed(0)} <span style={{fontSize: 20, color: C.dim}}>TRIMP</span></div>
          <div style={{fontSize: 19, color: C.dim, marginTop: 4}}>vs {p.previous.toFixed(0)} last week (−{(cut * 100).toFixed(0)} %)</div>
        </div>
        <div style={{flex: 1.6, padding: '18px 22px', borderRadius: 14, border: `1.5px solid ${C.blue}`}}>
          <div style={{fontSize: 20, color: C.dim}}>Dose-response {v.detected ? 'detected' : 'not detected'} for this athlete</div>
          <div style={{fontFamily: mono, fontSize: 30, fontWeight: 600, marginTop: 6}}>
            <span style={{color: C.blue}}>{v.skill >= 0 ? '+' : ''}{v.skill.toFixed(3)}</span>
            <span style={{fontSize: 20, color: C.dim}}> [{v.ci_low >= 0 ? '+' : ''}{v.ci_low.toFixed(3)} · {v.ci_high >= 0 ? '+' : ''}{v.ci_high.toFixed(3)}], {v.folds} folds</span>
          </div>
        </div>
      </div>
    </Scene>
  );
};
