import {AbsoluteFill, interpolate, spring, useCurrentFrame, useVideoConfig} from 'remotion';
import {Grid} from '../Layout';
import {C, mono} from '../theme';

export const Hook = () => {
  const frame = useCurrentFrame();
  const {fps, durationInFrames} = useVideoConfig();
  const fade = interpolate(frame, [0, 8, durationInFrames - 8, durationInFrames], [0, 1, 1, 0], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  const a = spring({frame: frame - 2, fps, config: {damping: 200}});
  const b = spring({frame: frame - 22, fps, config: {damping: 200}});
  const c = spring({frame: frame - 48, fps, config: {damping: 12}});
  return (
    <AbsoluteFill style={{opacity: fade, justifyContent: 'center', alignItems: 'center'}}>
      <Grid />
      <div style={{fontSize: 40, color: C.dim, opacity: a}}>Most training platforms rely on a model from 1975:</div>
      <div style={{fontFamily: mono, fontSize: 64, marginTop: 30, opacity: b, transform: `translateY(${(1 - b) * 20}px)`}}>
        performance = <span style={{color: C.blue}}>fitness</span> − <span style={{color: C.red}}>fatigue</span>
      </div>
      <div style={{fontSize: 92, fontWeight: 800, letterSpacing: -2, marginTop: 56, opacity: c, transform: `scale(${0.85 + 0.15 * c})`}}>
        Does it actually <span style={{color: C.gold}}>predict</span>?
      </div>
    </AbsoluteFill>
  );
};
