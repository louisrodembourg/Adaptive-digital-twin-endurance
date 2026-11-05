import {AbsoluteFill, Audio, Sequence, staticFile} from 'remotion';
import {Cohort} from './scenes/Cohort';
import {FirstAnswer} from './scenes/FirstAnswer';
import {Hook} from './scenes/Hook';
import {Outro} from './scenes/Outro';
import {Plan} from './scenes/Plan';
import {Signal} from './scenes/Signal';
import {Title} from './scenes/Title';
import {Twin} from './scenes/Twin';
import {C, sans, T} from './theme';
import type {Data} from './types';

const SCENES = [
  [Title, T.title],
  [Hook, T.hook],
  [Signal, T.signal],
  [Twin, T.twin],
  [FirstAnswer, T.firstAnswer],
  [Cohort, T.cohort],
  [Plan, T.plan],
  [Outro, T.outro],
] as const;

export const Demo = ({data}: {data: Data | null}) => {
  if (!data) return null;
  let from = 0;
  return (
    <AbsoluteFill style={{background: C.bg, fontFamily: sans, color: C.text}}>
      {/* musique originale, synthetisee par video/make_music.py */}
      <Audio src={staticFile('music.wav')} volume={0.7} />
      {SCENES.map(([Scene, duration], i) => {
        const start = from;
        from += duration;
        return (
          <Sequence key={i} from={start} durationInFrames={duration}>
            <Scene data={data} />
          </Sequence>
        );
      })}
    </AbsoluteFill>
  );
};
