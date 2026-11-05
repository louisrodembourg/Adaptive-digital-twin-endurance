import {Composition, staticFile} from 'remotion';
import {Demo} from './Demo';
import {T} from './theme';
import type {Data} from './types';

export const RemotionRoot = () => (
  <Composition
    id="Demo"
    component={Demo}
    width={1920}
    height={1080}
    fps={25}
    durationInFrames={Object.values(T).reduce((a, b) => a + b, 0)}
    defaultProps={{data: null as Data | null}}
    calculateMetadata={async () => {
      const res = await fetch(staticFile('data.json'));
      if (!res.ok) throw new Error('public/data.json absent : lancer `python video/export_data.py`');
      return {props: {data: (await res.json()) as Data}};
    }}
  />
);
