import {loadFont as loadInter} from '@remotion/google-fonts/Inter';
import {loadFont as loadMono} from '@remotion/google-fonts/JetBrainsMono';

export const sans = loadInter('normal', {weights: ['400', '500', '600', '800'], subsets: ['latin']})
  .fontFamily;
export const mono = loadMono('normal', {weights: ['400', '600'], subsets: ['latin']}).fontFamily;

// Palette sombre de docs/figures/make_figures.py : la video et la figure du
// README parlent la meme langue (bleu = la charge aide, rouge = elle nuit).
export const C = {
  bg: '#141413',
  card: '#1c1c1a',
  line: '#33332f',
  text: '#f0efec',
  dim: '#a5a49a',
  faint: '#6f6e66',
  blue: '#3987e5',
  neutral: '#5e5d59',
  red: '#e66767',
  gold: '#e8b04a',
};

// Duree de chaque scene, en images a 25 FPS (45 s au total).
export const T = {
  title: 100,
  hook: 100,
  signal: 175,
  twin: 125,
  firstAnswer: 150,
  cohort: 200,
  plan: 150,
  outro: 125,
};

export const STEPS = ['Signal', 'Twin', 'Evaluate', 'Plan'];
