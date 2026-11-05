"""
Musique de fond de la video (originale, synthetisee ici : aucune question de
licence) vers video/public/music.wav. 45 s a 100 BPM : nappe sur Am-F-C-G,
basse, arpege pince avec echo, batterie discrete qui entre avec le pipeline et
sort pour la conclusion. Les reperes suivent les coupes de video/src/theme.ts.

    python video/make_music.py
"""
import argparse
import wave
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "public" / "music.wav"
SR = 44_100
DURATION = 45.0
BPM = 100
BEAT = 60 / BPM

# Reperes en secondes (theme.ts, 25 FPS) : la batterie entre avec le pipeline,
# l'arpege avec le jumeau, une montee annonce la cohorte, la batterie sort pour
# la conclusion. --cuts les remplace.
MAP, PIPELINE, RESULTS, OUTRO = 8.0, 15.0, 26.0, 40.0

# Am, F, C, G (MIDI notes), one chord per two bars
CHORDS = [[57, 60, 64], [53, 57, 60], [48, 52, 55], [55, 59, 62]]

t_all = np.arange(int(SR * DURATION)) / SR


def hz(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def lowpass(x: np.ndarray, cutoff: float) -> np.ndarray:
    """One-pole low-pass, applied twice (12 dB/oct)."""
    a = np.exp(-2 * np.pi * cutoff / SR)
    for _ in range(2):
        y = np.empty_like(x)
        acc = 0.0
        for i, v in enumerate(x):  # fine for 2M samples once
            acc = (1 - a) * v + a * acc
            y[i] = acc
        x = y
    return x


def add(track: np.ndarray, start: float, sound: np.ndarray) -> None:
    i = int(start * SR)
    if i >= len(track):
        return
    n = min(len(sound), len(track) - i)
    track[i:i + n] += sound[:n]


def chord_at(time: float) -> list[int]:
    return CHORDS[int(time / (8 * BEAT)) % len(CHORDS)]


def pad() -> np.ndarray:
    out = np.zeros_like(t_all)
    bar2 = 8 * BEAT
    for k in range(int(DURATION / bar2) + 1):
        start = k * bar2
        n = int((bar2 + 1.0) * SR)
        t = np.arange(n) / SR
        env = np.minimum(1, t / 1.2) * np.minimum(1, np.maximum(0, (bar2 + 1.0 - t) / 1.0))
        tone = np.zeros(n)
        for note in chord_at(start + 0.01):
            for detune in (-0.08, 0.0, 0.07):
                f = hz(note + detune)
                tone += np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t) + 0.12 * np.sin(6 * np.pi * f * t)
        add(out, start, 0.035 * env * tone)
    return lowpass(out, 1800)


def bass() -> np.ndarray:
    out = np.zeros_like(t_all)
    step = BEAT / 2
    for k in range(int((DURATION - MAP) / step)):
        start = MAP + k * step
        if start >= OUTRO + 2 * BEAT:
            break
        n = int(step * SR)
        t = np.arange(n) / SR
        f = hz(chord_at(start)[0] - 12)
        env = np.exp(-t * 6) * (0.6 if k % 2 else 1.0)
        add(out, start, 0.22 * env * (np.sin(2 * np.pi * f * t) + 0.25 * np.sin(4 * np.pi * f * t)))
    return lowpass(out, 600)


def arpeggio() -> np.ndarray:
    out = np.zeros_like(t_all)
    step = BEAT / 2
    pattern = [0, 1, 2, 1, 2, 0, 1, 2]
    for k in range(int((DURATION - PIPELINE) / step)):
        start = PIPELINE + k * step
        if start >= OUTRO:
            break
        notes = chord_at(start)
        f = hz(notes[pattern[k % len(pattern)]] + 12)
        n = int(0.5 * SR)
        t = np.arange(n) / SR
        tri = 2 * np.abs(2 * ((f * t) % 1) - 1) - 1
        add(out, start, 0.07 * np.exp(-t * 9) * tri)
    echo = np.zeros_like(out)  # dotted-eighth echo, two repeats
    d = int(0.75 * BEAT * SR)
    echo[d:] += 0.45 * out[:-d]
    echo[2 * d:] += 0.2 * out[:-2 * d]
    return lowpass(out + echo, 3500)


def drums() -> np.ndarray:
    out = np.zeros_like(t_all)
    rng = np.random.default_rng(0)
    k = 0
    while (start := MAP + k * BEAT) < OUTRO:
        n = int(0.35 * SR)
        t = np.arange(n) / SR
        sweep = 45 + 75 * np.exp(-t * 28)  # kick: pitch drop 120 -> 45 Hz
        add(out, start, 0.5 * np.exp(-t * 9) * np.sin(2 * np.pi * np.cumsum(sweep) / SR))
        if start >= PIPELINE:  # off-beat hats from the pipeline scene on
            m = int(0.05 * SR)
            hat = rng.standard_normal(m) * np.exp(-np.arange(m) / SR * 90)
            add(out, start + BEAT / 2, 0.05 * np.diff(hat, prepend=0))
        k += 1
    return out


def swell(end: float, length: float) -> np.ndarray:
    """Filtered-noise riser into a scene cut."""
    out = np.zeros_like(t_all)
    n = int(length * SR)
    t = np.arange(n) / SR
    noise = np.random.default_rng(1).standard_normal(n)
    add(out, end - length, 0.05 * (t / length) ** 2 * noise)
    return lowpass(out, 2500)


def main() -> None:
    global MAP, PIPELINE, RESULTS, OUTRO, OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuts", help="drums,hats,results,outro start times in seconds")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.cuts:
        MAP, PIPELINE, RESULTS, OUTRO = (float(v) for v in args.cuts.split(","))
    OUT = args.out
    mix = pad() + bass() + arpeggio() + drums() + swell(MAP, 2.0) + swell(RESULTS, 1.5)
    fade = np.minimum(1, t_all / 1.5) * np.minimum(1, (DURATION - t_all) / 3.0)
    mix = np.tanh(1.6 * mix * fade) / np.tanh(1.6)  # gentle saturation, no clipping
    mix = 0.85 * mix / np.max(np.abs(mix))
    stereo = np.stack([mix, np.roll(mix, int(0.012 * SR))], axis=1)  # slight width
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(OUT), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes((stereo * 32767).astype("<i2").tobytes())
    print(f"{OUT}: {DURATION:.0f} s, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
