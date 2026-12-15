"""Generates the game's sound effects as WAV files (no external assets needed).
Run:  python make_sounds.py      (needs numpy:  pip install numpy)"""
import wave
from pathlib import Path
import numpy as np

SR = 22050
OUT = Path(__file__).with_name('sounds')
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(3)


def save(name, data, vol=0.8):
    data = np.asarray(data, dtype=np.float64)
    data = data / (np.max(np.abs(data)) + 1e-9) * vol
    pcm = (data * 32767).astype('<i2')
    with wave.open(str(OUT / f'{name}.wav'), 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def t(sec):
    return np.linspace(0, sec, int(SR * sec), endpoint=False)


def env(n, a=0.01, r=0.1):
    e = np.ones(n)
    na, nr = max(1, int(SR * a)), max(1, int(SR * r))
    e[:na] = np.linspace(0, 1, na)
    e[-nr:] = np.minimum(e[-nr:], np.linspace(1, 0, nr))
    return e


def tone(f, sec, shape='sine'):
    x = t(sec)
    w = np.sin(2 * np.pi * f * x)
    if shape == 'square':
        w = np.sign(w) * 0.6
    return w * env(len(x), 0.005, min(0.12, sec / 2))


def lowpass(x, k):
    return np.convolve(x, np.ones(k) / k, mode='same')


# --- ambience
x = lowpass(rng.normal(size=SR * 4), 6) * 0.9
save('rain', x * (0.8 + 0.2 * np.sin(2 * np.pi * 0.5 * t(4))), 0.5)
# --- thunder
n = SR * 3
th = lowpass(rng.normal(size=n), 120) * np.exp(-np.linspace(0, 4.5, n))
save('thunder', th * (1 + np.sin(np.linspace(0, 30, n)) * 0.3), 0.9)
# --- feedback sounds
save('pickup', np.concatenate([tone(660, 0.09), tone(880, 0.12)]))
save('deliver', np.concatenate([tone(523, 0.11), tone(659, 0.11), tone(784, 0.11), tone(1047, 0.3)]))
save('jacket', np.concatenate([tone(300, 0.05, 'square'), tone(450, 0.09, 'square')]), 0.5)
save('medkit', np.concatenate([tone(700, 0.07), tone(700, 0.07), tone(990, 0.16)]), 0.6)
save('click', tone(520, 0.05), 0.4)
save('warn', np.concatenate([tone(880, 0.12, 'square'), np.zeros(int(SR * 0.05)), tone(880, 0.12, 'square')]), 0.45)
save('lost', np.concatenate([tone(330, 0.2), tone(262, 0.2), tone(196, 0.5)]), 0.7)
save('win', np.concatenate([tone(523, 0.14), tone(659, 0.14), tone(784, 0.14), tone(659, 0.14), tone(1047, 0.5)]), 0.7)
save('lose', np.concatenate([tone(392, 0.25), tone(311, 0.25), tone(262, 0.25), tone(196, 0.7)]), 0.7)
# --- electric zap
z = rng.normal(size=int(SR * 0.35)) * np.sign(np.sin(2 * np.pi * 60 * t(0.35)))
save('zap', z * np.exp(-np.linspace(0, 5, len(z))), 0.7)
# --- siren (wailing)
x = t(2.6)
freq = 700 + 350 * np.sin(2 * np.pi * x / 1.3)
save('siren', np.sin(2 * np.pi * np.cumsum(freq) / SR) * env(len(x), 0.05, 0.3), 0.55)
# --- footsteps
st = lowpass(rng.normal(size=int(SR * 0.09)), 14) * np.exp(-np.linspace(0, 8, int(SR * 0.09)))
save('step', st, 0.5)
sp = lowpass(rng.normal(size=int(SR * 0.22)), 4) * np.exp(-np.linspace(0, 5, int(SR * 0.22)))
save('splash', sp, 0.55)

# --- background music: calm, tense ambient loop (Am - F - C - G, 8 chords)
def note(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)

BEAT = 60 / 72
CH = [(57, (57, 60, 64)), (53, (53, 57, 60)), (48, (48, 52, 55)), (55, (55, 59, 62))] * 2
tracks = []
for root, chord in CH:
    dur = BEAT * 4
    x = t(dur)
    pad = np.zeros_like(x)
    for m in chord:
        f = note(m)
        pad += np.sin(2 * np.pi * f * x) + 0.4 * np.sin(2 * np.pi * 2 * f * x + 0.5)
    pad *= env(len(x), 0.9, 0.9) * 0.18
    bass = np.sin(2 * np.pi * note(root - 12) * x) * env(len(x), 0.05, 0.6) * 0.5
    arp = np.zeros_like(x)
    for k in range(8):
        f = note(chord[k % 3] + 12)
        st = int(k * dur / 8 * SR)
        seg = t(0.5)
        tone_k = np.sin(2 * np.pi * f * seg) * np.exp(-seg * 7) * 0.22
        end = min(len(arp), st + len(seg))
        arp[st:end] += tone_k[:end - st]
    tracks.append(pad + bass + arp)
m = np.concatenate(tracks)
save('music', m, 0.6)

print('sounds written to', OUT)
