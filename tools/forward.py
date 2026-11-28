"""Прямой проход модели на numpy: вероятность слова по кадрам для wav-файлов.

    python3 forward.py model.nnet a.wav b.wav
"""
import sys
import numpy as np
import torch
import torchaudio
from nnet3 import load


def fbank(wav16k):
    w = torch.tensor(wav16k, dtype=torch.float32)[None] * 32768
    return torchaudio.compliance.kaldi.fbank(
        w, num_mel_bins=40, frame_length=25, frame_shift=10, dither=0.0,
        sample_frequency=16000, energy_floor=0.0).numpy()


def run(comps, order, feats, reverse=False):
    x = feats.astype(np.float64)  # [T, D]
    for n in order:
        c = comps[n]
        t = c['type']
        if t == '<FixedBiasComponent>':
            x = x + c['<Bias>']
        elif t == '<FixedScaleComponent>':
            x = x * c['<Scales>']
        elif t == '<Q16FixedAffineComponent>':
            W = c['<LinearParams>'].astype(np.float64) * c['<S>']
            x = x @ W.T + c['<BiasParams>']
        elif t == '<Q16GroupConvCorouComponent>':
            W = c['<LinearParams>'].astype(np.float64) * c['<S>']  # [C, K]
            if reverse:
                W = W[:, ::-1]
            K = W.shape[1]
            right = c['<ContextParam>']
            left = K - 1 - right
            T = x.shape[0]
            pad = np.concatenate([np.repeat(x[:1], left, 0), x, np.repeat(x[-1:], right, 0)])
            y = np.zeros_like(x)
            for k in range(K):
                y += pad[k:k + T] * W[:, k]
            x = y + c['<BiasParams>']
        elif t == '<RectifiedLinearComponent>':
            x = np.maximum(x, 0)
        elif t == '<SoftmaxComponent>':
            x = x - x.max(1, keepdims=True)
            x = np.exp(x)
            x = x / x.sum(1, keepdims=True)
    return x


def load_wav(p):
    import soundfile as sf
    w, sr = sf.read(p, dtype='float32', always_2d=True)
    w = torch.tensor(w.mean(1))
    if sr != 16000:
        w = torchaudio.functional.resample(w, sr, 16000)
    return w.numpy()


if __name__ == '__main__':
    model = sys.argv[1]
    cfg, order, comps = load(model)
    for p in sys.argv[2:]:
        f = fbank(load_wav(p))
        for rev in (False, True):
            post = run(comps, order, f, rev)[:, 1]
            top = np.argsort(post)[-3:][::-1]
            print(f'{p.split("/")[-1]:28s} rev={rev!s:5s} featmean={f.mean():.2f} max={post.max():.3f} at={list(top)} frames={len(post)}')
