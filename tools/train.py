"""Дообучение заводской модели activation/yandex на своё слово.

Архитектура и CMVN заводской модели сохраняются, веса дообучаются в float и
квантуются обратно в int16 (Q16). Признаки: 0.5 * Kaldi fbank (40 полос, 25/10 мс)
по int16-шкале - так совпадают ответы с движком колонки. Аугментации: скорость,
эхо, АЧХ, шум, VTLP, маскирование частот.

    python3 train.py 5000     # шаги; пишет work/model_best.nnet и work/model_last.nnet
"""
import os, json, random, sys, copy
import numpy as np
import soundfile as sf
import torch, torch.nn as nn, torch.nn.functional as F
import torchaudio
from nnet3 import load, save

HERE = os.environ.get('WORK', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work'))
DATA = os.path.join(HERE, 'data')
# заводская модель activation/yandex, снятая со своей колонки (deploy/pull_base.sh)
BASE = os.path.join(HERE, 'base', 'acoustic_model.nnet')
HOLDOUT = 'ruslan'  # голос, который не участвует в обучении: на нём меряется качество
SR = 16000
torch.manual_seed(0); random.seed(0); np.random.seed(0)


class Net(nn.Module):
    def __init__(self, order, comps):
        super().__init__()
        self.order, self.layers = [], nn.ModuleDict()
        self.params = nn.ParameterDict()
        self.meta = {}
        for n in order:
            c = comps[n]; t = c['type']
            self.order.append(n); self.meta[n] = c
            if t in ('<Q16FixedAffineComponent>', '<Q16GroupConvCorouComponent>'):
                W = torch.tensor(c['<LinearParams>'].astype(np.float32) * c['<S>'])
                self.params[n + '_W'] = nn.Parameter(W)
                self.params[n + '_b'] = nn.Parameter(torch.tensor(c['<BiasParams>']))
            elif t == '<FixedScaleComponent>':
                self.params[n + '_s'] = nn.Parameter(torch.tensor(c['<Scales>']), requires_grad=not n.startswith('cmvn'))
            elif t == '<FixedBiasComponent>':
                self.params[n + '_s'] = nn.Parameter(torch.tensor(c['<Bias>']), requires_grad=not n.startswith('cmvn'))

    def forward(self, x):  # x [B, T, 40]
        for n in self.order:
            t = self.meta[n]['type']
            if t == '<FixedBiasComponent>':
                x = x + self.params[n + '_s']
            elif t == '<FixedScaleComponent>':
                x = x * self.params[n + '_s']
            elif t == '<Q16FixedAffineComponent>':
                x = x @ self.params[n + '_W'].T + self.params[n + '_b']
            elif t == '<Q16GroupConvCorouComponent>':
                W = self.params[n + '_W']; C, K = W.shape
                right = self.meta[n]['<ContextParam>']; left = K - 1 - right
                T = x.shape[1]
                h = torch.cat([x[:, :1].expand(-1, left, -1), x, x[:, -1:].expand(-1, right, -1)], 1)
                y = h[:, 0:T] * W[:, 0]
                for k in range(1, K):
                    y = y + h[:, k:k + T] * W[:, k]
                x = y + self.params[n + '_b']
            elif t == '<RectifiedLinearComponent>':
                x = F.relu(x)
            elif t == '<SoftmaxComponent>':
                pass  # logits
        return x

    def export(self, path, config, order, comps):
        comps = copy.deepcopy(comps)
        for n in order:
            c = comps[n]; t = c['type']
            if t in ('<Q16FixedAffineComponent>', '<Q16GroupConvCorouComponent>'):
                W = self.params[n + '_W'].detach().numpy().astype(np.float64)
                S = float(np.abs(W).max() / 32767.0)
                c['<S>'] = np.float32(S).item()
                c['<LinearParams>'] = np.clip(np.round(W / np.float32(S)), -32767, 32767).astype(np.int16)
                c['<BiasParams>'] = self.params[n + '_b'].detach().numpy().astype(np.float32)
            elif t == '<FixedScaleComponent>':
                c['<Scales>'] = self.params[n + '_s'].detach().numpy().astype(np.float32)
            elif t == '<FixedBiasComponent>':
                c['<Bias>'] = self.params[n + '_s'].detach().numpy().astype(np.float32)
        save(path, config, order, comps)


def feats(w):
    x = torch.as_tensor(w, dtype=torch.float32)[None] * 32768
    return 0.5 * torchaudio.compliance.kaldi.fbank(x, num_mel_bins=40, frame_length=25, frame_shift=10,
                                                     dither=0.0, sample_frequency=SR, energy_floor=0.0)


meta = json.load(open(os.path.join(DATA, 'meta.json')))
clips = {m['file']: sf.read(os.path.join(DATA, m['file']), dtype='float32')[0] for m in meta}
def pick(kinds, train):
    return [m['file'] for m in meta if m['kind'] in kinds and ((m['voice'] != HOLDOUT) == train)]
TR = {'pos': pick(['pos'], True), 'neg': pick(['neg', 'conf', 'hard'], True), 'hard': pick(['hard'], True)}
TE = {'pos': pick(['pos'], False), 'neg': pick(['neg', 'conf', 'hard'], False), 'hard': pick(['hard'], False)}
SENTS_TR = pick(['neg'], True)


def noise(n):
    k = random.random()
    w = np.random.randn(n).astype(np.float32)
    if k < 0.3:
        w = np.cumsum(w); w -= np.convolve(w, np.ones(400) / 400, 'same')  # brown-ish
    elif k < 0.55:
        f = np.fft.rfft(w); f /= np.sqrt(np.arange(len(f)) + 1); w = np.fft.irfft(f, n)  # pink
    elif k < 0.75:
        t = np.arange(n) / SR; w = 0.3 * w + np.sin(2 * np.pi * random.choice([50, 100, 120, 60]) * t) * 3
    elif k < 1.0:
        w = np.zeros(n, np.float32)
        for _ in range(random.randint(2, 4)):
            c = clips[random.choice(SENTS_TR)]
            o = random.randint(-len(c) // 2, n)
            a, b = max(o, 0), min(o + len(c), n)
            if b > a: w[a:b] += c[a - o:b - o]
    return (w / (np.std(w) + 1e-9)).astype(np.float32)


def reverb(w):
    rt = random.uniform(0.1, 0.6)
    L = int(rt * SR)
    ir = np.random.randn(L) * np.exp(-6.9 * np.arange(L) / L)
    ir[0] = 1.0 / random.uniform(0.3, 1.0)
    y = np.convolve(w, ir)[:len(w)]
    return (y / (np.abs(y).max() + 1e-9) * np.abs(w).max()).astype(np.float32)


def speed(w, f):
    n = int(len(w) / f)
    return np.interp(np.arange(n) * f, np.arange(len(w)), w).astype(np.float32)


def eq(w):
    t = torch.tensor(w)
    if random.random() < 0.5:
        t = torchaudio.functional.highpass_biquad(t, SR, random.uniform(80, 400))
    if random.random() < 0.5:
        t = torchaudio.functional.lowpass_biquad(t, SR, random.uniform(2500, 7000))
    return t.numpy()


def warp(x, a):  # VTLP по оси mel: «другой» речевой тракт
    src = torch.clamp(torch.arange(40, dtype=torch.float32) * a, 0, 39)
    lo = src.floor().long(); hi = torch.clamp(lo + 1, max=39); f = src - lo
    return x[:, lo] * (1 - f) + x[:, hi] * f


def make(split, positive, aug=True):
    S = TR if split == 'tr' else TE
    sil = lambda a, b: np.zeros(int(random.uniform(a, b) * SR), np.float32)
    parts, end = [sil(0.3, 1.2)], None
    if random.random() < 0.5:
        parts += [clips[random.choice(S['neg'])], sil(0.05, 0.5)]
    if positive:
        p = clips[random.choice(S['pos'])]
        if aug: p = speed(p, random.uniform(0.82, 1.2))
        parts.append(p)
        end = sum(len(x) for x in parts)
        parts.append(sil(0.0, 0.5))
        if random.random() < 0.6:
            parts.append(clips[random.choice(S['neg'])])
    else:
        for _ in range(random.randint(1, 3)):
            c = clips[random.choice(S['hard'] if random.random() < 0.45 else S['neg'])]
            if aug: c = speed(c, random.uniform(0.82, 1.2))
            parts += [c, sil(0.0, 0.4)]
    parts.append(sil(0.3, 0.8))
    w = np.concatenate(parts)
    if aug:
        if random.random() < 0.5: w = reverb(w)
        w = eq(w)
        w = w / (np.abs(w).max() + 1e-9) * 10 ** (random.uniform(-26, -1) / 20)
        if random.random() < 0.85:
            snr = random.uniform(3, 30)
            ps = np.sqrt(np.mean(w[np.abs(w) > 1e-4] ** 2) + 1e-12)
            w = w + noise(len(w)) * ps / 10 ** (snr / 20)
        else:
            w = w + np.random.randn(len(w)).astype(np.float32) * 1e-4
    x = feats(w)
    if aug:
        x = warp(x, random.uniform(0.85, 1.15))
        if random.random() < 0.5:
            f0 = random.randint(0, 35); x[:, f0:f0 + random.randint(1, 5)] = x.mean()
    T = x.shape[0]
    y = torch.zeros(T, dtype=torch.long)
    m = torch.ones(T)
    if end is not None:
        e = end // 160
        y[max(e - 3, 0):min(e + 12, T)] = 1
        m[max(e - 40, 0):max(e - 3, 0)] = 0
        m[min(e + 12, T):min(e + 25, T)] = 0
    return x, y, m


def batch(split, n, pos_frac=0.4, aug=True):
    items = [make(split, random.random() < pos_frac, aug) for _ in range(n)]
    T = max(i[0].shape[0] for i in items)
    X = torch.zeros(n, T, 40); Y = torch.zeros(n, T, dtype=torch.long); M = torch.zeros(n, T)
    for k, (x, y, m) in enumerate(items):
        t = x.shape[0]
        X[k, :t] = x; X[k, t:] = x[-1]
        Y[k, :t] = y; M[k, :t] = m
    return X, Y, M


def evaluate(net, n=300, thr=0.93):
    net.eval(); random.seed(123)
    hits = fas = 0
    with torch.no_grad():
        for i in range(n):
            pos = i % 2 == 0
            x, y, m = make('te', pos, aug=True)
            p = torch.softmax(net(x[None])[0], -1)[:, 1]
            if pos:
                e = int(torch.nonzero(y)[0])
                hits += bool((p[max(e - 20, 0):e + 30] > thr).any())
                fas += bool((p[:max(e - 40, 0)] > thr).any())
            else:
                fas += bool((p > thr).any())
    net.train(); random.seed()
    return hits / (n // 2), fas / n


if __name__ == '__main__':
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    config, order, comps = load(BASE)
    net = Net(order, comps)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
    print('before: recall %.2f fa %.3f' % evaluate(net, 100), flush=True)
    best = None
    for s in range(1, steps + 1):
        X, Y, M = batch('tr', 24)
        logits = net(X)
        l = F.cross_entropy(logits.reshape(-1, 2), Y.reshape(-1), reduction='none',
                            weight=torch.tensor([1.0, 3.0]))
        loss = (l * M.reshape(-1)).sum() / M.sum()
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step(); sched.step()
        if s % 250 == 0:
            r, fa = evaluate(net, 200)
            print(f'step {s} loss {loss.item():.4f} holdout recall {r:.2f} false-alarm/utt {fa:.3f}', flush=True)
            if best is None or r - 3 * fa > best:
                best = r - 3 * fa
                torch.save(net.state_dict(), os.path.join(HERE, 'model_best.pt'))
                net.export(os.path.join(HERE, 'model_best.nnet'), config, order, comps)
                print('  saved best', flush=True)
    net.export(os.path.join(HERE, 'model_last.nnet'), config, order, comps)
    print('exported')
