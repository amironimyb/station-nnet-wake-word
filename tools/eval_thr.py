"""Полнота и ложные срабатывания по порогам на отложенном голосе (с шумом и эхом)."""
import random, sys, torch, numpy as np
from train import Net, make, load
cfg, order, comps = load(sys.argv[1])
net = Net(order, comps); net.eval()
random.seed(7); np.random.seed(7)
P, N = [], []
with torch.no_grad():
    for i in range(400):
        pos = i % 2 == 0
        x, y, m = make('te', pos, aug=True)
        p = torch.softmax(net(x[None])[0], -1)[:, 1].numpy()
        if pos:
            e = int(torch.nonzero(y)[0]); P.append(p[max(e-20,0):e+30].max()); N.append(p[:max(e-40,0)].max() if e>40 else 0)
        else: N.append(p.max())
P, N = np.array(P), np.array(N)
for t in [0.3,0.5,0.7,0.8,0.9,0.93]:
    print(f'thr {t}: recall {np.mean(P>t):.2f}  fa/utt {np.mean(N>t):.3f}')
