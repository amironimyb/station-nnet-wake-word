"""Оценка каждой чистой записи и список худших ложных срабатываний."""
import torch, numpy as np, sys
from collections import defaultdict
from train import Net, feats, load, meta, clips, HOLDOUT
cfg, order, comps = load(sys.argv[1])
net = Net(order, comps); net.eval()
res = defaultdict(list)
with torch.no_grad():
    for m in meta:
        w = np.concatenate([np.zeros(8000,np.float32), clips[m['file']]*0.3, np.zeros(8000,np.float32)])
        w = w + np.random.randn(len(w)).astype(np.float32)*1e-4
        p = torch.softmax(net(feats(w)[None])[0], -1)[:,1].max().item()
        res[(m['kind'], m['voice'] == HOLDOUT)].append((p, m['text']))
for k, v in sorted(res.items()):
    ps = np.array([a for a,_ in v])
    print(k, len(v), 'mean', round(ps.mean(),3), '>0.93', round((ps>0.93).mean(),3))
bad = sorted([x for k,v in res.items() if k[0]!='pos' for x in v], reverse=True)[:25]
for p,t in bad: print(f'{p:.3f} {t}')
