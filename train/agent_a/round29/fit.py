"""Fixed budgets, matched seeds and hashed per-job replay."""
from time import perf_counter

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve

from train.agent_a.round27.cost import peak_mib
from train.agent_a.round27.baseline import sha, read, write

BATCH = 32
PRE, ENC, JOINT = 6, 10, 12


def train(model, ids, forward, target, epochs, lr, seed, aux=None):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=.0001)
    rng = np.random.default_rng(seed)
    loss_curve = []
    for _ in range(epochs):
        total = torch.zeros((), device=target.device)
        for b in np.array_split(rng.permutation(ids), np.arange(BATCH,len(ids),BATCH)):
            j = torch.as_tensor(b, device=target.device)
            opt.zero_grad(set_to_none=True)
            p, coarse = forward(j)
            e = p-target[j]
            loss = e.square().mean()
            if aux is not None:
                op, c = aux
                loss = loss+.25*(op.up(coarse-c[j]).square().mean()+op.fine(e).square().mean())
            loss.backward()
            opt.step()
            total += loss.detach()*len(b)
        loss_curve.append(total.item()/len(ids))
    if not np.isfinite(loss_curve).all():
        raise RuntimeError('Nonfinite objective')
    return dict(epochs=epochs, updates=epochs*((len(ids)+BATCH-1)//BATCH), rows=len(ids),
                loss_curve=loss_curve, trainable=sum(p.numel() for p in params))


def learned(path, module, runner, provenance, audit):
    index = path.with_suffix('.json')
    device = next(module.parameters()).device
    cuda = device.type == 'cuda'
    if not index.exists():
        if audit:
            raise FileNotFoundError(index)
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        row = runner()
        if cuda:
            torch.cuda.synchronize()
        row.update(seconds=perf_counter()-start, rss_high_water_mib=peak_mib(),
                   vram_alloc_mib=torch.cuda.max_memory_allocated()/2**20 if cuda else 0.,
                   parameters=sum(p.numel() for p in module.parameters()), provenance=provenance)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp')
        torch.save(module.state_dict(), tmp)
        tmp.replace(path)
        write(index, dict(**row, sha256=sha(path)))
    row = read(index)
    assert row['sha256'] == sha(path) and row['provenance'] == provenance, path
    module.load_state_dict(torch.load(path, weights_only=True, map_location=device))
    module.eval()
    return row


@torch.no_grad()
def predict(forward, ids, device):
    return np.concatenate([forward(torch.as_tensor(j, device=device)).cpu().numpy() for j in
                           np.array_split(ids, np.arange(BATCH,len(ids),BATCH))])


def statistical(features, target, tr, va):
    """Kernel ridge in the dual; shared design for all output pixels/channels."""
    t = perf_counter()
    a, q = features[tr], features[va]
    mu, sd = a.mean(0), a.std(0).clip(.05)
    a = (a-mu)/sd/np.sqrt(a.shape[1]); q = (q-mu)/sd/np.sqrt(a.shape[1])
    g, cross = a@a.T, a@q.T
    av, qv = (a*a).sum(1), (q*q).sum(1)
    y = target.reshape(len(target),-1)
    center = y.mean(0)
    out = {}; costs = {}
    for name in ('ridge','krr'):
        tick = perf_counter()
        if name == 'krr':
            gram = np.exp(-.5*(av[:,None]+av[None,:]-2*g).clip(0))
            z = np.exp(-.5*(av[:,None]+qv[None,:]-2*cross).clip(0))
        else:
            gram, z = g.copy(), cross
        gram.flat[::len(gram)+1] += 1.
        w = cho_solve(cho_factor(gram),z)
        out[name] = (center+w.T.astype('float32')@(y-center)).reshape(len(va),*target.shape[1:])
        costs[name] = dict(seconds=perf_counter()-tick, rss_high_water_mib=peak_mib(),
                           vram_alloc_mib=0., coefficients=(target[0].size*(len(tr) if name=='krr' else a.shape[1])+target[0].size))
    return out, dict(shared_seconds=perf_counter()-t-sum(v['seconds'] for v in costs.values()), methods=costs)
