"""Grow binary neurons for observed digit confusions, preserving the four encoders."""
import argparse
from itertools import combinations
from pathlib import Path
from random import Random
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from growth import file_hash
from lab import ROOT, digest, reviewed, save_json
from relation_grow import load_pair, predict as encode
from stable import paired


RUNS = ("robust-scratch", "second-layer-two", "robust-digit", "robust-covered")
PAIRS = tuple(combinations(range(10), 2))
MAX_STEPS, SHORTLIST = 12, 4
RANDOM_SEEDS = (183, 184, 185)


def sources(from_run=None):
    if from_run is not None:
        import json
        meta = json.loads((from_run/"selection.json").read_text(encoding="utf-8"))
        path = from_run/"baseline.pt"
        review = from_run/"review.json"
        data = reviewed(review)
        if digest(data)!=meta["data"] or file_hash(path)!=meta["files"]["baseline.pt"]:
            raise ValueError("Saved baseline or review changed")
        return data,review,load_model(path)["banks"],{"baseline.pt":file_hash(path)}
    paths = [ROOT / "runs" / name / "network-5-2.pt" for name in RUNS]
    review = paths[0].parent / "review.json"
    data = reviewed(review)
    banks, hashes = [], {}
    for name, path in zip(RUNS, paths):
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["review"] != digest(data):
            raise ValueError(f"{name} used a different review")
        banks.append(load_pair(path))
        hashes[name] = file_hash(path)
    return data, review, banks, hashes


def ink_grid(x, *, grayscale=False):
    """Pool only observed ink bounds. Neither size metadata nor labels enter here."""
    if x.ndim < 3 or x.shape[-2:] != (25,25):
        raise ValueError("Expected batches of 25 by 25 images")
    if grayscale:
        if not ((x >= 0) & (x <= 1)).all():
            raise ValueError("Ink coverage must be finite and between 0 and 1")
    elif not ((x == 0) | (x == 1)).all():
        raise ValueError("Expected binary pixels")
    flat = x.reshape(-1,25,25).cpu().float()
    out = torch.zeros(len(flat),49,dtype=torch.double)
    for i, image in enumerate(flat):
        y, col = image.nonzero(as_tuple=True)
        if y.numel():
            crop = image[y.min():y.max()+1,col.min():col.max()+1]
            out[i] = F.adaptive_avg_pool2d(crop[None], (7,7)).flatten()
    return out.reshape(*x.shape[:-2],49).numpy()


def inputs(images, banks, *, grayscale=False):
    base = np.concatenate([z for bank in banks for z in encode(images.cpu(),*bank)],axis=-1)
    return base.astype(np.float64), ink_grid(images, grayscale=grayscale)


def output_layer(x, labels):
    """Same zero-start regularized logistic readout as the 28-bit experiment."""
    matrix = torch.as_tensor(x.reshape(-1,x.shape[-1]), dtype=torch.double)
    y = torch.tensor(np.tile(labels,len(x)), dtype=torch.long)
    w = torch.zeros(x.shape[-1],10,dtype=torch.double,requires_grad=True)
    b = torch.zeros(10,dtype=torch.double,requires_grad=True)
    opt = torch.optim.LBFGS([w,b],max_iter=150,line_search_fn="strong_wolfe")
    def loss():
        opt.zero_grad()
        value = F.cross_entropy(matrix @ w+b,y) + .0005*w.square().sum()
        value.backward()
        return value
    opt.step(loss)
    return w.detach(), b.detach()


def logits(x, head):
    w,b = head
    return x @ w.numpy()+b.numpy()


def feature(grid, neuron):
    return grid @ neuron["weight"].numpy()+neuron["bias"]


def combine(base, grid, neurons):
    if not neurons:
        return base
    return np.concatenate([base, np.stack([feature(grid,n)>=0 for n in neurons],axis=-1)],axis=-1)


def load_model(path):
    model = torch.load(path,weights_only=True,map_location="cpu")
    if (model["runs"] != RUNS or len(model["banks"]) != len(RUNS)
            or model["head"][0].shape != (28+len(model["neurons"]),10)):
        raise ValueError("Incompatible checkpoint")
    return model


def predict(images, model, reject=False):
    base,grid = inputs(images,model["banks"])
    z = logits(combine(base,grid,model["neurons"]),model["head"])
    pred = z.argmax(-1)
    if reject:
        pred = np.where(margin(z) >= model["cutoff"],pred,-1)
    return pred


def margin(scores):
    top = np.partition(scores,-2,axis=-1)
    return top[...,-1]-top[...,-2]


def collisions(x, y):
    """For each view, mark every digit that also produced exactly these bits."""
    codes = np.packbits(x.astype(bool),axis=-1)
    _,ids = np.unique(codes.reshape(-1,codes.shape[-1]),axis=0,return_inverse=True)
    ids = ids.reshape(x.shape[:2])
    seen = np.zeros((ids.max()+1,10),bool)
    seen[ids, y] = True
    return seen[ids]


def troubles(x, y, pred):
    seen = collisions(x,y)
    rows = []
    for a,b in PAIRS:
        wrong = ((y==a)&(pred==b)) | ((y==b)&(pred==a))
        tied = wrong & (((y==a)&seen[...,b]) | ((y==b)&seen[...,a]))
        count = int(wrong.any(0).sum())
        shared = int(tied.any(0).sum())
        rows.append(dict(pair=(a,b),sources=count,shared=shared,views=int(wrong.sum()),
                         priority=count+shared))
    return sorted(rows,key=lambda r:(-r["priority"],-r["sources"],-r["views"],r["pair"]))


def specialist(grid, y, pred, pair, focus=True):
    """One linear threshold neuron, 49 weights and one bias. The lower digit is ON."""
    a,b = pair
    mask = (y==a)|(y==b)
    side = y[mask]==a
    if not (side.any() and (~side).any()):
        raise ValueError("Both digits must be represented")
    sign = torch.tensor(np.where(side,1.,-1.),dtype=torch.double)
    failed = np.where(side,pred[:,mask]==b,pred[:,mask]==a).any(0)
    mass = np.ones(len(side))
    if focus:
        mass[failed] = 2.
    for group in (side,~side):
        mass[group] /= 2*mass[group].sum()
    z = torch.tensor(grid[:,mask],dtype=torch.double)
    weights = torch.tensor(mass)
    w = torch.zeros(49,dtype=torch.double,requires_grad=True)
    bias = torch.zeros((),dtype=torch.double,requires_grad=True)
    opt = torch.optim.LBFGS([w,bias],max_iter=80,line_search_fn="strong_wolfe")
    def loss():
        opt.zero_grad()
        errors = F.softplus(-sign*(z @ w + bias))
        # A smooth maximum over a drawing's views, followed by a class-balanced mean.
        value = (weights * torch.logsumexp(5*errors,dim=0)).sum()/5 + .001*w.square().sum()
        value.backward()
        return value
    opt.step(loss)
    return dict(pair=pair, weight=w.detach(), bias=float(bias.detach()))


def score(pred, y):
    right = pred==y
    return int(right.all(0).sum()), int(right.sum())


def assess(features, labels):
    head = output_layer(features[0],labels[0])
    predictions = [logits(x,head).argmax(-1) for x in features]
    scores = tuple(score(p,y) for p,y in zip(predictions,labels))
    return head,predictions,scores


def admissible(before, after):
    return all(a>b for a,b in zip(after,before))


def grow(folder, base, grids, labels, baseline, seed=None):
    """A proposal can use only training mistakes. Selection uses validation too."""
    rng = Random(seed)
    name = "mistakes" if seed is None else f"random-{seed}"
    units,history = [],[]
    current = base
    head,pred,scores = baseline
    for step in range(1, MAX_STEPS+1):
        pairs = troubles(current[0],labels[0],pred[0])
        if not pairs[0]["sources"]:
            break
        if seed is None:
            offered = [r for r in pairs if r["sources"]][:SHORTLIST]
        else:
            offered = rng.sample(sorted(pairs,key=lambda r:r["pair"]),SHORTLIST)
        trials,best = [],None
        for row in offered:
            u = specialist(grids[0],labels[0],pred[0],row["pair"],focus=seed is None)
            features = [combine(x,g,[u]) for x,g in zip(current,grids)]
            candidate = assess(features,labels)
            new = candidate[2]
            valid = admissible(scores,new)
            trials.append(dict(row,scores=new,eligible=valid))
            rank = new[1],new[0]
            if valid and (best is None or rank>best[0]):
                best = rank,u,candidate,features
        record = dict(step=step,before=scores,trials=trials,chosen=None)
        history.append(record)
        if best is None:
            print(name,"stopped at",len(units),"neurons",scores,flush=True)
            break
        _,u,(head,pred,scores),current = best
        units.append(u)
        record.update(chosen=u["pair"],after=scores)
        print(name,step,u["pair"],scores,flush=True)
        if seed is None:
            torch.save(dict(neurons=units,head=head),folder/f"step-{step:02}.pt")
    # Protect the existing 28 outputs. Try dropping each new bit and refitting the head.
    removals = []
    kept = list(range(len(units)))
    for i in reversed(range(len(units))):
        trial = [units[j] for j in kept if j!=i]
        features = [combine(x,g,trial) for x,g in zip(base,grids)]
        fit = assess(features,labels)
        remove = all(a>=b for a,b in zip(fit[2],scores))
        removals.append(dict(step=i+1,before=scores,without=fit[2],removed=remove))
        if remove:
            kept.remove(i)
            head,pred,scores = fit
    return (dict(neurons=[units[i] for i in kept],head=head),
            dict(history=history,pruning=removals,kept=[i+1 for i in kept],scores=scores))


def fit(folder,from_run=None):
    if folder.exists():
        raise FileExistsError("Choose a fresh run directory")
    start = monotonic()
    torch.set_num_threads(3)
    data,review,banks,hashes = sources(from_run)
    folder.mkdir(parents=True)
    (folder/"review.json").write_bytes(review.read_bytes())
    base,grids,labels = [],[],[]
    for split in ("train","validation"):
        x,y = paired(data,split)
        z,grid = inputs(x,banks)
        base.append(z)
        grids.append(grid)
        labels.append(y.numpy())
    baseline = assess(base,labels)
    print("28-bit baseline, train/validation",baseline[2],flush=True)
    meta = dict(data=digest(data),banks=hashes,torch=str(torch.__version__),
                baseline=baseline[2],max_steps=MAX_STEPS,shortlist=SHORTLIST,branches={})
    def checkpoint(name,state):
        z = logits(combine(base[1],grids[1],state["neurons"]),state["head"])
        cutoff = float(np.quantile(margin(z),.01,method="lower"))
        with (folder/f"{name}.pt").open("xb") as f:
            torch.save(dict(state,banks=banks,runs=RUNS,cutoff=cutoff),f)
    checkpoint("baseline",dict(neurons=[],head=baseline[0]))
    for seed in (None,*RANDOM_SEEDS):
        name = "mistakes" if seed is None else f"random-{seed}"
        state,info = grow(folder,base,grids,labels,baseline,seed)
        checkpoint(name,state)
        meta["branches"][name] = info
    # Compare against directly giving the decoder the same pooled pixels.
    for name,features in (("ink",grids),("direct",[np.concatenate([x,g],-1) for x,g in zip(base,grids)])):
        head,_,scores = assess(features,labels)
        meta[name] = scores
        torch.save(head,folder/f"{name}.pt")
    for name,h in hashes.items():
        path = from_run/name if from_run is not None else ROOT/"runs"/name/"network-5-2.pt"
        if file_hash(path)!=h:
            raise ValueError("A source checkpoint changed")
    meta.update(seconds=round(monotonic()-start,2),
                files={p.name:file_hash(p) for p in folder.glob("*.pt")})
    save_json(folder/"selection.json",meta)
    print("Frozen",meta["seconds"],"seconds",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--from-run",type=Path,help="Use the frozen banks embedded in a previous baseline")
    args = parser.parse_args()
    fit(args.folder,args.from_run)
