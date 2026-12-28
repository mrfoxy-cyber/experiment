"""Fit one sparse, shared second-layer neuron to a frozen five-filter bank."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from combo import assignments, mi_counts, N
from growth import (apply_slots, conditional_scores, file_hash, load_network,
                    pack, validate_slots)
from lab import ROOT, digest, reviewed, save_json
from stable import paired

LIMIT = N-1
WIDTH = 2*LIMIT+1
RADIUS = 6
PAIRS = list(combinations(range(1,6),2))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@torch.no_grad()
def feature_maps(images, slots):
    """Expose the same local tests, before discarding their spatial coordinates."""
    if len(slots)!=5 or images.shape[-2:]!=(25,25):
        raise ValueError("Expected five filters and 25 by 25 images")
    w = torch.stack([s["weights"] for s in slots])[:,None].double()
    bias = torch.tensor([s["bias"] for s in slots],dtype=torch.float64)
    grids = [F.conv2d(x[:,None].double(),w,bias)>=0
             for x in images.reshape(-1,25,25).split(128)]
    return torch.cat(grids).reshape(*images.shape[:-2],5,N,N).numpy()


def cofire(maps,a,b):
    return maps[...,a-1,:,:].any((-2,-1)) & maps[...,b-1,:,:].any((-2,-1))


def displacement_maps(maps,a,b):
    """For every drawing, mark all relative offsets B minus A that occur."""
    if not (1<=a<=5 and 1<=b<=5 and a!=b):
        raise ValueError("Use two distinct, 1-based pattern indices")
    z = maps.reshape(-1,5,N,N)
    result = np.zeros((len(z),WIDTH,WIDTH),bool)
    for i in np.flatnonzero(cofire(z,a,b)):
        ay,ax = np.nonzero(z[i,a-1])
        by,bx = np.nonzero(z[i,b-1])
        result[i,by[:,None]-ay+LIMIT,bx[:,None]-ax+LIMIT] = True
    return result.reshape(*maps.shape[:-3],WIDTH,WIDTH)


def expand(grid):
    """One more pixel of horizontal and vertical tolerance, without wrapping."""
    h = grid.copy()
    h[...,1:] |= grid[...,:-1]
    h[...,:-1] |= grid[...,1:]
    out = h.copy()
    out[...,1:,:] |= h[...,:-1,:]
    out[...,:-1,:] |= h[...,1:,:]
    return out


def fire(maps,rule):
    """One shared threshold neuron, applied at every active A.

    B is max-pooled over the learned relative box. With unit weights and
    bias -1.5 the neuron requires both inputs. Any passing location wins.
    Use a summed-area table for B, independent of the training sweep.
    """
    a,b,dx,dy,r = (rule[k] for k in ("a","b","dx","dy","r"))
    if not (1<=a<=5 and 1<=b<=5 and a!=b and abs(dx)<=LIMIT and abs(dy)<=LIMIT and 0<=r<=LIMIT):
        raise ValueError("Invalid spatial rule")
    z = maps.reshape(-1,5,N,N)
    ids,y,x = np.nonzero(z[:,a-1])
    top,bottom = (y+dy-r).clip(0,N),(y+dy+r+1).clip(0,N)
    left,right = (x+dx-r).clip(0,N),(x+dx+r+1).clip(0,N)
    sums = z[:,b-1].cumsum(1,dtype=np.int32).cumsum(2,dtype=np.int32)
    sums = np.pad(sums,((0,0),(1,0),(1,0)))
    matches = sums[ids,bottom,right]-sums[ids,top,right]-sums[ids,bottom,left]+sums[ids,top,left]
    out = np.zeros(len(z),bool)
    out[ids[matches>0]] = True
    return out.reshape(maps.shape[:-3])


def _choose(value,agreement):
    """Best candidate in each row, then highest centered agreement, then first."""
    rounded = np.round(value,12)
    return np.where(rounded==rounded.max(1,keepdims=True),agreement,-1).argmax(1)


def best_for_pair(maps,labels,a,b,max_radius=RADIUS):
    """Search all 511 partitions for one pair. This stage uses training data only.

    The output is always off outside the co-present cell. The remaining
    cell's contribution to conditional information has weight n_both/n.
    """
    y = np.asarray(labels)
    if maps.ndim!=5 or maps.shape[1]!=len(y) or set(y.tolist())!=set(range(10)):
        raise ValueError("Need paired images for each digit")
    masks = assignments()[:511].numpy().astype(np.float64)
    presence = cofire(maps[0],a,b)
    total = int(presence.sum())
    pos = (masks @ np.bincount(y[presence],minlength=10))[:,None]
    neg = total-pos
    npos = (masks @ np.bincount(y,minlength=10))[:,None]
    grid = displacement_maps(maps,a,b)
    winners = [None]*len(masks)
    row = np.arange(len(masks))
    for radius in range(max_radius+1):
        if radius:
            grid = expand(grid)
        center = grid[0].reshape(len(y),-1)
        stable = (grid.all(0)|~grid.any(0)).mean(0).ravel()
        counts = np.stack([center[y==d].sum(0) for d in range(10)]).astype(np.float64)
        hit = masks @ counts
        yes = counts.sum(0)[None,:]
        false = yes-hit
        raw = mi_counts(hit,false,np.maximum(pos,1.),np.maximum(neg,1.))
        info = np.where((pos>0)&(neg>0),raw*(total/len(y)),0.)
        # Align the positive side with the higher firing rate within co-presence.
        agree = len(y)-npos-yes+2*hit
        reverse = (hit*neg<false*pos)|((hit*neg==false*pos)&(agree<len(y)/2))
        agree = np.where(reverse,len(y)-agree,agree)
        value = info*stable[None,:]
        pick = _choose(value,agree)
        for j,k in zip(row,pick):
            merit = (round(float(value[j,k]),12),int(agree[j,k]),-radius)
            if winners[j] is not None and winners[j][0]>=merit:
                continue
            dy,dx = divmod(int(k),WIDTH)
            on = np.flatnonzero(masks[j].astype(bool)!=reverse[j,k]).tolist()
            candidate = dict(a=a,b=b,dx=dx-LIMIT,dy=dy-LIMIT,r=radius,on=on,
                             train_gain=float(info[j,k]),train_stable=float(stable[k]),
                             train=float(value[j,k]),train_matches=int(agree[j,k]))
            winners[j] = merit,candidate
    return [s[1] for s in winners]


def fit_rules(train,ty,validation,vy,max_radius=RADIUS):
    winners = [None]*511
    for a,b in PAIRS:
        rows = best_for_pair(train,ty,a,b,max_radius)
        for j,s in enumerate(rows):
            merit = (round(s["train"],12),s["train_matches"],-s["r"])
            if winners[j] is None or merit>winners[j][0]:
                winners[j] = merit,s
        print(f"N{a} and N{b}   best training score {max(s['train'] for s in rows):.5f}",flush=True)
    ranking = [s[1] for s in winners]
    # Only the single training winner per partition gets a validation score.
    for a,b in PAIRS:
        subset = [s for s in ranking if s["a"]==a and s["b"]==b]
        if not subset:
            continue
        grid = displacement_maps(validation,a,b)
        prior = cofire(validation[0],a,b)
        for radius in range(max_radius+1):
            if radius:
                grid = expand(grid)
            for s in subset:
                if s["r"]!=radius:
                    continue
                z = grid[...,s["dy"]+LIMIT,s["dx"]+LIMIT]
                target = np.isin(vy,s["on"])
                gain = float(conditional_scores(target,z[0],prior))
                stable = float((z==z[0]).all(0).mean())
                s.update(validation_gain=gain,validation_stable=stable,
                         validation=gain*stable,validation_matches=int((z[0]==target).sum()),
                         reward=min(s["train"],gain*stable))
    ranking.sort(key=lambda s:(-round(s["reward"],12),-round(s["train"],12),
                               -s["train_matches"],s["r"],s["a"],s["b"],s["on"]))
    return ranking


def measures(maps,labels,rule):
    z = fire(maps,rule)
    t = np.isin(labels,rule["on"])
    both = cofire(maps[0],rule["a"],rule["b"])
    frozen = pack(maps[0].any((-1,-2)))
    gain = float(conditional_scores(t,z[0],both))
    stable = float((z==z[0]).all(0).mean())
    return dict(total=len(t),gain=gain,stable=stable,score=gain*stable,
                matches=int((z[0]==t).sum()),on=int(z[0].sum()),both=int(both.sum()),
                prior_gain=float(conditional_scores(t,z[0],frozen)),
                stable_on=int(z.all(0).sum()),stable_off=int((~z).all(0).sum()),
                agree=int((z==t).all(0).sum()))


def load_relation(path):
    state = torch.load(path,weights_only=True,map_location="cpu")
    slots = state["slots"]
    validate_slots(slots)
    if len(slots)!=5 or state["widths"]!=[5,1]:
        raise ValueError("Expected the frozen 5 + 1 architecture")
    return slots,state["rule"]


def predict(images,slots,rule):
    maps = feature_maps(images,slots)
    return maps.any((-1,-2)),fire(maps,rule)


def fit(source,out):
    if out.exists():
        raise FileExistsError("Choose a fresh output folder")
    path = source/"network-5.pt"
    fingerprint = file_hash(path)
    slots = load_network(path)
    data = reviewed(source/"review.json")
    if len(slots)!=5 or torch.load(path,weights_only=True,map_location="cpu")["review"]!=digest(data):
        raise ValueError("The reviewed data and the frozen model differ")
    dev = {}
    for key in ("train","validation"):
        x,y = paired(data,key)
        maps = feature_maps(x,slots)
        np.testing.assert_array_equal(maps[0].any((-1,-2)),apply_slots(x[0],slots)[0])
        dev[key] = maps,y.numpy()
    ranking = fit_rules(*dev["train"],*dev["validation"])
    best = ranking[0]
    rule = {key:best[key] for key in ("a","b","dx","dy","r","on")}
    rule["off"] = [d for d in range(10) if d not in rule["on"]]
    scores = {key:measures(*value,rule) for key,value in dev.items()}
    for key,m in scores.items():
        if abs(m["score"]-best[key])>1e-10 or m["matches"]!=best[key+"_matches"]:
            raise ValueError("Replay of the learned filter disagrees with the search")
    if file_hash(path)!=fingerprint:
        raise ValueError("Frozen weights changed")
    out.mkdir(parents=True)
    model = out/"network-5-1.pt"
    with model.open("xb") as file:
        torch.save(dict(slots=slots,rule=rule,widths=[5,1],source_sha256=fingerprint,
                        review=digest(data),weights=[1.,1.],bias=-1.5),file)
    save_json(out/"ranking.json",ranking)
    save_json(out/"selection.json",dict(rule=rule,scores=scores,reward=best["reward"],
              source_sha256=fingerprint,model_sha256=file_hash(model),
              layouts=len(PAIRS)*WIDTH*WIDTH*(RADIUS+1),partitions=len(ranking)))
    print("Selected",rule,scores)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--source",type=Path,default=ROOT/"runs"/"stable-seven")
    parser.add_argument("--stage",choices=("fit","evaluate","report","all"),default="all")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage in ("fit","all"):
        fit(args.source,args.out)
    if args.stage in ("evaluate","all"):
        from relation_eval import evaluate
        evaluate(args.source,args.out)
    if args.stage in ("report","all"):
        from relation_report import render
        page = render(read(args.out/"analysis.json"))
        with (args.out/"Report.html").open("x",encoding="utf-8") as file:
            file.write(page)
