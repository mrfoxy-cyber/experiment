"""Add one spatial relationship beside a frozen first rule and five frozen filters."""
import argparse
from pathlib import Path

import numpy as np
import torch

from combo import assignments, mi_counts
from growth import conditional_scores, file_hash, pack, signature, validate_slots
from lab import ROOT, digest, reviewed, save_json
from relation import (LIMIT, WIDTH, PAIRS, RADIUS, _choose, cofire, displacement_maps,
                      expand, feature_maps, fire, load_relation, read)
from stable import paired


def strata(prior,both):
    """Distinguish the two R1 states and the co-presence of R2's inputs."""
    return 2*np.asarray(prior,dtype=np.int64)+both.astype(np.int64)


def best_for_pair(maps,labels,a,b,prior,max_radius=RADIUS):
    """Score all offsets and tolerances on training sources only.

    R2 cannot fire if a parent is absent. Sum the two nontrivial contributions
    to I(group;R2 | R1,co-presence), each weighted by its share of all sources.
    """
    y = np.asarray(labels)
    prior = np.asarray(prior,bool)
    if (maps.ndim!=5 or maps.shape[1]!=len(y) or y.shape!=prior.shape
            or set(y.tolist())!=set(range(10))):
        raise ValueError("Need one centered R1 state per source and every digit")
    masks = assignments()[:511].numpy().astype(np.float64)
    both = cofire(maps[0],a,b)
    cells = []
    for value in (False,True):
        ids = np.flatnonzero(both & (prior==value))
        if not len(ids):
            continue
        by_digit = np.eye(10)[y[ids]].T.copy()
        p = masks @ by_digit.sum(1,keepdims=True)
        cells.append((ids,by_digit,p,len(ids)-p))
    total_positive = masks @ np.bincount(y,minlength=10)[:,None]
    parent_positive = masks @ np.bincount(y[both],minlength=10)[:,None]
    grid = displacement_maps(maps,a,b)
    winners = [None]*len(masks)
    for r in range(max_radius+1):
        if r:
            grid = expand(grid)
        center = grid[0].reshape(len(y),-1)
        stable = (grid.all(0)|~grid.any(0)).mean(0).ravel()
        info = np.zeros((len(masks),center.shape[1]))
        hits = np.zeros_like(info)
        for ids,by_digit,p,n in cells:
            counts = by_digit @ center[ids].astype(np.float64)
            true = masks @ counts
            false = counts.sum(0)[None,:]-true
            local = mi_counts(true,false,np.maximum(p,1),np.maximum(n,1))
            info += np.where((p>0)&(n>0),local,0.)*(len(ids)/len(y))
            hits += true
        # As in R1, orient by firing rate in the co-present population.
        fired = center.sum(0,dtype=np.float64)[None,:]
        matches = len(y)-total_positive-fired+2*hits
        left,right = hits*both.sum(),fired*parent_positive
        reverse = (left<right)|((left==right)&(matches<len(y)/2))
        matches = np.where(reverse,len(y)-matches,matches)
        value = info*stable[None,:]
        for j,k in enumerate(_choose(value,matches)):
            merit = (round(float(value[j,k]),12),int(matches[j,k]),-r)
            if winners[j] is not None and winners[j][0]>=merit:
                continue
            dy,dx = divmod(int(k),WIDTH)
            on = np.flatnonzero(masks[j].astype(bool)!=reverse[j,k]).tolist()
            row = dict(a=a,b=b,dx=dx-LIMIT,dy=dy-LIMIT,r=r,on=on,
                       train_gain=float(info[j,k]),train_stable=float(stable[k]),
                       train=float(value[j,k]),train_matches=int(matches[j,k]))
            winners[j] = merit,row
    return [s[1] for s in winners]


def partition(on):
    return signature(sum(1<<d for d in on))


def rank_rules(train,ty,validation,vy,first):
    prior = fire(train[0],first)
    vprior = fire(validation[0],first)
    winners = [None]*511
    for a,b in PAIRS:
        rows = best_for_pair(train,ty,a,b,prior)
        for j,s in enumerate(rows):
            merit = (round(s["train"],12),s["train_matches"],-s["r"])
            if winners[j] is None or merit>winners[j][0]:
                winners[j] = merit,s
        print(f"N{a} and N{b}  best training score {max(s['train'] for s in rows):.5f}",flush=True)
    ranking = [s[1] for s in winners]
    for a,b in PAIRS:
        subset = [s for s in ranking if s["a"]==a and s["b"]==b]
        if not subset:
            continue
        grid = displacement_maps(validation,a,b)
        conditions = strata(vprior,cofire(validation[0],a,b))
        for radius in range(RADIUS+1):
            if radius:
                grid = expand(grid)
            for s in subset:
                if s["r"]!=radius:
                    continue
                z = grid[...,s["dy"]+LIMIT,s["dx"]+LIMIT]
                target = np.isin(vy,s["on"])
                gain = float(conditional_scores(target,z[0],conditions))
                stable = float((z==z[0]).all(0).mean())
                s.update(validation_gain=gain,validation_stable=stable,
                         validation=gain*stable,validation_matches=int((z[0]==target).sum()),
                         eligible=partition(s["on"])!=partition(first["on"]),
                         reward=min(s["train"],gain*stable))
    ranking.sort(key=lambda s:(not s["eligible"],-round(s["reward"],12),-round(s["train"],12),
                               -s["train_matches"],s["r"],s["a"],s["b"],s["on"]))
    return ranking


def measures(maps,labels,rule,prior):
    z = fire(maps,rule)
    t = np.isin(labels,rule["on"])
    both = cofire(maps[0],rule["a"],rule["b"])
    frozen = pack(maps[0].any((-1,-2)))
    gain = float(conditional_scores(t,z[0],strata(prior,both)))
    stable = float((z==z[0]).all(0).mean())
    return dict(total=len(t),gain=gain,stable=stable,score=gain*stable,
                matches=int((z[0]==t).sum()),on=int(z[0].sum()),both=int(both.sum()),
                prior_gain=float(conditional_scores(t,z[0],frozen*2+prior)),
                after_first=float(conditional_scores(t,z[0],prior)),
                stable_on=int(z.all(0).sum()),stable_off=int((~z).all(0).sum()),
                agree=int((z==t).all(0).sum()))


def load_pair(path):
    model = torch.load(path,weights_only=True,map_location="cpu")
    slots,rules = model["slots"],model["rules"]
    validate_slots(slots)
    if (model["widths"]!=[5,2] or len(slots)!=5 or len(rules)!=2
            or model["weights"]!=[1.,1.] or model["bias"]!=-1.5
            or len({partition(s["on"]) for s in rules})!=2):
        raise ValueError("Expected five frozen inputs and two distinct spatial switches")
    return slots,rules


def predict(images,slots,rules):
    maps = feature_maps(images,slots)
    return maps.any((-1,-2)),np.stack([fire(maps,r) for r in rules],axis=-1)


def frozen(source):
    path = source/"network-5-1.pt"
    fingerprint = file_hash(path)
    selection = read(source/"selection.json")
    slots,first = load_relation(path)
    model = torch.load(path,weights_only=True,map_location="cpu")
    base = source.parent/"stable-seven"
    data = reviewed(base/"review.json")
    if (selection["model_sha256"]!=fingerprint or first!=selection["rule"]
            or file_hash(base/"network-5.pt")!=model["source_sha256"]
            or model["review"]!=digest(data) or model["weights"]!=[1.,1.] or model["bias"]!=-1.5):
        raise ValueError("Changed first-layer checkpoint, first rule or review")
    return slots,first,data,fingerprint


def fit(source,out):
    if out.exists():
        raise FileExistsError("Use a new folder for the 5 + 2 model")
    slots,first,data,fingerprint = frozen(source)
    dev = {}
    for key in ("train","validation"):
        x,y = paired(data,key)
        dev[key] = feature_maps(x,slots),y.numpy()
    ranking = rank_rules(*dev["train"],*dev["validation"],first)
    best = ranking[0]
    if not best["eligible"] or best["reward"]<=0:
        raise ValueError("No useful new relationship")
    rule = {key:best[key] for key in ("a","b","dx","dy","r","on")}
    rule["off"] = [d for d in range(10) if d not in rule["on"]]
    scores = {}
    for key,(maps,y) in dev.items():
        m = measures(maps,y,rule,fire(maps[0],first))
        if abs(m["score"]-best[key])>1e-10 or m["matches"]!=best[key+"_matches"]:
            raise ValueError("Independent replay did not reproduce the search")
        scores[key] = m
    if fingerprint!=file_hash(source/"network-5-1.pt"):
        raise ValueError("First model changed during fitting")
    out.mkdir(parents=True)
    path = out/"network-5-2.pt"
    with path.open("xb") as f:
        torch.save(dict(slots=slots,rules=[first,rule],widths=[5,2],weights=[1.,1.],bias=-1.5,
                        source_sha256=fingerprint,review=digest(data)),f)
    save_json(out/"ranking.json",ranking)
    save_json(out/"selection.json",dict(rule=rule,first=first,scores=scores,reward=best["reward"],
              source_sha256=fingerprint,model_sha256=file_hash(path),
              layouts=len(PAIRS)*WIDTH*WIDTH*(RADIUS+1),partitions=len(ranking),
              eligible=sum(s["eligible"] for s in ranking)))
    print("New relationship",rule,scores)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--source",type=Path,default=ROOT/"runs"/"second-layer-one")
    parser.add_argument("--stage",choices=("fit","evaluate","report","all"),default="all")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage in ("fit","all"):
        fit(args.source,args.out)
    if args.stage in ("evaluate","all"):
        from two_eval import evaluate
        evaluate(args.source,args.out)
    if args.stage in ("report","all"):
        from spatial_two_report import render
        page = render(read(args.out/"analysis.json"))
        with (args.out/"Report.html").open("x",encoding="utf-8") as f:
            f.write(page)
