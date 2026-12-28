"""Replay frozen error-driven growth and controls on identical, paired views."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from growth import file_hash
from lab import reviewed, digest, batch, benchmark, load
from mistake_growth import (RANDOM_SEEDS, combine, feature, inputs, load_model, logits,
                            margin, output_layer, predict, score)
from stable import paired
from transfer import _panels, HEIGHTS, DIAGONALS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def bits(x):
    return "".join(str(int(v)) for v in x.reshape(-1).tolist())


def new_fonts(folder,used):
    fresh = read(folder/"fresh.json")
    old = {row["family"].casefold() for rows in load().values() for row in rows}
    families,excluded,triples = set(),[],[]
    for row in fresh["families"]:
        name = row["name"]
        if name.casefold() in old|families:
            raise ValueError(f"Repeated family {name}")
        families.add(name.casefold())
        for s in row["samples"]:
            masks = s.get("masks",[])
            if len(masks)!=3 or len(set(masks))!=3 or used.intersection(masks):
                excluded.append([name,s["digit"],s.get("excluded","duplicate pixels")])
                continue
            if any(len(m)!=625 or set(m)-set("01") or "1" not in m for m in masks):
                raise ValueError("Invalid raster")
            used.update(masks)
            triples.append((name,s["digit"],masks))
    x,_ = batch([(name,d,ms[i]) for i in range(3) for name,d,ms in triples])
    return (x.reshape(3,-1,25,25), np.array([s[1] for s in triples]),
            [s[0] for s in triples],excluded)


def measures(pred,y):
    correct = pred==y
    always = correct.all(0)
    return dict(center=int(correct[0].sum()),all=int(always.sum()),views=int(correct.sum()),
                by_view=correct.sum(1).tolist(),by_digit=np.bincount(y[always],minlength=10).tolist())


def changes(p,q,y):
    a,b = p==y,q==y
    return dict(fixed=int((~a & b).sum()),lost=int((a & ~b).sum()),
                gained=int((~a.all(0)&b.all(0)).sum()),regressed=int((a.all(0)&~b.all(0)).sum()))


def ambiguous(x,y):
    # In-sample upper bound on correctly labelled views using these bits alone.
    _,groups = np.unique(x.reshape(-1,x.shape[-1]),axis=0,return_inverse=True)
    table = np.zeros((groups.max()+1,10),int)
    np.add.at(table,(groups.ravel(),np.tile(y,len(x))),1)
    return dict(mixed_codes=int(((table>0).sum(1)>1).sum()),
                unavoidable=int((table.sum(1)-table.max(1)).sum()))


def standard_names():
    ways = ("right","left","down","up")
    return (["19 px"]+[f"{s} {n}" for n in (1,2) for s in ways]
            +[f"{h} px" for h in (13,16,22,23)]+[f"{h} px {s}" for h in (13,23) for s in ways])


def same_banks(a,b):
    if len(a)!=len(b):
        return False
    for (slots,rules),(other,layouts) in zip(a,b):
        if rules!=layouts or len(slots)!=len(other):
            return False
        for left,right in zip(slots,other):
            if not torch.equal(left["weights"],right["weights"]) or left["bias"]!=right["bias"]:
                return False
    return True


def evaluate(folder):
    torch.set_num_threads(3)
    meta = read(folder/"selection.json")
    for name,value in meta["files"].items():
        if file_hash(folder/name)!=value:
            raise ValueError(f"Changed checkpoint {name}")
    data = reviewed(folder/"review.json")
    if digest(data)!=meta["data"]:
        raise ValueError("Changed inputs")
    old = load_model(folder/"baseline.pt")
    final = load_model(folder/"mistakes.pt")
    banks = old["banks"]
    steps = [old]
    for path in sorted(folder.glob("step-*.pt")):
        state = torch.load(path,weights_only=True,map_location="cpu")
        for u,v in zip(steps[-1]["neurons"],state["neurons"]):
            if not torch.equal(u["weight"],v["weight"]) or u["bias"]!=v["bias"]:
                raise ValueError("Earlier growth changed")
        steps.append(state)
    models = dict(baseline=old,**{f"step{i}":s for i,s in enumerate(steps[1:],1)},final=final)
    width = len(final["neurons"])
    tx,ty = paired(data,"train")
    tr,grid = inputs(tx,banks)
    # Save the equal-width control predictions separately from each run's own stopping point.
    for seed in RANDOM_SEEDS:
        name = f"random-{seed}"
        model = load_model(folder/f"{name}.pt")
        models[name] = model
        if len(model["neurons"])>=width:
            prefix = model["neurons"][:width]
            head = output_layer(combine(tr,grid,prefix),ty.numpy())
            models[f"matched-{seed}"] = dict(neurons=prefix,head=head)
    if not all(same_banks(m["banks"],banks) for m in models.values() if "banks" in m):
        raise ValueError("Encoder changed between branches")
    direct = {n:torch.load(folder/f"{n}.pt",weights_only=True,map_location="cpu")
              for n in ("direct","ink")}
    units = [dict(pair=u["pair"],weight=u["weight"].tolist(),bias=u["bias"]) for u in steps[-1]["neurons"]]
    report = dict(meta=meta,units=units,panels={},cutoffs={k:models[k]["cutoff"] for k in ("baseline","final")},
                  fresh_hash=file_hash(folder/"fresh.json"))
    def panel(key,images,y,viewnames=None,families=None,precomputed=None):
        base,g = precomputed if precomputed is not None else inputs(images,banks)
        if base.shape[:2]!=(len(images),len(y)):
            raise ValueError("Misaligned views")
        scores = {k:logits(combine(base,g,m["neurons"]),m["head"]) for k,m in models.items()}
        scores.update(ink=logits(g,direct["ink"]),direct=logits(np.concatenate([base,g],-1),direct["direct"]))
        preds = {k:z.argmax(-1) for k,z in scores.items()}
        for k,t in report["cutoffs"].items():
            preds[k+"-reject"] = np.where(margin(scores[k])>=t,preds[k],-1)
        stats = {k:measures(p,y) for k,p in preds.items()}
        for k in report["cutoffs"]:
            stats[k+"-reject"]["rejected"] = int((preds[k+"-reject"]<0).sum())
        after = combine(base,g,final["neurons"])
        p = dict(n=len(y),views=len(images),stats=stats,change=changes(preds["baseline"],preds["final"],y),
                 counts=np.bincount(y,minlength=10).tolist(),
                 collisions=[ambiguous(base,y),ambiguous(after,y)])
        if key in ("train","validation"):
            split = int(key=="validation")
            for name in ["baseline",*meta["branches"]]:
                expected = meta["baseline"] if name=="baseline" else meta["branches"][name]["scores"]
                if list(score(preds["final" if name=="mistakes" else name],y)) != expected[split]:
                    raise ValueError(f"{name} did not replay")
        if families is not None:
            if len(viewnames)!=len(images) or len(families)!=len(y):
                raise ValueError("Missing labels")
            p["names"] = viewnames
            p["examples"] = []
            raw = [feature(g,u) for u in steps[-1]["neurons"]]
            for i,(family,d) in enumerate(zip(families,y)):
                item = dict(family=family,digit=int(d),views=[])
                for j,img in enumerate(images[:,i]):
                    item["views"].append(dict(ink=[int(row,2) for row in
                                              [bits(r) for r in img]],code=bits(base[j,i]),
                                              signals=[round(float(t[j,i]),5) for t in raw],
                                              predictions=[int(preds[k][j,i]) for k in ["baseline",
                                                  *[f"step{t}" for t in range(1,len(steps))],"final"]]))
                p["examples"].append(item)
        report["panels"][key] = p
        print(key,"center / all / views",[(k,s["center"],s["all"],s["views"]) for k,s in stats.items()],
              p["change"],p["collisions"],flush=True)
        return preds

    panel("train",tx,ty.numpy(),precomputed=(tr,grid))
    vx,vy = paired(data,"validation")
    panel("validation",vx,vy.numpy())
    x,y,_ = _panels(data)
    x = x.reshape(31,len(y),25,25)
    groups = benchmark(data)
    names = {r["id"]:r["family"] for rows in load().values() for r in rows}
    families = [names[k.split(".")[0]] for k,_,_ in data["test"]]
    p = panel("test",x[:21],y,standard_names(),families)
    if not np.array_equal(predict(x[:21].reshape(-1,25,25),final).reshape(21,-1),p["final"]):
        raise ValueError("Inference does not reproduce the benchmark")
    panel("extra",x[[0,*range(21,31)]],y,["19 px"]+[f"{h} px" for h in HEIGHTS]+
          [f"Move {dx}, {dy}" for dx,dy in DIAGONALS],families)
    fx,fy = batch([s for k in ("font19","font13","font23") for s in groups[k]])
    fy = fy.numpy().reshape(3,-1)
    if not (fy==fy[:1]).all():
        raise ValueError("Unpaired alternate fonts")
    panel("fonts",fx.reshape(3,-1,25,25),fy[0],["19 px","13 px","23 px"],
          [names[k.split(".")[0]] for k,_,_ in groups["font19"]])
    used = {s[2] for rows in data.values() for s in rows}
    for images in (tx,vx,x):
        used.update(bits(img) for img in images.reshape(-1,25,25))
    fresh,digits,families,excluded = new_fonts(folder,used)
    report["excluded"] = excluded
    panel("fresh",fresh,digits,["19 px","13 px","23 px"],families)
    nx,_ = batch(groups["noise"])
    report["noise"] = dict(n=len(nx),**{k:int((predict(nx,models[k],reject=True)<0).sum())
                                      for k in ("baseline","final")})
    print("Noise",report["noise"],"fresh exclusions",excluded)
    with (folder/"analysis.json").open("x",encoding="utf-8") as f:
        json.dump(report,f,allow_nan=False,separators=(",",":"))


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
