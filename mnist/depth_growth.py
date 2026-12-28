"""Extend the saved symmetric MNIST stack until mean validation accuracy plateaus."""
import argparse
from pathlib import Path

import torch

import stacked_gates as s
from stacked_gates import b,g,p

BASE = Path("run/patch-symmetric")
STACK = Path("run/stacked-gates")
DELTAS = (0,*p.OFFSETS)


def plan(base,stack):
    if b.read(stack/"plan.json")!=s.plan(base):
        raise ValueError("Incompatible two-layer baseline")
    return dict(code=b.digest(Path(__file__)),stack=b.digest(stack/"selection.json"),
                seeds=list(b.SEEDS),initial_depth=2,require_parent=True,
                stopping="first non-increase in validation hits summed over selected seeds",
                spatial="full same-channel neighborhoods at selected previous centers",
                archive=b.CHECKSUM,split_seed=b.SPLIT_SEED)


def baseline(base,stack):
    one,two = [b.read(root/"selection.json") for root in (base,stack)]
    if two["plan"]!=s.plan(base) or [r["seed"] for r in two["runs"]]!=list(b.SEEDS):
        raise ValueError("Inconsistent baseline")
    models = {}
    for r1,r2 in zip(one["runs"],two["runs"],strict=True):
        fp = stack/r2["second"]["file"]
        if r1["front"]!=r2["first"] or b.digest(fp)!=r2["second"]["sha256"]:
            raise ValueError("Baseline layer changed")
        models[r2["seed"]] = [s.first_model(base,r1),torch.load(fp,weights_only=True,map_location="cpu")]
    return models,one["runs"],two["runs"]


def interior(outputs,depth):
    return [key for key in outputs if depth<=key[0]//28<28-depth and depth<=key[0]%28<28-depth]


def outputs(layers):
    """A key is the physical center pixel followed by one channel per layer."""
    keys = [(i,) for i in range(g.PIXELS)]
    for depth,layer in enumerate(layers,1):
        centers = interior(keys,depth)
        slots = layer["slots"].tolist()
        if (len(slots)!=g.PIXELS or len(set(slots))!=len(slots) or min(slots)<0
                or max(slots)>=len(centers)*p.CHANNELS or any((k<p.K)!=(slot%p.CHANNELS==0)
                    for k,slot in enumerate(slots))):
            raise ValueError("Invalid spatial slot selection")
        keys = [(*centers[slot//p.CHANNELS],slot%p.CHANNELS) for slot in slots]
    return keys


def neighbor(key,j):
    return (key[0]+DELTAS[j],*key[1:])


def fields(centers):
    """Gather the same response type at nine positions, including unshortlisted neighbors."""
    inputs = {}
    rows = []
    for key in centers:
        rows.append([inputs.setdefault(neighbor(key,j),len(inputs)) for j in range(9)])
    return list(inputs),rows


def geometry(rows,device):
    return (torch.tensor(rows,device=device,dtype=torch.long),
            torch.tensor(p.COMBOS,device=device).T.contiguous())


def compile_maps(layers,keys,device):
    """Trace requested outputs backwards, sharing repeated spatial locations."""
    program = []
    for layer in reversed(layers):
        sites = {}
        slots = [sites.setdefault(key[:-1],len(sites))*p.CHANNELS+key[-1] for key in keys]
        keys,rows = fields(sites)
        if not program and not rows:
            raise ValueError("Empty spatial map")
        w,t = layer["context"],layer["tables"]
        if (w.shape!=(10,) or t.shape!=(8,4) or not torch.isfinite(w).all()
                or not t[:,1].equal(t[:,2]) or not ((t>=0)&(t<=1)).all()):
            raise ValueError("Invalid symmetric layer")
        program.append((w.to(device),t.to(device),geometry(rows,device),torch.tensor(slots,device=device)))
    if any(len(key)!=1 or not 0<=key[0]<g.PIXELS for key in keys):
        raise ValueError("Invalid pixel dependency")
    return torch.tensor([key[0] for key in keys],device=device),program[::-1]


@torch.no_grad()
def extract(x,layers,keys):
    pixels,program = compile_maps(layers,keys,x.device)
    batch = min(p.BATCH,max(1,1000000//max(len(op[2][0]) for op in program)))
    dest = x.new_empty(len(x),len(keys))
    for chunk,result in zip(x.split(batch),dest.split(batch),strict=True):
        signals = chunk.index_select(1,pixels)
        for w,t,geo,slots in program:
            signals = p.features(signals,w,t,geo).index_select(1,slots)
        result.copy_(signals)
    return dest


def encode(x,layers):
    return extract(x,layers,outputs(layers))


def predict(images,model,device="cpu"):
    x = torch.as_tensor(images,device=device).flatten(1).float()/255
    logic = model["logic"]
    graph = g.wiring(logic["edges"],logic["pairs"],device,require_parent=True)
    return g.bank(encode(x,model["layers"]),logic["tables"].to(device),graph)[0].argmax(1)


def grow(folder,layers,centers,seed,tr,va):
    x,y = tr
    vx,vy = va
    keys,rows = fields(centers)
    geo = geometry(rows,x.device)
    depth = len(layers)+1
    print("Depth",depth,"seed",seed,len(centers),"valid centers,",len(keys),"inputs",flush=True)
    cache = extract(x,layers,keys)
    blank = extract(x.new_zeros(1,g.PIXELS),layers,keys)
    # Reuse the exact optimizer, ranking and six-epoch schedule of layer two.
    new = s.fit_second(cache,y,blank,geo,seed)
    path = folder/f"{seed}-layer.pt"
    with path.open("xb") as file:
        torch.save(new,file)
    train_features = s.project(cache,new,geo)
    del cache
    layers.append(new)
    valid_features = encode(vx,layers)
    run = g.search(folder,seed,(train_features,y),(valid_features,vy),require_parent=True)
    run.update(layer=dict(file=path.name,sha256=b.digest(path)),depth=depth,centers=len(centers))
    b.write(folder/f"{seed}.json",run)
    return run


def summary(depth,runs):
    if [r["seed"] for r in runs]!=list(b.SEEDS):
        raise ValueError("Unmatched seeds")
    selected = [r["history"][r["selected"]-1] for r in runs]
    return dict(depth=depth,hits=sum(h["hits"] for h in selected),
                gates=[r["selected"] for r in runs],validation=[h["hits"] for h in selected])


def improved(history):
    return history[-1]["hits"]>history[-2]["hits"]


def train(out,base,stack,path,device):
    g.configure(device)
    config = plan(base,stack)
    models,one,two = baseline(base,stack)
    tr,va = p.raw(path,device)
    history = [summary(1,one),summary(2,two)]
    out.mkdir(parents=True,exist_ok=False)
    b.write(out/"plan.json",config)
    while improved(history):
        depth = len(history)+1
        centers = {seed:interior(outputs(layers),depth) for seed,layers in models.items()}
        if min(map(len,centers.values()))<p.K:
            raise RuntimeError("Too few complete neighborhoods for the 392 context slots")
        folder = out/f"depth-{depth}"
        folder.mkdir()
        runs = [grow(folder,models[seed],centers[seed],seed,tr,va) for seed in b.SEEDS]
        b.write(folder/"selection.json",dict(depth=depth,runs=runs))
        history.append(summary(depth,runs))
        print("Completed",history[-1],"improvement",improved(history),flush=True)
    b.write(out/"selection.json",dict(plan=config,history=history,chosen=history[-2]["depth"],
            searches=[b.digest(out/f"depth-{i}/selection.json") for i in range(3,len(history)+1)]))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--base",type=Path,default=BASE)
    parser.add_argument("--stack",type=Path,default=STACK)
    parser.add_argument("--archive",type=Path,default=b.ARCHIVE)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    return parser.parse_args()


if __name__=="__main__":
    args = arguments()
    train(args.out,args.base,args.stack,args.archive,args.device)
