"""Grow a DAG of two-input soft truth tables on raw MNIST pixels."""
import argparse
from itertools import combinations
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

import benchmark as b

PIXELS = 784
DRAW = 2048
SHORTLIST = 32
TRAIN_BATCH = 6144
GATE_STEPS = 12
PATIENCE = 8
KIND = "two_input_truth_tables"


def configure(device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    b.configure(device)
    if device=="cuda":
        torch.cuda.set_per_process_memory_fraction(.78)


def data(images,labels,device):
    x = torch.as_tensor(images,device=device).flatten(1).float()/255
    y = torch.as_tensor(labels,device=device,dtype=torch.long)
    if x.shape!=(len(y),PIXELS):
        raise ValueError("Expected 28 x 28 images")
    return x,y


def basis(a,d):
    return torch.stack(((1-a)*(1-d),(1-a)*d,a*(1-d),a*d),-1)


def interpolate(a,d,w):
    # Four trainable values in 00, 01, 10, 11 order.
    low = torch.lerp(w[...,0],w[...,1],d)
    high = torch.lerp(w[...,2],w[...,3],d)
    return torch.lerp(low,high,a)


def wiring(edges,pairs,device,require_parent=False):
    """Topological levels only batch independent computations, never mix inputs."""
    depths,levels = [],{}
    if len(edges)!=len(pairs):
        raise ValueError("Each neuron needs a vote pair")
    for k,((a,d),(c,j)) in enumerate(zip(edges,pairs)):
        if (not 0<=a<d<PIXELS+k or not 0<=c<j<10):
            raise ValueError("Expected distinct existing inputs and two digit outputs")
        if require_parent and k and d<PIXELS:
            raise ValueError("Each gate after the first needs an earlier gate as input")
        level = 1+max(0 if idx<PIXELS else depths[idx-PIXELS] for idx in (a,d))
        depths.append(level)
        levels.setdefault(level,[]).append(k)
    order = [k for level in levels.values() for k in level]
    new_id = {PIXELS+k:PIXELS+i for i,k in enumerate(order)}
    def tensor(values):
        return torch.tensor(values,dtype=torch.long,device=device)
    groups = []
    for level in levels.values():
        sources = [[new_id.get(i,i) for i in edges[k]] for k in level]
        groups.append((tensor(level),tensor(sources).flatten()))
    pair = tensor([pairs[k] for k in order])
    routes = (F.one_hot(pair[:,0],10)-F.one_hot(pair[:,1],10)).float()
    return groups,routes,tensor(np.argsort(order).tolist())


def forward(x,tables,graph):
    groups,routes,restore = graph
    store = x
    gates = []
    for idx,inputs in groups:
        signals = store.index_select(1,inputs)
        w = tables.index_select(0,idx)
        g = interpolate(signals[:,::2],signals[:,1::2],w)
        gates.append(g)
        store = torch.cat((store,g),1)
    # No learned readout. A gate adds 2g-1 to one score and subtracts it
    # from the other. The 10 fixed accumulators have no direct pixel inputs.
    z = (2*store[:,PIXELS:]-1)@routes
    return z,store,gates


@torch.no_grad()
def bank(x,tables,graph):
    if graph is None:
        return x.new_zeros(len(x),10),x
    z,store,_ = forward(x,tables,graph)
    return z,torch.cat((x,store[:,PIXELS:].index_select(1,graph[2])),1)


def conflict(positive_and_negative,net_gradient,n,count):
    """Mean cancelled gradient magnitude per image and gate.

    For a cell with positive pressure P and negative magnitude N, the
    conflicting part is min(P,N) = (P+N-|P-N|)/2. The four interpolation
    coefficients are nonnegative and sum to one, so total absolute pressure
    can be computed without materializing per-example parameter gradients.
    """
    return ((positive_and_negative-net_gradient)/(2*n*count)).clamp_min(0)


def evaluate(x,y,tables,graph):
    """Differentiate validation loss to measure conflict only. Never fit on it."""
    w = tables.detach().requires_grad_()
    z,_,gates = forward(x,w,graph)
    grads = torch.autograd.grad(F.cross_entropy(z,y,reduction="sum"),[w,*gates])
    absolute = torch.stack([g.abs().sum() for g in grads[1:]]).sum()
    pressure = conflict(absolute,grads[0].abs().sum(),len(x),len(tables))
    return int((z.detach().argmax(1)==y).sum()),float(pressure)


def choose(hits,pressures,baseline):
    """Accuracy is a strict eligibility test. Conflict is the ranking key."""
    eligible = [i for i,v in enumerate(hits) if v>baseline]
    return min(eligible,key=lambda i:(pressures[i],-hits[i],i),default=None)


def selected(history):
    idx = choose([r["hits"] for r in history],[r["conflict"] for r in history],history[0]["hits"])
    return 0 if idx is None else idx


def connect_parents(ids,total,rng):
    """Keep existing links, replacing one source in each pixel-only draw."""
    if total>PIXELS:
        parent = torch.randint(PIXELS,total,(len(ids),),generator=rng,device=ids.device)
        ids[:,0] = torch.where((ids<PIXELS).all(1),parent,ids[:,0])


@torch.no_grad()
def propose(inputs,z,y,all_pairs,rng,used,parent_rng=None):
    """Shortlist input combinations using the training loss gradients."""
    n,p = inputs.shape
    prob = z.softmax(1)
    residual = F.one_hot(y,10)-prob
    stats = torch.cat((residual,prob),1)
    main = inputs.T@stats
    # Mix informative inputs, earlier gates, and exploratory pixel pairs.
    signal = main[:,:10].abs().amax(1)/(inputs.var(0)+.02).sqrt()
    top = signal.topk(min(256,p)).indices
    def rand(high,shape):
        return torch.randint(high,shape,device=z.device,generator=rng)
    ids = top[rand(len(top),(DRAW,2))]
    ids[:DRAW//4] = rand(p,(DRAW//4,2))
    if p>PIXELS:
        ids[DRAW//4:DRAW//2,0] = PIXELS+rand(p-PIXELS,(DRAW//4,))
        if parent_rng is not None:
            connect_parents(ids,p,parent_rng)
    a,d = ids.sort(1).values.T
    ab = (inputs.index_select(1,a)*inputs.index_select(1,d)).T@stats
    cells = torch.stack((stats.sum(0)-main[a]-main[d]+ab,main[d]-ab,main[a]-ab,ab),1)
    grad,mass = cells.split(10,-1)
    c,j = all_pairs.T
    g = grad[:,:,c]-grad[:,:,j]
    h = (mass[:,:,c]+mass[:,:,j]).clamp_min(0)+2.
    vote = (g/h).clamp(-1,1)
    gain = (g*vote-.5*h*vote.square()).sum(1)
    gain[a==d] = -torch.inf
    # Include the strongest proposal for many different digit pairs.
    value,winner = gain.max(0)
    order = value.argsort(descending=True,stable=True)
    info = torch.stack((a[winner],d[winner],c,j),1)[order].tolist()
    keep = []
    for i,key in enumerate(info):
        if key[0]!=key[1] and tuple(key) not in used:
            keep.append(i)
        if len(keep)==SHORTLIST:
            break
    if not keep:
        return None
    which = order[keep]
    chosen = winner[which]
    sources = torch.stack((a[chosen],d[chosen]),1)
    pairs = all_pairs[which]
    return sources,pairs,.5+.4*vote[chosen,:,which]


def votes(inputs,src,weights):
    a,d = inputs[:,src[:,0]],inputs[:,src[:,1]]
    return 2*interpolate(a,d,weights)-1


def fit_candidates(inputs,z,y,src,pair,initial):
    """Fit alternative new gates in parallel, holding the existing graph fixed."""
    f = basis(inputs[:,src[:,0]],inputs[:,src[:,1]]).transpose(0,1).contiguous()
    c,j = pair.T
    p = z.softmax(1)
    pc,pj = p[:,c],p[:,j]
    sign = (y[:,None]==c).float()-(y[:,None]==j).float()
    tables = initial.detach().requires_grad_()
    opt = torch.optim.Adam([tables],lr=.075)
    for _ in range(GATE_STEPS):
        opt.zero_grad(set_to_none=True)
        t = 2*torch.bmm(f,tables[:,:,None]).squeeze(2).T-1
        # Exact CE change for each candidate evaluated separately.
        loss = torch.log1p(pc*t.expm1()+pj*(-t).expm1())-t*sign
        loss.mean(0).sum().backward()
        opt.step()
        with torch.no_grad():
            tables.clamp_(0,1)
    return tables.detach()


@torch.no_grad()
def assess(inputs,z,y,src,pair,tables):
    """Score each independent extension for accuracy and local conflict."""
    a,d = pair.T
    route = (F.one_hot(a,10)-F.one_hot(d,10)).float()
    vote = votes(inputs,src,tables)
    trial = z[:,None,:]+vote[:,:,None]*route
    hits = (trial.argmax(2)==y[:,None]).sum(0)
    dz = trial.softmax(2)-F.one_hot(y,10)[:,None,:]
    dg = 2*(dz*route).sum(2)
    f = basis(inputs[:,src[:,0]],inputs[:,src[:,1]])
    gradient = (dg[:,:,None]*f).sum(0)
    pressure = conflict(dg.abs().sum(0),gradient.abs().sum(1),len(y),1)
    return hits.tolist(),pressure.tolist()


def refine(x,y,table,graph):
    """One immediate joint backpropagation step on training images."""
    weights = table.detach().requires_grad_()
    z,_,_ = forward(x,weights,graph)
    grad, = torch.autograd.grad(F.cross_entropy(z,y),weights)
    rate = .45/(1+len(weights)/64)**.5
    return (weights.detach()-rate*grad).clamp(0,1)


def plan(require_parent=False):
    return dict(code=b.digest(Path(__file__)),archive=b.CHECKSUM,split_seed=b.SPLIT_SEED,
                require_parent=require_parent,
                seeds=list(b.SEEDS),patience=PATIENCE,draw=DRAW,shortlist=SHORTLIST,
                batch=TRAIN_BATCH,steps=GATE_STEPS,selection="strict improvement then least conflict",
                outputs="fixed opposing digit votes",hidden="two distinct sources and four soft values per gate")


def snapshot(seed,edges,pairs,weights):
    return dict(kind=KIND,seed=seed,edges=list(edges),pairs=list(pairs),tables=weights.detach().cpu().clone())


def restore(path,device="cpu",require_parent=False):
    model = torch.load(path,weights_only=True,map_location="cpu")
    tables = model["tables"].to(device)
    if (model["kind"]!=KIND or tables.shape!=(len(model["edges"]),4)
            or not ((tables>=0)&(tables<=1)).all()):
        raise ValueError("Invalid gate checkpoint")
    return tables,wiring(model["edges"],model["pairs"],device,require_parent),model


def search(out,seed,tr,va,require_parent=False):
    x,y = tr
    vx,vy = va
    device = x.device
    rng = torch.Generator(device=device).manual_seed(seed)
    # Keep the training batches and initial gate paired across both experiments.
    parent_rng = torch.Generator(device=device).manual_seed(seed+10000) if require_parent else None
    digit_pairs = torch.tensor(list(combinations(range(10),2)),device=device)
    edges,pairs,history,attempts = [],[],[],[]
    used = set()
    graph = tables = None
    valid_z,valid_inputs = bank(vx,None,None)
    stalled = 0
    winner = None
    chosen = 0
    started = perf_counter()
    files = {}
    def save(name,model):
        path = out/f"{seed}-{name}.pt"
        with path.open("xb") as file:
            torch.save(model,file)
        files[name] = dict(file=path.name,sha256=b.digest(path))

    while stalled<PATIENCE:
        if device.type=="cuda" and len(attempts)%32==0:
            torch.cuda.empty_cache()
        idx = torch.randperm(len(x),generator=rng,device=device)[:TRAIN_BATCH]
        tx,ty = x[idx],y[idx]
        z,inputs = bank(tx,tables,graph)
        proposal = propose(inputs,z,ty,digit_pairs,rng,used,parent_rng)
        baseline = history[-1]["hits"] if history else -1
        if proposal is None:
            attempts.append(dict(before=len(edges),baseline=baseline,hits=[],pressure=[],pick=None))
            stalled += 1
            continue
        src,dest,initial = proposal
        candidates = fit_candidates(inputs,z,ty,src,dest,initial)
        hits,pressures = assess(valid_inputs,valid_z,vy,src,dest,candidates)
        # Start with one learned gate. Subsequent gates require strict gains.
        pick = choose(hits,pressures,baseline)
        log = dict(before=len(edges),baseline=baseline,hits=hits,pressure=pressures,pick=pick)
        attempts.append(log)
        if pick is None:
            stalled += 1
            continue
        edge,pair = src[pick].tolist(),dest[pick].tolist()
        candidate = candidates[pick:pick+1]
        if tables is not None:
            candidate = torch.cat((tables,candidate))
        structure = wiring(edges+[edge],pairs+[pair],device,require_parent)
        # Compare the direct extension with its joint update. Both are ranked
        # on full-network conflict subject to beating the incumbent accuracy.
        joint = refine(tx,ty,candidate,structure)
        variants = [candidate,joint]
        scores = [evaluate(vx,vy,t,structure) for t in variants]
        option = choose([s[0] for s in scores],[s[1] for s in scores],baseline)
        log["variants"] = scores
        log["option"] = option
        if option is None:
            stalled += 1
            continue
        tables = variants[option]
        graph = structure
        valid_z,valid_inputs = bank(vx,tables,graph)
        edges.append(edge)
        pairs.append(pair)
        used.add(tuple(edge+pair))
        correct,pressure = scores[option]
        count = len(edges)
        row = dict(gates=count,hits=correct,conflict=pressure,edge=edge,pair=pair,depth=len(graph[0]),
                   joint=bool(option),attempt=len(attempts),higher_accuracy=max(hits)>hits[pick])
        history.append(row)
        if count==1 or selected(history)==count-1:
            chosen = count
            winner = snapshot(seed,edges,pairs,tables)
        if count&(count-1)==0 or count%100==0:
            save(f"width-{count}",snapshot(seed,edges,pairs,tables))
        if count<=5 or count%25==0:
            print(f"{seed} {perf_counter()-started:6.1f}s  {count:4} gates  depth {len(graph[0]):2}  "
                  f"validation {correct/100:.2f}%  conflict {pressure:.6f}  pick {chosen}",flush=True)
        stalled = 0
    if not history:
        raise RuntimeError("No first gate learned")
    save("selected",winner)
    save("last",snapshot(seed,edges,pairs,tables))
    print(seed,"stopped",len(history),"selected",chosen,"validation",history[chosen-1]["hits"],
          "seconds",round(perf_counter()-started,1),flush=True)
    return dict(seed=seed,history=history,attempts=attempts,files=files,selected=chosen,
                seconds=round(perf_counter()-started,2))


def train(out,path,device,require_parent=False):
    configure(device)
    if b.digest(path)!=b.CHECKSUM:
        raise ValueError("Dataset changed")
    out.mkdir(parents=True,exist_ok=False)
    config = plan(require_parent)
    b.write(out/"plan.json",config)
    with np.load(path,allow_pickle=False) as archive:
        x,y = archive["x_train"],archive["y_train"]
    tr,va = (data(x[i],y[i],device) for i in b.split())
    runs = []
    for seed in b.SEEDS:
        run = search(out,seed,tr,va,require_parent)
        b.write(out/f"{seed}.json",run)
        runs.append(run)
    b.write(out/"selection.json",dict(plan=config,runs=runs))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--archive",type=Path,default=b.ARCHIVE)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--require-parent",action="store_true",
                        help="After gate 1, use at least one earlier gate in every pair of inputs")
    args = parser.parse_args()
    train(args.out,args.archive,args.device,args.require_parent)
