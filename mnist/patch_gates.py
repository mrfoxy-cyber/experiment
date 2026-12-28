"""Learn local pixel relationships, then grow a sparse two-input MNIST classifier."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import binary_gates as g
from binary_gates import b

NAMES = ("N","NE","E","SE","S","SW","W","NW")
OFFSETS = (-28,-27,1,29,28,27,-1,-29)
COMBOS = tuple(combinations(range(8),2))
CHANNELS = 1+len(COMBOS)
EPOCHS, BATCH = 6, 500
K = g.PIXELS//2


def plan(symmetric=False):
    return dict(g.plan(True),front=b.digest(Path(__file__)),epochs=EPOCHS,front_batch=BATCH,
                directions=list(NAMES),positions=26*26,patch_slots=K,and_slots=K,symmetric=symmetric)


def layout(device):
    p = torch.arange(26*26,device=device)
    centers = (1+p//26)*28+1+p%26
    offsets = torch.tensor((0,*OFFSETS),device=device)
    return centers[:,None]+offsets,torch.tensor(COMBOS,device=device).T.contiguous()


def local(pixels,context,tables):
    """Center first, then its neighbors clockwise from north."""
    whole = torch.sigmoid((pixels*context[:9]).sum(-1)+context[9])
    pairs = g.interpolate(pixels[...,0:1],pixels[...,1:],tables)
    return whole,pairs


def features(x,context,tables,geometry):
    locations,(a,d) = geometry
    patch = x[:,locations]
    whole,pairs = local(patch,context,tables)
    # Multiplication agrees with Boolean AND at the four binary corners.
    conjunction = pairs.index_select(2,a)*pairs.index_select(2,d)
    return torch.cat((whole.unsqueeze(2),conjunction),2).flatten(1)


def shortlist(importance):
    weight = importance.reshape(-1,CHANNELS)
    context = weight[:,0].argsort(descending=True,stable=True)[:K]*CHANNELS
    both = weight[:,1:].flatten().argsort(descending=True,stable=True)[:K]
    return torch.cat((context,both//28*CHANNELS+1+both%28))


def expand(tables):
    """Symmetric tables use one parameter for 01 and 10."""
    if tables.shape[-1]==4:
        return tables
    a,b0,d = tables.unbind(-1)
    return torch.stack((a,b0,b0,d),-1)


def fit_front(x,y,seed,symmetric=False):
    """Fit the nine shared functions on training data only, then discard the temporary head."""
    rng = torch.Generator(device=x.device).manual_seed(seed)
    geometry = layout(x.device)
    context = x.new_tensor([.45]*9+[-1.5],requires_grad=True)
    initial = [.04,.18,.9] if symmetric else [.04,.18,.18,.9]
    tables = x.new_tensor([initial]*8,requires_grad=True)
    head = x.new_zeros((10,26*26*CHANNELS),requires_grad=True)
    bias = x.new_zeros(10,requires_grad=True)
    opt = torch.optim.Adam([dict(params=[context,tables],lr=.01),
                            dict(params=[head,bias],lr=.001,weight_decay=.0005)])
    blank = x.new_zeros(1,g.PIXELS)
    for epoch in range(EPOCHS):
        order = torch.randperm(len(x),generator=rng,device=x.device)
        for ids in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            signal = features(torch.cat((blank,x[ids])),context,expand(tables),geometry)
            logits = F.linear(signal[1:]-signal[:1],head,bias)
            loss = F.cross_entropy(logits,y[ids])
            loss.backward()
            opt.step()
            with torch.no_grad():
                tables.clamp_(0,1)
        print(seed,"patch training epoch",epoch+1,flush=True)
    with torch.no_grad():
        tables = expand(tables)
        # Standard deviation times the magnitude of the class-specific weights.
        sums = torch.zeros_like(head[0])
        sq = sums.clone()
        for block in x.split(BATCH):
            f = features(block,context,tables,geometry)
            sums += f.sum(0)
            sq += f.square().sum(0)
        sd = (sq/len(x)-(sums/len(x)).square()).clamp_min(0).sqrt()
        slots = shortlist(sd*(head-head.mean(0)).norm(dim=0))
        return dict(context=context.detach().cpu(),tables=tables.detach().cpu(),slots=slots.cpu())


def decode(slot):
    loc,channel = divmod(slot,CHANNELS)
    center = (loc//26+1)*28+loc%26+1
    return center,COMBOS[channel-1] if channel else ()


@torch.no_grad()
def encode(x,front):
    """Only evaluate the chosen patch and AND signals. No learned readout here."""
    slots = front["slots"].to(x.device)
    w,t = front["context"].to(x.device),front["tables"].to(x.device)
    if (w.shape!=(10,) or t.shape!=(8,4) or not torch.isfinite(w).all()
            or not ((t>=0)&(t<=1)).all() or slots.shape!=(g.PIXELS,)
            or len(slots.unique())!=g.PIXELS or not ((slots>=0)&(slots<676*CHANNELS)).all()
            or (slots[:K]%CHANNELS!=0).any() or (slots[K:]%CHANNELS==0).any()):
        raise ValueError("Invalid local signal bank")
    positions,combos = layout(x.device)
    indices = positions[slots//CHANNELS]
    a,d = combos[:,slots[K:]%CHANNELS-1]
    loc = torch.arange(K,device=x.device)
    outputs = []
    for batch in x.split(BATCH):
        region = batch[:,indices[:K]]
        whole = torch.sigmoid((region*w[:9]).sum(-1)+w[9])
        c = batch[:,indices[K:,0]]
        def relation(j):
            return g.interpolate(c,batch[:,indices[K:][loc,j+1]],t[j])
        outputs.append(torch.cat((whole,relation(a)*relation(d)),1))
    return torch.cat(outputs)


def raw(path,device):
    if b.digest(path)!=b.CHECKSUM:
        raise ValueError("Dataset changed")
    with np.load(path,allow_pickle=False) as archive:
        x,y = archive["x_train"],archive["y_train"]
    return [g.data(x[i],y[i],device) for i in b.split()]


def train(out,path,device,symmetric=False):
    g.configure(device)
    (x,y),(vx,vy) = raw(path,device)
    out.mkdir(parents=True,exist_ok=False)
    config = plan(symmetric)
    b.write(out/"plan.json",config)
    runs = []
    for seed in b.SEEDS:
        front = fit_front(x,y,seed,symmetric)
        fp = out/f"{seed}-patch.pt"
        with fp.open("xb") as file:
            torch.save(front,file)
        tr,va = (encode(x,front),y),(encode(vx,front),vy)
        run = g.search(out,seed,tr,va,require_parent=True)
        run["front"] = dict(file=fp.name,sha256=b.digest(fp))
        b.write(out/f"{seed}.json",run)
        runs.append(run)
    b.write(out/"selection.json",dict(plan=config,runs=runs))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--archive",type=Path,default=b.ARCHIVE)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--symmetric",action="store_true",help="Tie the two mixed entries of each pair")
    args = parser.parse_args()
    train(args.out,args.archive,args.device,args.symmetric)
