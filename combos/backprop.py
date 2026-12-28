"""Backpropagate digit loss through the four grown neurons and all 20 local filters."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from growth import file_hash
from lab import ROOT, digest, reviewed, save_json
from mistake_eval import read
from mistake_growth import combine, inputs, ink_grid, load_model, logits
from stable import paired

SOURCE = ROOT/"runs"/"mistake-growth"
SEED, EPOCHS, BATCH = 183, 12, 20
RATES = {"head":.02, "grown":.01, "filters":.003}
BRANCHES = ("head","grown","joint")


def relation_margin(maps,rule):
    """Best minimum score of A and an allowed B. Its sign reproduces the binary rule."""
    a,b,dx,dy,r = rule
    h,w = maps.shape[-2:]
    pad = (r+max(-dx,0),r+max(dx,0),r+max(-dy,0),r+max(dy,0))
    padded = F.pad(maps[:,b:b+1],pad,value=-torch.inf)
    nearby = F.max_pool2d(padded,2*r+1,stride=1)
    x,y = max(0,dx),max(0,dy)
    return torch.minimum(maps[:,a],nearby[:,0,y:y+h,x:x+w]).amax((1,2))


class DigitNet(nn.Module):
    def __init__(self,rules,width=4,*,grayscale=False):
        super().__init__()
        self.rules = rules
        self.grayscale = grayscale
        self.filters = nn.Conv2d(1,20,7)
        self.grown = nn.Linear(49,width)
        self.head = nn.Linear(28+width,10)

    @classmethod
    def from_grown(cls,m):
        slots = [slot for bank,_ in m["banks"] for slot in bank]
        rules = [(5*i+r["a"]-1,5*i+r["b"]-1,r["dx"],r["dy"],r["r"])
                 for i,(_,group) in enumerate(m["banks"]) for r in group]
        width = len(m["neurons"])
        if len(m["banks"])!=4 or any(len(s)!=5 or len(r)!=2 for s,r in m["banks"]):
            raise ValueError("Expected four groups of five filters and two spatial rules")
        model = cls(rules,width,grayscale=m.get("grayscale",False)).double()
        with torch.no_grad():
            model.filters.weight.copy_(torch.stack([s["weights"] for s in slots])[:,None])
            model.filters.bias.copy_(torch.tensor([s["bias"] for s in slots],dtype=torch.double))
            if width:
                model.grown.weight.copy_(torch.stack([u["weight"] for u in m["neurons"]]))
                model.grown.bias.copy_(torch.tensor([u["bias"] for u in m["neurons"]],dtype=torch.double))
            model.head.weight.copy_(m["head"][0].T)
            model.head.bias.copy_(m["head"][1])
        return model

    def original(self,x):
        z = self.filters(x[:,None])
        pooled = z.amax((2,3)).view(-1,4,5)
        spatial = torch.stack([relation_margin(z,r) for r in self.rules],1).view(-1,4,2)
        return torch.cat([pooled,spatial],2).flatten(1)

    def responses(self,x,grid,previous=None):
        base = self.original(x) if previous is None else previous
        return torch.cat((base,self.grown(grid)),1)

    def forward(self,x,grid,previous=None,binary=False):
        z = self.responses(x,grid,previous)
        return self.head((z>=0).to(z.dtype) if binary else z.sigmoid())


def snapshot(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def load_net(path):
    state = torch.load(path,weights_only=True,map_location="cpu")
    net = DigitNet(state["rules"],state["weights"]["grown.weight"].shape[0],
                   grayscale=state.get("grayscale",False))
    net.load_state_dict(state["weights"])
    return net.eval()


def prepare(x,device,*,grayscale=False):
    grid = torch.from_numpy(ink_grid(x,grayscale=grayscale))
    return x.to(device,dtype=torch.float32),grid.to(device,dtype=torch.float32)


@torch.no_grad()
def infer(model,x,grid,binary=False):
    n = x.shape[:-2]
    return torch.cat([model(xb,gb,binary=binary) for xb,gb in
                      zip(x.reshape(-1,25,25).split(256),grid.reshape(-1,49).split(256))]).reshape(*n,10)


def predict(model,images,binary=False):
    """25 by 25 ink grids. Grayscale checkpoints take coverage in [0,1]."""
    batch = prepare(images,next(model.parameters()).device,grayscale=model.grayscale)
    return infer(model,*batch,binary=binary).argmax(-1)


def losses(scores,y):
    targets = y.expand(scores.shape[:2]).flatten()
    return F.cross_entropy(scores.flatten(0,1),targets,reduction="none").view(scores.shape[:2])


def objective(loss):
    return .75*loss.mean()+.25*loss.amax(0).mean()


def metric(z,y):
    correct = z.argmax(-1)==y
    loss = losses(z,y)
    return dict(all=int(correct.all(0).sum()),views=int(correct.sum()),center=int(correct[0].sum()),
                loss=float(loss.mean()),objective=float(objective(loss)))


def rank(s):
    return s["all"],s["views"],-s["objective"]


def configure(net,branch):
    active = {"head":("head",),"grown":("head","grown"),"joint":tuple(RATES)}[branch]
    net.requires_grad_(False)
    groups = []
    for name in active:
        block = getattr(net,name).requires_grad_(True)
        groups.append(dict(params=list(block.parameters()),lr=RATES[name]))
    return torch.optim.Adam(groups)


def shuffled_batches(n):
    rng = torch.Generator().manual_seed(SEED)
    for _ in range(EPOCHS):
        yield torch.randperm(n,generator=rng).split(BATCH)


def branch_fit(out,name,net,start,train,validation,cache):
    net.load_state_dict(start)
    net.zero_grad(set_to_none=True)
    opt = configure(net,name)
    x,grid,y = train
    vx,vg,vy = validation
    history,first_grad = [],{}
    best = None
    def check(epoch,training_loss):
        nonlocal best
        s = metric(infer(net,vx,vg),vy)
        if not np.isfinite(s["objective"]):
            raise ArithmeticError("Non-finite validation loss")
        record = dict(epoch=epoch,validation=s,train_objective=training_loss)
        history.append(record)
        if best is None or rank(s)>rank(best[0]["validation"]):
            best = record,snapshot(net)
    with torch.no_grad():
        check(0,float(objective(losses(infer(net,x,grid),y))))
    for epoch,batches in enumerate(shuffled_batches(len(y)),1):
        running = torch.zeros((),device=x.device)
        for batch in batches:
            ids = batch.to(x.device)
            z = net(x[:,ids].flatten(0,1),grid[:,ids].flatten(0,1),
                    None if name=="joint" else cache[:,ids].flatten(0,1))
            loss = objective(losses(z.view(len(x),-1,10),y[ids]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if not first_grad:
                first_grad = {k:float(v.grad.norm()) if v.grad is not None else 0.
                              for k,v in net.named_parameters()}
            opt.step()
            running += loss.detach()*len(ids)
        check(epoch,float(running/len(y)))
    selected,weights = best
    sizes = {k:float((v-start[k]).norm()) for k,v in weights.items()}
    if any(sizes[k] for k,v in net.named_parameters() if not v.requires_grad):
        raise ValueError("A frozen weight changed")
    with (out/f"{name}.pt").open("xb") as f:
        torch.save(dict(rules=net.rules,weights=weights,epoch=selected["epoch"],branch=name),f)
    print(name,selected,"weight changes",sizes,flush=True)
    return dict(history=history,chosen=selected["epoch"],delta=sizes,grad=first_grad,
                count=sum(v.numel() for v in net.parameters() if v.requires_grad))


def fit(out,source=SOURCE,device="cpu"):
    if out.exists():
        raise FileExistsError("Use a new folder for this experiment")
    then = monotonic()
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    meta = read(source/"selection.json")
    original = source/"mistakes.pt"
    data = reviewed(source/"review.json")
    if file_hash(original)!=meta["files"]["mistakes.pt"] or digest(data)!=meta["data"]:
        raise ValueError("Unexpected growth network or dataset")
    parent = load_model(original)
    net = DigitNet.from_grown(parent)
    splits = []
    checks = {}
    for split in ("train","validation"):
        x,y = paired(data,split)
        base,grid = inputs(x,parent["banks"])
        target = combine(base,grid,parent["neurons"])
        with torch.no_grad():
            got = torch.cat([net.responses(a.double(),b) for a,b in
                zip(x.flatten(0,1).split(256),torch.from_numpy(grid).flatten(0,1).split(256))])
            got = (got>=0).double().view(*target.shape)
            np.testing.assert_array_equal(got.numpy(),target)
            np.testing.assert_allclose(net.head(got).numpy(),logits(target,parent["head"]),atol=1e-10)
        checks[split] = int(got.numel())
        splits.append((x.to(device),torch.from_numpy(grid).float().to(device),y.to(device)))
    net = net.float().to(device)
    start = snapshot(net)
    with torch.no_grad():
        tx = splits[0][0]
        cache = torch.cat([net.original(x) for x in tx.flatten(0,1).split(256)]).view(*tx.shape[:2],28)
    out.mkdir(parents=True)
    report = dict(source=file_hash(original),review=digest(data),epochs=EPOCHS,batch=BATCH,seed=SEED,
                  device=str(device),rates=RATES,torch=str(torch.__version__),bits_checked=checks,branches={})
    for name in BRANCHES:
        report["branches"][name] = branch_fit(out,name,net,start,*splits,cache)
    report["winner"] = max(BRANCHES,key=lambda k:rank(report["branches"][k]["history"][
                                      report["branches"][k]["chosen"]]["validation"]))
    report["hashes"] = {name:file_hash(out/f"{name}.pt") for name in BRANCHES}
    report["seconds"] = round(monotonic()-then,2)
    if report["source"]!=file_hash(original):
        raise ValueError("The original checkpoint changed")
    save_json(out/"selection.json",report)
    print("Validation choice",report["winner"],report["seconds"],"seconds")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    fit(args.out,args.source,args.device)
