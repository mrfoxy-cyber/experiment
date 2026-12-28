"""Join the ten frozen digit specialists with a start and a finish neuron."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import benchmark as b
from curriculum import snapshot
import mixed
import regional as reg
import regional_neuron as rn
import specialists as sp

KIND = "linked_specialists"
EPOCHS = 12
RATE = .01
MODES = ("indirect","direct")


def bounded(x):
    return 2*torch.sigmoid(x)-1


class Links(nn.Module):
    """Two scalar signals. All 10 independent pathways remain available."""
    def __init__(self,direct):
        super().__init__()
        self.start = nn.Linear(49,1)
        self.to_hidden = nn.Parameter(torch.zeros(10,reg.SIGNALS))
        self.finish = nn.Linear(10,1)
        self.shortcut = nn.Parameter(torch.zeros(()),requires_grad=direct)
        self.to_digits = nn.Parameter(torch.zeros(10))

    def apply_to_inputs(self,grid,raw):
        start = bounded(self.start(grid))
        return start,raw+start.unsqueeze(-1)*self.to_hidden

    def apply_to_scores(self,start,scores,cut=False):
        pre = self.finish(scores/5)
        if not cut:
            pre = pre + start*self.shortcut
        end = bounded(pre)
        return scores+end*self.to_digits,end


class Specialists(nn.Module):
    def __init__(self,detectors,direct=True):
        super().__init__()
        if len(detectors)!=10:
            raise ValueError("Ten specialists required in label order")
        self.detectors = nn.ModuleList(detectors).eval().requires_grad_(False)
        self.links = Links(direct)

    def responses(self,image,grid):
        return torch.stack([d.base.responses(image,grid) for d in self.detectors],dim=-2)

    def read(self,raw):
        return torch.stack([d.read(raw[...,i,:]) for i,d in enumerate(self.detectors)],dim=-1)

    def explain(self,image,grid):
        raw = self.responses(image,grid)
        start,shifted = self.links.apply_to_inputs(grid,raw)
        adjusted = self.read(shifted)
        final,end = self.links.apply_to_scores(start,adjusted)
        return dict(independent=self.read(raw),start=start,adjusted=adjusted,finish=end,final=final)

    def forward(self,image,grid):
        start,raw = self.links.apply_to_inputs(grid,self.responses(image,grid))
        return self.links.apply_to_scores(start,self.read(raw))[0]


def restore(file,device="cpu"):
    state = torch.load(file,map_location="cpu",weights_only=True)
    if state["kind"]!=KIND:
        raise ValueError("Expected connected specialists")
    model = Specialists([sp.Detector(r) for r in state["rules"]],state["mode"]=="direct")
    model.load_state_dict(state["weights"])
    return model.to(device).eval(),state


def lock(folder,out):
    _,source = sp.source(folder)
    selected = b.read(out/"selection.json")
    expected = sp.plan(source)
    if (expected!=selected["plan"] or expected!=b.read(out/"plan.json")
            or [r["digit"] for r in selected["runs"]]!=list(sp.ORDER)):
        raise ValueError("Incomplete or changed detector training plan")
    models = []
    for row in sorted(selected["runs"],key=lambda r:r["digit"]):
        file = out/row["file"]
        history = row["history"]
        if (row!=b.read(file.with_suffix(".json")) or row["sha256"]!=b.digest(file)
                or row["parent"]!=source or any(row[k]!=v for k,v in sp.pick(history).items())
                or [r["epoch"] for r in history]!=list(sp.CHECKS)):
            raise ValueError("Detector weights or selection changed")
        model,state = sp.restore(file)
        if (any(state[k]!=row[k] for k in ("digit","seed","epoch","parent"))
                or row["params"]!=sum(p.numel() for p in model.parameters())):
            raise ValueError("Unexpected checkpoint metadata")
        models.append(model)
    return models,selected


@torch.no_grad()
def cache(net,pair):
    raw = torch.stack([sp.raw_features(d,pair) for d in net.detectors],dim=-2)
    return raw,torch.stack([v["grid"] for v in pair]),pair[0]["y"]


class PackedReadout:
    """Evaluate the ten frozen heads together during link training only."""
    def __init__(self,net):
        def stack(name):
            return torch.stack([d.get_parameter(name) for d in net.detectors])
        self.hidden = [stack("hidden."+name) for name in ("lower","log_range","log_slope","midpoint")]
        self.output = [stack("output."+name).squeeze(-1) for name in ("lower","log_range","log_slope","midpoint")]
        self.weight = stack("base.head.weight").squeeze(-2)
        self.bias = stack("base.head.bias").squeeze(-1)

    @staticmethod
    def curves(z,params):
        lower,log_range,log_slope,midpoint = params
        return lower+log_range.exp()*torch.sigmoid(log_slope.exp()*(z-midpoint))

    def __call__(self,raw):
        h = self.curves(raw,self.hidden)
        z = (h*self.weight).sum(-1)+self.bias
        return 10*self.curves(z,self.output)-5


def linked(read,links,raw,grid,cut=False):
    first,shifted = links.apply_to_inputs(grid,raw)
    return links.apply_to_scores(first,read(shifted),cut)[0]


def plan(out):
    return dict(code=b.digest(Path(__file__)),selection=b.digest(out/"selection.json"),
                epochs=EPOCHS,seeds=list(b.SEEDS),batch=b.BATCH,rate=RATE,modes=list(MODES),
                archive=b.CHECKSUM,split_seed=b.SPLIT_SEED,
                selection_rule="total validation hits, both sizes, lower mean cross entropy",
                start="49 ink inputs, one bounded scalar, one link to every private hidden response",
                finish="ten adjusted binary logits divided by five, optional direct start link, ten additive outputs")


def best(rows):
    return max(rows,key=lambda r:mixed.rank(r["validation"]))


def fit(net,packed,train,valid,mode,seed,device,out):
    torch.manual_seed(seed)
    links = Links(mode=="direct").to(device)
    net.links = links
    opt = torch.optim.Adam([p for p in links.parameters() if p.requires_grad],lr=RATE)
    rng = torch.Generator().manual_seed(seed)
    raw,grid,y = train
    vr,vg,vy = valid
    history,choice,weights = [],None,None
    for epoch in range(1,EPOCHS+1):
        opt.param_groups[0]["lr"] = RATE*(1 if epoch<=8 else .3 if epoch<=10 else .1)
        for ids in torch.randperm(len(y),generator=rng).to(device).split(b.BATCH):
            opt.zero_grad(set_to_none=True)
            z = linked(packed,links,raw[:,ids],grid[:,ids])
            loss = F.cross_entropy(z.flatten(0,1),y[ids].repeat(2))
            loss.backward()
            opt.step()
        with torch.no_grad():
            z = linked(net.read,links,vr,vg)
            stat = rn.metrics(z,vy)
            if not np.isfinite(stat["mean_loss"]):
                raise ValueError("Non-finite link loss")
            row = dict(epoch=epoch,validation=stat)
            history.append(row)
            if choice is None or mixed.rank(stat)>mixed.rank(choice["validation"]):
                choice,weights = row,snapshot(links)
    links.load_state_dict(weights)
    with torch.no_grad():
        torch.testing.assert_close(linked(packed,links,vr,vg),linked(net.read,links,vr,vg),atol=5e-5,rtol=1e-5)
    path = out/f"{mode}-{seed}.pt"
    info = dict(mode=mode,seed=seed,epoch=choice["epoch"],parent=b.digest(out/"selection.json"),
                params=sum(p.numel() for p in links.parameters() if p.requires_grad),shortcut=float(links.shortcut.detach()))
    with path.open("xb") as file:
        torch.save(dict(**info,kind=KIND,rules=[d.base.rules for d in net.detectors],weights=snapshot(net)),file)
    result = dict(**info,file=path.name,sha256=b.digest(path),history=history,validation=choice["validation"])
    b.write(path.with_suffix(".json"),result)
    print(path.name,choice,"direct weight",info["shortcut"],flush=True)
    return result


def train_links(folder,path,device,destination):
    start = perf_counter()
    b.configure(device)
    out = folder/destination
    detectors,selected = lock(folder,out)
    if b.digest(path)!=b.CHECKSUM:
        raise ValueError("Expected original MNIST archive")
    settings = plan(out)
    b.write(out/"links-plan.json",settings)
    net = Specialists(detectors).to(device).eval()
    packed = PackedReadout(net)
    with np.load(path,allow_pickle=False) as archive:
        x,y = archive["x_train"],archive["y_train"]
    ti,vi = b.split()
    valid = cache(net,mixed.paired_inputs(x[vi],y[vi],device))
    vr,vg,vy = valid
    with torch.no_grad():
        z = net.read(vr)
        torch.testing.assert_close(z,packed(vr),atol=5e-5,rtol=1e-5)
        for row in selected["runs"]:
            digit = row["digit"]
            v = sp.binary_metrics(z[...,digit],vy,digit)
            if any(v[k]!=row["validation"][k] for k in v if k!="balanced_loss"):
                raise ValueError("Binary validation did not replay")
        independent = rn.metrics(z,vy)
    print("Independent validation",independent,flush=True)
    train = cache(net,mixed.paired_inputs(x[ti],y[ti],device))
    print("Features ready",round(perf_counter()-start,1),flush=True)
    rows = [fit(net,packed,train,valid,mode,seed,device,out) for mode in MODES for seed in b.SEEDS]
    chosen = {mode:best([r for r in rows if r["mode"]==mode])["file"] for mode in MODES}
    b.write(out/"links-selection.json",dict(plan=settings,runs=rows,chosen=chosen,
                                           independent=independent,device=device,torch=str(torch.__version__)))
    print("Selected before testing",chosen,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--archive",type=Path,default=b.ARCHIVE)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    parser.add_argument("--out",default=sp.DEFAULT)
    args = parser.parse_args()
    train_links(args.folder,args.archive,args.device,args.out)
