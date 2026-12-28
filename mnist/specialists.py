"""Train ten independent regional networks on one digit versus all others."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import benchmark as b
import curriculum as c
import curriculum_score
import mixed
import regional as reg

ORDER = (5,3,0,1,2,4,6,7,8,9)
SEED = 184
CHECKS = (5,10,14,18,20)
KIND = "regional_binary"
DEFAULT = "specialists"


class Detector(nn.Module):
    def __init__(self,rules):
        super().__init__()
        self.base = reg.RegionalDigits(rules)
        self.base.head = nn.Linear(reg.SIGNALS,1)
        self.hidden = b.Curves(reg.SIGNALS)
        self.output = b.Curves(1)

    def read(self,raw):
        return (10*self.output(self.base.head(self.hidden(raw)))-5).squeeze(-1)

    def forward(self,image,grid):
        return self.read(self.base.responses(image,grid))


def source(folder):
    _,_,lessons = curriculum_score.lock(folder,folder/"curriculum")
    row = next(r for r in lessons["shapes"] if r["seed"]==SEED)
    parent,state = reg.restore(folder/"curriculum"/row["file"])
    if state["stage"]!="shapes" or state["seed"]!=SEED:
        raise ValueError("Expected the checkpoint before any digit training")
    return parent,row["sha256"]


def initialize(parent,seed):
    torch.manual_seed(seed)
    net = Detector(parent.base.rules)
    net.base.filters.load_state_dict(parent.base.filters.state_dict())
    net.base.grown.load_state_dict(parent.base.grown.state_dict())
    net.hidden.load_state_dict(parent.hidden.state_dict())
    return net


def restore(file,device="cpu"):
    state = torch.load(file,map_location="cpu",weights_only=True)
    if state["kind"]!=KIND:
        raise ValueError("Expected a single digit detector")
    net = Detector(state["rules"])
    net.load_state_dict(state["weights"])
    return net.to(device).eval(),state


def batches(y,digit,seed,epochs=b.EPOCHS,batch=b.BATCH):
    """Shuffle all positives each epoch and rotate through the full negative pool."""
    y = y.cpu()
    pos = torch.where(y==digit)[0]
    neg = torch.where(y!=digit)[0]
    if not len(pos) or not len(neg) or batch<2 or batch%2:
        raise ValueError("Need examples on both sides and an even batch size")
    rng = torch.Generator().manual_seed(seed)
    def permute(v):
        return v[torch.randperm(len(v),generator=rng)]
    half = batch//2
    count = ((len(pos)+half-1)//half)*half
    queue = neg[:0]
    for _ in range(epochs):
        positives = permute(pos)
        positives = positives.repeat((count+len(pos)-1)//len(pos))[:count]
        while len(queue)<count:
            queue = torch.cat((queue,permute(neg)))
        indices = torch.cat((positives.reshape(-1,half),queue[:count].reshape(-1,half)),dim=1)
        queue = queue[count:]
        yield indices


@torch.no_grad()
def raw_features(net,pair):
    return torch.stack([torch.cat([net.base.responses(a,g) for a,g in
            zip(v["gray"].split(b.BATCH),v["grid"].split(b.BATCH),strict=True)]) for v in pair])


def binary_metrics(scores,y,digit):
    target = y==digit
    correct = (scores>=0)==target
    losses = F.binary_cross_entropy_with_logits(scores,target.float().expand_as(scores),reduction="none")
    return dict(balanced_loss=float((losses[:,target].mean()+losses[:,~target].mean())*.5),
                positives=int(target.sum()),negatives=int((~target).sum()),
                true_positive_both=int(correct[:,target].all(0).sum()),
                true_negative_both=int(correct[:,~target].all(0).sum()),
                false_positives=int((~correct[:,~target]).sum()),
                false_negatives=int((~correct[:,target]).sum()))


def pick(history):
    return min(history,key=lambda r:r["validation"]["balanced_loss"])


def plan(parent):
    return dict(code=b.digest(Path(__file__)),archive=b.CHECKSUM,split_seed=b.SPLIT_SEED,
                parent=parent,shape_seed=SEED,order=list(ORDER),batch=b.BATCH,
                epochs=b.EPOCHS,checks=list(CHECKS),sizes=[28,56],
                seed_rule="shape seed times 100 plus target digit",
                selection="lowest balanced validation binary cross entropy per detector",
                training="independent weights and Adam states, half positive, half rotating negatives",
                fusion="Freeze all detectors, compare highest score with start and finish neurons, with and without a direct link")


def fit(parent,source_hash,digit,train,valid,device,out):
    seed = SEED*100+digit
    net = initialize(parent,seed).to(device)
    params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam([dict(params=m.parameters(),lr=rate,initial=rate)
                            for m,rate in b.rates(net,"joint")])
    history,best,weights = [],None,None
    labels = train[0]["y"]
    seen = torch.zeros(len(labels),dtype=torch.bool)
    total = 0
    start = perf_counter()
    for epoch,indices in enumerate(batches(labels,digit,seed),1):
        net.train()
        seen[indices] = True
        total += indices.numel()
        for group in opt.param_groups:
            group["lr"] = group["initial"]*(1 if epoch<=14 else .3 if epoch<=18 else .1)
        for ids in indices.to(device):
            target = (labels[ids]==digit).float()
            opt.zero_grad(set_to_none=True)
            loss = 0.
            for view in train:
                score = net(view["gray"][ids],view["grid"][ids])
                loss = loss + .5*F.binary_cross_entropy_with_logits(score,target)
            curves = torch.cat(list(net.hidden.parameters())+list(net.output.parameters()))
            (loss+b.PENALTY*curves.square().mean()).backward()
            opt.step()
        if epoch in CHECKS:
            net.eval()
            with torch.no_grad():
                scores = net.read(raw_features(net,valid))
                stat = binary_metrics(scores,valid[0]["y"],digit)
            if not np.isfinite(stat["balanced_loss"]):
                raise ValueError("Non-finite detector loss")
            row = dict(epoch=epoch,validation=stat,samples=total,distinct=int(seen.sum()))
            history.append(row)
            if best is None or stat["balanced_loss"]<best["validation"]["balanced_loss"]:
                best,weights = row,c.snapshot(net)
            print("Digit",digit,"epoch",epoch,"validation loss",round(stat["balanced_loss"],5),
                  "FP/FN",stat["false_positives"],stat["false_negatives"],
                  "seconds",round(perf_counter()-start,1),flush=True)
    if not seen.all():
        raise ValueError("Incomplete negative rotation")
    file = out/f"digit-{digit}.pt"
    with file.open("xb") as f:
        torch.save(dict(kind=KIND,digit=digit,seed=seed,epoch=best["epoch"],parent=source_hash,
                        rules=net.base.rules,weights=weights),f)
    result = dict(file=file.name,sha256=b.digest(file),digit=digit,seed=seed,params=params,
                  parent=source_hash,history=history,**best)
    b.write(file.with_suffix(".json"),result)
    print("Selected",digit,"epoch",best["epoch"],flush=True)
    return result


def train(folder,path,device,destination):
    b.configure(device)
    if b.digest(path)!=b.CHECKSUM:
        raise ValueError("Archive changed")
    parent,source_hash = source(folder)
    out = folder/destination
    out.mkdir(exist_ok=True)
    settings = plan(source_hash)
    if (out/"plan.json").exists():
        if b.read(out/"plan.json")!=settings or (out/"selection.json").exists():
            raise ValueError("Use a new directory for a different or completed experiment")
    else:
        b.write(out/"plan.json",settings)
    with np.load(path,allow_pickle=False) as archive:
        x,y = archive["x_train"],archive["y_train"]
    train_set,valid = [mixed.paired_inputs(x[i],y[i],device) for i in b.split()]
    print("Training",ORDER,"on",len(train_set[0]["y"]),"paired sources",flush=True)
    rows = []
    for digit in ORDER:
        record = out/f"digit-{digit}.json"
        if record.exists():
            row = b.read(record)
            if row["digit"]!=digit or row["sha256"]!=b.digest(out/row["file"]) or row["parent"]!=source_hash:
                raise ValueError("Incomplete checkpoint")
        else:
            row = fit(parent,source_hash,digit,train_set,valid,device,out)
        rows.append(row)
    b.write(out/"selection.json",dict(plan=settings,runs=rows,device=device,torch=str(torch.__version__)))
    print("Ten validation-selected detectors saved.",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--archive",type=Path,default=b.ARCHIVE)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    parser.add_argument("--out",default=DEFAULT)
    args = parser.parse_args()
    train(args.folder,args.archive,args.device,args.out)
