"""Repeat the 3x3 symmetric patch operation on spatial maps of the first layer."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

import patch_gates as p
from patch_gates import b,g


def plan(base):
    previous = b.read(base/"selection.json")
    if (previous["plan"]!=p.plan(True) or previous["plan"]!=b.read(base/"plan.json")
            or [r["seed"] for r in previous["runs"]]!=list(b.SEEDS)):
        raise ValueError("Expected matched one-layer symmetric runs")
    return dict(previous["plan"],stack=b.digest(Path(__file__)),base=b.digest(base/"selection.json"),
                layers=2,frozen_first=True,second_centers="interior first-layer slots, same channel")


def first_model(base,run):
    info = run["front"]
    path = base/info["file"]
    if b.digest(path)!=info["sha256"]:
        raise ValueError("Changed first layer")
    first = torch.load(path,weights_only=True,map_location="cpu")
    if not first["tables"][:,1].equal(first["tables"][:,2]):
        raise ValueError("Expected symmetric pairs")
    return first


def neighbors(slots):
    """Keep location and channel. Each row is center, N, NE, E, SE, S, SW, W, NW."""
    location = slots//p.CHANNELS
    r,c = location//26,location%26
    centers = slots[(r>0)&(r<25)&(c>0)&(c<25)]
    delta = slots.new_tensor([0,-26,-25,1,27,26,25,-1,-27])
    return centers[:,None]+delta*p.CHANNELS


def geometry(first,device):
    fields = neighbors(first["slots"])
    if len(fields)<p.K:
        raise ValueError("Too few valid centers for requested slot count")
    gather,locations = torch.unique(fields,sorted=True,return_inverse=True)
    return gather.to(device),(locations.to(device),torch.tensor(p.COMBOS,device=device).T.contiguous())


@torch.no_grad()
def cache(x,first,gather):
    """Compute full first-layer maps and retain the union of second-layer inputs."""
    w,t = first["context"].to(x.device),first["tables"].to(x.device)
    original = p.layout(x.device)
    result = x.new_empty(len(x),len(gather))
    for block,dest in zip(x.split(p.BATCH),result.split(p.BATCH),strict=True):
        dest.copy_(p.features(block,w,t,original).index_select(1,gather))
    return result


def fit_second(train,y,blank,geo,seed):
    """Match the first layer's six epochs, symmetric tables, Adam and ranking."""
    rng = torch.Generator(device=train.device).manual_seed(seed)
    w = train.new_tensor([.45]*9+[-1.5],requires_grad=True)
    t = train.new_tensor([[.04,.18,.9]]*8,requires_grad=True)
    head = train.new_zeros((10,len(geo[0])*p.CHANNELS),requires_grad=True)
    bias = train.new_zeros(10,requires_grad=True)
    opt = torch.optim.Adam([dict(params=[w,t],lr=.01),
                            dict(params=[head,bias],lr=.001,weight_decay=.0005)])
    for epoch in range(p.EPOCHS):
        order = torch.randperm(len(train),generator=rng,device=train.device)
        for ids in order.split(p.BATCH):
            opt.zero_grad(set_to_none=True)
            # A blank image can yield nonzero first-layer signals.
            f = p.features(torch.cat((blank,train[ids])),w,p.expand(t),geo)
            loss = F.cross_entropy(F.linear(f[1:]-f[:1],head,bias),y[ids])
            loss.backward()
            opt.step()
            with torch.no_grad():
                t.clamp_(0,1)
        print(seed,"layer two epoch",epoch+1,flush=True)
    with torch.no_grad():
        t = p.expand(t)
        sums = torch.zeros_like(head[0])
        sq = sums.clone()
        for block in train.split(p.BATCH):
            f = p.features(block,w,t,geo)
            sums += f.sum(0)
            sq += f.square().sum(0)
        sd = (sq/len(train)-(sums/len(train)).square()).clamp_min(0).sqrt()
        slots = p.shortlist(sd*(head-head.mean(0)).norm(dim=0))
        return dict(context=w.detach().cpu(),tables=t.cpu(),slots=slots.cpu())


@torch.no_grad()
def project(signals,second,geo):
    w,t,slots = (second[k].to(signals.device) for k in ("context","tables","slots"))
    if (w.shape!=(10,) or not torch.isfinite(w).all() or t.shape!=(8,4)
            or not t[:,1].equal(t[:,2]) or not ((t>=0)&(t<=1)).all()
            or slots.shape!=(g.PIXELS,) or slots.unique().numel()!=g.PIXELS
            or (slots<0).any() or (slots>=len(geo[0])*p.CHANNELS).any()
            or (slots[:p.K]%p.CHANNELS!=0).any() or (slots[p.K:]%p.CHANNELS==0).any()):
        raise ValueError("Invalid second layer")
    return torch.cat([p.features(z,w,t,geo).index_select(1,slots) for z in signals.split(p.BATCH)])


def encode(x,first,second):
    gather,geo = geometry(first,x.device)
    return project(cache(x,first,gather),second,geo)


def predict(images,model,device="cpu"):
    """Load a complete bundle and classify a batch of 28x28 byte images."""
    x = torch.as_tensor(images,device=device).flatten(1).float()/255
    net = model["logic"]
    graph = g.wiring(net["edges"],net["pairs"],device,require_parent=True)
    signals = encode(x,model["first"],model["second"])
    return g.bank(signals,net["tables"].to(device),graph)[0].argmax(1)


def train(out,base,path,device):
    g.configure(device)
    config = plan(base)
    (x,y),(vx,vy) = p.raw(path,device)
    out.mkdir(parents=True,exist_ok=False)
    b.write(out/"plan.json",config)
    runs = []
    for previous in b.read(base/"selection.json")["runs"]:
        seed = previous["seed"]
        first = first_model(base,previous)
        gather,geo = geometry(first,device)
        print(seed,len(geo[0]),"centers,",len(gather),"distinct first-layer outputs",flush=True)
        train_inputs = cache(x,first,gather)
        blank = cache(x.new_zeros(1,g.PIXELS),first,gather)
        second = fit_second(train_inputs,y,blank,geo,seed)
        fp = out/f"{seed}-second.pt"
        with fp.open("xb") as file:
            torch.save(second,file)
        tr = project(train_inputs,second,geo),y
        del train_inputs
        va = encode(vx,first,second),vy
        run = g.search(out,seed,tr,va,require_parent=True)
        run["first"] = previous["front"]
        run["second"] = dict(file=fp.name,sha256=b.digest(fp))
        b.write(out/f"{seed}.json",run)
        runs.append(run)
    b.write(out/"selection.json",dict(plan=config,runs=runs))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--base",type=Path,default=Path("run/patch-symmetric"))
    parser.add_argument("--archive",type=Path,default=b.ARCHIVE)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args = parser.parse_args()
    train(args.out,args.base,args.archive,args.device)
