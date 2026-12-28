"""Frozen-prefix growth for the digit partition experiment.

One bit is added at a time. No test or transformed image enters selection.
"""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from combo import (K, N, SEEDS, STEPS, BATCH_PER_DIGIT, LR, all_scores,
                   assignments, calibrate, digit_batches, information,
                   mi_counts, patches, peak_logits, predict, soft_entropy)
from lab import ROOT, anchor, batch, benchmark, digest, load, load_neuron, reviewed, save_json

SIZE = 7
PERMUTATIONS = 200


def conditional_scores(target, bit, prior):
    """I(target;bit|prior), in bits. Last axis is the sample dimension."""
    target = np.asarray(target,bool)
    bit = np.asarray(bit,bool)
    prior = np.asarray(prior)
    if target.shape[-1]!=len(prior) or bit.shape[-1]!=len(prior):
        raise ValueError("Mismatched sample counts")
    result = np.zeros(np.broadcast_shapes(target.shape[:-1],bit.shape[:-1]))
    for code in np.unique(prior):
        loc = np.flatnonzero(prior==code)
        n = len(loc)
        if n<2:
            continue
        g,b = target[...,loc],bit[...,loc]
        yes = g.sum(-1)
        no = n-yes
        hits = (g&b).sum(-1)
        false = b.sum(-1)-hits
        value = mi_counts(hits,false,np.maximum(yes,1),np.maximum(no,1))
        result += np.where((yes>0)&(no>0),value,0.)*(n/len(prior))
    return result


def joint_information(labels,codes):
    """Empirical mutual information of digit identity and the entire current code."""
    _,y = np.unique(labels,return_inverse=True)
    _,z = np.unique(codes,return_inverse=True)
    table = np.zeros((int(y.max())+1,int(z.max())+1))
    np.add.at(table,(y,z),1)
    p = table/len(y)
    product = p.sum(1,keepdims=True)*p.sum(0,keepdims=True)
    use = p>0
    return float((p[use]*np.log2(p[use]/product[use])).sum())


def conditional_calibration(scores, targets, prior):
    """Sweep every distinct threshold in each row using training data alone.

    A sample crossing the threshold changes only its own prior-code cell.
    Compute that cell's successive changes and then sum in global score order.
    """
    s = np.asarray(scores,np.float64)
    t = np.asarray(targets,bool)
    prior = np.asarray(prior)
    if s.shape!=t.shape or s.ndim!=2 or len(prior)!=s.shape[1] or not np.isfinite(s).all():
        raise ValueError("Invalid training score arrays")
    if len(np.unique(prior))==1:
        return calibrate(s,t)
    count,n = s.shape
    rows = np.arange(count)[:,None]
    order = np.argsort(-s,axis=1,kind="stable")
    rank = np.empty_like(order)
    rank[rows,order] = np.arange(n)
    delta = np.zeros_like(s)
    for code in np.unique(prior):
        loc = np.flatnonzero(prior==code)
        if len(loc)<2:
            continue
        positions = np.sort(rank[:,loc],axis=1)
        inside = t[rows,order[rows,positions]]
        pos = inside.sum(1,keepdims=True)
        neg = len(loc)-pos
        tp = inside.cumsum(1)
        fp = np.arange(1,len(loc)+1)-tp
        local = mi_counts(tp,fp,np.maximum(pos,1),np.maximum(neg,1))
        local[(pos*neg).ravel()==0,:] = 0.
        delta[rows,positions] = np.diff(local,axis=1,prepend=0.)*(len(loc)/n)
    values = s[rows,order]
    gaps = values[:,:-1]-values[:,1:]
    yes = t.sum(1,keepdims=True)
    if ((yes==0)|(yes==n)).any():
        raise ValueError("Missing one side of the training split")
    hits = t[rows,order].cumsum(1)[:,:-1]
    oriented = hits*n>np.arange(1,n)*yes
    gains = np.where((gaps>0)&oriented,delta.cumsum(1)[:,:-1].clip(0,1),-1.)
    best = gains.max(1,keepdims=True)
    pick = np.where(gains>=best-1.e-12,gaps,-1.).argmax(1)
    ii = rows[:,0]
    cut = (values[ii,pick]+values[ii,pick+1])/2
    valid = best[:,0]>=0.
    return (np.where(valid,cut,values[:,0]+1.),best[:,0].clip(min=0.),
            np.where(valid,gaps[ii,pick],0.))


def soft_conditional(logits, groups, cells):
    """Differentiable I(group; stochastic sigmoid bit | frozen output code)."""
    p = logits.sigmoid()
    n = cells.sum(0)
    pos = groups @ cells
    neg = n-pos
    fires = p @ cells
    hits = (p*groups) @ cells
    # Pure and empty cells cannot contribute conditional information.
    value = (n*soft_entropy(fires/n.clamp_min(1))
             -pos*soft_entropy(hits/pos.clamp_min(1))
             -neg*soft_entropy((fires-hits)/neg.clamp_min(1)))
    return (value*((pos>0)&(neg>0))).sum(1)/logits.shape[1]


def candidates(x, y, groups, prior, seed, device, steps=STEPS):
    """Parallel independent trials for one new slot. Previous outputs are constants."""
    gen = torch.Generator().manual_seed(seed)
    start = torch.randn(K*K,generator=gen)*0.02
    w = (start-start.mean()).repeat(len(groups),1).to(device).requires_grad_(True)
    b = torch.zeros(len(groups),device=device,requires_grad=True)
    opt = torch.optim.Adam([w,b],lr=LR)
    ids = digit_batches(y,steps,seed).to(device)
    target = groups.float().repeat_interleave(BATCH_PER_DIGIT,dim=1).to(device)
    codes = np.unique(prior,return_inverse=True)[1]
    cells = F.one_hot(torch.tensor(codes,dtype=torch.long)).float().to(device)
    for indices in ids:
        logits = peak_logits(x[indices],w,b)
        polarity = F.binary_cross_entropy_with_logits(logits,target,reduction="none").mean(1)
        reward = soft_conditional(logits,target,cells[indices])
        opt.zero_grad(set_to_none=True)
        (polarity-reward).sum().backward()
        opt.step()
        with torch.no_grad():
            w.sub_(w.mean(1,keepdim=True))
    if not torch.isfinite(w).all():
        raise ArithmeticError("Invalid learned weights")
    return w.detach().cpu().double()


def signature(mask):
    return min(mask,1023-mask)


def select_slot(tx,ty,vx,vy,tc,vc,used,device,steps=STEPS,seeds=SEEDS):
    """Two orientations and two initial states. Each split sends one fit to validation."""
    groups = assignments()
    targets = groups[:,ty].numpy()
    x = patches(tx).to(device)
    winners = {}
    chunk = 1022 if device.type=="cuda" else 128
    for seed in seeds:
        for i in range(0,len(groups),chunk):
            block = groups[i:i+chunk]
            w = candidates(x,ty,block,tc,seed,device,steps)
            scores = all_scores(tx,w)
            cuts,gain,gaps = conditional_calibration(scores,targets[i:i+len(block)],tc)
            for j in range(len(block)):
                mask = i+j+1
                key = signature(mask)
                margin = float(gaps[j])/max(float(w[j].norm()),1e-9)
                merit = (round(float(gain[j]),12),margin)
                if key not in winners or merit>winners[key][0]:
                    winners[key]=(merit,mask,seed,w[j].clone(),float(cuts[j]),float(gain[j]))
    ordered = [winners[i] for i in range(1,512)]
    val_scores = all_scores(vx,torch.stack([row[3] for row in ordered]))
    responses = val_scores>=np.array([row[4] for row in ordered])[:,None]
    masks = np.array([row[1] for row in ordered])
    targets = groups[masks-1][:,vy].numpy()
    validation = conditional_scores(targets,responses,vc)
    rows = []
    for idx,(_,mask,seed,weight,cut,tr) in enumerate(ordered):
        val = float(validation[idx])
        rows.append(dict(on=torch.where(groups[mask-1])[0].tolist(),mask=mask,seed=seed,
                         train=tr,validation=val,reward=min(tr,val),eligible=signature(mask) not in used,
                         validation_agreement=float((responses[idx]==targets[idx]).mean())))
    rows.sort(key=lambda t:(not t["eligible"],-round(t["reward"],12),-round(t["train"],12),t["mask"]))
    best = rows[0]
    _,mask,seed,w,cut,_ = winners[signature(best["mask"])]
    chosen = dict(weights=w.reshape(K,K).contiguous(),bias=-cut,on=best["on"],seed=seed,
                  off=[j for j in range(10) if j not in best["on"]])
    for images,labels,prior,key in ((tx,ty,tc,"train"),(vx,vy,vc,"validation")):
        actual = predict(images,w,-cut)[0].numpy()
        expected = groups[mask-1,labels].numpy()
        if abs(float(conditional_scores(expected,actual,prior))-best[key])>1.e-9:
            raise ArithmeticError("The chosen detector failed the conditional gain check")
    available = np.array([i not in used for i in range(1,512)])
    null95 = null_cutoff(groups[masks-1].numpy(),vy.numpy(),responses,vc,available,
                         [r[5] for r in ordered],seed=900+len(used))
    return chosen,rows,null95


def null_cutoff(groups, labels, responses, prior, eligible, train_bits, seed, repeats=PERMUTATIONS):
    """Shuffle validation labels inside the actual code cells, keeping all fits fixed.

    Re-rank every eligible candidate each time. This is a local diagnostic,
    not a correction for earlier selection on the same validation drawings.
    """
    generator = np.random.default_rng(seed)
    y = np.broadcast_to(np.asarray(labels),(repeats,len(prior))).copy()
    for c in np.unique(prior):
        ids = np.where(prior==c)[0]
        if len(ids)>1:
            y[:,ids] = generator.permuted(y[:,ids],axis=1)
    target = np.asarray(groups)[eligible][:,y]
    bit = np.asarray(responses)[eligible,None,:]
    vals = conditional_scores(target,bit,prior)
    maxima = np.minimum(np.asarray(train_bits)[eligible,None],vals).max(0)
    return float(np.quantile(maxima,.95,method="higher"))


def pack(bits):
    """Integer encoding of N1, N2, ... in reading order."""
    return bits.astype(np.int64) @ (1 << np.arange(bits.shape[1]-1,-1,-1))


def assigned(labels,slots):
    return np.stack([np.isin(labels,s["on"]) for s in slots],axis=1)


def apply_slots(images,slots):
    calls = [predict(images,row["weights"],row["bias"]) for row in slots]
    return tuple(torch.stack([a[k] for a in calls],1).numpy() for k in range(3))


def validate_slots(slots):
    keys = set()
    for s in slots:
        if s["weights"].shape!=(K,K) or sorted(s["on"]+s["off"])!=list(range(10)):
            raise ValueError("Invalid switch")
        key = signature(sum(1<<d for d in s["on"]))
        if not key or key in keys:
            raise ValueError("Empty or repeated partition")
        keys.add(key)


def load_network(path):
    model = torch.load(path,weights_only=True,map_location="cpu")
    slots = model["slots"]
    if len(slots)!=model["neurons"] or not 1<=len(slots)<=SIZE:
        raise ValueError("Incorrect network width")
    validate_slots(slots)
    return slots


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def fit(source,out,device):
    if out.exists():
        raise FileExistsError("Use a fresh output directory to preserve previous runs")
    data = reviewed(source/"review.json")
    path = source/"neuron.pt"
    base = load_neuron(path)
    original_hash = file_hash(path)
    selection = json.loads((source/"selection.json").read_text(encoding="utf-8"))
    if digest(data)!=base["review"] or original_hash!=selection["checkpoint_sha256"]:
        raise ValueError("Wrong baseline or review")
    tx,ty = batch(data["train"])
    vx,vy = batch(data["validation"])
    if any(set(y.tolist())!=set(range(10)) for y in (ty,vy)):
        raise ValueError("Missing development digits")
    out.mkdir(parents=True)
    with (out/"review.json").open("xb") as file:
        file.write((source/"review.json").read_bytes())
    tc = np.zeros(len(tx),dtype=np.int64)
    vc = np.zeros(len(vx),dtype=np.int64)
    slots,history,used = [],[],set()
    start = time.monotonic()
    for n in range(1,SIZE+1):
        if n==1:
            chosen = {k:base[k] for k in ("weights","bias","on","off","seed")}
            ranking = json.loads((source/"ranking.json").read_text(encoding="utf-8"))
            for entry in ranking:
                entry["eligible"] = True
            null95 = None
        else:
            chosen,ranking,null95 = select_slot(tx,ty,vx,vy,tc,vc,used,device)
        best = ranking[0]
        if best["on"]!=chosen["on"] or not best["eligible"]:
            raise ValueError("Inconsistent winner")
        slots.append(chosen)
        validate_slots(slots)
        used.add(signature(best["mask"]))
        tc = tc*2+predict(tx,chosen["weights"],chosen["bias"])[0].numpy()
        vc = vc*2+predict(vx,chosen["weights"],chosen["bias"])[0].numpy()
        if not (torch.equal(slots[0]["weights"],base["weights"]) and slots[0]["bias"]==base["bias"]):
            raise ArithmeticError("N1 changed")
        row = dict(n=n,**best,off=chosen["off"],null95=null95,
                   train_total_info=joint_information(ty.numpy(),tc),
                   val_total_info=joint_information(vy.numpy(),vc),
                   train_codes=int(len(np.unique(tc))),validation_codes=int(len(np.unique(vc))))
        history.append(row)
        save_json(out/f"ranking-{n}.json",ranking)
        checkpoint=dict(neurons=n,slots=slots,source_sha256=original_hash,
                        review=base["review"],history=history,steps=STEPS,seeds=SEEDS,
                        permutations=PERMUTATIONS,device=str(device),torch_version=str(torch.__version__))
        with (out/f"network-{n}.pt").open("xb") as file:
            torch.save(checkpoint,file)
        print(f'N{n} on {chosen["on"]}  gain {row["reward"]:.5f}  '
              f'train {row["train"]:.5f}  validation {row["validation"]:.5f}  '
              f'null {null95}  cumulative validation {row["val_total_info"]:.5f}  '
              f'{time.monotonic()-start:.1f}s',flush=True)
    if original_hash!=file_hash(path):
        raise ValueError("Source file changed")
    save_json(out/"selection.json",dict(stages=history,train=len(tx),validation=len(vx),
              sizes=[19],checkpoint_sha256=file_hash(out/f"network-{SIZE}.pt"),
              source_sha256=original_hash))


def bitstring(bits):
    return "".join("1" if bit else "0" for bit in bits)


def summarize(rows):
    if not rows:
        raise ValueError("Empty group")
    result = dict(total=len(rows))
    for other,key,individual in (("base","stable","same_bits"),("expected","agree","match_bits")):
        same = np.asarray([[a==b for a,b in zip(s["code"],s[other],strict=True)] for s in rows])
        result[key] = same.cumprod(axis=1).sum(axis=0).tolist()
        result[individual] = same.sum(axis=0).tolist()
    return result


def across(groups,keys,views):
    examples = {}
    for key in keys:
        for record in groups[key]:
            examples.setdefault(anchor(record),[]).append(record)
    if any(len(rows)!=views or len({s["id"] for s in rows})!=views for rows in examples.values()):
        raise ValueError("Incomplete paired set")
    result = dict(total=len(examples),views_each=views)
    for field,col in (("base","stable"),("expected","agree")):
        result[col] = [sum(all(s["code"][:n]==s[field][:n] for s in rows)
                           for rows in examples.values()) for n in range(1,SIZE+1)]
    return result


def describe_stages(history,slots,x,y):
    output = apply_slots(x,slots)[0]
    groups = assigned(y,slots)
    expected = assigned(np.arange(10),slots)
    stats = []
    code = np.zeros(len(y),dtype=np.int64)
    for i,stage in enumerate(history):
        gain = float(conditional_scores(groups[:,i],output[:,i],code))
        code = code*2+output[:,i]
        total = joint_information(y,code)
        targets = pack(expected[:,:i+1])
        unresolved = [[d for d in range(10) if targets[d]==value] for value in np.unique(targets)]
        stats.append(dict(**stage,test=gain,total_info=total,
                          test_codes=int(len(np.unique(code))),target_codes=len(unresolved),
                          unresolved=[a for a in unresolved if len(a)>1],
                          test_on=int(output[:,i].sum())))
    return stats


def check_run(out):
    selection=json.loads((out/"selection.json").read_text(encoding="utf-8"))
    final=out/f"network-{SIZE}.pt"
    if file_hash(final)!=selection["checkpoint_sha256"]:
        raise ValueError("Changed checkpoint")
    slots=load_network(final)
    for n in range(1,SIZE+1):
        previous=load_network(out/f"network-{n}.pt")
        if len(previous)!=n:
            raise ValueError("Incorrect checkpoint width")
        for a,b in zip(previous,slots[:n]):
            if (not torch.equal(a["weights"],b["weights"]) or
                    any(a[key]!=b[key] for key in ("bias","on","off","seed"))):
                raise ValueError("A frozen switch changed")
    return selection,slots


@torch.no_grad()
def evaluate(out):
    selection,slots = check_run(out)
    data = reviewed(out/"review.json")
    saved = torch.load(out/f"network-{SIZE}.pt",weights_only=True,map_location="cpu")
    if saved["review"]!=digest(data) or saved["history"]!=selection["stages"]:
        raise ValueError("Run metadata mismatch")
    raw = load()
    families = {r["id"]:r["family"] for split in ("test","unknown") for r in raw[split]}
    groups = {}
    intended = [bitstring(row) for row in assigned(np.arange(10),slots)]
    for key,items in benchmark(data).items():
        if key=="noise" or not items:
            continue
        x,y = batch(items)
        response,score,loc = apply_slots(x,slots)
        rows = []
        for i,(ident,digit,ink) in enumerate(items):
            rows.append(dict(id=ident,family=families[ident.partition(".")[0]],digit=digit,
                 bits=ink,x=(loc[i]%N).tolist(),y=(loc[i]//N).tolist(),
                 scores=score[i].tolist(),code=bitstring(response[i]),expected=intended[digit]))
        groups[key] = rows
    summary = {}
    for name,rows in groups.items():
        key = "font19" if name.startswith("font") else "center"
        base = {anchor(s):s["code"] for s in groups[key]}
        if len(base)!=len(groups[key]):
            raise ValueError("Repeated font or digit at baseline")
        for s in rows:
            s["base"]=base[anchor(s)]
        summary[name]=summarize(rows)
    shifts = ["center","shift1","shift2"]
    resize = ["resize13","resize16","resize22","resize23"]
    totals = dict(movements=across(groups,shifts,9),
                  sizes=across(groups,["center"]+resize,5),
                  all=across(groups,shifts+resize+["both13","both23"],21))
    if "font19" in groups:
        totals["fonts"]=across(groups,["font19","font13","font23"],3)
    x,y = batch(data["test"])
    stats=describe_stages(saved["history"],slots,x,y.numpy())
    for s in stats:
        print(f'N{s["n"]}  {s["on"]}  test conditional gain {s["test"]:.4f}  '
              f'digit info {s["total_info"]:.4f}   target codes {s["target_codes"]}  '
              f'observed codes {s["test_codes"]}  unresolved {s["unresolved"]}')
    print("Intended codes",intended)
    for key,m in summary.items():
        print(f'{key:10s} {m["total"]} views   stable {m["stable"][-1]}   '
              f'match {m["agree"][-1]}   bits stable {m["same_bits"]}')
    print("Complete",totals)
    save_json(out/"measurements.json",dict(stages=stats,expected=intended,summary=summary,
              complete=totals,checkpoint_sha256=selection["checkpoint_sha256"]))
    save_json(out/"views.json",groups)


@torch.no_grad()
def border_control(groups, slots):
    """Check all saved states independently, then allow windows to cross an edge.

    K-1 blank pixels include every placement that touches the original image.
    Each version uses its own centered output as the stability reference.
    """
    weights = torch.stack([s["weights"] for s in slots])[:,None].double()
    bias = torch.tensor([s["bias"] for s in slots], dtype=torch.float64)
    def peaks(images, padding):
        return torch.cat([F.conv2d(x[:,None], weights, padding=padding).flatten(2).amax(2)
                          for x in images.split(32)]) + bias
    padded = {}
    for key,rows in groups.items():
        x,_ = batch([(s["id"],s["digit"],s["bits"]) for s in rows])
        logits = peaks(x.double(),0)
        np.testing.assert_allclose(logits.sigmoid().numpy(), [r["scores"] for r in rows],
                                   rtol=0, atol=1e-10)
        if [bitstring(row) for row in (logits>=0).tolist()]!=[r["code"] for r in rows]:
            raise ValueError("Stored code differs from checkpoint inference")
        if key.startswith("font"):
            continue
        extra = peaks(x.double(), K-1)
        padded[key] = [dict(s,code=bitstring(bits)) for s,bits in zip(rows,(extra>=0).tolist(),strict=True)]
    center = {anchor(s):s["code"] for s in padded["center"]}
    for rows in padded.values():
        for s in rows:
            s["base"] = center[anchor(s)]
    moves = ["center","shift1","shift2"]
    resize = ["resize13","resize16","resize22","resize23"]
    return dict(padding=K-1, center_changed=sum(s["code"]!=center[anchor(s)] for s in groups["center"]),
                center=summarize(padded["center"]),
                movements=across(padded,moves,9),sizes=across(padded,["center"]+resize,5),
                all=across(padded,moves+resize+["both13","both23"],21))


def report(out):
    from seven_report import render
    selection,slots=check_run(out)
    def read(name):
        return json.loads((out/name).read_text(encoding="utf-8"))
    r=read("measurements.json")
    if r["checkpoint_sha256"]!=selection["checkpoint_sha256"]:
        raise ValueError("Mismatched report")
    r["groups"]=read("views.json")
    r["border"]=border_control(r["groups"],slots)
    for row,s in zip(r["stages"],slots,strict=True):
        ranking=read(f'ranking-{row["n"]}.json')
        if len(ranking)!=511 or ranking[0]["on"]!=s["on"]:
            raise ValueError("Incomplete ranking")
        for candidate in ranking:
            candidate.setdefault("eligible",True)
        row.update(weights=s["weights"].flatten().tolist(),bias=s["bias"],ranking=ranking)
    html=render(r)
    with (out/"Report.html").open("x", encoding="utf-8") as file:
        file.write(html)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path,help="A new folder for the 7-slot experiment")
    parser.add_argument("--source",type=Path,default=ROOT/"runs"/"one-neuron")
    parser.add_argument("--stage",choices=("fit","evaluate","report","all"),default="all")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda" if torch.cuda.is_available() else "cpu")
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    if args.stage in ("fit","all"):
        fit(args.source,args.out,torch.device(args.device))
    if args.stage in ("evaluate","all"):
        evaluate(args.out)
    if args.stage in ("report","all"):
        report(args.out)

