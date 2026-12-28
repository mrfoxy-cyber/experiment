"""Grow seven frozen switches with a reward for consistent groups across views."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from combo import (K, N, SEEDS, STEPS, BATCH_PER_DIGIT, LR, assignments,
                   digit_batches, mi_counts, patches, peak_logits, predict)
from growth import (SIZE, PERMUTATIONS, check_run, conditional_scores, evaluate,
                    file_hash, joint_information, signature, soft_conditional,
                    validate_slots)
from lab import ROOT, batch, digest, reviewed, save_json
from parts_bench import development, _shifts, source_id

VIEWS = 21


def paired(data, split):
    """First row is centered. Other rows reuse the benchmark's perturbation rules."""
    groups = development(data, split)
    for h in (13,23):
        groups[f"both{h}"] = _shifts(groups[f"resize{h}"], 1)
    order = [(s[0],s[1]) for s in groups["center"]]
    n = len(order)
    records = [s for rows in groups.values() for s in rows]
    if ([(source_id(s[0]),s[1]) for s in records]!=order*VIEWS
            or len({s[0] for s in records})!=n*VIEWS):
        raise ValueError("Missing or misaligned development views")
    x,y = batch(records)
    return x.reshape(VIEWS,n,*x.shape[1:]),y[:n]


def score_views(scores,cuts,targets,prior):
    """Keep the original conditional gain. One unstable source costs one vote."""
    states = scores>=np.asarray(cuts)[:,None,None]
    center = states[:,0]
    gain = conditional_scores(targets,center,prior)
    stable = np.all(states==center[:,None,:],axis=1).mean(1)
    return center,gain,stable


def calibrate_views(scores,targets,prior):
    """Exact sweep over center, min and max scores per drawing. Train only.

    A source is unstable when min < cut <= max. Only a centered score
    crossing can change group information. Only the extrema change stability.
    """
    s = np.asarray(scores,np.float64)
    t = np.asarray(targets,bool)
    prior = np.asarray(prior)
    if (s.ndim!=3 or s[:,0].shape!=t.shape or prior.shape!=(s.shape[2],)
            or not np.isfinite(s).all()):
        raise ValueError("Invalid trial scores")
    count,n = t.shape
    pos = t.sum(1,keepdims=True)
    if ((pos==0)|(pos==n)).any():
        raise ValueError("Need both sides of each group")
    center = s[:,0]
    rows = np.arange(count)[:,None]
    delta = np.zeros_like(center)
    for code in np.unique(prior):
        ids = np.flatnonzero(prior==code)
        if len(ids)<2:
            continue
        ix = ids[np.argsort(-center[:,ids],axis=1,kind="stable")]
        local = t[rows,ix]
        yes = local.sum(1,keepdims=True)
        no = len(ids)-yes
        tp = local.cumsum(1)
        fp = np.arange(1,len(ids)+1)-tp
        values = mi_counts(tp,fp,np.maximum(yes,1),np.maximum(no,1))
        values[(yes*no).ravel()==0] = 0.
        delta[rows,ix] = np.diff(values,axis=1,prepend=0.)*(len(ids)/n)
    events = np.concatenate((center,s.max(1),s.min(1)),axis=1)
    order = np.argsort(-events,axis=1,kind="stable")
    values = events[rows,order]
    gaps = values[:,:-1]-values[:,1:]
    event = order[:,:-1]
    central = event<n
    index = event%n
    gains = (delta[rows,index]*central).cumsum(1).clip(0,1)
    hits = (t[rows,index]&central).cumsum(1)
    oriented = hits*n>central.cumsum(1)*pos
    unstable = np.where(central,0,np.where(event<2*n,1,-1)).cumsum(1)
    stable = (n-unstable)/n
    valid = (gaps>0)&oriented
    merit = np.where(valid,gains*stable,-1.)
    keep = valid & (merit>=merit.max(1,keepdims=True)-1e-12)
    high = np.where(keep,gains,-1.).max(1,keepdims=True)
    pick = np.where(keep & (gains>=high-1e-12),gaps,-1.).argmax(1)
    r = rows[:,0]
    good = valid.any(1)
    cut = (values[r,pick]+values[r,pick+1])/2
    cuts = np.where(good,cut,values[:,0]+1.)
    return (cuts,np.where(good,gains[r,pick],0.),
            np.where(good,stable[r,pick],1.),np.where(good,gaps[r,pick],0.))


def bank(images,device):
    return patches(images.flatten(0,1)).to(device).view(len(images),images.shape[1],N*N,K*K)


@torch.no_grad()
def all_views(x,weights):
    """Use float64 and bounded batches for selected thresholds and hard states."""
    w = weights.reshape(len(weights),K*K).to(x.device,torch.float64)
    result = []
    for z in x.flatten(0,1).split(32):
        dot = w @ z.flatten(0,1).double().T
        result.append(dot.view(len(w),len(z),-1).amax(2))
    return torch.cat(result,1).view(len(w),x.shape[0],x.shape[1]).cpu().numpy()


def candidates(x,y,groups,prior,seed,steps):
    """Learn a group on paired images and penalize changes in firing probability."""
    device = x.device
    rng = torch.Generator().manual_seed(seed)
    start = torch.randn(K*K,generator=rng)*0.02
    w = (start-start.mean()).repeat(len(groups),1).to(device).requires_grad_(True)
    b = torch.zeros(len(groups),device=device,requires_grad=True)
    opt = torch.optim.Adam([w,b],lr=LR)
    ids = digit_batches(y,steps,seed)
    views = torch.randint(1,x.shape[0],ids.shape,generator=rng).to(device)
    ids = ids.to(device)
    target = groups.float().repeat_interleave(BATCH_PER_DIGIT,dim=1).to(device)
    cells = F.one_hot(torch.from_numpy(np.unique(prior,return_inverse=True)[1]).long()).float().to(device)
    for ix,v in zip(ids,views):
        images = torch.cat((x[0,ix],x[v,ix]))
        z,z2 = peak_logits(images,w,b).chunk(2,dim=1)
        group_loss = (F.binary_cross_entropy_with_logits(z,target,reduction="none")
                      +F.binary_cross_entropy_with_logits(z2,target,reduction="none")).mean(1)*0.5
        change = (z.sigmoid()-z2.sigmoid()).square().mean(1)
        information = soft_conditional(z,target,cells[ix])
        opt.zero_grad(set_to_none=True)
        (group_loss+change-information).sum().backward()
        opt.step()
        with torch.no_grad():
            w.sub_(w.mean(1,keepdim=True))
    if not torch.isfinite(w).all():
        raise ArithmeticError("Invalid learned weights")
    return w.detach().cpu().double()


def shuffled95(groups, labels, responses, prior, eligible, train_scores, stability, seed):
    """The stability factor is unchanged by shuffling digit labels."""
    rng = np.random.default_rng(seed)
    y = np.broadcast_to(np.asarray(labels),(PERMUTATIONS,len(prior))).copy()
    for c in np.unique(prior):
        ids = np.where(prior==c)[0]
        if len(ids)>1:
            y[:,ids] = rng.permuted(y[:,ids],axis=1)
    targets = np.asarray(groups)[eligible][:,y]
    gain = conditional_scores(targets,responses[eligible,None,:],prior)
    scores = gain*stability[eligible,None]
    maxima = np.minimum(train_scores[eligible,None],scores).max(0)
    return float(np.quantile(maxima,.95,method="higher"))

def select(tx,ty,vx,vy,tc,vc,used,steps=STEPS,seeds=SEEDS):
    groups = assignments()
    targets = groups[:,ty].numpy()
    chunk = 1022 if tx.device.type=="cuda" else 128
    winners = {}
    for seed in seeds:
        for i in range(0,len(groups),chunk):
            block = groups[i:i+chunk]
            w = candidates(tx,ty,block,tc,seed,steps)
            scores = all_views(tx,w)
            cuts,gain,stable,gaps = calibrate_views(scores,targets[i:i+len(block)],tc)
            _,actual,retained = score_views(scores,cuts,targets[i:i+len(block)],tc)
            np.testing.assert_allclose(gain,actual,atol=1.e-10,rtol=0.)
            np.testing.assert_array_equal(stable,retained)
            for j in range(len(block)):
                mask = i+j+1
                key = signature(mask)
                tr = float(actual[j])
                rate = float(stable[j])
                margin = float(gaps[j])/max(float(w[j].norm()),1e-9)
                merit = (round(tr*rate,12),round(tr,12),margin)
                if key not in winners or merit>winners[key][0]:
                    winners[key] = (merit,mask,seed,w[j].clone(),float(cuts[j]),tr,rate)
    ordered = [winners[i] for i in range(1,512)]
    masks = np.array([a[1] for a in ordered])
    scores = all_views(vx,torch.stack([a[3] for a in ordered]))
    targets = groups[masks-1][:,vy].numpy()
    responses,validation,stability = score_views(scores,[a[4] for a in ordered],targets,vc)
    rows = []
    for idx,(_,mask,seed,_,_,tr,rate) in enumerate(ordered):
        val = float(validation[idx])
        share = float(stability[idx])
        rows.append(dict(on=torch.where(groups[mask-1])[0].tolist(),mask=mask,seed=seed,
                         train=tr,validation=val,train_stable=rate,validation_stable=share,
                         train_score=tr*rate,validation_score=val*share,reward=min(tr*rate,val*share),
                         eligible=signature(mask) not in used,
                         validation_agreement=float((responses[idx]==targets[idx]).mean())))
    rows.sort(key=lambda t:(not t["eligible"],-round(t["reward"],12),
                             -round(t["train_score"],12),t["mask"]))
    best = rows[0]
    _,mask,seed,w,cut,_,_ = winners[signature(best["mask"])]
    chosen = dict(weights=w.reshape(K,K).contiguous(),bias=-cut,on=best["on"],seed=seed,
                  off=[j for j in range(10) if j not in best["on"]])
    eligible = np.array([i not in used for i in range(1,512)])
    null = shuffled95(groups[masks-1].numpy(),vy.numpy(),responses,vc,eligible,
                      np.array([s[5]*s[6] for s in ordered]),stability,900+len(used))
    return chosen,rows,null


def verify_switch(images,y,prior,slot,best,name):
    """Independently replay the selected filter on CPU before freezing it."""
    state = torch.cat([predict(part,slot["weights"],slot["bias"])[0]
                       for part in images.flatten(0,1).split(64)]).view(len(images),-1).numpy()
    gain = float(conditional_scores(np.isin(y.numpy(),slot["on"]),state[0],prior))
    fraction = (state==state[0]).all(0).mean()
    if abs(gain-best[name])>1e-10 or fraction!=best[name+"_stable"]:
        raise ArithmeticError("Selected weights do not reproduce the reward")
    return prior*2+state[0]


def fit(source,out,device):
    if out.exists():
        raise FileExistsError("Use a new folder to keep previous experiments intact")
    start = time.monotonic()
    # Read only the original review and its digest, never the older winners.
    data = reviewed(source/"review.json")
    tx,ty = paired(data,"train")
    vx,vy = paired(data,"validation")
    out.mkdir(parents=True)
    with (out/"review.json").open("xb") as file:
        file.write((source/"review.json").read_bytes())
    print(f"{len(ty)} train and {len(vy)} validation, {VIEWS} views each. Device {device}.",flush=True)
    tbank,vbank = bank(tx,device),bank(vx,device)
    tc,vc = np.zeros(len(ty),dtype=np.int64),np.zeros(len(vy),dtype=np.int64)
    slots,history,used = [],[],set()
    for n in range(1,SIZE+1):
        chosen,ranking,null = select(tbank,ty,vbank,vy,tc,vc,used)
        best = ranking[0]
        if best["on"]!=chosen["on"] or not best["eligible"]:
            raise ValueError("Inconsistent winner")
        tc = verify_switch(tx,ty,tc,chosen,best,"train")
        vc = verify_switch(vx,vy,vc,chosen,best,"validation")
        slots.append(chosen)
        validate_slots(slots)
        used.add(signature(best["mask"]))
        row = dict(n=n,**best,off=chosen["off"],null95=null,
                   train_total_info=joint_information(ty.numpy(),tc),
                   val_total_info=joint_information(vy.numpy(),vc),
                   train_codes=int(len(np.unique(tc))),validation_codes=int(len(np.unique(vc))))
        history.append(row)
        save_json(out/f"ranking-{n}.json",ranking)
        checkpoint=dict(neurons=n,slots=slots,review=digest(data),history=history,
                        steps=STEPS,seeds=SEEDS,permutations=PERMUTATIONS,
                        views=VIEWS,objective="centered conditional MI x unchanged fraction",
                        device=str(device),torch_version=str(torch.__version__))
        with (out/f"network-{n}.pt").open("xb") as file:
            torch.save(checkpoint,file)
        print(f'N{n} on {chosen["on"]}  reward {best["reward"]:.5f}  '
              f'train {best["train"]:.5f} x {best["train_stable"]:.3f}  '
              f'val {best["validation"]:.5f} x {best["validation_stable"]:.3f}  '
              f'null {null:.5f}  {time.monotonic()-start:.1f}s',flush=True)
    save_json(out/"selection.json",dict(stages=history,train=len(ty),validation=len(vy),
              sizes=[13,16,19,22,23],views=VIEWS,objective=checkpoint["objective"],
              checkpoint_sha256=file_hash(out/f"network-{SIZE}.pt")))
    check_run(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path,help="Fresh output folder for the stability experiment")
    parser.add_argument("--source",type=Path,default=ROOT/"runs"/"seven-neurons")
    parser.add_argument("--stage",choices=("fit","evaluate","report","all"),default="all")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    if args.stage in ("fit","all"):
        fit(args.source,args.out,torch.device(args.device))
    if args.stage in ("evaluate","all"):
        evaluate(args.out)
        from transfer import compare
        save_json(args.out/"transfer.json",compare(args.source,args.out))
    if args.stage in ("report","all"):
        from stable_results import report
        report(args.source,args.out)


if __name__=="__main__":
    main()
