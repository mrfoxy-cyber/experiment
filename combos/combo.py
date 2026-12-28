"""One shared switch. Candidate connections compete for a useful digit split."""

import numpy as np
import torch
from torch.nn import functional as F

SIDE, K = 25, 7
N = SIDE - K + 1
SEEDS = (183, 184)
STEPS = 600
LR = 0.035
BATCH_PER_DIGIT = 4


def assignments():
    """The two orders of an unordered split have masks m and 1023-m."""
    masks = torch.arange(1,1023)
    return ((masks[:,None] >> torch.arange(10)) & 1).bool()


def patches(images):
    if images.ndim!=3 or images.shape[1:]!=(SIDE,SIDE):
        raise ValueError("Expected N binary 25 by 25 images")
    return images.unfold(1,K,1).unfold(2,K,1).reshape(len(images),N*N,K*K)


def entropy(p):
    p = np.clip(np.asarray(p,dtype=np.float64),0.,1.)
    return -(p*np.log2(np.maximum(p,1e-300))+(1-p)*np.log2(np.maximum(1-p,1e-300)))


def mi_counts(hits, false, pos, neg):
    """I(group; switch) in bits. The prior code is empty for neuron one."""
    n = pos + neg
    value = entropy((hits+false)/n) - (pos*entropy(hits/pos)+neg*entropy(false/neg))/n
    return np.clip(value,0.,1.)


def information(group, response):
    g,r = np.asarray(group,bool),np.asarray(response,bool)
    if g.shape!=r.shape or g.ndim!=1:
        raise ValueError("Expected paired binary vectors")
    if not g.any() or g.all():
        return 0.
    return float(mi_counts((g&r).sum(), (~g&r).sum(), g.sum(), (~g).sum()))


def calibrate(scores, target):
    """One exact threshold sweep per candidate, over training images only.

    Equal activations cannot be split. For an oriented target, require a
    higher firing rate on the intended ON side. Prefer a wider gap on ties.
    """
    s = np.asarray(scores,np.float64)
    t = np.asarray(target,bool)
    if s.shape!=t.shape or s.ndim!=2 or not np.isfinite(s).all():
        raise ValueError("Expected finite scores and paired targets")
    pos = t.sum(1,keepdims=True)
    neg = t.shape[1]-pos
    if np.any((pos==0)|(neg==0)):
        raise ValueError("Both sides must be represented")
    order = np.argsort(-s,axis=1,kind="stable")
    values = np.take_along_axis(s,order,axis=1)
    hits = np.take_along_axis(t,order,axis=1).cumsum(1)[:,:-1]
    false = np.arange(1,s.shape[1])[None,:] - hits
    gaps = values[:,:-1]-values[:,1:]
    valid = (gaps>0) & (hits*neg>false*pos)
    bits = np.where(valid,mi_counts(hits,false,pos,neg),-1.)
    best = bits.max(1,keepdims=True)
    pick = np.where(bits>=best-1.e-12,gaps,-1).argmax(1)
    rows = np.arange(len(s))
    cut = (values[rows,pick]+values[rows,pick+1])/2
    # In a degenerate case an all-OFF switch carries zero bits.
    cut = np.where(best[:,0]<0,values[:,0]+1.,cut)
    width = np.where(best[:,0]<0,0.,gaps[rows,pick])
    return cut,best[:,0].clip(min=0),width


def soft_entropy(p):
    p = p.clamp(1.e-6,1.-1.e-6)
    return -(p*p.log2()+(1.-p)*(1.-p).log2())


def soft_information(logits, groups):
    """Differentiable estimate of I(G;B) for a stochastic sigmoid switch."""
    p = logits.sigmoid()
    mass = groups.mean(1)
    on = (p*groups).mean(1)/mass
    off = (p*(1-groups)).mean(1)/(1-mass)
    return soft_entropy(p.mean(1))-mass*soft_entropy(on)-(1-mass)*soft_entropy(off)


def peak_logits(x,w,b):
    """Independent 49-weight filters. Only the winning windows get gradients."""
    with torch.no_grad():
        flat = x.reshape(-1,K*K)
        chosen = (w @ flat.T).reshape(len(w),len(x),N*N).argmax(-1)
        local = x[torch.arange(len(x),device=x.device)[None,:],chosen]
    return (w[:,None,:]*local).sum(2)+b[:,None]


def digit_batches(y,steps,seed):
    # The same sequence of equally represented digits for every candidate.
    gen = torch.Generator().manual_seed(seed+6000)
    ids = [torch.where(y==d)[0] for d in range(10)]
    if not all(len(g)>0 for g in ids):
        raise ValueError("Missing a training digit")
    return torch.cat([g[torch.randint(len(g),(steps,BATCH_PER_DIGIT),generator=gen)]
                      for g in ids],dim=1)


def fit_candidates(x, y, groups, seed, device, steps=STEPS):
    """Fits independent alternatives for a single slot, with identical starts."""
    dims = len(groups)
    rng = torch.Generator().manual_seed(seed)
    start = torch.randn(K*K,generator=rng)*0.02
    w = (start-start.mean()).repeat(dims,1).to(device).requires_grad_(True)
    b = torch.zeros(dims,device=device,requires_grad=True)
    opt = torch.optim.Adam([w,b],lr=LR)
    batches = digit_batches(y,steps,seed).to(device)
    target = groups.float().repeat_interleave(BATCH_PER_DIGIT,dim=1).to(device)
    for step,ids in enumerate(batches):
        logits = peak_logits(x[ids],w,b)
        # Cross-entropy sets the orientation and supplies a gradient near an
        # uninformative switch. The information term is symmetric under inversion.
        polarity = F.binary_cross_entropy_with_logits(logits,target,reduction="none").mean(1)
        reward = soft_information(logits,target)
        loss = (polarity - reward).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            w.sub_(w.mean(1,keepdim=True))
    if not torch.isfinite(w).all():
        raise ValueError("Non-finite filter weight")
    return w.detach().cpu().double()


@torch.no_grad()
def all_scores(images,w):
    """Score in float64 on CPU, chunked to avoid storing all activation maps."""
    x = patches(images).double()
    return torch.cat([(w @ piece.flatten(0,1).T).reshape(len(w),len(piece),N*N).amax(2)
                      for piece in x.split(16)],dim=1).numpy()


@torch.no_grad()
def predict(images,weights,bias):
    """Frozen one-neuron inference on raw pixels. No target, name, or size input."""
    values = patches(images).double() @ torch.as_tensor(weights,dtype=torch.float64).flatten()
    logits,index = values.max(1)
    logits = logits + float(bias)
    return logits>=0,logits.sigmoid(),index


def search(train_x,train_y,val_x,val_y,device,seeds=SEEDS,steps=STEPS):
    if not set(val_y.tolist())==set(range(10)):
        raise ValueError("Expected every validation digit")
    groups = assignments()
    targets = groups[:,train_y].numpy()
    x = patches(train_x).to(device)
    winners = {}
    for seed in seeds:
        for i in range(0,len(groups),1022 if device.type=="cuda" else 128):
            trial = groups[i:i+(1022 if device.type=="cuda" else 128)]
            w = fit_candidates(x,train_y,trial,seed,device,steps)
            values = all_scores(train_x,w)
            cuts, information_bits, gaps = calibrate(values,targets[i:i+len(w)])
            for j in range(len(w)):
                mask = i+j+1
                key = min(mask,1023-mask)
                margin = float(gaps[j])/max(float(w[j].norm()),1e-9)
                merit = (round(float(information_bits[j]),12),margin)
                if key not in winners or merit>winners[key][0]:
                    winners[key]=(merit,mask,seed,w[j].clone(),float(cuts[j]),float(information_bits[j]))
        print(f"Finished seed {seed}, {len(winners)} distinct splits",flush=True)
    # Choose the orientation and start within each partition using training only.
    ordered = [winners[i] for i in range(1,512)]
    val_scores = all_scores(val_x,torch.stack([row[3] for row in ordered]))
    ranking = []
    for idx,(_,mask,seed,weight,cut,tr) in enumerate(ordered):
        y = groups[mask-1,val_y].numpy()
        predicted = val_scores[idx]>=cut
        val = information(y,predicted)
        on = torch.where(groups[mask-1])[0].tolist()
        ranking.append(dict(on=on,train=tr,validation=val,reward=min(tr,val),
                            seed=seed,mask=mask,
                            validation_agreement=float((predicted==y).mean())))
    ranking.sort(key=lambda t:(-round(t["reward"],12),-round(t["train"],12),t["mask"]))
    best = ranking[0]
    _,mask,seed,w,cut,_ = winners[min(best["mask"],1023-best["mask"])]
    for images,labels,key in ((train_x,train_y,"train"),(val_x,val_y,"validation")):
        actual = predict(images,w,-cut)[0].numpy()
        expected = groups[mask-1,labels].numpy()
        if abs(information(expected,actual)-best[key])>1.e-10:
            raise ArithmeticError("Winner was not reproduced at the selected threshold")
    return dict(weights=w.reshape(K,K).contiguous(),bias=-cut,on=best["on"],
                off=[i for i in range(10) if i not in best["on"]],seed=seed,
                bits=best["reward"],size=K,steps=steps,seeds=list(seeds)),ranking
