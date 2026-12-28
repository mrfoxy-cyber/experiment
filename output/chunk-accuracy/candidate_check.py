"""Verify a proposed digit with frozen stroke readers and one-vs-rest detectors."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

import chunk_unknown as u
from chunk_unknown import b, ca, UNKNOWN
import native
import specialist_links as links


SPECIALISTS = b.HERE/"run/specialists"
MIN_STROKE = .95
TOP = 4
DEFAULT_RULE = "two_view"
DIRECT_CUTOFF = .999
HIGH_CUTOFF = .99
STANDARD_CUTOFF = .90
MIN_CONFIRM = .75
VOTE_RATIO = 10
DUAL_STROKE = .95
DUAL_VOTE = .99
CUTOFF = .99
AMBIGUITY_CUTOFF = .95
AMBIGUOUS = -2
NO, YES = 0, 1


class Evidence(NamedTuple):
    strokes: torch.Tensor       # [image, digit], mean softmax
    detectors: torch.Tensor     # [image, size, digit], independent sigmoid scores

    def candidates(self):
        return self.strokes.argsort(dim=1, descending=True, stable=True)[:, :TOP]

    def votes(self):
        digits = self.candidates()
        return self.detectors.gather(2, digits[:,None].expand(-1,2,-1))


def load(device="cpu"):
    detectors, _ = links.lock(b.HERE/"run", SPECIALISTS)
    return nn.ModuleDict(dict(strokes=u.load(device), detectors=nn.ModuleList(detectors))
                         ).to(device).requires_grad_(False).eval()


@torch.inference_mode()
def detector_scores(model, images, *, sizes=(28,56)):
    """Run only the detector sizes requested by the current decision."""
    device = next(model["detectors"].parameters()).device
    original = native.frame(images)
    readings = []
    for size in sizes:
        if size not in (28,56):
            raise ValueError("Detector views must be 28 or 56 pixels")
        view = original if size == 28 else F.interpolate(
            original[:,None], scale_factor=2, mode="bilinear", align_corners=False)[:,0]
        grid = native.grid(view).to(device)
        batches = []
        for x, g in zip(view.to(device).split(b.BATCH), grid.split(b.BATCH), strict=True):
            batches.append(torch.stack([det(x,g) for det in model["detectors"]], dim=1))
        readings.append(torch.cat(batches).double().sigmoid())
    return torch.stack(readings,dim=1)


@torch.inference_mode()
def inspect(model, images):
    """Full diagnostic scores for comparing rules. Use predict for routed inference."""
    probs = u.scores(model["strokes"], images)
    return Evidence(probs, detector_scores(model, images))


def sole_vote(digits, votes, cutoff):
    """Require the same single qualifying digit on each of the two views."""
    yes = votes >= cutoff
    both = yes.all(1)
    unique = (yes.sum(2) == 1).all(1) & both.any(1)
    endorsed = digits.gather(1, both.long().argmax(1,keepdim=True)).squeeze(1)
    return endorsed.masked_fill(~unique, UNKNOWN)


def competing_digits(detectors):
    """Count each digit once even if both views give it a strong Yes."""
    return detectors.amax(dim=1) >= AMBIGUITY_CUTOFF


def mark_ambiguity(labels, detectors):
    return labels.masked_fill(competing_digits(detectors).sum(1) >= 2, AMBIGUOUS)


def score_bands(best):
    """Direct answer, three confirmation bands, and automatic abstention."""
    direct = best > DIRECT_CUTOFF
    high = (best >= HIGH_CUTOFF) & ~direct
    standard = (best >= STANDARD_CUTOFF) & (best < HIGH_CUTOFF)
    strong = (best >= MIN_CONFIRM) & (best < STANDARD_CUTOFF)
    return direct, high, standard, strong, best < MIN_CONFIRM


def ratio_vote(detectors):
    """Return each view's winner if it outscores every rival by at least 10x."""
    scores, digits = detectors.topk(2, dim=-1)
    leader, rival = scores.unbind(-1)
    clear = (leader > 0) & (leader >= VOTE_RATIO * rival)
    return digits[...,0].masked_fill(~clear, AMBIGUOUS)


def joint_vote(detectors):
    """Both views must independently give the same digit a Yes."""
    small, large = ratio_vote(detectors).unbind(1)
    return large.masked_fill(small != large, AMBIGUOUS)


def cascade(strokes, second, rule="cascade", *, large_only=None, small_only=None):
    """Route by score. Live inference can omit the small view for high scores."""
    if rule == "two_view":
        first, best = u.decide(strokes, 0)
        direct, high, standard, strong, _ = score_bands(best)
        labels = first.masked_fill(~direct, AMBIGUOUS)
        high_ids = torch.where(high)[0]
        if high_ids.numel():
            cached = second(high_ids) if large_only is None else None
            votes = large_only(high_ids) if cached is None else cached[:,1]
            if votes.shape != (len(high_ids),10) or not torch.isfinite(votes).all():
                raise ValueError("Invalid 56 x 56 detector scores")
            guess = first[high_ids]
            accepted = ratio_vote(votes) == guess
            # Only a strong 56 x 56 score can make the extra detector pass useful.
            retry = ~accepted & (best[high_ids] > DUAL_STROKE) & (votes.gather(1,guess[:,None])[:,0] > DUAL_VOTE)
            if retry.any():
                if cached is not None:
                    small = cached[retry,0]
                elif small_only is not None:
                    small = small_only(high_ids[retry])
                else:
                    small = second(high_ids[retry])[:,0]
                if small.shape != (len(guess[retry]),10) or not torch.isfinite(small).all():
                    raise ValueError("Invalid 28 x 28 detector scores")
                accepted[retry] = small.gather(1,guess[retry,None])[:,0] > DUAL_VOTE
            labels[high_ids] = guess.masked_fill(~accepted, AMBIGUOUS)
        ids = torch.where(standard | strong)[0]
    else:
        labels, best = u.decide(strokes, CUTOFF)
        ids = torch.where((labels == UNKNOWN) & (best > .1))[0]
    if ids.numel():
        ev = Evidence(strokes[ids], second(ids))
        if ev.detectors.shape != (len(ids),2,10) or not torch.isfinite(ev.detectors).all():
            raise ValueError("Invalid detector scores")
        if rule == "two_view":
            # A detector can confirm the first digit, never replace it.
            guess = first[ids]
            support = ev.detectors.gather(2,guess[:,None,None].expand(-1,2,1)).squeeze(2)
            dual = (best[ids] > DUAL_STROKE) & (support > DUAL_VOTE).all(1)
            accepted = (joint_vote(ev.detectors) == guess) | dual
            labels[ids] = guess.masked_fill(~accepted, AMBIGUOUS)
        else:
            winner = sole_vote(ev.candidates(), ev.votes(), CUTOFF)
            labels[ids] = mark_ambiguity(winner, ev.detectors)
    return labels


def agreement(evidence):
    """Require the stroke winner at both sizes, with no other positive detector."""
    first, _ = u.decide(evidence.strokes, CUTOFF)
    detectors = evidence.detectors
    leader = first.clamp_min(0)[:,None,None].expand(-1,2,1)
    support = detectors.gather(2,leader).squeeze(2)
    alone = (detectors >= .5).sum(2) == 1
    accepted = ((support >= CUTOFF) & alone).all(1)
    return mark_ambiguity(first.masked_fill(~accepted, UNKNOWN), detectors)


def decisions(evidence):
    """Compare all rules on saved evidence, without changing any training weights."""
    base, score = u.decide(evidence.strokes)
    if (evidence.detectors.shape != (len(base),2,10) or not torch.isfinite(evidence.detectors).all()
            or (evidence.detectors < 0).any() or (evidence.detectors > 1).any()):
        raise ValueError("Expected two finite scores in [0,1] per digit")
    digits, votes = evidence.candidates(), evidence.votes()
    endorsed = sole_vote(digits, votes, .5)
    first = digits[:,0]
    confirmed = first == endorsed
    use = (base == UNKNOWN) & (score > .1)
    return dict(two_view=cascade(evidence.strokes, lambda ids: evidence.detectors[ids], "two_view"),
                cascade=cascade(evidence.strokes, lambda ids: evidence.detectors[ids]),
                agreement=agreement(evidence),
                original=base,
                override=torch.where(use, endorsed, base),
                confirmed=torch.where(confirmed & (score >= MIN_STROKE), first, base),
                strict=torch.where(confirmed & (score >= .995) & (votes[:,:,0] >= .75).all(1)
                                   & (votes[:,:,1:] <= .25).all((1,2)), first, base))


@torch.inference_mode()
def predict(model, images, rule=DEFAULT_RULE):
    """Return a digit, -1 for Unknown or -2 for Ambiguous."""
    if rule in ("two_view", "cascade"):
        strokes = u.scores(model["strokes"], images)
        batch = torch.as_tensor(images)
        def second(ids, sizes=(28,56)):
            return detector_scores(model, batch[ids.to(batch.device)], sizes=sizes)
        return cascade(strokes, second, rule, large_only=lambda ids: second(ids,(56,))[:,0],
                       small_only=lambda ids: second(ids,(28,))[:,0])
    return decisions(inspect(model, images))[rule]


def checks(evidence, rule=DEFAULT_RULE):
    """A signed answer for each of the ten possible questions about each image."""
    decision = decisions(evidence)[rule]
    digits = torch.arange(10, device=decision.device)
    answers = (decision[:,None] == digits).long()
    if rule in ("two_view", "cascade", "agreement"):
        return torch.where(decision[:,None] < 0, decision[:,None], answers)
    # Even when the digit is unknown, both detectors can rule out a remote
    # alternative. Never reject a finalist just because it lost the vote.
    outside = torch.ones_like(answers, dtype=torch.bool)
    outside.scatter_(1, evidence.candidates(), False)
    ruled_out = outside & (evidence.strokes < .001) & (evidence.detectors <= .25).all(1)
    return answers.masked_fill((decision[:,None] == UNKNOWN) & ~ruled_out, UNKNOWN)


def _target(digit, device, shape):
    target = torch.as_tensor(digit, device=device)
    if (target.dtype == torch.bool or target.is_floating_point() or target.is_complex()
            or (target.ndim and target.shape != shape)
            or (target < 0).any() or (target > 9).any()):
        raise ValueError("Use a digit 0–9 or one digit per image")
    return target.long()


def check(evidence, digit, rule=DEFAULT_RULE):
    """Ask about one digit or one proposed digit per image."""
    target = _target(digit, evidence.strokes.device, evidence.strokes.shape[:1])
    answers = checks(evidence, rule)
    return answers.gather(1, target.expand(len(answers))[:,None])[:,0]


def is_digit(model, images, digit, rule=DEFAULT_RULE):
    """Return 1 for Yes, 0 for No, -1 for Unknown or -2 for Ambiguous."""
    if rule in ("two_view", "cascade"):
        labels = predict(model, images, rule)
        target = _target(digit, labels.device, labels.shape)
        return torch.where(labels < 0, labels, (labels == target).long())
    return check(inspect(model, images), digit, rule)
