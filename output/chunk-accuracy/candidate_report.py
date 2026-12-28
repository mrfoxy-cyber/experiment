"""Export an offline verifier and audit every digit query against the saved runs."""
import base64
import json
from pathlib import Path

import numpy as np
import torch

# Import this folder's drawing helpers before benchmark adds the older MNIST
# directory (which contains a different unknown_report.py) to the search path.
from unknown_report import digits, encode, gray_png, head_weights
import candidate_check as cc
import candidate_score as score
from candidate_check import ca, b, u


def binary_metrics(answers, truth):
    match = torch.arange(10)[None,:] == truth[:,None]
    return dict(yes=int((answers==cc.YES).sum()), no=int((answers==cc.NO).sum()),
                unknown=int((answers==cc.UNKNOWN).sum()),
                ambiguous=int((answers==cc.AMBIGUOUS).sum()),
                false_yes=int(((answers==cc.YES) & ~match).sum()),
                false_no=int(((answers==cc.NO) & match).sum()))


def detector_weights(net):
    return dict(rules=net.base.rules,
                weights={k:v.flatten().tolist() for k,v in net.state_dict().items()})


@torch.no_grad()
def build(out, archive, device="cpu"):
    info = b.read(out/"results.json")
    val = b.read(out/"validation.json")
    if (b.digest(archive) != b.CHECKSUM or b.digest(out/"validation.json") != info["validation"]
            or b.digest(out/"predictions.npz") != info["predictions"]
            or val["sources"] != [b.digest(d/"selection.json") for d in (u.SOURCE,cc.SPECIALISTS)]):
        raise ValueError("Changed inputs or results")
    model = cc.load(device)
    with np.load(archive, allow_pickle=False) as data, np.load(out/"predictions.npz") as p:
        truth = torch.from_numpy(p["truth"])
        np.testing.assert_array_equal(data["y_test"],truth.numpy())
        ev = cc.Evidence(torch.from_numpy(p["strokes"]),torch.from_numpy(p["detectors"]))
        if score.summarize(ev,truth) != info["rows"]:
            raise ValueError("The original comparison did not replay")
        decisions = cc.decisions(ev)
        for name in info["rows"]:
            np.testing.assert_array_equal(decisions[name].numpy(),p[name])
        # Replay the conditional path from pixels. No detector work is needed
        # on images accepted by stage one. The historical archive has both
        # sets of scores for every image, for comparisons with the older rules.
        index = b.split()[1]
        validation = cc.predict(model, data["x_train"][index],"cascade").cpu()
        live = cc.predict(model,data["x_test"],"cascade").cpu()
        torch.testing.assert_close(live,decisions["cascade"])
        current = cc.predict(model,data["x_test"]).cpu()
        torch.testing.assert_close(current,decisions["two_view"])
        current_val = cc.predict(model,data["x_train"][index]).cpu()
        queries = cc.checks(ev)
        best, first = ev.strokes.max(1)
        direct, high, standard, strong, _ = cc.score_bands(best)
        referred = high | standard | strong
        winner = torch.where(high, cc.ratio_vote(ev.detectors[:,1]), cc.joint_vote(ev.detectors))
        rival = referred & (winner >= 0) & (current == cc.AMBIGUOUS)
        dual = referred & (winner != first) & (current >= 0)
        retry = high & (winner != first) & (best > cc.DUAL_STROKE) & (
            ev.detectors[:,1].gather(1, first[:,None])[:,0] > cc.DUAL_VOTE)
        conflict = torch.where(high & ~retry, (ev.detectors[:,1] >= cc.AMBIGUITY_CUTOFF).sum(1) >= 2,
                               cc.competing_digits(ev.detectors).sum(1) >= 2)
        with (out/"two_view.npz").open("wb") as file:
            np.savez_compressed(file,truth=truth.numpy(),decision=current.numpy(),
                                answers=queries.numpy(),validation=current_val.numpy(),forwarded=referred.numpy())
        summary = dict(default=cc.DEFAULT_RULE,direct_above=cc.DIRECT_CUTOFF,require_original=True,
                       high_from=cc.HIGH_CUTOFF,high_ratio_views=[56],lower_ratio_views=[28,56],
                       dual_stroke_above=cc.DUAL_STROKE,dual_both_views_above=cc.DUAL_VOTE,
                       extra_small_checks=int(retry.sum()),dual_confirmations=int(dual.sum()),
                       ratio_confirmations=int((referred & (winner == first)).sum()),
                       standard_from=cc.STANDARD_CUTOFF,strong_from=cc.MIN_CONFIRM,
                       rejected_rival_ids=torch.where(rival)[0].tolist(),
                       vote_ratio_at_least=cc.VOTE_RATIO,compare_against="strongest_other_digit_per_view",
                       stages=score.two_view_stages(ev.strokes,current,truth),
                       validation=score.counts(current_val,torch.from_numpy(data["y_train"][index])),
                       counts=binary_metrics(queries,truth),predictions=b.digest(out/"two_view.npz"))
        (out/"two_view.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
        # A separate, more conservative rule for freehand input. Always check
        # both detector views, even when the first score would pass on its own.
        guarded = cc.predict(model,data["x_test"],"agreement").cpu()
        torch.testing.assert_close(guarded,decisions["agreement"])
        guard_val = cc.predict(model,data["x_train"][index],"agreement").cpu()
        guard_answers = cc.checks(ev,"agreement")
        with (out/"agreement.npz").open("wb") as file:
            np.savez_compressed(file,truth=truth.numpy(),decision=guarded.numpy(),
                                answers=guard_answers.numpy(),validation=guard_val.numpy())
        guard = dict(cutoff=cc.CUTOFF, rival_veto=.5, ambiguity_cutoff=cc.AMBIGUITY_CUTOFF,
                     test=score.counts(guarded,truth),
                     validation=score.counts(guard_val,torch.from_numpy(data["y_train"][index])),
                     counts=binary_metrics(guard_answers,truth),
                     predictions=b.digest(out/"agreement.npz"))
        (out/"agreement.json").write_text(json.dumps(guard,indent=2)+"\n",encoding="utf-8")
        answers = cc.checks(ev,"cascade")
        accepted = decisions["cascade"] >= 0
        forwarded = ev.strokes.max(1).values < cc.CUTOFF
        recovered = accepted & forwarded
        checks = dict(default="cascade", stages=score.stages(ev,truth),
                      validation=score.counts(validation,torch.from_numpy(data["y_train"][index])),
                      code=b.digest(Path(cc.__file__)), questions=answers.numel(),
                      counts=binary_metrics(answers,truth),
                      unresolved=binary_metrics(answers[~accepted],truth[~accepted]))
        with (out/"cascade.npz").open("wb") as file:
            np.savez_compressed(file,truth=truth.numpy(),forwarded=forwarded.numpy(),
                                decision=live.numpy(),answers=answers.numpy())
        checks["predictions"] = b.digest(out/"cascade.npz")
        print(checks)
        (out/"cascade.json").write_text(json.dumps(checks,indent=2)+"\n",encoding="utf-8")
        if not (out/"checks.json").exists():
            strict = cc.checks(ev,"strict")
            mask = decisions["strict"] == cc.UNKNOWN
            b.write(out/"checks.json",dict(default="strict",selected_on_validation=val["selected"],
                    code=b.digest(Path(cc.__file__)),questions=strict.numel(),
                    counts=binary_metrics(strict,truth),unresolved=binary_metrics(strict[mask],truth[mask])))
        atlas = data["x_test"].reshape(100,100,28,28).transpose(0,2,1,3).reshape(2800,2800)
        strokes = model["strokes"]
        payload = dict(truth=digits(truth), start=int(torch.where(recovered & (current>=0))[0][0]) if (recovered & (current>=0)).any() else 0,
                       directCutoff=cc.DIRECT_CUTOFF, voteRatio=cc.VOTE_RATIO,
                       highCutoff=cc.HIGH_CUTOFF,minConfirm=cc.MIN_CONFIRM,dualStroke=cc.DUAL_STROKE,
                       dualVote=cc.DUAL_VOTE,dualConfirmed=digits(dual.long()),
                       bands="".join("D" if d else "H" if h else "M" if m else "S" if s else "L"
                                     for d,h,m,s in zip(direct.tolist(),high.tolist(),standard.tolist(),strong.tolist())),
                       rejectedRival=digits(rival.long()),strongConflict=digits((referred & conflict).long()),
                       cutoff=cc.CUTOFF, ambiguityCutoff=cc.AMBIGUITY_CUTOFF, forwarded=digits(forwarded.long()),
                       mode=cc.DEFAULT_RULE, first=digits(ev.candidates()[:,0]),
                       choices={k:"".join("?" if i==cc.AMBIGUOUS else "-" if i==cc.UNKNOWN else str(i) for i in v.tolist())
                                for k,v in decisions.items()},
                       matrix=encode(strokes.measure.matrix.T),
                       heads=[head_weights(head) for head in strokes.heads],
                       detectors=[detector_weights(net) for net in model["detectors"]],
                       saved=encode(ev.detectors))
    template = (ca.HERE/"candidate.html.in").read_text(encoding="utf-8")
    # Keep the existing drawing pad, stroke calculations and navigation in sync.
    shared = (ca.HERE/"unknown.html.in").read_text(encoding="utf-8")
    def part(start,end):
        a = shared.index(start)
        return shared[a:shared.index(end,a)]
    pieces = dict(STYLE=part("<style>","</style>"), HEADER=part('<div class="brand">',"<h1>"),
                  METRICS=part('<div class="metrics"','<article>'),
                  READER=part("const data=","let id=data.start"),
                  ATLAS_READER=part("const board=","function showDecision"),
                  PAD=part('$("filter").onchange=',"</script>").replace("reading=read(","reading=readDrawing("),
                  DETECTOR=(ca.HERE/"candidate.js").read_text(encoding="utf-8"),
                  DATA=json.dumps(payload,separators=(",",":"),allow_nan=False),
                  ATLAS=base64.b64encode(gray_png(atlas)).decode("ascii"))
    pieces["METRICS"] = pieces["METRICS"].replace('<div><small>Accuracy among answers',
        '<div><small>Ambiguous</small><b class="ambiguous" id="ambiguous"></b></div>\n'
        '<div><small>Accuracy among answers').replace('<i></i></div>', '<i></i><i></i></div>')
    for key,value in pieces.items():
        template = template.replace(f"__{key}__",value)
    (out/"Report.html").write_text(template,encoding="utf-8")


if __name__ == "__main__":
    args = ca.arguments()
    b.configure(args.device)
    build(args.out,args.archive,args.device)
