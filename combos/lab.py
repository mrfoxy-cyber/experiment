"""CLI for a reproducible one-neuron combinations experiment."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import torch

from combo import K, N, SEEDS, STEPS, search, information, predict

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT.parent/"biggergrid"
sys.path.insert(0,str(REFERENCE))
from dataset import digest, reviewed, load
from network import batch
from parts_bench import benchmark


def save_json(path, obj):
    with path.open("x", encoding="utf-8") as file:
        json.dump(obj,file,allow_nan=False,indent=2)
        file.write("\n")


def fit(review,out,device):
    if out.exists():
        raise FileExistsError("Choose a fresh output folder")
    data = reviewed(review)
    start = time.monotonic()
    tx,ty = batch(data["train"])
    vx,vy = batch(data["validation"])
    print(f"Fitting on {len(tx)} drawings, selecting on {len(vx)}. Device {device}.",flush=True)
    state,ranking = search(tx,ty,vx,vy,device)
    state.update(review=digest(data),neurons=1,torch_version=str(torch.__version__),device=str(device))
    out.mkdir(parents=True)
    with (out/"neuron.pt").open("xb") as file:
        torch.save(state,file)
    with (out/"review.json").open("xb") as file:
        file.write(review.read_bytes())
    save_json(out/"ranking.json",ranking)
    save_json(out/"selection.json",dict(train_count=len(tx),validation_count=len(vx),
              sizes=[19],seed_list=SEEDS,steps=STEPS,partitions=len(ranking),
              trials=len(ranking)*2*len(SEEDS),winner=ranking[0],
              weights=state["weights"].tolist(),bias=state["bias"],
              checkpoint_sha256=sha256((out/"neuron.pt").read_bytes()).hexdigest()))
    print("Selected",state["on"],"vs",state["off"],flush=True)
    print("Training and validation MI",ranking[0]["train"],ranking[0]["validation"])
    print("Time",round(time.monotonic()-start,1),"seconds")
    print("Weights",state["weights"],"bias",state["bias"])


def load_neuron(path):
    model = torch.load(path,weights_only=True,map_location="cpu")
    if (model["neurons"]!=1 or model["weights"].shape!=(K,K)
            or sorted(model["on"]+model["off"])!=list(range(10))):
        raise ValueError("Invalid group neuron")
    return model


def anchor(record):
    """The same font and digit identify a drawing across all its views."""
    return record["family"], record["digit"]


def measures(records, on):
    expected = [s["digit"] in on for s in records]
    actual = [s["on"] for s in records]
    return dict(total=len(records),stable=sum(s["on"]==s["base"] for s in records),
                agree=sum(a==b for a,b in zip(actual,expected)),
                mi=information(expected,actual),on=sum(actual),
                lost=sum(s["on"]!=g and s["base"]==g for s,g in zip(records,expected)),
                gained=sum(s["on"]==g and s["base"]!=g for s,g in zip(records,expected)))


def complete(groups, keys, views, on):
    by_key = {}
    for key in keys:
        for record in groups[key]:
            by_key.setdefault(anchor(record),[]).append(record)
    if any(len(rows)!=views or len({s["id"] for s in rows})!=views for rows in by_key.values()):
        raise ValueError("Incomplete or duplicated paired views")
    results = dict(total=len(by_key),stable=0,agree=0,views_each=views,flipped=[])
    for (family,digit),rows in by_key.items():
        stable = all(s["on"]==s["base"] for s in rows)
        results["stable"] += int(stable)
        results["agree"] += int(all(s["on"]==(digit in on) for s in rows))
        if not stable:
            results["flipped"].append(dict(family=family,digit=digit,
                                        ids=[s["id"] for s in rows if s["on"]!=s["base"]]))
    return results


def per_digit(groups, on):
    result = []
    for digit in range(10):
        row = dict(digit=digit,assigned=digit in on)
        for key,items in groups.items():
            subset = [s for s in items if s["digit"]==digit]
            row[key] = dict(total=len(subset),on=sum(s["on"] for s in subset),
                            stable=sum(s["on"]==s["base"] for s in subset))
        result.append(row)
    return result


@torch.no_grad()
def evaluate(out):
    data = reviewed(out/"review.json")
    path = out/"neuron.pt"
    state = load_neuron(path)
    selection = json.loads((out/"selection.json").read_text(encoding="utf-8"))
    if state["review"]!=digest(data) or selection["checkpoint_sha256"]!=sha256(path.read_bytes()).hexdigest():
        raise ValueError("Checkpoint or review does not match the saved run")
    on = state["on"]
    if selection["winner"]["on"]!=on:
        raise ValueError("Group changed since selection")
    raw = load()
    families = {r["id"]:r["family"] for split in ("test","unknown") for r in raw[split]}
    groups = {}
    for key,items in benchmark(data).items():
        if key=="noise" or not items:
            continue
        x,_ = batch(items)
        response,score,loc = predict(x,state["weights"],state["bias"])
        rows = []
        for i,(ident,digit,ink) in enumerate(items):
            y0,x0=divmod(int(loc[i]),N)
            rows.append(dict(id=ident,family=families[ident.partition(".")[0]],digit=digit,
                             bits=ink,x=x0,y=y0,score=float(score[i]),on=bool(response[i])))
        groups[key] = rows
    summary = {}
    for name,rows in groups.items():
        base_key = "font19" if name.startswith("font") else "center"
        base = {anchor(s):s["on"] for s in groups[base_key]}
        if len(base)!=len(groups[base_key]):
            raise ValueError("Duplicate baseline drawing")
        for record in rows:
            record["base"] = base[anchor(record)]
        summary[name]=measures(rows,on)
        m = summary[name]
        print(f'{name:11s} stable {m["stable"]:3d}/{len(rows):3d}   group {m["agree"]:3d}/{len(rows):3d}   MI {m["mi"]:.4f}')
    moves = ["center","shift1","shift2"]
    resize = ["resize13","resize16","resize22","resize23"]
    all_tests = moves+resize+["both13","both23"]
    totals = dict(movements=complete(groups,moves,9,on),
                  sizes=complete(groups,["center"]+resize,5,on),
                  all=complete(groups,all_tests,21,on))
    if "font19" in groups:
        totals["fonts"] = complete(groups,["font19","font13","font23"],3,on)
    for k,m in totals.items():
        print(f'{k:11s} stable for every view {m["stable"]}/{m["total"]}, agrees for every view {m["agree"]}/{m["total"]}')
    metrics = dict(on=on,off=state["off"],summary=summary,complete=totals,
                   per_digit=per_digit(groups,on),checkpoint_sha256=selection["checkpoint_sha256"])
    save_json(out/"measurements.json",metrics)
    save_json(out/"views.json",groups)


def report(out):
    from combo_report import render
    def read(name):
        return json.loads((out/name).read_text(encoding="utf-8"))
    state=load_neuron(out/"neuron.pt")
    r=read("measurements.json")
    if (r["checkpoint_sha256"]!=sha256((out/"neuron.pt").read_bytes()).hexdigest()
            or r["on"]!=state["on"]):
        raise ValueError("Mismatched report")
    r.update(groups=read("views.json"),ranking=read("ranking.json"),
             weights=state["weights"].flatten().tolist(),bias=state["bias"])
    html = render(r)
    with (out/"Report.html").open("x", encoding="utf-8") as file:
        file.write(html)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path,help="Fresh directory for a new experiment")
    parser.add_argument("--review",type=Path,default=REFERENCE/"digit-review-25-900.json")
    parser.add_argument("--stage",choices=("fit","evaluate","report","all"),default="all")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda" if torch.cuda.is_available() else "cpu")
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    if args.stage in ("fit","all"):
        fit(args.review,args.out,torch.device(args.device))
    if args.stage in ("evaluate","all"):
        evaluate(args.out)
    if args.stage in ("report","all"):
        report(args.out)
