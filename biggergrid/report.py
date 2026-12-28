"""Self-contained comparison of frozen reconstructions. Reads no files or models."""
from html import escape
import json


def _pct(value):
    return "—" if value is None else f"{value:.2%}"


def _table(headers, rows, caption):
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = "".join('<tr><th scope="row">' + row[0] + '</th>' +
                   "".join(f"<td>{value}</td>" for value in row[1:]) + "</tr>" for row in rows)
    return (f'<div class="scroll"><table aria-label="{escape(caption)}"><thead><tr>{head}</tr>'
            f'</thead><tbody>{body}</tbody></table></div>')


def _models(models):
    rows = []
    for model in models:
        rows.append([escape(model["name"]), model["hidden"], f'{model["parameters"]:,}',
                     f'{model["updates"]:,}', _pct(model["validation_iou"]), _pct(model["minimum"])])
    return _table(["Network", "Hidden neurons", "Parameters", "Total updates", "Validation IoU",
                   "Match cutoff"], rows, "Selected networks")


def _history(model):
    name = escape(model["name"])
    stop = f'<p><strong>{name}</strong> · {escape(model["stop"])}</p>'
    history = model["history"]
    if len(history) <= 1:
        return stop
    labels = {"initial": "Start", "grow": "Added one", "reject": "Rejected",
              "continue": "Kept width", "fixed": "Fixed width"}
    rows = []
    for step in history:
        score = _pct(step["iou"])
        bar = f'<span class="meter"><i style="width:{score}"></i></span> {score}'
        decision = escape(labels.get(step["decision"], step["decision"]))
        pair = " vs ".join(map(str, step.get("pair") or []))
        conflicts = step.get("conflicts")
        rows.append([f'{step["updates"]:,}', decision, step["hidden"], escape(pair) or "—",
                     f"{conflicts}/45" if conflicts is not None else "—", _pct(step.get("parent_iou")),
                     _pct(step.get("control_iou")), _pct(step.get("candidate_iou")), bar])
    table = _table(["Updates", "Decision", "Kept size", "Digit pair", "Conflicts",
                    "Before", "Same size", "One more", "Kept IoU"], rows, f"{name} training history")
    return f'''{stop}
    <details open><summary>{name} · {len(rows)} training stages</summary>
    <p>Each trial compares more training at the same size with adding one neuron.
    The bars show validation overlap for the model kept at each stage.
    Conflicts count digit pairs that push the output biases in opposite directions.</p>{table}</details>'''


def _outcomes(models, groups):
    """Keep the noisy input denominator separate from the digit denominators."""
    rows = []
    for group, samples in groups.items():
        noise = all(s["label"] == -1 for s in samples)
        for i, model in enumerate(models):
            predictions = [s["predictions"][i] for s in samples]
            n = len(samples)
            correct = sum(p["label"] == s["label"] for p, s in zip(predictions, samples))
            missed = 0 if noise else sum(p["label"] == -1 for p in predictions)
            mean = None if noise else sum(p["iou"] for p in predictions) / n
            rows.append([escape(group), escape(model["name"]), f"{correct} / {n}", _pct(correct/n),
                         n-correct-missed, "—" if noise else missed, _pct(mean)])
    if not rows:
        return "<p>No samples in this report.</p>"
    return _table(["Set", "Network", "Correct", "Accuracy", "Wrong digit", "Digit rejected", "Mean IoU"],
                  rows, "Accuracy and shape overlap by set")


def render(result: dict) -> str:
    """Render the supplied validation or final run, with no external dependencies."""
    models = result["models"]
    final = result["evaluated"]
    groups = {}
    for sample in result["samples"]:
        if final or sample["group"] in ("Validation", "Validation noise"):
            groups.setdefault(sample["group"], []).append(sample)
    # Keep the samples compact and prevent a sample ID from ending the script element.
    bundle = {"names": [m["name"] for m in models], "groups": groups}
    payload = json.dumps(bundle, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    stage = "Final evaluation" if final else "Validation only"
    note = ("Validation guided model selection. The other sets measure the frozen networks."
            if final else "Only validation drawings are shown. The final tests remain reserved.")
    sizes = [f"{escape(m['name'])} {m['all_sizes']['correct']}/{m['all_sizes']['total']}"
             for m in models if "all_sizes" in m]
    complete = ("<p><b>Correct at all three heights</b> · " + " · ".join(sizes) + "</p>") if sizes else ""
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Digit Lab · {stage}</title><style>{_STYLE}</style></head>
<body><header><div class="wrap"><b>Digit Lab</b> <span>25 × 25</span> <strong>{stage}</strong></div></header>
<main class="wrap">
<h1>Shape reconstruction</h1><p>{note}</p>
<section>{_models(models)}
<p>Updates include trials that were discarded. Overlap (IoU) measures shared ink divided by all pixels
with ink in either the reconstruction or the target. Each match cutoff comes from validation.</p>
<p>The matched network uses the same number of optimizer updates as the adaptive search.
Training time can differ because the networks have different widths.</p></section>
<section><h2>Recognition by set</h2>{_outcomes(models, groups)}{complete}
<p>Each drawing counts once. IoU compares the output to the intended shape, even when the answer is wrong.
{"Random pixels have no target shape. Only Unknown is correct for them." if final or "Validation noise" in groups else ""}</p></section>
{_VIEWER if groups else ""}
<section><h2>Training decisions</h2>{"".join(_history(m) for m in models)}</section>
</main><script type="application/json" id="data">{payload}</script>
<script>{_SCRIPT if groups else ""}</script></body></html>'''


_VIEWER = """
<section id="viewer">
<h2>Inspect the pixels</h2>
<div class="controls">
<select id="group" aria-label="Drawing set"></select>
<select id="filter" aria-label="Filter answers">
<option value="all">All drawings</option>
<option value="errors">Any error</option>
<option value="differ">Different answers</option>
<option value="unknown">Any Unknown answer</option>
</select>
<select id="sample" aria-label="Drawing ID"></select>
<button id="back" aria-label="Previous drawing">←</button><button id="next" aria-label="Next drawing">→</button>
<span id="position" role="status"></span>
</div>
<div id="pictures"></div>
<label id="legend"><input id="compare" type="checkbox"> Compare with target
<b class="good">Shared ink</b> <b class="extra">Extra ink</b> <b class="missing">Missing ink</b></label>
<noscript>Enable JavaScript to inspect the saved drawings.</noscript>
</section>
"""

_STYLE = """
*{box-sizing:border-box}
:root{--ink:#132d36;--teal:#007363;--line:#dbe4e5;--gray:#526970;--rust:#aa442a;--blue:#4558b4}
body{margin:0;background:#f6f8f8;color:var(--ink);font:15px/1.5 "Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
.wrap{width:min(94%,1150px);margin:auto}
header{background:white;border-bottom:1px solid var(--line)}
header .wrap{display:flex;align-items:center;gap:14px;padding:17px 0}
header b{font-size:21px;letter-spacing:-.7px}header strong{margin-left:auto;color:var(--teal)}
header span{font:600 14px Consolas,monospace;color:var(--gray);padding-left:12px;border-left:1px solid var(--line)}
h1,h2{letter-spacing:-.035em;line-height:1.15}h1{font-size:clamp(28px,4vw,40px);margin:28px 0 0}
h2{font-size:23px;margin:0 0 14px}p{margin:10px 0 0;color:var(--gray)}
section{padding:20px;margin:18px 0;border-radius:14px;background:white;border:1px solid var(--line)}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}
td,th{padding:10px 12px;text-align:right}th{font-weight:600}tr>*:first-child{text-align:left}
thead th{background:#e4f7f1;color:#176559;font-size:14px}tbody tr+tr{border-top:1px solid var(--line)}
tbody tr:hover{background:#f6f8f8}details{margin-top:16px}summary{cursor:pointer;font-weight:600;color:var(--teal)}
details .scroll{margin-top:12px;max-height:465px}details thead th{position:sticky;top:0}
.meter{display:inline-block;width:clamp(80px,15vw,190px);margin-right:12px;background:#e4efed;height:10px;border-radius:4px;overflow:hidden}
.meter i{height:100%;display:block;background:var(--teal)}
.controls{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
button,select{font:600 14px "Segoe UI",sans-serif;padding:8px 11px;background:white;color:inherit;border:1px solid #cbd7d9;border-radius:8px;cursor:pointer}
button:hover,select:hover{border-color:var(--teal)}button:disabled,select:disabled{opacity:.55;cursor:default}
#position{color:var(--gray);margin-left:auto}
#pictures{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(150px,45%),1fr));gap:16px;margin:18px 0}
figure{margin:0;text-align:center}canvas{display:block;width:min(100%,225px);margin:0 auto 10px;image-rendering:pixelated;border:1px solid var(--line);border-radius:8px}
figcaption{font-size:14px;color:var(--gray)}figcaption b{display:block;font-size:16px;color:var(--ink)}
.good{color:var(--teal)}.extra{color:var(--rust)}.missing{color:var(--blue)}
label{cursor:pointer}label b{margin-left:14px;font-size:14px}input{accent-color:var(--teal)}
@media(max-width:600px){section{padding:12px}#pictures{gap:10px}label b{display:block;margin-left:24px}}
"""

_SCRIPT = """
"use strict";
const $ = id => document.getElementById(id);
const {names,groups} = JSON.parse($("data").textContent);
const group=$("group"), filter=$("filter"), sample=$("sample"), compare=$("compare");
const label = n => n===-1 ? "Unknown" : String(n);
const style = getComputedStyle(document.documentElement);
const color = name => style.getPropertyValue("--"+name);
let rows=[];

function picture(title,bits,caption,target,status){
  const fig=document.createElement("figure"), canvas=document.createElement("canvas");
  canvas.width=canvas.height=25;
  const ctx=canvas.getContext("2d");
  for(let i=0;i<625;i++){
    const on=bits[i]==="1", match=compare.checked && target;
    if(!on && !(match && target[i]==="1")) continue;
    ctx.fillStyle=color(!match ? "ink" : !on ? "blue" : target[i]==="1" ? "teal" : "rust");
    ctx.fillRect(i%25, Math.floor(i/25), 1, 1);
  }
  const text=document.createElement("figcaption"), heading=document.createElement("b");
  heading.textContent=title;
  text.append(heading,caption);
  if(status)text.className=status;
  fig.append(canvas,text);
  $("pictures").append(fig);
}

function show(){
  const i=sample.selectedIndex, row=rows[i];
  $("pictures").replaceChildren();
  $("legend").hidden=!row?.target;
  $("back").disabled=$("next").disabled=rows.length<2;
  $("position").textContent=row ? (i+1)+" of "+rows.length : "No matching drawings";
  if(!row)return;
  picture("Input",row.bits,"Expected "+label(row.label));
  if(row.target)picture("Target",row.target,"Digit "+row.label);
  row.predictions.forEach((p,k)=>{
    const correct=p.label===row.label;
    const verdict=correct ? "Correct" : p.label===-1 ? "Rejected" : row.label===-1 ? "False alarm" : "Wrong digit";
    const score=p.iou==null ? "" : " · "+(p.iou*100).toFixed(1)+"% IoU";
    picture(names[k]+" → "+label(p.label),p.bits,verdict+score,row.target,correct?"good":"extra");
  });
}
function refresh(){
  rows=groups[group.value].filter(row=>{
    const answers=row.predictions.map(p=>p.label);
    if(filter.value==="errors")return answers.some(n=>n!==row.label);
    if(filter.value==="differ")return new Set(answers).size>1;
    if(filter.value==="unknown")return answers.includes(-1);
    return true;
  });
  sample.replaceChildren(...rows.map((row,i)=>new Option(row.id,i)));
  sample.disabled=!rows.length;
  show();
}
for(const name of Object.keys(groups))group.add(new Option(name,name));
if(groups["Clean test"])group.value="Clean test";
if(names.length<2)filter.querySelector('[value="differ"]').remove();
$("back").onclick=()=>{sample.selectedIndex=(sample.selectedIndex+rows.length-1)%rows.length;show()};
$("next").onclick=()=>{sample.selectedIndex=(sample.selectedIndex+1)%rows.length;show()};
group.onchange=filter.onchange=refresh;
sample.onchange=compare.onchange=show;
refresh();
"""
