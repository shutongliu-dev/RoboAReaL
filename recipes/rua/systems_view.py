"""Render an offline comparison of the training and scaling windows."""

import argparse
import html
import json
from pathlib import Path


def dashboard(report):
    rows = report["training"]
    table = report["scale"]["table"]
    if any("startup_to_result_s" not in r for r in rows):
        raise ValueError("The comparison requires completed single-session jobs")

    def pane(name, data, metrics):
        controls, panels = [], []
        for j, (label, key, unit) in enumerate(metrics):
            ident = f"{name}-{j}"
            controls.append(
                f'<input type="radio" id="{ident}" name="{name}" '
                f'{"checked" if not j else ""}><label for="{ident}">{label}</label>'
            )
            maximum = max(r[key] for _, r in data) or 1
            bars = []
            for text, r in data:
                value = r[key]
                color = "teal" if r.get("replicas", len(r.get("routing", {}))) == 2 else "blue"
                bars.append(
                    f'<div class="row"><b>{html.escape(text)}</b><div class="track">'
                    f'<div class="{color}" style="width:{100 * value / maximum:.2f}%"></div></div>'
                    f"<output>{value:,.2f} {unit}</output></div>"
                )
            panels.append(
                f"<style>#{ident}:checked ~ .{ident} {{ display:block }}</style>"
                f'<div class="panel {ident}">{"".join(bars)}</div>'
            )
        return "<section>" + "".join(controls + panels) + "</section>"

    sweep = pane(
        "scale",
        [(f"{r['concurrency']} × {r['replicas']}", r) for r in table],
        [
            ("Rollout throughput", "episodes_s", "ep/s"),
            ("Mean trial p95", "mean_trial_p95_s", "s"),
            ("Replica scaling efficiency", "efficiency", "×"),
        ],
    )
    training = pane(
        "train",
        [(r["run"], r) for r in rows],
        [
            ("Whole job", "startup_to_result_s", "s"),
            ("Training window", "seconds", "s"),
            ("After update 1", "after_first_s", "s"),
            ("Server setup and admission", "startup_to_admission_s", "s"),
        ],
    )
    body = []
    for r in rows:
        cells = [
            r["run"],
            r["committed_steps"],
            r["episodes"],
            r["context_tokens_in_loss"],
            max(v["lag"] for v in r["versions"]),
            f"{r['trace_bytes'] / 1e6:.1f}",
            " / ".join(str(s["calls"]) for s in r["routing"].values()),
        ]
        body.append("<tr>" + "".join("<td>" + html.escape(str(x)) + "</td>" for x in cells) + "</tr>")
    n = sum(t["episodes"] for point in table for t in point["trials"])
    return (
        _HEAD
        + f"""
<h1>RoboAReaL <small> / Runtime study</small></h1>
<p><strong class="one">One policy server</strong> &nbsp; <strong class="two">Two policy servers</strong></p>
<h2>Rollouts on warm workers</h2>
<p>{n} timed episodes. Rows show concurrency × active policy servers.
Throughput pools the trials. The latency view averages per-trial percentiles.</p>
{sweep}
<h2>Time spent training</h2>
<p>The whole job includes service startup, evaluation and teardown. The training window starts with
group admission. Removing the first update reduces sensitivity to one-time initialization.</p>
{training}
<h2>Run checks</h2>
<div style="overflow:auto"><table><thead><tr><th>Run</th><th>Updates</th><th>Episodes</th>
<th>Context tokens in loss</th><th>Max lag</th><th>Trace MB</th><th>Calls per server</th>
</tr></thead><tbody>{"".join(body)}</tbody></table></div>
<p>Shared devices introduce contention. These timings measure the system at a fixed update budget.
They do not establish a change in model quality or cost to accuracy.</p>
</main></html>"""
    )


_HEAD = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RoboAReaL | Runtime study</title>
<style>
body{background:#f3f6fa;color:#142c45;font:15px/1.5 system-ui;margin:0}
main{max-width:960px;margin:auto;padding:2% 4% 5%}h1{letter-spacing:-1px}h2{margin:34px 0 5px}
small,p{color:#53687c;font-weight:400}p{margin:5px 0 15px}small{font-size:.8em}
section,table{background:white;border:1px solid #d6e1e8;border-radius:12px;padding:18px}
.panel{display:none;padding-top:14px}input{position:absolute;opacity:0}
label{display:inline-block;padding:6px 11px;border-radius:7px;cursor:pointer;font-size:14px}
input:checked+label{background:#17334d;color:white}input:focus-visible+label{outline:3px solid #ffb86b}
.row{display:grid;grid-template-columns:85px 1fr 100px;align-items:center;min-height:36px}
.track{background:#edf2f6} .track,.track div{height:16px;border-radius:4px}
.blue{background:#3c6cd9}.teal{background:#008577}.one{color:#3157bf}.two{color:#00756a}
output,td{text-align:right;font-variant-numeric:tabular-nums}
table{width:100%;border-spacing:0}td,th{white-space:nowrap;padding:9px;border-bottom:1px solid #ecf0f4}
th{text-align:right;font-size:13px}td:first-child,th:first-child{text-align:left}
</style><main>"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(dashboard(json.loads(args.report.read_text())), encoding="utf-8")
