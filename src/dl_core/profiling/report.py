"""Offline, rank-aware execution graph and performance summaries."""

from __future__ import annotations

from html import escape
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def merge_reports(attempt: Path) -> dict | None:
    """Merge complete rank reports on disk without involving other ranks."""
    profiles, graphs = [], []
    for directory in sorted((attempt / "ranks").glob("rank_*")):
        timing = directory / "performance.json"
        graph = directory / "execution_graph.json"
        if not timing.is_file() or not graph.is_file():
            continue
        profiles.extend(json.loads(timing.read_text())["ranks"])
        graphs.extend(json.loads(graph.read_text())["ranks"])
    if profiles:
        return write_reports(attempt, profiles, graphs)
    return None


def write_reports(directory: Path, profiles: list[dict], graphs: list[dict]) -> dict:
    """Publish each complete file atomically, marking absent ranks explicitly."""
    directory.mkdir(parents=True, exist_ok=True)
    ranks = {profile["rank"] for profile in profiles}
    missing = sorted(set(range(profiles[0]["world_size"])) - ranks)
    slowest = {}
    for profile in profiles:
        for name, timing in profile["components"].items():
            if name not in slowest or timing["inclusive_ns"] > slowest[name]["inclusive_ns"]:
                slowest[name] = {"rank": profile["rank"], **timing}
    performance = {
        "ranks": profiles, "missing_ranks": missing,
        "slowest_rank": max(profiles, key=lambda p: p["elapsed_ns"])["rank"],
        "slowest_by_component": slowest,
    }
    graph = {
        "ranks": graphs, "missing_ranks": missing,
        "coverage": "Observed calls only. Partial steps omit trainer operations. "
                    "Unknown inputs, scalar conversions and aliased or mutated tensors "
                    "limit inference. Unobserved paths may differ.",
    }
    rows = "".join(
        f"<tr><td>{escape(name)}</td><td>{row['rank']}</td><td>{row['count']}</td>"
        f"<td>{row['inclusive_ns'] / 1e6:.3f}</td><td>{row['exclusive_ns'] / 1e6:.3f}</td>"
        f"<td>{row['median_ns'] / 1e6:.3f}</td><td>{row['p95_ns'] / 1e6:.3f}</td>"
        f"<td>{row['cuda_ms'] if row['cuda_samples'] else '—'}</td></tr>"
        for name, row in sorted(slowest.items(), key=lambda item: -item[1]["exclusive_ns"])
    )
    header, script = _PAGE.split("GRAPH_DATA")
    html = header.replace("TIMING_ROWS", rows) + json.dumps(graph).replace("<", "\\u003c") + script
    for name, data in (
        ("execution_graph.json", json.dumps(graph)),
        ("execution_graph.html", html),
        ("performance.json", json.dumps(performance)),
    ):
        with NamedTemporaryFile(dir=directory, delete=False, mode="w", encoding="utf-8") as out:
            out.write(data)
        Path(out.name).replace(directory / name)
    return performance


_PAGE = """<!doctype html>
<meta charset="utf-8"><title>Execution graph</title>
<style>
body{font:16px system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#132744}
select,button{font:inherit;padding:.4rem;margin:.25rem;cursor:pointer}
button:focus,button:hover{background:#b4eddd}table{border-collapse:collapse;width:100%}
td,th{padding:.5rem;text-align:right;border-bottom:1px solid #ccd5de}td:first-child{text-align:left}
pre{white-space:pre-wrap;background:#f0f4f6;padding:1rem}
</style>
<h1>Execution graph</h1>
<p id="limits"></p><label>Rank and step <select id="steps"></select></label>
<details><summary>Tracking coverage and metric windows by rank</summary>
<pre id="tracking"></pre></details>
<p id="status"></p><h2>Timeline</h2>
<div id="timeline"></div><h2>Tensor flow</h2>
<p>Select an invocation to filter incoming and outgoing edges.</p><pre id="edges"></pre>
<h2>Slowest rank by component</h2>
<p>Times in milliseconds. Host return and sampled CUDA completion are separate.</p>
<table><thead><tr><th>Component</th><th>Rank</th><th>Calls</th><th>Inclusive</th>
<th>Exclusive</th><th>Median</th><th>P95</th><th>CUDA</th></tr></thead>
<tbody>TIMING_ROWS</tbody></table>
<script>
const data=GRAPH_DATA, get=id=>document.getElementById(id), select=get('steps');
get('limits').textContent=data.coverage+' Missing ranks '+JSON.stringify(data.missing_ranks);
get('tracking').textContent=JSON.stringify(data.ranks.map(
  r=>({rank:r.rank,tracking:r.tracking,metric_windows:r.metric_windows})),null,2);
const steps=[];
for(const rank of data.ranks) for(const step of rank.steps){
  select.add(new Option([rank.rank,step.phase,step.iteration,step.coverage].join(' · ')));
  steps.push(step);
}
function render(){
 const s=steps[select.selectedIndex];
 if(!s)return;
 get('status').textContent=JSON.stringify({sample:s.sample,new_path:s.new_path,
   scalar_conversions:s.scalar_conversions,failed:s.failed});
 const calls=new Map(s.nodes.map(n=>[n.invocation,n]));
 const label=id=>calls.has(id)?calls.get(id).name+' #'+id:'unknown';
 function show(id){
  const lines=s.edges.filter(e=>id===undefined||e.producer===id||e.consumer===id)
    .map(e=>label(e.producer)+'.'+e.output+' → '+label(e.consumer)+'.'+e.input+'  ['+e.kind+']');
  if(id!==undefined)lines.push(JSON.stringify(calls.get(id),null,2));
  get('edges').textContent=lines.join('\\n')||'No observed edges';
 }
 get('timeline').replaceChildren();
 for(const n of [{name:'All'},...s.nodes]){
  const b=document.createElement('button');
  b.textContent=n.invocation===undefined?n.name:label(n.invocation)+
     (n.duration_ns===undefined?'':' · '+(n.duration_ns/1e6).toFixed(3)+' ms');
  b.onclick=()=>show(n.invocation);
  get('timeline').append(b);
 }
 show();
}
select.onchange=render;render();
</script>"""
