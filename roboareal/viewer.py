"""Build one self-contained HTML file from a Perfetto-compatible runtime trace."""
import json


def render(trace):
    data = json.dumps(trace["traceEvents"], ensure_ascii=True, allow_nan=False).replace("<","\\u003c")
    return _HTML.replace("__TRACE__",data)


_HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><title>RoboAReaL | Runtime timeline</title>
<style>
body{background:#111b28;color:#dbe7f3;font:15px system-ui;max-width:1350px;margin:4% auto;padding:0 3%}
p{color:#a9bbce}h1{font-size:26px}b{font-weight:600}canvas{width:100%;cursor:crosshair}
#legend{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0;font-size:13px}
button,select{background:#223347;border:1px solid #495d74;color:white;padding:7px}
pre{white-space:pre-wrap;background:#192838;padding:18px;min-height:85px}
</style>
<h1>RoboAReaL &nbsp; <small>Runtime timeline</small></h1>
<p>Each simulator row follows one worker. Move across an interval for details. Zoom to inspect short calls.</p>
<select id="zoom"><option value="1">Full run</option><option value="4">4×</option>
<option value="16">16×</option><option value="64">64×</option></select>
<input type="range" id="pan" min="0" max="1000" value="0" style="width:42%">
<button id="reset">Reset</button><div id="legend"></div><canvas></canvas><pre id="info">Select an interval</pre>
<script>
const data=__TRACE__, q=s=>document.querySelector(s),c=q('canvas'),g=c.getContext('2d');
const spans=data.filter(x=>x.ph==='X'), gpu=data.filter(x=>x.ph==='C');
const colors={prepare:'#d594c7',train:'#65d4ab',publish:'#fc8c66',checkpoint:'#edc774',group:'#769ee8',vlm:'#ab99fa',
 physics:'#f792ba',render:'#4fb5d6',vla:'#ecb561',motion:'#dceaf6',transfer:'#82b4ac',cap:'#e1bdff'};
let lo=Infinity,hi=0,marks=[];
for(const x of spans){lo=Math.min(lo,x.ts);hi=Math.max(hi,x.ts+x.dur)}
for(const [name,color] of Object.entries(colors)){
 const a=document.createElement('b');a.textContent='■ '+name;a.style.color=color;q('#legend').append(a)}
const lanes=x=>x.pid===1?'Trainer':x.pid===2?'Group '+x.tid:x.pid===3?'Simulator '+x.tid:x.pid===5?'Prepare '+x.tid:'GPU '+x.tid;
const labels=[...new Set([...data].sort((a,b)=>a.pid-b.pid||a.tid-b.tid).map(lanes))];
function draw(){
 const W=c.clientWidth,H=50+labels.length*23,d=devicePixelRatio;
 c.style.height=H+'px';c.width=W*d;c.height=H*d;g.scale(d,d);g.font='12px system-ui';
 let span=(hi-lo)/+q('#zoom').value,start=lo+(hi-lo-span)*q('#pan').value/1000;
 let X=t=>125+(W-142)*(t-start)/span,Y=x=>34+labels.indexOf(lanes(x))*23;
 marks=[];
 labels.forEach((label,i)=>{g.fillStyle='#a9bbce';g.fillText(label,0,47+i*23);
 g.fillStyle='#192838';g.fillRect(125,34+i*23,W-142,18)});
 for(let j=0;j<6;j++){const t=start+j*span/5;g.fillStyle='#a9bbce';g.fillText(((t-lo)/1e6).toFixed(2)+' s',X(t)-20,19)}
 for(const x of spans){let a=Math.max(125,X(x.ts)),b=Math.min(W-17,X(x.ts+x.dur));
 if(a>b)continue;g.fillStyle=colors[x.name]||'#eeeeee';g.fillRect(a,Y(x),Math.max(1,b-a),18);
 marks.push([a,b,Y(x),x])}
 for(const x of gpu){let a=X(x.ts);if(a<125||a>W-17)continue;
 const h=18*x.args.percent/100;g.fillStyle='#65d4ab';g.fillRect(a,Y(x)+18-h,Math.max(1,X(500000)-X(0)),h)}
}
c.onmousemove=e=>{let found=marks.find(([a,b,y])=>e.offsetX>=a&&e.offsetX<=b+1&&e.offsetY>=y&&e.offsetY<y+18);
 if(found){const x=found[3];q('#info').textContent=lanes(x)+'   '+x.name+'   '+(x.dur/1000).toFixed(2)+' ms   at '+
 ((x.ts-lo)/1e6).toFixed(3)+' s'+'\\n'+JSON.stringify(x.args,null,2)}};
q('#zoom').onchange=q('#pan').oninput=window.onresize=draw;
q('#reset').onclick=()=>{q('#zoom').value=1;q('#pan').value=0;draw()}; draw();
</script></html>"""
