"""Interactive 3D home (three.js, bundled locally so it works offline).

Everything shown is driven by the data passed in: the forecast, the tariff rates and the
appliance schedules produced by the optimizer. Nothing is hardcoded or invented here.
"""
import json
from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components

THREE_JS = Path(__file__).parent / "vendor" / "three.min.js"

TEMPLATE = r"""
<div id="wrap">
  <canvas id="c"></canvas>
  <div id="labels"></div>
  <div id="hud">
    <div id="clock">00:00</div>
    <div id="tier" class="chip">Standard</div>
    <div class="row"><span>Total load</span><b id="load">0.00 kW</b></div>
    <div id="bar"><div id="barfill"></div><div id="limitmark"></div></div>
    <div class="row small"><span id="limitlbl"></span><span id="pct"></span></div>
    <div class="row"><span>Cost this hour</span><b id="cost">0.00</b></div>
    <div class="row small"><span>Forecast base load</span><span id="base">0.00 kW</span></div>
  </div>
  <div id="controls">
    <div class="seg">
      <button id="bBefore">Usual schedule</button><button id="bAfter" class="on">Optimized schedule</button>
    </div>
    <button id="play">▶ Play day</button>
    <input id="slider" type="range" min="0" max="23" step="1" value="19">
  </div>
  <div id="hint">Drag to rotate · scroll to zoom · __SOURCE__</div>
</div>
<style>
  html,body{margin:0;background:transparent;font-family:Inter,Segoe UI,Arial,sans-serif;color:#ebe9f7}
  #wrap{position:relative;width:100%;height:620px;border-radius:18px;overflow:hidden;
        background:radial-gradient(900px 500px at 70% 0%,#2a1d5e 0%,#0d0a1a 70%);border:1px solid #2a2255}
  canvas{width:100%;height:100%;display:block;cursor:grab} canvas:active{cursor:grabbing}
  #labels div{position:absolute;transform:translate(-50%,-100%);padding:4px 9px;border-radius:9px;font-size:12px;
        background:rgba(20,16,46,.88);border:1px solid #3a2f75;white-space:nowrap;pointer-events:none}
  #labels div b{font-weight:600} #labels .on{border-color:var(--c);box-shadow:0 0 14px var(--c)}
  #hud{position:absolute;top:14px;left:14px;width:230px;padding:14px 16px;border-radius:14px;
        background:rgba(20,16,46,.82);border:1px solid #2f2663;backdrop-filter:blur(6px)}
  #clock{font-size:34px;font-weight:700;letter-spacing:.02em}
  .chip{display:inline-block;padding:2px 10px;border-radius:999px;font-size:12px;margin:2px 0 10px;color:#0d0a1a;font-weight:600}
  .row{display:flex;justify-content:space-between;font-size:13px;margin:5px 0;color:#cfc8f5}
  .row b{color:#fff} .small{font-size:11px;color:#9a94c4}
  #bar{position:relative;height:8px;border-radius:6px;background:#2a2255;margin:8px 0 4px;overflow:visible}
  #barfill{height:100%;border-radius:6px;width:0;background:#2ee59d;transition:width .25s,background .25s}
  #limitmark{position:absolute;top:-4px;width:2px;height:16px;background:#ff4d6d;right:0}
  #controls{position:absolute;left:14px;right:14px;bottom:14px;display:flex;gap:12px;align-items:center;
        padding:10px 14px;border-radius:14px;background:rgba(20,16,46,.85);border:1px solid #2f2663}
  button{background:#241c4d;color:#e6e1ff;border:1px solid #3a2f75;border-radius:9px;padding:7px 12px;font-size:13px;cursor:pointer}
  button:hover{background:#2f2566} .seg{display:flex} .seg button{border-radius:0}
  .seg button:first-child{border-radius:9px 0 0 9px} .seg button:last-child{border-radius:0 9px 9px 0}
  .seg .on{background:#7c5cff;border-color:#8d72ff;color:#fff}
  #slider{flex:1;accent-color:#7c5cff}
  #hint{position:absolute;right:16px;top:14px;font-size:11px;color:#9a94c4}
</style>
<script>__THREE__</script>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const rates = D.rates, lo = Math.min(...rates), hi = Math.max(...rates);
function tier(h){
  if (hi - lo < 1e-9) return ["Flat rate", "#7c5cff"];
  if (rates[h] <= lo + 1e-9) return ["Off-peak", "#2ee59d"];
  if (rates[h] >= hi - 1e-9) return ["Peak", "#ff4d6d"];
  return ["Standard", "#ffb84d"];
}
let mode = "after", hour = 19, playing = false, lastTick = 0;

// ---------- scene ----------
const canvas = $("c");
const renderer = new THREE.WebGLRenderer({canvas, antialias:true, alpha:true});
renderer.outputEncoding = THREE.sRGBEncoding;
renderer.shadowMap.enabled = true;
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(33, 1, 0.1, 100);
let camDist = 25.5, camTarget = new THREE.Vector3(-1.9, 0.2, 0.6);
function placeCamera(){
  const d = camDist, v = new THREE.Vector3(0.62, 0.55, 0.78).normalize().multiplyScalar(d);
  camera.position.copy(camTarget).add(v); camera.lookAt(camTarget);
}
const world = new THREE.Group(); scene.add(world); world.rotation.y = -0.15;

scene.add(new THREE.HemisphereLight(0xbfb4ff, 0x1a1236, 0.9));
const sun = new THREE.DirectionalLight(0xffffff, 0.85); sun.position.set(8, 14, 9); sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
Object.assign(sun.shadow.camera, {left:-12, right:12, top:12, bottom:-12, near:1, far:40});
scene.add(sun);

const M = (color, o={}) => new THREE.MeshStandardMaterial(Object.assign({color, roughness:.55, metalness:.1}, o));
function box(w,h,d,mat,x,y,z,parent){ const m = new THREE.Mesh(new THREE.BoxGeometry(w,h,d), mat); m.position.set(x,y,z);
  m.castShadow = true; m.receiveShadow = true; (parent||world).add(m); return m; }

// ---------- house shell (cut-away) ----------
box(15, .3, 10, M(0x1a1438), 0, -.15, 0);                                  // base plate
box(6, .06, 4.5, M(0x3a3359), -4, .03, -2.25);                               // kitchen floor
box(6, .06, 4.5, M(0x2c3a5e), -4, .03, 2.25);                                // laundry floor
box(8, .06, 9, M(0x241f3a), 3, .03, 0);                                      // garage floor
const wallMat = M(0x4a3d8f, {transparent:true, opacity:.55});
box(14.3, 3.2, .18, wallMat, 0, 1.6, -4.6);                                  // back wall
box(.18, 3.2, 9.3, wallMat, -7.1, 1.6, 0);                                   // left wall
const low = M(0x6f62c4);
box(.12, .45, 9, low, -1, .22, 0); box(6, .45, .12, low, -4, .22, 0);        // room outlines
const edgeMat = new THREE.LineBasicMaterial({color:0xffb84d});
const edges = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(15, .3, 10)), edgeMat);
edges.position.set(0, -.15, 0); world.add(edges);

// ---------- appliances ----------
const items = [];   // {app, setOn(on,color,t), pos}
function glowMat(){ return M(0x222244, {emissive:0x000000, emissiveIntensity:1}); }
function washer(){
  const g = new THREE.Group(), body = M(0xdfe3ee), glass = glowMat();
  box(1.05, 1.15, .95, body, 0, .58, 0, g);
  const door = new THREE.Mesh(new THREE.CylinderGeometry(.33, .33, .08, 32), glass);
  door.rotation.x = Math.PI/2; door.position.set(0, .6, .5); g.add(door);
  const spoke = box(.4, .06, .02, M(0xffffff,{emissive:0x000000}), 0, .6, .46, g);
  box(.9, .12, .04, M(0x444466), 0, 1.0, .49, g);
  g.rotation.y = Math.PI/2; g.position.set(-6.3, 0, 2.2); world.add(g);
  return {g, pos:[-6.3, 1.5, 2.2], set(on, col, t){
    glass.emissive.set(on ? col : 0x000000); glass.emissiveIntensity = on ? .9 : 0;
    spoke.rotation.z = on ? t*6 : 0; g.position.x = -6.3 + (on ? Math.sin(t*38)*.012 : 0); }};
}
function dishwasher(){
  const g = new THREE.Group(), led = glowMat();
  box(1.05, .98, .85, M(0xc9cfdf), 0, .5, 0, g);
  box(.95, .18, .05, led, 0, .88, .44, g);
  box(.5, .05, .05, M(0x666688), 0, .6, .45, g);
  g.position.set(-4.7, 0, -4.0); world.add(g);
  return {g, pos:[-4.7, 1.7, -4.0], set(on, col, t){
    led.emissive.set(on ? col : 0x000000); led.emissiveIntensity = on ? .6 + .4*Math.sin(t*5) : 0; }};
}
function ev(){
  const g = new THREE.Group(), port = glowMat(), strip = glowMat();
  box(3.3, .62, 1.55, M(0x6c5ce7, {metalness:.4}), 0, .62, 0, g);
  box(1.8, .5, 1.35, M(0x2a3a7a, {metalness:.6, roughness:.2, emissive:0x0a1030}), -.1, 1.17, 0, g);
  [[-1.0,.34,.78],[1.0,.34,.78],[-1.0,.34,-.78],[1.0,.34,-.78]].forEach(p=>{
    const w = new THREE.Mesh(new THREE.CylinderGeometry(.34,.34,.26,20), M(0x111122));
    w.rotation.x = Math.PI/2; w.position.set(...p); w.castShadow = true; g.add(w); });
  const p = new THREE.Mesh(new THREE.SphereGeometry(.09, 12, 12), port); p.position.set(.5, .85, -.8); g.add(p);
  g.position.set(3.4, 0, .9); world.add(g);
  const post = new THREE.Group(); box(.34, 1.2, .24, M(0x2b2455), 0, .6, 0, post);
  const led = new THREE.Mesh(new THREE.BoxGeometry(.06, .7, .02), strip); led.position.set(0, .7, .13); post.add(led);
  post.position.set(3.9, 0, -4.2); world.add(post);
  const curve = new THREE.CatmullRomCurve3([new THREE.Vector3(3.9,.9,-4.0), new THREE.Vector3(3.9,.25,-2.8),
      new THREE.Vector3(3.95,.35,-1.4), new THREE.Vector3(3.9,.85,.1)]);
  const cableMat = glowMat();
  world.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 30, .035, 8), cableMat));
  return {g, pos:[3.4, 2.1, .9], set(on, col, t){
    [port, strip, cableMat].forEach(m=>{ m.emissive.set(on ? col : 0x000000); m.emissiveIntensity = on ? .7 + .3*Math.sin(t*4) : 0; }); }};
}
function generic(i){
  const g = new THREE.Group(), m = glowMat(); box(.9, .9, .9, M(0xb9b3e0), 0, .45, 0, g);
  box(.7, .1, .05, m, 0, .75, .46, g); g.position.set(-2.4 + i*1.2, 0, 3.6); world.add(g);
  return {g, pos:[-2.4 + i*1.2, 1.5, 3.6], set(on, col, t){ m.emissive.set(on ? col : 0x000000); m.emissiveIntensity = on ? .8 : 0; }};
}
let gi = 0;
D.appliances.forEach(a => {
  const n = a.name.toLowerCase(); let o;
  if (n.includes("dish")) o = dishwasher(); else if (n.includes("wash") || n.includes("laundry")) o = washer();
  else if (n.includes("ev") || n.includes("car") || n.includes("charg")) o = ev(); else o = generic(gi++);
  o.app = a; items.push(o);
  const el = document.createElement("div"); $("labels").appendChild(el); o.el = el;
});

// smart meter
const ringMat = glowMat();
box(.6, .8, .2, M(0x2b2455), -1.0, 1.7, -4.45);
const ring = new THREE.Mesh(new THREE.TorusGeometry(.2, .045, 10, 32), ringMat); ring.position.set(-1.0, 1.75, -4.33); world.add(ring);
const meterEl = document.createElement("div"); $("labels").appendChild(meterEl);

// ---------- state ----------
function running(a, h){ const s = mode === "after" ? a.after_start : a.before_start; return h >= s && h < s + a.duration; }
function update(t){
  const [tname, tcol] = tier(hour), col = new THREE.Color(tcol);
  let total = D.forecast[hour];
  items.forEach(o => { if (running(o.app, hour)) total += o.app.power; });
  items.forEach(o => { const on = running(o.app, hour); o.set(on, col, t); o.on = on; });
  edgeMat.color.set(tcol);
  const frac = total / D.limit, rc = frac < .6 ? 0x2ee59d : (frac < .9 ? 0xffb84d : 0xff4d6d);
  ringMat.emissive.set(rc); ringMat.emissiveIntensity = .8 + .3*Math.sin(t*3);
  $("clock").textContent = String(hour).padStart(2,"0") + ":00";
  const chip = $("tier"); chip.textContent = tname + " · " + D.currency + rates[hour].toFixed(2) + "/kWh"; chip.style.background = tcol;
  $("load").textContent = total.toFixed(2) + " kW";
  $("base").textContent = D.forecast[hour].toFixed(2) + " kW";
  $("cost").textContent = D.currency + (total * rates[hour]).toFixed(3);
  const bf = $("barfill"); bf.style.width = Math.min(100, frac*100) + "%"; bf.style.background = "#" + new THREE.Color(rc).getHexString();
  $("limitlbl").textContent = "Limit " + D.limit.toFixed(1) + " kW"; $("pct").textContent = (frac*100).toFixed(0) + "% of limit";
  $("limitmark").style.right = "0";
  items.forEach(o => { const on = o.on; o.el.className = on ? "on" : ""; o.el.style.setProperty("--c", tcol);
    o.el.innerHTML = "<b>" + o.app.name + "</b> · " + (on ? o.app.power.toFixed(1) + " kW" : "idle"); });
  meterEl.innerHTML = "<b>Smart meter</b> · " + total.toFixed(2) + " kW"; meterEl.className = "on"; meterEl.style.setProperty("--c", "#" + new THREE.Color(rc).getHexString());
}
function project(p, el){
  const v = new THREE.Vector3(p[0], p[1], p[2]).applyMatrix4(world.matrixWorld).project(camera);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  el.style.left = ((v.x + 1) / 2 * w) + "px"; el.style.top = ((1 - v.y) / 2 * h) + "px";
}

// ---------- interaction ----------
let drag = false, px = 0;
canvas.addEventListener("pointerdown", e => { drag = true; px = e.clientX; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointerup", () => drag = false);
canvas.addEventListener("pointermove", e => { if (!drag) return; world.rotation.y += (e.clientX - px) * 0.008; px = e.clientX; });
canvas.addEventListener("wheel", e => { e.preventDefault(); camDist = Math.min(40, Math.max(14, camDist + e.deltaY * 0.02)); placeCamera(); }, {passive:false});
$("slider").addEventListener("input", e => { hour = +e.target.value; });
$("play").addEventListener("click", () => { playing = !playing; $("play").textContent = playing ? "⏸ Pause" : "▶ Play day"; });
function setMode(m){ mode = m; $("bBefore").className = m === "before" ? "on" : ""; $("bAfter").className = m === "after" ? "on" : ""; }
$("bBefore").addEventListener("click", () => setMode("before")); $("bAfter").addEventListener("click", () => setMode("after"));
function resize(){ const w = $("wrap").clientWidth, h = $("wrap").clientHeight; renderer.setSize(w, h, false);
  camera.aspect = w / h; camera.updateProjectionMatrix(); placeCamera(); }
window.addEventListener("resize", resize); resize();

function frame(ms){
  const t = ms / 1000;
  if (playing && ms - lastTick > 700){ hour = (hour + 1) % 24; $("slider").value = hour; lastTick = ms; }
  update(t); world.updateMatrixWorld();
  items.forEach(o => project(o.pos, o.el)); project([1.1, 2.5, -4.3], meterEl);
  renderer.render(scene, camera); requestAnimationFrame(frame);
}
setMode("after"); requestAnimationFrame(frame);
</script>
"""


def render_house(forecast, rates, rows, limit_kw, currency, source_label, height=640):
    """forecast, rates: 24 values. rows: optimizer schedule rows (dicts)."""
    data = {
        "forecast": [round(float(v), 4) for v in forecast],
        "rates": [round(float(v), 4) for v in rates],
        "currency": currency,
        "limit": float(limit_kw),
        "appliances": [{"name": r["appliance"], "power": float(r["power_kw"]), "duration": int(r["duration_h"]),
                        "before_start": int(r["preferred_start"]), "after_start": int(r["optimal_start"])} for r in rows],
    }
    html = (TEMPLATE.replace("__THREE__", THREE_JS.read_text(encoding="utf-8"))
            .replace("__DATA__", json.dumps(data))
            .replace("__SOURCE__", source_label.replace("<", "").replace(">", "")))
    if hasattr(st, "iframe"):          # newer Streamlit
        try:
            st.iframe(html, height=height)
            return
        except Exception:
            pass
    components.html(html, height=height, scrolling=False)
