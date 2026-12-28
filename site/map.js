// The moving map. Data files are made by real/export_day.py and copied here by make_site.py.
{
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const calm = matchMedia("(prefers-reduced-motion:reduce)").matches;
const START = 4 * 3600, END = 86340, NEVER = 999999;      // the day runs from 04:00 to 04:00; times below are seconds after 04:00

// ---------- loading: number lists are packed as [type, base64 of gzip] ----------
const TYPES = {uint8: Uint8Array, int8: Int8Array, uint16: Uint16Array, int16: Int16Array, uint32: Uint32Array};
const packed = v => Array.isArray(v) && v.length == 2 && TYPES[v[0]];
async function unpack([type, text]) {
  const bytes = Uint8Array.from(atob(text), c => c.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new TYPES[type](await new Response(stream).arrayBuffer());
}
// lengths -> where each item starts
function starts(n) {
  const p = new Uint32Array(n.length + 1);
  for (let i = 0; i < n.length; i++) p[i + 1] = p[i] + n[i];
  return p;
}
async function unpackAll(d) {
  for (const k in d) {
    if (packed(d[k])) d[k] = await unpack(d[k]);
    else if (d[k] && d[k].n && d[k].x) await unpackAll(d[k]);
  }
  if (d.n && d.x) d.p = starts(d.n);
  return d;
}
async function load(name, what) {
  const r = await fetch(`data/${name}.json`);
  if (!r.ok) throw Error(name);
  const reader = r.body.getReader(), parts = [];
  let size = 0;
  for (;;) {
    const {done, value} = await reader.read();
    if (done) break;
    parts.push(value);
    size += value.length;
    $("msg").textContent = `Loading ${what}: ${(size / 1e6).toFixed(1)} MB`;
  }
  return unpackAll(JSON.parse(await new Blob(parts).text()));
}

// ---------- state ----------
const cv = $("cv"), g = cv.getContext("2d"), under = $("base"), b = under.getContext("2d");
let M = null, D = null, trips = null;                      // map, the day on show, timetable
const loaded = {};
let t = 12600, running = !calm, speed = 20, visible = true;
let W = 0, H = 0, dpr = 1, cx = 300, cy = 300, z = 0;      // centre in metres, z in pixels per metre
let stale = true, quarter = -1, sel = null, tick = 0;
const C = {};
const X = x => (x - cx) * z + W / 2, Y = y => H / 2 - (y - cy) * z;
// what the trip planner (trip.js) may use, and the hooks it fills in: under, over, clicked, selected, dayChanged
let mapLoaded;
const hooks = window.cityMap = {C, X, Y, load, riding: new Set(), mapReady: new Promise(done => mapLoaded = done), get M() { return M; }, get D() { return D; }, day: "",
  redraw: () => redraw(),
  play(start, pace) { t = start; setSpeed(pace); running = !calm; label(); redraw(); },
  fit(x0, x1, y0, y1) { fitBox(x0, x1, y0, y1); stale = true; redraw(); },
  vehicle: i => placeTrip(i) ? [at[0], at[1]] : null};

function readColours() {
  const s = document.createElement("span");
  document.body.append(s);
  for (const k of ["bg", "ink", "soft", "street", "water", "track", "tram", "bus", "slow", "jam", "car", "art"]) {
    s.style.color = `var(--${k})`;
    C[k] = getComputedStyle(s).color;
  }
  s.remove();
  stale = true;
}
function resize() {
  const r = $("box").getBoundingClientRect();
  W = r.width; H = r.height; dpr = Math.min(2, devicePixelRatio || 1);
  if (!z) z = Math.max(.075, W / 9500);                    // first look: the inner city
  for (const c of [cv, under]) { c.width = W * dpr; c.height = H * dpr; }
  stale = true;
}

// ---------- streets, river, stops ----------
function trace(L, i) {
  const a = L.p[i], e = L.p[i + 1];
  b.moveTo(X(L.x[a]), Y(L.y[a]));
  for (let k = a + 1; k < e; k++) b.lineTo(X(L.x[k]), Y(L.y[k]));
}
function addBoxes(L) {
  L.box = new Int16Array(L.n.length * 4);
  for (let i = 0; i < L.n.length; i++) {
    let x0 = 32767, x1 = -32768, y0 = 32767, y1 = -32768;
    for (let k = L.p[i]; k < L.p[i + 1]; k++) {
      x0 = Math.min(x0, L.x[k]); x1 = Math.max(x1, L.x[k]);
      y0 = Math.min(y0, L.y[k]); y1 = Math.max(y1, L.y[k]);
    }
    L.box.set([x0, x1, y0, y1], i * 4);
  }
}
const inView = (L, i) => X(L.box[i * 4 + 1]) > -9 && X(L.box[i * 4]) < W + 9 && Y(L.box[i * 4 + 2]) > -9 && Y(L.box[i * 4 + 3]) < H + 9;
// river banks come as loose pieces: join them end to end so they can be filled
function joinBanks(L) {
  const left = [], out = [], near = (a, c) => Math.hypot(a[0] - c[0], a[1] - c[1]) < 3;
  for (let i = 0; i < L.n.length; i++) {
    const a = [];
    for (let k = L.p[i]; k < L.p[i + 1]; k++) a.push([L.x[k], L.y[k]]);
    left.push(a);
  }
  while (left.length) {
    let ring = left.pop(), grew = true;
    while (grew && !near(ring[0], ring.at(-1))) {
      grew = false;
      for (let i = 0; i < left.length; i++) {
        const end = ring.at(-1), piece = left[i];
        if (!near(end, piece[0]) && !near(end, piece.at(-1))) continue;
        if (!near(end, piece[0])) piece.reverse();
        ring = ring.concat(piece.slice(1));
        left.splice(i, 1);
        grew = true;
        break;
      }
    }
    out.push(ring);
  }
  return out;
}
const PLACES = [["Bielany", 20.945, 52.288], ["Praga", 21.045, 52.258], ["Wola", 20.968, 52.236], ["Śródmieście", 21.013, 52.2325], ["Mokotów", 21.02, 52.196], ["Ursynów", 21.034, 52.148], ["Bemowo", 20.905, 52.249], ["Wilanów", 21.09, 52.164], ["Ochota", 20.98, 52.213], ["Żoliborz", 20.98, 52.27], ["Białołęka", 21.0, 52.325], ["Targówek", 21.06, 52.282], ["Wawer", 21.17, 52.205], ["Ursus", 20.885, 52.193], ["Włochy", 20.93, 52.19], ["Rembertów", 21.165, 52.26]]
  .map(([name, lon, lat]) => [name, (lon - 21.01) * 68185, (lat - 52.23) * 111200]);

const showStops = () => z > .16;
// street names from close up, stop names from closer still; one that would sit on another is left out
function drawNames() {
  if (z < .3) return;
  const taken = [], free = (x, y, w, h) => !taken.some(o => Math.abs(o[0] - x) < (o[2] + w) / 2 && Math.abs(o[1] - y) < (o[3] + h) / 2) && taken.push([x, y, w, h]);
  const write = (text, x, y) => { b.strokeText(text, x, y); b.fillText(text, x, y); };
  b.textAlign = "center"; b.textBaseline = "middle"; b.lineWidth = 4; b.strokeStyle = C.bg;
  if (z > .7) {
    b.font = "700 13px Archivo,Arial,sans-serif"; b.fillStyle = C.ink;
    for (let i = 0; i < M.sx.length; i++) {
      const x = X(M.sx[i]), y = Y(M.sy[i]) + 15;
      if (x < 0 || x > W || y < 0 || y > H) continue;
      const w = b.measureText(M.stops[i]).width;
      if (free(x, y, w + 8, 18)) write(M.stops[i], x, y);
    }
  }
  b.font = "500 13px Archivo,Arial,sans-serif"; b.fillStyle = C.soft;
  const L = M.roads, last = new Map();
  for (let kind = 0; kind < 5; kind++) for (let i = 0; i < L.n.length; i++) {
    if (M.kind[i] != kind || M.len[i] * z < 60 || !inView(L, i)) continue;
    const name = M.names[M.name[i]];
    if (!name) continue;
    let k = L.p[i], half = M.len[i] / 2;
    while (k < L.p[i + 1] - 2 && half > M.seg[k]) half -= M.seg[k++];
    const f = M.seg[k] ? half / M.seg[k] : 0, x = X(L.x[k] + f * (L.x[k + 1] - L.x[k])), y = Y(L.y[k] + f * (L.y[k + 1] - L.y[k]));
    if (x < 0 || x > W || y < 0 || y > H || (last.get(name) || []).some(o => Math.hypot(o[0] - x, o[1] - y) < 320)) continue;
    const w = b.measureText(name).width;
    let turn = Math.atan2(-(L.y[k + 1] - L.y[k]), L.x[k + 1] - L.x[k]);
    if (Math.abs(turn) > Math.PI / 2) turn -= Math.sign(turn) * Math.PI;      // never upside down
    if (M.len[i] * z < w * .8 || !free(x, y, Math.abs(Math.cos(turn)) * w + 18, Math.abs(Math.sin(turn)) * w + 18)) continue;
    last.set(name, [...(last.get(name) || []), [x, y]]);
    b.save(); b.translate(x, y); b.rotate(turn); write(name, 0, 0); b.restore();
  }
  b.textBaseline = "alphabetic";
}
function drawBase() {
  b.setTransform(dpr, 0, 0, dpr, 0, 0);
  b.fillStyle = C.bg; b.fillRect(0, 0, W, H);
  stale = false;
  if (!M) return;
  b.lineCap = b.lineJoin = "round";
  const strokeAll = (L, test, colour, width) => {
    b.beginPath();
    for (let i = 0; i < L.n.length; i++) if (test(i) && inView(L, i)) trace(L, i);
    b.strokeStyle = colour; b.lineWidth = width; b.stroke();
  };
  b.fillStyle = C.water; b.beginPath();
  for (const ring of M.banks) { ring.forEach((p, i) => i ? b.lineTo(X(p[0]), Y(p[1])) : b.moveTo(X(p[0]), Y(p[1]))); b.closePath(); }
  b.fill("evenodd");
  strokeAll(M.tracks, () => true, C.track, Math.max(.8, z * 5));
  const f = Math.max(.55, Math.min(5, z * 14)), n = M.roads.n.length;
  for (const [kind, w] of [[4, .9], [3, 1.4], [2, 2.1], [1, 2.6], [0, 3]]) strokeAll(M.roads, i => M.kind[i] == kind, C.street, w * f);
  if (D && $("lj").checked) {                              // ratio: 20 = free flow, 10 = half as fast
    const o = quarter * n;
    for (const [lo, hi, colour, w] of [[6, 10, C.slow, 1.6], [0, 6, C.jam, 2.4]])
      strokeAll(M.roads, i => D.ratio[o + i] >= lo && D.ratio[o + i] < hi && M.len[i] > 35, colour, Math.max(1.4, w * f));
  }
  if (sel?.shapes && D) {
    b.globalAlpha = .6; b.beginPath();
    for (const s of sel.shapes) trace(D.shapes, s);
    b.strokeStyle = C.ink; b.lineWidth = Math.max(3, 2 * f); b.stroke(); b.globalAlpha = 1;
  }
  if (showStops()) {
    b.fillStyle = C.bg; b.strokeStyle = C.ink; b.lineWidth = 1.2; b.beginPath();
    for (let i = 0; i < M.sx.length; i++) {
      const x = X(M.sx[i]), y = Y(M.sy[i]);
      if (x > -9 && x < W + 9 && y > -9 && y < H + 9) { b.moveTo(x + 3.5, y); b.arc(x, y, 3.5, 0, 7); }
    }
    b.fill(); b.stroke();
  }
  if (sel?.stop != null) {
    b.strokeStyle = C.ink; b.lineWidth = 3; b.beginPath();
    b.arc(X(M.sx[sel.stop]), Y(M.sy[sel.stop]), 9, 0, 7); b.stroke();
  }
  drawNames();
  if (z < .2) {
    b.font = "700 15px Archivo,Arial,sans-serif"; b.textAlign = "center"; b.lineWidth = 4; b.strokeStyle = C.bg; b.fillStyle = C.ink;
    for (const [name, x, y] of PLACES) { b.strokeText(name, X(x), Y(y)); b.fillText(name, X(x), Y(y)); }
  }
}

// ---------- where everything is at time t ----------
const at = [0, 0];                                         // the last position worked out
// last index in [lo, hi) whose value is not above v
function find(a, lo, hi, v) {
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (a[m] <= v) lo = m; else hi = m; }
  return lo;
}
// kt, kd: points of time and distance of a trip; between them it moves evenly
function placeTrip(i) {
  const a = D.kp[i], e = D.kp[i + 1];
  if (e - a < 2 || t < D.kt[a] || t >= D.kt[e - 1]) return false;
  const k = find(D.kt, a, e, t), dt = D.kt[k + 1] - D.kt[k];
  const d = D.kd[k] + (dt ? (t - D.kt[k]) / dt : 0) * (D.kd[k + 1] - D.kd[k]);
  const S = D.shapes, s = D.shape[i], u = Math.min(find(S.d, S.p[s], S.p[s + 1], d), S.p[s + 1] - 2);
  const len = S.d[u + 1] - S.d[u], f = len ? Math.min(1, (d - S.d[u]) / len) : 0;
  at[0] = S.x[u] + f * (S.x[u + 1] - S.x[u]);
  at[1] = S.y[u] + f * (S.y[u + 1] - S.y[u]);
  return true;
}
function placeCar(i) {
  const a = D.cp[i], e = D.cp[i + 1], k = find(D.enter, a, e, t), leave = k + 1 < e ? D.enter[k + 1] : D.carEnd[i];
  const road = D.ce[k], L = M.roads, last = L.p[road + 1] - 1;
  let u = L.p[road], f = (t - D.enter[k]) / Math.max(1, leave - D.enter[k]) * M.len[road];
  while (u < last - 1 && f > M.seg[u]) f -= M.seg[u++];
  const q = M.seg[u] ? Math.min(1, f / M.seg[u]) : 0, dx = L.x[u + 1] - L.x[u], dy = L.y[u + 1] - L.y[u], n = Math.hypot(dx, dy) || 1;
  at[0] = L.x[u] + q * dx + dy / n * 4;                    // 4 m to the right of the middle
  at[1] = L.y[u] + q * dy - dx / n * 4;
}
// whole minutes behind the timetable at stop call k
const minutesLate = k => Math.max(0, Math.floor(D.sa[k] / 60 - D.ss[k]));
function tripLate(i) {
  let late = 0;
  for (let k = D.sp[i]; k < D.sp[i + 1] && D.sa[k] <= t; k++) late = minutesLate(k);
  return late;
}
function prepare(d) {
  Object.assign(d, trips);
  d.kt = Uint32Array.from(d.kt, v => v * 2);
  d.sa = Uint32Array.from(d.sa, v => v == 65535 ? NEVER : v * 2);
  d.kp = starts(d.kn); d.sp = starts(d.sn); d.cp = starts(d.cn);
  const cars = d.cn.length, n = d.kn.length;
  d.carEnd = new Uint32Array(cars); d.enter = new Uint32Array(d.ce.length);
  for (let i = 0; i < cars; i++) {
    let s = d.cs[i];
    for (let k = d.cp[i]; k < d.cp[i + 1]; k++) { d.enter[k] = s; s += d.ct[k]; }
    d.carEnd[i] = s;
  }
  d.callsAt = new Map();                                   // stop -> [trip, call]
  for (let i = 0; i < n; i++) for (let k = d.sp[i]; k < d.sp[i + 1]; k++) {
    if (!d.callsAt.has(d.si[k])) d.callsAt.set(d.si[k], []);
    d.callsAt.get(d.si[k]).push([i, k]);
  }
  d.px = new Float32Array(n); d.py = new Float32Array(n);
  d.on = new Uint8Array(n); d.late = new Uint16Array(n); d.numbered = new Uint8Array(n);
  return d;
}

// ---------- drawing vehicles ----------
function drawCars() {
  const show = $("lc").checked, r = z < .08 ? .9 : z < .25 ? 1.4 : 2.6;
  let n = 0;
  for (const extra of [0, 1]) {
    const q = extra ? r * 1.5 : r;
    g.fillStyle = extra ? C.art : C.car; g.beginPath();
    for (let i = 0; i < D.cs.length; i++) {
      if (D.cf[i] != extra || D.cs[i] > t || t >= D.carEnd[i]) continue;
      n++;
      if (!show) continue;
      placeCar(i);
      const x = X(at[0]), y = Y(at[1]);
      if (x > 0 && x < W && y > 0 && y < H) g.rect(x - q, y - q, 2 * q, 2 * q);
    }
    g.fill();
  }
  return n;
}
// Every bus and tram carries its line number. Where two numbers would overlap, one of them becomes a dot;
// those that had a number in the last frame go first, so numbers don't flicker.
const HIGH = 18, CELL = 48;
function drawTransit(recount) {
  const list = [];
  let buses = 0, trams = 0, late = 0;
  for (let i = 0; i < D.kn.length; i++) {
    D.on[i] = placeTrip(i) ? 1 : 0;
    if (!D.on[i]) { D.numbered[i] = 0; continue; }
    if (recount) D.late[i] = tripLate(i);
    if (D.tram[i]) trams++; else { buses++; if (D.late[i] > 3) late++; }
    const x = D.px[i] = X(at[0]), y = D.py[i] = Y(at[1]);
    if (!$(D.tram[i] ? "lt" : "lb").checked || x < -20 || x > W + 20 || y < -20 || y > H + 20) { D.numbered[i] = 0; continue; }
    list.push(i);
  }
  const mine = i => hooks.riding.has(i) || sel && (sel.trip != null ? sel.trip == i : sel.line === D.line[i]);
  const rank = i => mine(i) ? 0 : D.numbered[i] ? 1 : 2;
  const order = [[], [], []], cells = new Map(), numbers = [], dots = [];
  for (const i of list) order[rank(i)].push(i);
  for (const i of order.flat()) {
    const w = D.lines[D.line[i]].length * 7.5 + 9, x = D.px[i], y = D.py[i], c = Math.floor(x / CELL), r = Math.floor(y / CELL);
    let free = true;
    for (let u = c - 1; free && u <= c + 1; u++) for (let v = r - 1; free && v <= r + 1; v++)
      for (const o of cells.get(u * 1000 + v) || []) if (Math.abs(o[0] - x) < (o[2] + w) / 2 + 1 && Math.abs(o[1] - y) < HIGH + 1) { free = false; break; }
    D.numbered[i] = free ? 1 : 0;
    if (!free) { dots.push(i); continue; }
    const key = c * 1000 + r;
    if (!cells.has(key)) cells.set(key, []);
    cells.get(key).push([x, y, w]);
    numbers.push([i, x, y, w]);
  }
  for (const tram of [0, 1]) {
    g.fillStyle = tram ? C.tram : C.bus; g.beginPath();
    for (const i of dots) if (D.tram[i] == tram) { g.moveTo(D.px[i] + 3, D.py[i]); g.arc(D.px[i], D.py[i], 3, 0, 7); }
    g.fill();
  }
  g.font = "700 13px Archivo,Arial,sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
  for (const [i, x, y, w] of numbers) {
    const chosen = mine(i);
    g.beginPath(); g.roundRect(x - w / 2, y - HIGH / 2, w, HIGH, D.tram[i] ? 0 : 5);
    g.fillStyle = D.tram[i] ? C.tram : C.bus; g.fill();
    g.strokeStyle = chosen ? C.ink : D.late[i] > 3 ? C.slow : C.bg; g.lineWidth = chosen ? 3 : D.late[i] > 3 ? 2.5 : 1; g.stroke();
    g.fillStyle = C.bg; g.fillText(D.lines[D.line[i]], x, y + 1);
  }
  return [buses, trams, late];
}
const clock = s => { const m = Math.floor((START + s) / 60); return String(Math.floor(m / 60) % 24).padStart(2, "0") + ":" + String(m % 60).padStart(2, "0"); };
function frame() {
  if (!D) return;
  const q = Math.min(95, Math.floor(t / 900));
  if (q != quarter) { quarter = q; stale = true; }
  if (stale) drawBase();
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  hooks.under?.(g);
  const recount = tick % 15 == 0, cars = drawCars(), [buses, trams, late] = drawTransit(recount);
  hooks.over?.(g, t);
  if (recount) {
    $("nb").textContent = buses.toLocaleString("en"); $("nt").textContent = trams.toLocaleString("en");
    $("nc").textContent = (Math.round(cars / D.share / 500) * 500).toLocaleString("en");
    $("nl").textContent = buses ? Math.round(late / buses * 100) + "%" : "–";
    $("clock").textContent = clock(t); $("time").value = t;
  }
  if (tick % 60 == 0) showInfo();
  tick++;
}
const redraw = () => { tick = 0; frame(); };

// ---------- the panel ----------
const badge = i => `<span class="no ${D.tram[i] ? "tram" : ""}">${esc(D.lines[D.line[i]])}</span>`;
const state = k => D.sa[k] == NEVER ? "not reached" : minutesLate(k) ? `<span class="late">${minutesLate(k)} min late</span>` : "on time";
const table = (heads, rows) => `<table><thead><tr>${heads.map(h => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table>`;
function stopInfo(s) {
  const calls = (D.callsAt.get(s) || []).filter(([, k]) => D.sa[k] >= t && D.ss[k] <= t / 60 + 60).sort((p, q) => D.ss[p[1]] - D.ss[q[1]]).slice(0, 20);
  return `<h3>${esc(M.stops[s])}</h3>` + (calls.length ? table(["Line", "Towards", "Due", ""], calls.map(([i, k]) =>
    `<tr><td>${badge(i)}</td><td>${esc(D.to[D.dest[i]])}</td><td>${clock(D.ss[k] * 60)}</td><td>${state(k)}</td></tr>`)) : "<p>No departures in the next hour.</p>");
}
function tripInfo(i) {
  const rows = [];
  for (let k = D.sp[i]; k < D.sp[i + 1]; k++) rows.push(`<tr class="${D.sa[k] < t ? "gone" : ""}"><td>${esc(M.stops[D.si[k]])}</td><td>${clock(D.ss[k] * 60)}</td><td>${state(k)}</td></tr>`);
  return `<h3>${badge(i)} to ${esc(D.to[D.dest[i]])}</h3>${D.on[i] ? "" : "<p>Not on the road at this time.</p>"}<button data-line="${D.line[i]}">See all of line ${esc(D.lines[D.line[i]])}</button>` + table(["Stop", "Due", ""], rows);
}
function lineInfo(l) {
  const all = [], now = [];
  let calls = 0, late = 0;
  for (let i = 0; i < D.kn.length; i++) if (D.line[i] == l) {
    all.push(i);
    if (D.on[i]) now.push(i);
    for (let k = D.sp[i]; k < D.sp[i + 1]; k++) if (D.sa[k] != NEVER) { calls++; if (minutesLate(k) > 3) late++; }
  }
  const first = Math.min(...all.map(i => D.ss[D.sp[i]])), last = Math.max(...all.map(i => D.ss[D.sp[i]]));
  return `<h3>${D.tram[all[0]] ? "Tram" : "Bus"} ${badge(all[0])}</h3><p>${all.length} trips, setting off from ${clock(first * 60)} to ${clock(last * 60)}. Over 3 minutes late at ${Math.round(100 * late / Math.max(1, calls))}% of stops. ${now.length ? `${now.length} out now:` : "None out now."}</p>`
    + now.map(i => `<button class="go" data-trip="${i}">${badge(i)}<span>${esc(D.to[D.dest[i]])}</span><span>${D.late[i] ? `<span class="late">${D.late[i]} min late</span>` : "on time"}</span></button>`).join("");
}
let shown = "";
function showInfo() {
  const h = !sel ? "<p>Click a bus, a tram or a stop to see its times.</p>" : sel.stop != null ? stopInfo(sel.stop) : sel.trip != null ? tripInfo(sel.trip) : lineInfo(sel.line);
  if (h != shown) $("info").innerHTML = shown = h;
}
// what: {stop}, {trip} or {line}, or null for nothing
function select(what) {
  sel = what;
  if (sel?.trip != null) sel.shapes = [D.shape[sel.trip]];
  if (sel?.line != null) sel.shapes = [...new Set([...D.shape].filter((_, i) => D.line[i] == sel.line))];
  stale = true;
  redraw();
}
function fitLine() {
  let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
  for (const s of sel.shapes) for (let k = D.shapes.p[s]; k < D.shapes.p[s + 1]; k++) {
    x0 = Math.min(x0, D.shapes.x[k]); x1 = Math.max(x1, D.shapes.x[k]); y0 = Math.min(y0, D.shapes.y[k]); y1 = Math.max(y1, D.shapes.y[k]);
  }
  fitBox(x0, x1, y0, y1);
}
function fitBox(x0, x1, y0, y1) {
  goal = glide = null;
  cx = (x0 + x1) / 2; cy = (y0 + y1) / 2;
  z = Math.max(.012, Math.min(.5, (W - 80) / (x1 - x0 + 1), (H - 80) / (y1 - y0 + 1)));
}
// used by the list of lines further down the page
window.showLine = name => {
  hooks.selected?.();
  $("map").scrollIntoView();
  if (!D) { waiting = name; return; }
  select({line: D.lines.indexOf(name)});
  if (!D.on.some((on, i) => on && D.line[i] == sel.line)) {   // nobody out now: jump to its first trip
    let first = END;
    for (let i = 0; i < D.kn.length; i++) if (D.line[i] == sel.line && D.kn[i] > 1) first = Math.min(first, D.kt[D.kp[i]]);
    t = Math.min(END, first + 300);
  }
  fitLine(); stale = true; redraw();
};
let waiting = null;
$("info").onclick = e => {
  const q = e.target.closest("button");
  if (!q) return;
  if (q.dataset.line) { select({line: +q.dataset.line}); fitLine(); stale = true; redraw(); return; }
  const i = +q.dataset.trip;
  cx += (D.px[i] - W / 2) / z; cy -= (D.py[i] - H / 2) / z;
  select({trip: i});
};
const plain = s => s.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/ł/g, "l");
$("find").oninput = () => {
  const q = plain($("find").value.trim()), out = [];
  if (!q || !D) { $("hits").innerHTML = ""; return; }
  D.lines.forEach((l, i) => { if (plain(l).startsWith(q)) out.push([plain(l) == q ? 0 : 1, `Line ${l}`, "line", i]); });
  if (q.length > 1) M.stops.forEach((s, i) => { const n = plain(s); if (n.includes(q)) out.push([n.startsWith(q) ? 2 : 3, s, "stop", i]); });
  $("hits").innerHTML = out.sort((p, r) => p[0] - r[0]).slice(0, 7).map(([, text, kind, i]) => `<button data-kind="${kind}" data-i="${i}">${esc(text)}</button>`).join("") || "<p>Nothing found.</p>";
};
$("find").onkeydown = e => { if (e.key == "Enter") $("hits").querySelector("button")?.click(); };
$("hits").onclick = e => {
  const q = e.target.closest("button");
  if (!q) return;
  const i = +q.dataset.i;
  $("hits").innerHTML = "";
  if (q.dataset.kind == "line") return showLine(D.lines[i]);
  goal = glide = null;
  cx = M.sx[i]; cy = M.sy[i]; z = Math.max(z, .8);
  select({stop: i});
};

// ---------- moving and clicking the map ----------
function zoom(f, x = W / 2, y = H / 2) {
  const n = limit(z * f);
  cx += (x - W / 2) * (1 / z - 1 / n); cy -= (y - H / 2) * (1 / z - 1 / n);
  z = n; stale = true;
}
// zooming and letting go of a drag carry on smoothly; loop() moves them along
const LOW = .012, HIGHEST = 5, limit = v => Math.max(LOW, Math.min(HIGHEST, v));
let goal = null, glide = null;
function zoomTo(f, x = W / 2, y = H / 2) {
  glide = null; $("tip").hidden = true;
  if (calm) return zoom(f, x, y);
  goal = {z: limit((goal ? goal.z : z) * f), x, y};
}
function ease(ms) {
  if (goal) {
    zoom((goal.z / z) ** (1 - Math.exp(-ms / 70)), goal.x, goal.y);
    if (Math.abs(goal.z / z - 1) < .002) goal = null;
  }
  if (glide) {
    pan(glide[0] * ms, glide[1] * ms);
    const slow = Math.exp(-ms / 220);
    glide = Math.hypot(...glide) < .02 ? null : [glide[0] * slow, glide[1] * slow];
  }
}
const pan = (dx, dy) => { cx -= dx / z; cy += dy / z; stale = true; };
$("in").onclick = () => zoomTo(1.8);
$("out").onclick = () => zoomTo(1 / 1.8);
$("home").onclick = () => { goal = glide = null; cx = 300; cy = 300; z = Math.max(.075, W / 9500); stale = true; };
cv.ondblclick = e => zoomTo(e.shiftKey ? 1 / 2.2 : 2.2, e.offsetX, e.offsetY);
function fill(on) {
  $("map").classList.toggle("fill", on);
  $("full").setAttribute("aria-pressed", on);
  document.body.style.overflow = on ? "hidden" : "";
}
$("full").onclick = () => fill(!$("map").classList.contains("fill"));
addEventListener("keydown", e => { if (e.key == "Escape") fill(false); });
let pageMoved = -1e9;
addEventListener("scroll", () => pageMoved = performance.now(), {passive: true});
cv.addEventListener("wheel", e => {                        // scrolling zooms, but a page scroll that slides over the map carries on
  if (!e.ctrlKey && performance.now() - pageMoved < 250) return;
  e.preventDefault();
  const pixels = e.deltaY * (e.deltaMode == 1 ? 33 : e.deltaMode == 2 ? 400 : 1);
  zoomTo(Math.exp(-Math.max(-240, Math.min(240, pixels)) * (e.ctrlKey && Math.abs(pixels) < 50 ? .01 : .003)), e.offsetX, e.offsetY);
}, {passive: false});
function vehicleAt(x, y) {
  let best = 16, hit = null;
  for (let i = 0; i < D.kn.length; i++) {
    if (!D.on[i] || !$(D.tram[i] ? "lt" : "lb").checked) continue;
    const d = Math.hypot(D.px[i] - x, D.py[i] - y) - (D.numbered[i] ? 4 : 0);
    if (d < best) { best = d; hit = i; }
  }
  return hit;
}
function stopAt(x, y) {
  let best = 11, hit = null;
  if (showStops()) for (let i = 0; i < M.sx.length; i++) {
    const d = Math.hypot(X(M.sx[i]) - x, Y(M.sy[i]) - y);
    if (d < best) { best = d; hit = i; }
  }
  return hit;
}
const fingers = new Map();
let moved = 0, pace = [0, 0, 0];                            // speed of the drag, pixels per ms
cv.onpointerdown = e => {
  cv.setPointerCapture(e.pointerId);
  fingers.set(e.pointerId, [e.offsetX, e.offsetY]);
  if (fingers.size == 1) moved = 0;
  goal = glide = null; pace = [0, 0, performance.now()];
  $("tip").hidden = true;
};
cv.onpointermove = e => {
  const old = fingers.get(e.pointerId), now = [e.offsetX, e.offsetY];
  if (!old) return hover(e);
  if (fingers.size == 2) {
    const other = [...fingers].find(p => p[0] != e.pointerId)[1];
    const before = Math.hypot(old[0] - other[0], old[1] - other[1]), after = Math.hypot(now[0] - other[0], now[1] - other[1]);
    if (before > 5) zoom(after / before, other[0], other[1]);
    moved = 1e6;                                             // a pinch: no glide, no click
  } else {
    moved += Math.abs(now[0] - old[0]) + Math.abs(now[1] - old[1]);
    if (moved > 4) {
      pan(now[0] - old[0], now[1] - old[1]);
      cv.style.cursor = "grabbing";
      const clock = performance.now(), ms = Math.max(4, clock - pace[2]);
      pace = [.6 * pace[0] + .4 * (now[0] - old[0]) / ms, .6 * pace[1] + .4 * (now[1] - old[1]) / ms, clock];
    }
  }
  fingers.set(e.pointerId, now);
};
cv.onpointerup = e => {
  fingers.delete(e.pointerId);
  cv.style.cursor = "";
  if (moved > 4 && moved < 99999 && !fingers.size && !calm && performance.now() - pace[2] < 60) glide = pace.slice(0, 2);
  if (moved > 4 || !D) return;
  if (hooks.clicked?.(cx + (e.offsetX - W / 2) / z, cy - (e.offsetY - H / 2) / z)) return;
  const trip = vehicleAt(e.offsetX, e.offsetY), stop = trip == null ? stopAt(e.offsetX, e.offsetY) : null;
  select(trip != null ? {trip} : stop != null ? {stop} : null);
  if (sel) hooks.selected?.();
};
cv.onpointercancel = e => fingers.delete(e.pointerId);
cv.onpointerleave = () => $("tip").hidden = true;
function hover(e) {
  if (!D || e.pointerType == "touch") return;
  const i = vehicleAt(e.offsetX, e.offsetY), s = i == null ? stopAt(e.offsetX, e.offsetY) : null, tip = $("tip");
  tip.hidden = i == null && s == null;
  cv.style.cursor = tip.hidden ? "" : "pointer";
  if (tip.hidden) return;
  tip.textContent = i == null ? M.stops[s] : `${D.tram[i] ? "Tram" : "Bus"} ${D.lines[D.line[i]]} to ${D.to[D.dest[i]]}, ${D.late[i] ? D.late[i] + " min late" : "on time"}`;
  tip.style.left = Math.max(0, Math.min(W - 255, e.offsetX + 14)) + "px";
  tip.style.top = Math.min(H - 50, e.offsetY + 14) + "px";
}
cv.onkeydown = e => {
  const step = {ArrowLeft: [60, 0], ArrowRight: [-60, 0], ArrowUp: [0, 60], ArrowDown: [0, -60]}[e.key];
  if (step) { e.preventDefault(); pan(...step); }
  else if (e.key == "+" || e.key == "=") zoomTo(1.6);
  else if (e.key == "-") zoomTo(1 / 1.6);
  else if (e.key == "0") $("home").click();
};

// ---------- time and switches ----------
$("sp").innerHTML = [1, 20, 60, 300].map(s => `<button data-s="${s}" aria-pressed="${s == speed}">${s}×</button>`).join("");
$("sp").onclick = e => {
  const q = e.target.closest("button");
  if (q) setSpeed(+q.dataset.s);
};
function setSpeed(s) {
  speed = s;
  for (const c of $("sp").children) c.setAttribute("aria-pressed", +c.dataset.s == s);
}
const label = () => $("play").textContent = running ? "Pause" : "Play";
$("play").onclick = () => { if (!running && t >= END) t = 0; running = !running; label(); };
$("time").oninput = () => { t = +$("time").value; redraw(); };
for (const k of ["lt", "lb", "lc", "lj"]) $(k).onchange = () => { stale = true; redraw(); };
let asked = 0;
async function showDay() {
  const agent = $("rl").getAttribute("aria-pressed") == "true", name = `${$("art").checked ? "artificial" : "ordinary"}_${agent ? "rl" : "fixed"}`, me = ++asked;
  try {
    if (!loaded[name]) loaded[name] = prepare(await load(name, agent ? "the day with agent lights" : "the day with textbook lights"));
    if (me != asked) return;
    D = loaded[name]; hooks.day = name;
    for (const k in loaded) if (k != name && Object.keys(loaded).length > 2) { delete loaded[k]; break; }
    $("msg").textContent = ""; quarter = -1;
    select(sel);
    mapLoaded(); hooks.dayChanged?.();
    if (waiting) { showLine(waiting); waiting = null; }
  } catch (e) { failed(e); }
}
function failed(e) {
  $("msg").textContent = location.protocol == "file:" ? "The map needs a web server. Run: python -m http.server -d site" : "The map data didn't load. Reload the page to try again.";
  console.error(e);
}
const lights = agent => { $("rl").setAttribute("aria-pressed", agent); $("fx").setAttribute("aria-pressed", !agent); showDay(); };
$("rl").onclick = () => lights(true);
$("fx").onclick = () => lights(false);
$("art").onchange = showDay;

let before = 0;
function loop(now) {
  if (D && visible) {
    ease(Math.min(50, now - before));
    if (running) {
      t = Math.min(END, t + Math.min(100, now - before) / 1000 * speed);
      if (t >= END) { running = false; label(); }
      frame();
    } else if (stale) frame();
  }
  before = now;
  requestAnimationFrame(loop);
}
const sizes = new ResizeObserver(() => { resize(); drawBase(); frame(); });
const inSight = new IntersectionObserver(e => visible = e.at(-1).isIntersecting);
const themes = new MutationObserver(() => { readColours(); frame(); });
readColours(); resize(); label(); showInfo();
sizes.observe($("box")); inSight.observe($("box"));
themes.observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});
matchMedia("(prefers-color-scheme:dark)").addEventListener("change", () => { readColours(); frame(); });
(async () => {
  try {
    const m = await load("map", "the streets");
    trips = await load("trips", "the timetable");
    const L = m.roads;
    m.seg = new Float32Array(L.x.length); m.len = new Float32Array(L.n.length);
    for (let i = 0; i < L.n.length; i++) for (let k = L.p[i]; k < L.p[i + 1] - 1; k++) m.len[i] += m.seg[k] = Math.hypot(L.x[k + 1] - L.x[k], L.y[k + 1] - L.y[k]);
    addBoxes(L); addBoxes(m.tracks);
    m.banks = joinBanks(m.water);
    M = m;
    drawBase();
    await showDay();
  } catch (e) { failed(e); }
})();
requestAnimationFrame(loop);
}
