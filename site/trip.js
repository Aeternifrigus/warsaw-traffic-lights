// The trip planner: from A to B by car, bus or tram through the simulated day that the map shows.
// Cars take the quickest streets at the simulated speeds. Buses and trams are the simulated ones, with their delays.
{
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const plain = s => s.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/ł/g, "l").trim();
const city = window.cityMap;
const INF = 1e9, NEVER = 999999, DAY = 86400, START = 4 * 3600;
const WALK_SPEED = 1.2, DETOUR = 1.3, WALK = 400, FAR_WALK = 1200, CHANGE = 180, RIDES = 3;   // m/s, straight line to path, metres, metres, seconds, vehicles
const IDLE = .8 / 3600, RESTART = .012;                    // litres per second standing and per restart: assumed
const EXAMPLES = [["Metro Ursynów", "Pl. Wilsona", "08:00"], ["Lotnisko Chopina", "Centrum", "16:30"], ["Wilanów", "Stare Miasto", "12:00"], ["Gocławek", "Metro Młociny", "07:15"]];
const YELLOW = "#ffcf0d", BLACK = "#161616";

let G = null, stops = null, near = null, ready = null;     // street graph, stop groups by name, stops near each stop
const times = {};
const ends = {from: null, to: null};                       // {name, x, y}
let options = [], chosen = null, picking = null, asked = 0;

// ---------- data ----------
const walkTime = metres => Math.ceil(metres * DETOUR / WALK_SPEED);
function starts(n) { const p = new Uint32Array(n.length + 1); for (let i = 0; i < n.length; i++) p[i + 1] = p[i] + n[i]; return p; }
// one entry per stop name; the few names used in several towns get a number
function groupStops(M) {
  const byName = new Map(), out = new Map();
  M.stops.forEach((s, i) => {
    const name = s.replace(/ \d+$/, "");
    if (!byName.has(name)) byName.set(name, []);
    const groups = byName.get(name), g = groups.find(g => Math.hypot(g.x - M.sx[i], g.y - M.sy[i]) < 1500);
    if (g) { g.x += (M.sx[i] - g.x) / ++g.n; g.y += (M.sy[i] - g.y) / g.n; } else groups.push({x: M.sx[i], y: M.sy[i], n: 1});
  });
  for (const [name, groups] of byName) groups.sort((a, b) => Math.hypot(a.x, a.y) - Math.hypot(b.x, b.y)).forEach((g, k) => {
    const full = k ? `${name} (${k + 1})` : name;
    out.set(plain(full), {name: full, x: g.x, y: g.y});
  });
  return out;
}
function stopsAround(M, x, y, reach) {
  const out = [];
  for (let i = 0; i < M.sx.length; i++) {
    const d = Math.hypot(M.sx[i] - x, M.sy[i] - y);
    if (d <= reach) out.push([i, d]);
  }
  return out;
}
function prepare() {
  return ready ||= (async () => {
    await city.mapReady;
    G = await city.load("graph", "the street network");
    $("msg").textContent = "";
    G.tp = starts(G.turns);
    const n = G.metres.length;
    G.moving = new Float32Array(n);                        // litres to drive each street at 1 litre per 100 km
    const V = [10, 30, 50, 70, 90, 120], F = [1.35, 1.1, .98, .95, 1.02, 1.3];
    for (let e = 0; e < n; e++) {
      const v = Math.min(120, Math.max(10, G.metres[e] / (G.free[e] / 10) * 3.6)), k = Math.min(4, V.findLastIndex(u => u <= v));
      G.moving[e] = G.metres[e] / 1e5 * (F[k] + (F[k + 1] - F[k]) * (v - V[k]) / (V[k + 1] - V[k]));
    }
    stops = groupStops(city.M);
    near = [];
    $("stopnames").innerHTML = [...stops.values()].map(s => `<option value="${esc(s.name)}">`).join("");
  })().catch(e => { ready = null; throw e; });
}
async function streetTimes(name) {
  if (!times[name]) { times[name] = (await city.load("times_" + name, "street times")).half; $("msg").textContent = ""; }
  return times[name];
}

// ---------- by car ----------
// nearest point of street e: distance, and how far along it (0 to 1)
function project(L, e, x, y) {
  let best = INF, at = 0, run = 0;
  for (let k = L.p[e]; k < L.p[e + 1] - 1; k++) {
    const dx = L.x[k + 1] - L.x[k], dy = L.y[k + 1] - L.y[k], s = city.M.seg[k];
    const f = s ? Math.max(0, Math.min(1, ((x - L.x[k]) * dx + (y - L.y[k]) * dy) / (s * s))) : 0;
    const d = Math.hypot(L.x[k] + f * dx - x, L.y[k] + f * dy - y);
    if (d < best) { best = d; at = run + f * s; }
    run += s;
  }
  return [best, run ? Math.min(1, at / run) : 0];
}
// the streets beside a point, as Map(street -> how far along)
function streetsAt(p) {
  const L = city.M.roads, found = [];
  let best = INF;
  for (let e = 0; e < G.cars.length; e++) {
    if (!G.cars[e]) continue;
    const o = e * 4, away = Math.max(L.box[o] - p.x, p.x - L.box[o + 1], L.box[o + 2] - p.y, p.y - L.box[o + 3]);
    if (away > best + 25) continue;
    const [d, f] = project(L, e, p.x, p.y);
    found.push([e, d, f]);
    best = Math.min(best, d);
  }
  return best > FAR_WALK ? null : new Map(found.filter(q => q[1] <= best + 25).map(q => [q[0], q[2]]));
}
class Heap {                                               // smallest first
  constructor() { this.a = []; }
  push(v) {
    const a = this.a;
    let i = a.push(v) - 1;
    while (i && a[(i - 1) >> 1][0] > v[0]) { a[i] = a[(i - 1) >> 1]; i = (i - 1) >> 1; }
    a[i] = v;
  }
  pop() {
    const a = this.a, top = a[0], v = a.pop();
    if (a.length) {
      let i = 0;
      for (;;) {
        let c = 2 * i + 1;
        if (c >= a.length) break;
        if (c + 1 < a.length && a[c + 1][0] < a[c][0]) c++;
        if (a[c][0] >= v[0]) break;
        a[i] = a[c]; i = c;
      }
      a[i] = v;
    }
    return top;
  }
}
const secondsOn = (half, e, t) => half[e * 96 + Math.min(95, Math.floor(t / 900))] / 2;
function litresOn(e, seconds, l100) {
  const wait = Math.max(0, seconds - G.free[e] / 10);
  return G.moving[e] * l100 + wait * IDLE + RESTART * Math.min(1, wait / 30);
}
// best way for least time or least fuel: list of [street, from share, to share]
function drive(half, from, to, t0, l100, leastFuel) {
  const n = G.metres.length, best = new Float64Array(n).fill(INF), prev = new Int32Array(n).fill(-1), heap = new Heap();
  const cost = (e, s) => leastFuel ? litresOn(e, s, l100) : s;
  let goal = INF, last = -1, before = -1, direct = null;
  for (const [e, f] of from) {
    const s = secondsOn(half, e, t0);
    if (to.has(e) && to.get(e) >= f && cost(e, s) * (to.get(e) - f) < goal) { goal = cost(e, s) * (to.get(e) - f); direct = e; }
    best[e] = cost(e, s) * (1 - f);
    heap.push([best[e], t0 + s * (1 - f), e]);
  }
  while (heap.a.length) {
    const [c, t, e] = heap.pop();
    if (c >= goal) break;
    if (c > best[e]) continue;
    for (let k = G.tp[e]; k < G.tp[e + 1]; k++) {
      const u = G.to[k];
      if (!G.cars[u]) continue;
      const s = secondsOn(half, u, t), w = cost(u, s);
      if (to.has(u) && c + w * to.get(u) < goal) { goal = c + w * to.get(u); last = u; before = e; direct = null; }
      if (c + w < best[u]) { best[u] = c + w; prev[u] = e; heap.push([c + w, t + s, u]); }
    }
  }
  if (goal >= INF) return null;
  if (direct != null) return [[direct, from.get(direct), to.get(direct)]];
  const path = [[last, 0, to.get(last)]];
  for (let e = before; e >= 0; e = prev[e]) path.push([e, prev[e] < 0 ? from.get(e) : 0, 1]);
  return path.reverse();
}
// time, distance, fuel and the line on the map with the moment at every point
function follow(half, path, t0, l100) {
  const L = city.M.roads, track = [];
  let t = t0, metres = 0, litres = 0;
  for (const [e, a, b] of path) {
    const s = secondsOn(half, e, t), total = city.M.len[e] || 1;
    const add = share => {
      let left = share * total, k = L.p[e];
      while (k < L.p[e + 1] - 2 && left > city.M.seg[k]) left -= city.M.seg[k++];
      const f = city.M.seg[k] ? Math.min(1, left / city.M.seg[k]) : 0;
      track.push([t + s * (share - a), L.x[k] + f * (L.x[k + 1] - L.x[k]), L.y[k] + f * (L.y[k + 1] - L.y[k])]);
    };
    add(a);
    for (let k = L.p[e] + 1, run = 0; k < L.p[e + 1] - 1; k++) {
      run += city.M.seg[k - 1];
      if (run / total > a && run / total < b) track.push([t + s * (run / total - a), L.x[k], L.y[k]]);
    }
    add(b);
    t += s * (b - a); metres += G.metres[e] * (b - a); litres += litresOn(e, s, l100) * (b - a);
  }
  return {track, seconds: t - t0, metres, litres};
}
function shared(p, q) {                                    // share of the longer drive that both have in common
  const a = new Set(p.map(x => x[0])), sum = l => l.reduce((s, x) => s + G.metres[x[0]], 0);
  return sum(q.filter(x => a.has(x[0]))) / Math.max(sum(p), sum(q), 1);
}
function byCar(half, A, B, t0, set) {
  const from = streetsAt(A), to = streetsAt(B);
  if (!from || !to) return [];
  const quick = drive(half, from, to, t0, set.l100, false), thrifty = drive(half, from, to, t0, set.l100, true), out = [];
  for (const [path, title] of [[quick, "Car"], [thrifty, "Car, least fuel"]]) {
    if (!path || out.length && shared(quick, path) >= .9) continue;
    const r = follow(half, path, t0, set.l100);
    const names = [];
    for (const [e] of path) { const s = city.M.names[city.M.name[e]]; if (s && s != names.at(-1)) names.push(s); }
    const long = new Map();
    for (const [e, a, b] of path) { const s = city.M.names[city.M.name[e]]; if (s) long.set(s, (long.get(s) || 0) + G.metres[e] * (b - a)); }
    const main = [...long].sort((p, q) => q[1] - p[1]).slice(0, 4).map(p => p[0]);
    out.push({kind: "car", title, t0, end: t0 + r.seconds + set.park * 60, driven: t0 + r.seconds, track: r.track, metres: r.metres, litres: r.litres,
      pln: r.litres * set.price, via: [...new Set(names)].filter(s => main.includes(s)), park: set.park});
  }
  if (out[1] && out[1].litres >= out[0].litres * .99) out.pop();   // not worth a card
  return out;
}

// ---------- by bus and tram: scan all departures in order of time, keeping the earliest arrival per stop and number of vehicles ----------
function departures(D) {
  if (D.departures) return D.departures;
  const SLOT = 2, count = new Uint32Array(DAY / SLOT + 2), trip = D.tripOf = new Uint16Array(D.sa.length), usable = new Uint8Array(D.sa.length);
  for (let i = 0; i < D.kn.length; i++) for (let k = D.sp[i]; k < D.sp[i + 1]; k++) {
    trip[k] = i;
    if (k + 1 < D.sp[i + 1] && D.sa[k + 1] != NEVER && D.sa[k] <= DAY) { usable[k] = 1; count[D.sa[k] / SLOT + 1]++; }
  }
  for (let s = 1; s < count.length; s++) count[s] += count[s - 1];
  D.firstAt = count.slice();
  const order = new Uint32Array(count.at(-1));
  for (let k = 0; k < usable.length; k++) if (usable[k]) order[count[D.sa[k] / SLOT]++] = k;
  return D.departures = order;
}
const neighbours = s => near[s] ||= stopsAround(city.M, city.M.sx[s], city.M.sy[s], WALK).filter(q => q[0] != s).map(([i, d]) => [i, walkTime(d)]);
function reachable(p) {
  const close = stopsAround(city.M, p.x, p.y, WALK);
  return new Map((close.length ? close : stopsAround(city.M, p.x, p.y, FAR_WALK)).map(([i, d]) => [i, walkTime(d)]));
}
function byTransit(D, A, B, t0, allow) {
  const order = departures(D), n = city.M.sx.length, access = reachable(A), egress = reachable(B);
  if (!access.size || !egress.size) return null;
  const layers = () => Array.from({length: RIDES + 1}, () => new Int32Array(n));
  const at = layers(), board = layers(), off = layers(), walked = layers(), rode = layers();   // arrival; its last ride's first and last call; stop it was walked from, or -1; arrival by vehicle
  for (const a of [...at, ...rode]) a.fill(INF);
  for (const [s, w] of access) at[0][s] = t0 + w;
  const on = Array.from({length: RIDES + 1}, () => new Int32Array(D.kn.length).fill(-1));
  let best = INF;
  for (let q = D.firstAt[Math.ceil(t0 / 2)]; q < order.length; q++) {
    const k = order[q], leave = D.sa[k];
    if (leave > best + 600) break;                         // a little longer, to find ways with fewer changes
    const i = D.tripOf[k];
    if (allow != null && D.tram[i] != allow) continue;
    const s = D.si[k], u = D.si[k + 1], arrive = D.sa[k + 1];
    for (let r = 1; r <= RIDES; r++) {
      if (on[r][i] < 0 && at[r - 1][s] + (r > 1 ? CHANGE : 0) <= leave) on[r][i] = k;
      if (on[r][i] < 0 || arrive >= rode[r][u]) continue;
      rode[r][u] = arrive;
      const set = (stop, when, by) => {
        if (when >= at[r][stop]) return;
        at[r][stop] = when; board[r][stop] = on[r][i]; off[r][stop] = k + 1; walked[r][stop] = by;
        if (egress.has(stop)) best = Math.min(best, when + egress.get(stop));
      };
      set(u, arrive, -1);
      for (const [stop, w] of neighbours(u)) set(stop, arrive + w, u);
    }
  }
  let pick = null;                                         // each change must win at least 2 minutes
  for (let r = 1; r <= RIDES; r++) for (const [s, w] of egress) {
    const end = at[r][s] + w, score = end + 120 * r;
    if (at[r][s] < INF && (!pick || score < pick.score)) pick = {score, end, r, s, w};
  }
  if (!pick) return null;
  const point = s => [city.M.sx[s], city.M.sy[s]], legs = [];
  let s = pick.s;
  legs.unshift({kind: "walk", from: s, t0: pick.end - pick.w, t1: pick.end, a: point(s), b: [B.x, B.y]});
  for (let r = pick.r; r > 0; r--) {
    const k = board[r][s], o = off[r][s], w = walked[r][s];
    if (w >= 0) {
      const long = walkTime(Math.hypot(city.M.sx[w] - city.M.sx[s], city.M.sy[w] - city.M.sy[s]));
      legs.unshift({kind: "walk", from: w, to: s, t0: D.sa[o], t1: D.sa[o] + long, a: point(w), b: point(s)});
    }
    legs.unshift({kind: "ride", trip: D.tripOf[k], board: k, off: o, t0: D.sa[k], t1: D.sa[o], a: point(D.si[k]), b: point(D.si[o])});
    s = D.si[k];
  }
  legs.unshift({kind: "walk", to: s, t0, t1: t0 + access.get(s), a: [A.x, A.y], b: point(s)});
  return tidy(D, legs, t0, pick.end);
}
function tidy(D, legs, t0, end) {
  // two walks in a row (off, across to another stop, on to the goal) are one walk
  for (let i = legs.length - 1; i > 0; i--) if (legs[i].kind == "walk" && legs[i - 1].kind == "walk") legs.splice(i - 1, 2, {...legs[i - 1], to: legs[i].to, t1: legs[i].t1, b: legs[i].b, via: legs[i].a});
  const rides = legs.filter(l => l.kind == "ride");
  for (const l of rides) l.line = clip(D, l);
  const walk = legs.filter(l => l.kind == "walk").reduce((m, l) => m + l.t1 - l.t0, 0) * WALK_SPEED;
  return {kind: "transit", t0, end, legs, rides, walk, ticket: ticket(D, rides)};
}
// the part of a trip's line between two calls, using how far along it the vehicle was
function clip(D, l) {
  const far = when => {
    let k = D.kp[l.trip];
    while (k < D.kp[l.trip + 1] - 2 && D.kt[k + 1] <= when) k++;
    const span = D.kt[k + 1] - D.kt[k];
    return D.kd[k] + (span ? Math.max(0, Math.min(1, (when - D.kt[k]) / span)) : 0) * (D.kd[k + 1] - D.kd[k]);
  };
  const S = D.shapes, s = D.shape[l.trip], a = far(l.t0), b = far(l.t1), out = [l.a];
  for (let k = S.p[s]; k < S.p[s + 1]; k++) if (S.d[k] > a && S.d[k] < b) out.push([S.x[k], S.y[k]]);
  out.push(l.b);
  return out;
}
// normal single tickets, tariff checked 28 December 2026: warszawa19115.pl
function ticket(D, rides) {
  const zone = rides.flatMap(l => [G.zone[D.si[l.board]], G.zone[D.si[l.off]]]), minutes = (rides.at(-1).t1 - rides[0].t0) / 60;
  if (zone.includes(0)) return null;
  const outer = zone.includes(2);                          // 3 is the border, valid with either zone
  if (minutes <= 20) return ["20-minute ticket", 3.4];
  if (!outer && minutes <= 75) return ["75-minute ticket, zone 1", 4.4];
  if (minutes <= 90) return ["90-minute ticket", 7];
  return outer ? ["24-hour ticket, zones 1 and 2", 26] : ["24-hour ticket, zone 1", 15];
}

// ---------- putting a plan together ----------
function plan(D, half, A, B, t0, set) {
  const out = byCar(half, A, B, t0, set);
  const mixed = byTransit(D, A, B, t0, null), seen = new Set();
  const isTram = r => r.rides.every(l => D.tram[l.trip]), isBus = r => r.rides.every(l => !D.tram[l.trip]);
  for (const [r, title] of [[mixed, "Bus and tram"], [byTransit(D, A, B, t0, 0), "Bus only"], [byTransit(D, A, B, t0, 1), "Tram only"]]) {
    if (!r) continue;
    const key = r.rides.map(l => l.board + "-" + l.off).join();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push({...r, title: isTram(r) ? "Tram only" : isBus(r) ? "Bus only" : title});
  }
  const far = Math.hypot(A.x - B.x, A.y - B.y);
  if (far < 2000) out.push({kind: "walk", title: "Walk", t0, end: t0 + walkTime(far), walk: far * DETOUR, legs: [{kind: "walk", t0, t1: t0 + walkTime(far), a: [A.x, A.y], b: [B.x, B.y]}], rides: []});
  return out;
}
const cost = o => o.kind == "car" ? o.pln : o.kind == "walk" ? 0 : o.ticket?.[1];
const mins = o => Math.round((o.end - o.t0) / 60);
function verdict(all) {
  const car = all.find(o => o.kind == "car"), pt = all.filter(o => o.kind == "transit").sort((a, b) => a.end - b.end)[0];
  if (!car && !pt) return "";
  if (!car) return "No drive found from here, so only buses and trams are shown.";
  if (!pt) return "No bus or tram connection found, so only the car is shown.";
  const gap = mins(pt) - mins(car), saved = cost(car) - cost(pt), time = Math.abs(gap);
  const faster = gap > 0 ? "The car" : "Public transport", cheaper = saved > 0 ? "public transport" : "the car", money = `${Math.abs(saved).toFixed(2)} PLN`;
  if (Number.isNaN(saved)) return time ? `${faster} is ${time} min faster. The fare is not known.` : "Both take the same time.";
  if (time <= 5) return `About the same time. ${Math.abs(saved) >= 1 ? `${cheaper[0].toUpperCase() + cheaper.slice(1)} costs ${money} less.` : "The cost is similar too."}`;
  const same = (gap > 0) == (saved < 0);
  return `${faster} is ${time} min faster${Math.abs(saved) < 1 ? " for about the same money" : same ? ` and costs ${money} less` : `, but ${cheaper} costs ${money} less`}.`;
}

// ---------- panel ----------
const clock = s => { const m = Math.floor((START + s) / 60); return String(Math.floor(m / 60) % 24).padStart(2, "0") + ":" + String(m % 60).padStart(2, "0"); };
const say = s => $("tripsay").textContent = s;
const badge = (D, i) => `<span class="no ${D.tram[i] ? "tram" : ""}">${esc(D.lines[D.line[i]])}</span>`;
function card(o, n) {
  const D = city.D, c = cost(o);
  const what = o.kind == "car" ? `${(o.metres / 1000).toFixed(1)} km, ${o.litres.toFixed(1)} litres` : o.kind == "walk" ? `${(o.walk / 1000).toFixed(1)} km`
    : `${o.rides.map(l => badge(D, l.trip)).join(" ")} ${o.rides.length == 1 ? "direct" : o.rides.length == 2 ? "1 change" : "2 changes"}`;
  return `<button type="button" class="option" data-n="${n}" aria-pressed="${o == chosen}"><b>${esc(o.title)}</b><strong>${mins(o)} min</strong><span>${what}</span><span>${c == null ? "fare unknown" : c.toFixed(2) + " PLN"}</span></button>`;
}
function steps(o) {
  const D = city.D, row = (t, h) => `<li><time>${clock(t)}</time><span>${h}</span></li>`;
  if (o.kind == "car") {
    const ll = p => `${(p.y / G.ky + G.lat0).toFixed(5)},${(p.x / G.kx + G.lon0).toFixed(5)}`;
    return row(o.t0, `Drive${o.via.length ? " along " + o.via.map(esc).join(", ") : ""}`) + (o.park ? row(o.driven, `Park and walk, ${o.park} min`) : "") + row(o.end, `Arrive at ${esc(ends.to.name)}`)
      + `<li class="wide"><a href="https://www.google.com/maps/dir/?api=1&travelmode=driving&origin=${ll(ends.from)}&destination=${ll(ends.to)}" target="_blank" rel="noopener">Open this trip in Google Maps</a></li>`;
  }
  return o.legs.map(l => {
    if (l.kind == "walk") return l.t1 - l.t0 < 20 ? "" : row(l.t0, `Walk ${Math.round((l.t1 - l.t0) * WALK_SPEED / 10) * 10} m to ${esc(l.to == null ? ends.to.name : city.M.stops[l.to])}`);
    const late = Math.max(0, Math.floor(D.sa[l.board] / 60 - D.ss[l.board]));
    return row(l.t0, `${badge(D, l.trip)} towards ${esc(D.to[D.dest[l.trip]])} from ${esc(city.M.stops[D.si[l.board]])}${late ? `, <span class="late">${late} min late</span>` : ""}`)
      + row(l.t1, `Get off at ${esc(city.M.stops[D.si[l.off]])}, ${l.off - l.board} ${l.off - l.board == 1 ? "stop" : "stops"}`);
  }).join("") + row(o.end, `Arrive at ${esc(ends.to.name)}`) + (o.ticket ? `<li class="wide">${o.ticket[0]}, ${o.ticket[1].toFixed(2)} PLN</li>` : "");
}
function show() {
  $("options").innerHTML = options.map(card).join("");
  $("steps").innerHTML = chosen ? steps(chosen) : "";
  city.riding = new Set(chosen?.rides?.map(l => l.trip));
  city.redraw();
}
function settings() {
  const v = (id, low, high, other) => { const x = parseFloat($(id).value); return x >= low && x <= high ? x : other; };
  return {l100: v("l100", 1, 40, 6.5), price: v("fuelprice", 0, 50, 5.89), park: v("park", 0, 120, 5)};
}
function readEnd(key) {
  const text = $(key).value.trim();
  if (ends[key] && ends[key].name == text) return true;
  const want = plain(text), hit = want && (stops.get(want) || [...stops].filter(([k]) => k.startsWith(want)).sort((a, b) => a[0].length - b[0].length)[0]?.[1]);
  ends[key] = hit || null;
  if (hit) $(key).value = hit.name;
  return !!hit;
}
// go: also move the clock to the start and let the trip run
async function search(go) {
  const me = ++asked;
  try {
    say("Working out the trip");
    await prepare();
    for (const [key, what] of [["from", "start"], ["to", "end"]]) if (!readEnd(key)) { clear(`No stop matches the ${what}. Choose one from the list, or pick a point on the map.`); return; }
    if (!$("leave").value) return clear("Enter a time to leave.");
    const half = await streetTimes(city.day), D = city.D;
    if (me != asked) return;
    const [h, m] = $("leave").value.split(":").map(Number), t0 = (h * 3600 + m * 60 - START + DAY) % DAY, title = chosen?.title;
    options = plan(D, half, ends.from, ends.to, t0, settings());
    if (!options.length) return clear("No way found between these points at that time.");
    chosen = !go && options.find(o => o.title == title) || options.find(o => o.kind == "transit") || options[0];
    say(verdict(options));
    if (go) { frameTrip(); city.play(t0, 60); }
    show();
  } catch (e) { clear("The trip data didn't load. Try again."); console.error(e); }
}
function clear(text = "") { options = []; chosen = null; say(text); show(); }
const path = o => o.track ? o.track.map(p => [p[1], p[2]]) : o.legs.flatMap(l => l.line || [l.a, l.b]);
function frameTrip() {
  const all = options.flatMap(path), xs = all.map(p => p[0]), ys = all.map(p => p[1]);
  city.fit(Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys));
}

// ---------- on the map ----------
function strokeLine(g, points, colour, width, dash = []) {
  g.beginPath(); g.lineJoin = g.lineCap = "round"; g.setLineDash(dash);
  points.forEach(([x, y], i) => i ? g.lineTo(city.X(x), city.Y(y)) : g.moveTo(city.X(x), city.Y(y)));
  g.strokeStyle = city.C.bg; g.lineWidth = width + 4; if (!dash.length) g.stroke();
  g.strokeStyle = colour; g.lineWidth = width; g.stroke(); g.setLineDash([]);
}
city.under = g => {                                        // below the vehicles
  const order = options.filter(o => o != chosen && (o.kind == "car" || o == rival()));
  if (chosen) order.push(chosen);
  for (const o of order) {
    const w = o == chosen ? 7 : 4;
    if (o.kind == "car") strokeLine(g, path(o), city.C.art, w);
    else for (const l of o.legs) strokeLine(g, l.line || (l.via ? [l.a, l.via, l.b] : [l.a, l.b]), l.kind == "walk" ? city.C.ink : city.D.tram[l.trip] ? city.C.tram : city.C.bus, l.kind == "walk" ? 3 : w, l.kind == "walk" ? [2, 7] : []);
  }
};
// the car and the chosen bus or tram trip race each other
const rival = () => options.find(o => o.kind == "transit");
function where(o, t) {
  if (t <= o.t0) return path(o)[0];
  if (o.track) {
    let k = 0;
    while (k < o.track.length - 2 && o.track[k + 1][0] <= t) k++;
    const [a, b] = [o.track[k], o.track[k + 1] || o.track[k]], f = b[0] > a[0] ? Math.min(1, (t - a[0]) / (b[0] - a[0])) : 1;
    return [a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])];
  }
  const l = o.legs.find(l => t < l.t1);
  if (!l) return o.legs.at(-1).b;
  if (t < l.t0) return l.a;                                // waiting at the stop
  if (l.kind == "ride") return city.vehicle(l.trip) || l.a;
  const f = (t - l.t0) / (l.t1 - l.t0);
  return [l.a[0] + f * (l.b[0] - l.a[0]), l.a[1] + f * (l.b[1] - l.a[1])];
}
function pill(g, x, y, text, back, ink) {
  g.font = "700 14px Archivo,Arial,sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
  const w = g.measureText(text).width + 16;
  g.beginPath(); g.roundRect(x - w / 2, y - 12, w, 24, 12); g.fillStyle = back; g.fill();
  g.strokeStyle = ink; g.lineWidth = 2; g.stroke(); g.fillStyle = ink; g.fillText(text, x, y + 1);
}
city.over = (g, t) => {                                    // above them
  for (const [key, mark] of [["from", "A"], ["to", "B"]]) if (ends[key] && (options.length || !$("trip").hidden)) pill(g, city.X(ends[key].x), city.Y(ends[key].y), mark, BLACK, "#fff");
  const car = chosen?.kind == "car" ? chosen : options.find(o => o.kind == "car"), other = chosen && chosen.kind != "car" ? chosen : rival();
  for (const [o, name] of [[car, "Car"], [other, other?.kind == "walk" ? "You, walking" : "You"]]) if (o && t >= o.t0 - 60) {
    const [x, y] = where(o, t), px = city.X(x), py = city.Y(y);
    g.beginPath(); g.arc(px, py, 6, 0, 7); g.fillStyle = YELLOW; g.fill(); g.strokeStyle = BLACK; g.lineWidth = 2; g.stroke();
    pill(g, px, py + (name == "Car" ? 26 : -26), t >= o.end ? `${name}: ${mins(o)} min` : name, YELLOW, BLACK);
  }
};

// ---------- controls ----------
function open(trip) {
  $("trip").hidden = !trip; $("look").hidden = trip;
  $("tabtrip").setAttribute("aria-pressed", trip); $("tablook").setAttribute("aria-pressed", !trip);
  if (trip && !options.length && !$("from").value) example(0);
  city.redraw();
}
function example(i) {
  const [a, b, time] = EXAMPLES[i];
  $("from").value = a; $("to").value = b; $("leave").value = time;
  search(true);
}
function pickOn(key) {
  picking = picking == key ? null : key;
  for (const k of ["from", "to"]) $("pick" + k).setAttribute("aria-pressed", picking == k);
  if (picking) { say(`Click the map where the trip ${key == "from" ? "starts" : "ends"}.`); prepare(); $("map").scrollIntoView({block: "start"}); }
}
city.clicked = (x, y) => {                                 // true: the click was for the planner
  if (!picking) return false;
  const key = picking;
  ends[key] = {name: key == "from" ? "Start on the map" : "End on the map", x, y};
  $(key).value = ends[key].name;
  pickOn(key);
  if ($("from").value && $("to").value) search(true);
  else { say("Now set the other end."); city.redraw(); }
  return true;
};
city.selected = () => open(false);
city.dayChanged = () => { if (options.length) search(false); };
$("tabtrip").onclick = () => open(true);
$("tablook").onclick = () => open(false);
$("triplink").onclick = e => { e.preventDefault(); $("map").scrollIntoView(); open(true); };
$("examples").innerHTML = '<option value="">Choose an example</option>' + EXAMPLES.map(([a, b, t], i) => `<option value="${i}">${esc(a)} to ${esc(b)}, ${t}</option>`).join("");
$("examples").onchange = e => { if (e.target.value) example(+e.target.value); };
$("trip").onsubmit = e => { e.preventDefault(); search(true); };
$("swap").onclick = () => {
  [ends.from, ends.to] = [ends.to, ends.from];
  [$("from").value, $("to").value] = [$("to").value, $("from").value];
  if ($("from").value && $("to").value) search(true);
};
$("pickfrom").onclick = () => pickOn("from");
$("pickto").onclick = () => pickOn("to");
$("options").onclick = e => { const q = e.target.closest("button"); if (q) { chosen = options[+q.dataset.n]; show(); } };
$("from").onfocus = $("to").onfocus = () => prepare().catch(() => {});
window.tripPlanner = {plan, prepare, streetTimes, get stops() { return stops; }};      // for tests
}
