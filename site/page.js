// The list of lines, the charts and the tables. Numbers come from data/results.json, made by make_site.py.
{
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const pct = (v, d = 0) => `${v < 0 ? "−" : ""}${Math.abs(v * 100).toFixed(d)}%`;
const KINDS = [["tram", "Trams"], ["city", "City buses"], ["suburban", "Suburban buses"], ["local", "Local buses"], ["night", "Night buses"]];
let R = null, kind = "ordinary";

function drawLines() {
  const q = $("filter").value.trim().toLowerCase();
  $("chips").innerHTML = KINDS.map(([k, title]) => {
    const all = R.lines.filter(l => l.kind == k && l.name.toLowerCase().startsWith(q)).sort((a, b) => a.name.localeCompare(b.name, "en", {numeric: true}));
    if (!all.length) return "";
    return `<div class="lineset ${k}"><div><h3>${title}</h3><p>${all.length} ${all.length == 1 ? "line" : "lines"}, ${all.reduce((s, l) => s + l.trips, 0).toLocaleString("en")} trips</p></div>
      <div>${all.map(l => `<button data-line="${esc(l.name)}" title="${l.trips} trips">${esc(l.name)}</button>`).join("")}</div></div>`;
  }).join("") || "<p>No line starts with that.</p>";
}
$("filter").oninput = () => R && drawLines();
$("chips").onclick = e => { const q = e.target.closest("button"); if (q) showLine(q.dataset.line); };

const line = (x1, y1, x2, y2, colour = "rule") => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="var(--${colour})"/>`;
const text = (x, y, s, more = "") => `<text x="${x}" y="${y}" ${more}>${s}</text>`;
function drawDays() {
  const svg = $("daychart"), w = svg.clientWidth, h = svg.clientHeight, top = .5, low = -.6;
  const saved = R.days.map(d => 1 - d[kind][1] / d[kind][0]).sort((a, b) => b - a);
  const y = v => 10 + (h - 34) * (top - v) / (top - low), step = (w - 50) / saved.length;
  let out = [.4, .2, 0, -.2, -.4].map(v => line(46, y(v), w, y(v), v ? "rule" : "ink") + text(40, y(v) + 5, pct(v), 'text-anchor="end"')).join("");
  saved.forEach((v, i) => {
    const x = 48 + i * step, end = y(Math.max(low, v));
    out += `<rect x="${x}" y="${Math.min(y(0), end)}" width="${step * .76}" height="${Math.max(1, Math.abs(end - y(0)))}" fill="var(--${v >= 0 ? "good" : "bad"})"><title>${pct(v, 1)}</title></rect>`;
    if (v < low) out += text(x - 6, h - 28, `${(1 - v).toFixed(1)} times the delay`, 'text-anchor="end" class="k"');
  });
  svg.innerHTML = out;
}
function drawHours() {
  const svg = $("hourchart"), w = svg.clientWidth, h = svg.clientHeight, a = R.hours.map(r => r[kind + "_textbook"]), b = R.hours.map(r => r[kind + "_rl"]);
  const most = Math.max(...a, ...b), gap = [50, 100, 200, 500, 1000].find(s => most / s <= 6);
  const x = i => 50 + (w - 58) * i / 23, y = v => h - 26 - (h - 60) * v / most;
  const path = (v, colour, width) => `<polyline fill="none" stroke="var(--${colour})" stroke-width="${width}" stroke-linejoin="round" points="${v.map((d, i) => `${x(i)},${y(d)}`).join(" ")}"/>`;
  let out = "";
  for (let v = 0; v <= most; v += gap) out += line(46, y(v), w, y(v)) + text(40, y(v) + 5, v.toLocaleString("en"), 'text-anchor="end"');
  for (let i = 0; i < 24; i += w < 420 ? 8 : 4) out += text(x(i), h - 4, R.hours[i].hour, `text-anchor="${i ? "middle" : "start"}"`);
  out += path(a, "soft", 2.5) + path(b, "good", 3);
  out += `<rect x="50" y="4" width="16" height="4" fill="var(--soft)"/>${text(72, 12, "Textbook lights", 'class="k"')}<rect x="200" y="4" width="16" height="4" fill="var(--good)"/>${text(222, 12, "Agent", 'class="k"')}`;
  svg.innerHTML = out;
}
function drawCharts() {
  if ($("daychart").clientWidth < 100) return;            // not laid out yet; the observer calls again
  drawDays(); drawHours();
}
function drawResults() {
  const e = R.exam.find(r => r.set == "exam and later days" && r.traffic == kind);
  $("verdict").textContent = `On ${kind == "ordinary" ? "ordinary" : "busier"} days the agent beat textbook lights on ${e.better_on} of ${e.days}. The middle day saved ${pct(e.median_day, 1)}. The worst had ${(1 - e.worst_day).toFixed(1)} times the delay, so in total ${e.together >= 0 ? `only ${pct(e.together, 1)} was saved` : `the agent lost ${pct(-e.together, 1)}`}.`;
  drawCharts();
}
function setKind(k) {
  kind = k;
  $("ord").setAttribute("aria-pressed", k == "ordinary");
  $("busy").setAttribute("aria-pressed", k != "ordinary");
  if (R) drawResults();
}
$("ord").onclick = () => setKind("ordinary");
$("busy").onclick = () => setKind("artificial");

const signed = v => `<span class="${v >= 0 ? "up" : "down"}">${pct(v, 1)}</span>`;
function drawTables() {
  $("examtable").tBodies[0].innerHTML = R.exam.map(r => `<tr><td class="name">${r.set == "exam" ? "30 exam days" : "All 36 days"}, ${r.traffic == "ordinary" ? "ordinary" : "busier"}</td><td>${r.before.toFixed(0)} s</td><td>${r.after.toFixed(0)} s</td>
    <td><b>${signed(r.together)}</b></td><td>${pct(r.together_low, 1)} to ${pct(r.together_high, 1)}</td><td>${signed(r.median_day)}</td><td>${(1 - r.worst_day).toFixed(1)}× the delay</td></tr>`).join("");
  const names = [...new Set(R.sensitivity.map(r => r.assumption))], cell = (n, k) => R.sensitivity.find(r => r.assumption == n && (r.traffic == "ordinary") == k);
  $("stresstable").tBodies[0].innerHTML = names.map(n => `<tr><td class="name">${esc(n == "as assumed" ? "Nothing" : n[0].toUpperCase() + n.slice(1))}</td>${[true, false].map(k => {
    const r = cell(n, k), times = 1 - r.worst_day;
    return `<td>${signed(r.median_day)}</td><td class="${times >= 2 ? "bad" : ""}">${times.toFixed(1)}×</td>`;
  }).join("")}</tr>`).join("");
}
$("copy").onclick = async () => {
  try { await navigator.clipboard.writeText($("cmd").textContent); $("copy").textContent = "Copied"; }
  catch { getSelection().selectAllChildren($("cmd")); $("copy").textContent = "Press Ctrl+C"; }
};
const wide = new ResizeObserver(() => { if (R) drawCharts(); });
fetch("data/results.json").then(r => r.json()).then(d => {
  R = d;
  $("trips").textContent = R.lines.reduce((s, l) => s + l.trips, 0).toLocaleString("en");
  drawLines(); drawTables(); drawResults();
  wide.observe($("daychart"));
}).catch(e => { $("chips").innerHTML = "<p>The results didn't load. Open this page through a web server.</p>"; console.error(e); });
}
