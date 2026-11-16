const $ = (id) => document.getElementById(id);

const state = { samples: [], video: null, roi: null };

const clock = (sec) => {
  const s = Math.max(0, Math.round(sec));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
};
const num = (v, d = 0) => Number(v).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });
const has = (v) => v !== null && v !== undefined && !Number.isNaN(v);
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// ---------------------------------------------------------------- samples --
async function loadSamples() {
  const res = await fetch("/api/samples");
  state.samples = await res.json();
  const ul = $("samples");
  ul.innerHTML = "";
  for (const s of state.samples) {
    const li = document.createElement("li");
    li.dataset.id = "s:" + s.id;
    li.innerHTML = `<img src="${s.thumb_url}" alt=""><div><div class="t"></div><div class="s"></div></div>`;
    li.querySelector(".t").innerHTML = s.volcano
      ? `${esc(s.volcano)} <span class="place">· ${esc(s.place)}</span>` : esc(s.name);
    li.querySelector(".s").textContent = `${s.date || ""}${s.date ? " · " : ""}${Math.round(s.info.duration_s)} s`;
    li.onclick = () => selectVideo({ ...s, id: "s:" + s.id });
    ul.appendChild(li);
  }
}

function markActive(id) {
  document.querySelectorAll("#samples li").forEach((li) => li.classList.toggle("active", li.dataset.id === id));
}

// ------------------------------------------------------------------ setup --
function selectVideo(v) {
  state.video = v;
  markActive(v.id);
  $("empty").hidden = true;
  $("setup").hidden = false;
  clearResults();
  $("run").textContent = "Analyse this video";
  $("v-name").textContent = v.volcano ? `${v.volcano} Volcano` : v.name;
  $("v-desc").textContent = v.description || "Your own video. Drag a box over the crater, then press Analyse.";

  const chips = [v.place, v.date, `${Math.round(v.info.duration_s)} seconds`].filter(Boolean);
  const cal = v.config && v.config.calibration;
  let good = "";
  if (cal && cal.distance_m) good = "Real heights in metres";
  else if (cal && cal.clock_ref_time) good = "Real clock times";
  $("v-chips").innerHTML = chips.map((c) => `<span class="chip">${esc(c)}</span>`).join("")
    + (good ? `<span class="chip good">${good}</span>` : "");

  $("scrub").max = v.info.frames - 1;
  $("detector").querySelector('[value="colour"]').disabled = !(v.config && v.config.detection.method === "colour");
  applyPreset();
}

function presetRoi() {
  const v = state.video, i = v.info;
  if (v.config) {
    const r = v.config.roi;
    return r[2] && r[3] ? r.slice() : [0, 0, i.width, i.height];
  }
  const w = Math.round(i.width / 4), h = Math.round(i.height / 4);
  return [Math.round((i.width - w) / 2), Math.round(i.height / 2 - h / 2), w, h];
}

function applyPreset() {
  const v = state.video, c = v.config, i = v.info;
  state.roi = presetRoi();
  if (c) {
    $("detector").value = c.detection.method;
    $("tracking").checked = c.tracking.enabled;
    $("start").value = c.start_frame;
    $("end").value = c.end_frame ?? "";
    $("step").value = c.frame_step;
    $("spf").value = c.calibration.seconds_per_frame ?? "";
  } else {
    $("detector").value = "heuristic";
    $("tracking").checked = true;
    $("start").value = 0;
    $("end").value = "";
    $("step").value = i.frames > 1200 ? 4 : i.frames > 600 ? 2 : 1;
    $("spf").value = "";
  }
  const preview = v.setup_frame ?? (Number($("start").value) || 0);
  $("scrub").value = preview;
  showFrame(preview);
  syncRoi();
  $("status").textContent = "";
}

let frameTimer;
function showFrame(i) {
  $("scrub-label").textContent = clock(i / state.video.info.fps);
  clearTimeout(frameTimer);
  frameTimer = setTimeout(() => {
    $("frame").src = `/api/frame?video=${encodeURIComponent(state.video.id)}&i=${i}`;
  }, 60);
}
$("scrub").oninput = (e) => showFrame(e.target.value);
$("frame").onload = drawBox;

// ------------------------------------------------------------------- tabs --
function showTab(which) {
  $("tab-setup").classList.toggle("active", which === "setup");
  $("tab-result").classList.toggle("active", which === "result");
  $("pane-setup").hidden = which !== "setup";
  $("pane-result").hidden = which !== "result";
  const vid = $("out-video");
  if (which === "result") vid.play().catch(() => {});
  else vid.pause();
  if (which === "setup") requestAnimationFrame(drawBox);
}
$("tab-setup").onclick = () => showTab("setup");
$("tab-result").onclick = () => showTab("result");

// ---------------------------------------------------------------- the box --
function scale() {
  return $("frame").clientWidth / state.video.info.width || 1;
}

function drawBox() {
  if (!state.roi) return;
  const s = scale();
  const [x, y, w, h] = state.roi;
  Object.assign($("box").style, { left: x * s + "px", top: y * s + "px", width: w * s + "px", height: h * s + "px" });
  $("box").hidden = !(w && h);
}

function syncRoi() {
  $("roi").value = state.roi.join(" ");
  drawBox();
}

$("roi").onchange = () => {
  const n = $("roi").value.trim().split(/[\s,]+/).map(Number);
  if (n.length === 4 && n.every((v) => Number.isFinite(v) && v >= 0)) state.roi = n.map(Math.round);
  syncRoi();
};
$("reset-box").onclick = () => { state.roi = presetRoi(); syncRoi(); };

(() => {
  const stage = $("stage");
  let start = null;
  const pt = (e) => {
    const r = $("frame").getBoundingClientRect();
    const s = scale(), i = state.video.info;
    return [
      Math.max(0, Math.min(i.width, (e.clientX - r.left) / s)),
      Math.max(0, Math.min(i.height, (e.clientY - r.top) / s)),
    ];
  };
  stage.addEventListener("pointerdown", (e) => {
    if (!state.video) return;
    start = pt(e);
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener("pointermove", (e) => {
    if (!start) return;
    const [x, y] = pt(e);
    state.roi = [Math.min(x, start[0]), Math.min(y, start[1]), Math.abs(x - start[0]), Math.abs(y - start[1])].map(Math.round);
    syncRoi();
  });
  stage.addEventListener("pointerup", () => {
    if (start && (state.roi[2] < 8 || state.roi[3] < 8)) {
      state.roi[2] = Math.max(state.roi[2], 40);
      state.roi[3] = Math.max(state.roi[3], 40);
      syncRoi();
    }
    start = null;
  });
  window.addEventListener("resize", drawBox);
})();

$("reset").onclick = applyPreset;

// ----------------------------------------------------------------- upload --
$("file").onchange = async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  $("upload-status").textContent = `Loading ${f.name} …`;
  try {
    const res = await fetch(`/api/upload?name=${encodeURIComponent(f.name)}`, { method: "POST", body: f });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error);
    $("upload-status").textContent = "";
    addUploaded(data);
  } catch (err) {
    $("upload-status").textContent = "Couldn't open that video: " + err.message;
  }
  e.target.value = "";
};

function addUploaded(data) {
  const li = document.createElement("li");
  li.dataset.id = data.id;
  const v = { id: data.id, name: data.name, info: data.info, config: null };
  li.innerHTML = `<img src="/api/frame?video=${encodeURIComponent(data.id)}&i=0" alt=""><div><div class="t"></div><div class="s">Your video</div></div>`;
  li.querySelector(".t").textContent = data.name;
  li.onclick = () => selectVideo(v);
  $("samples").appendChild(li);
  selectVideo(v);
}

// -------------------------------------------------------------------- run --
$("run").onclick = async () => {
  const opts = {
    roi: state.roi,
    detector: $("detector").value,
    tracking: $("tracking").checked,
    start: Number($("start").value) || 0,
    end: $("end").value ? Number($("end").value) : null,
    step: Number($("step").value) || 1,
    seconds_per_frame: $("spf").value ? Number($("spf").value) : null,
    overlay: $("overlay-full").checked ? "full" : "simple",
  };
  clearResults();
  setBusy(true, "Starting …");
  try {
    const res = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video: state.video.id, options: opts }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error);
    poll(data.job, state.video.id);
  } catch (err) {
    setBusy(false, "Something went wrong: " + err.message);
  }
};

function setBusy(busy, msg) {
  $("run").disabled = busy;
  $("run").textContent = busy ? "Analysing …" : "Analyse this video";
  $("progress").hidden = !busy;
  if (!busy) $("progress").firstElementChild.style.width = "0";
  $("status").textContent = msg || "";
}

async function poll(jobId, videoId) {
  const res = await fetch(`/api/jobs/${jobId}`);
  const job = await res.json();
  if (!state.video || state.video.id !== videoId) return setBusy(false, "");
  $("progress").firstElementChild.style.width = Math.round(job.progress * 100) + "%";
  if (job.status === "done") {
    setBusy(false, "");
    $("run").textContent = "Analyse again";
    return showResults(job);
  }
  if (job.status === "error") return setBusy(false, "Something went wrong: " + job.error);
  $("status").textContent =
    job.status === "encoding" ? "Almost done, making the video …"
      : job.status === "queued" ? "Waiting …"
      : `Watching the ash cloud … ${Math.round(job.progress * 100)}%`;
  setTimeout(() => poll(jobId, videoId), 400);
}

// ---------------------------------------------------------------- results --
const DIRS = ["Right", "Up-right", "Up", "Up-left", "Left", "Down-left", "Down", "Down-right"];
const dirIndex = (deg) => Math.round((((deg % 360) + 360) % 360) / 45) % 8;
const DIR_LONG = ["to the right", "up and to the right", "straight up", "up and to the left",
  "to the left", "down and to the left", "straight down", "down and to the right"];

function steadiness(j) {
  if (!has(j)) return "";
  return j < 10 ? "very steady" : j < 30 ? "fairly steady" : "changes a lot";
}

function arrowSvg(deg) {
  // arrow drawn pointing right; screen angles grow anticlockwise, CSS rotation clockwise
  return `<svg class="arrow" viewBox="0 0 24 24" style="transform: rotate(${-deg}deg)" aria-hidden="true">
    <path d="M3 12h15M13 6l6 6-6 6" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
}

function tile(k, v, sub = "", unit = "") {
  return `<div class="tile"><div class="k">${k}</div><div class="v">${v}${unit ? ` <span class="u">${unit}</span>` : ""}</div>${sub ? `<div class="sub">${sub}</div>` : ""}</div>`;
}

function buildTiles(s) {
  const cal = !!s.metres_per_pixel;
  const out = [];
  if (has(s.mean_direction_deg)) {
    out.push(tile("Moving", `${arrowSvg(s.mean_direction_deg)}${DIRS[dirIndex(s.mean_direction_deg)]}`, steadiness(s.direction_jitter_deg)));
  } else out.push(tile("Moving", "—"));
  if (cal && has(s.median_speed_m_s)) out.push(tile("Drift speed", num(s.median_speed_m_s), `${num(s.median_speed_m_s * 3.6)} km/h`, "m/s"));
  else if (has(s.median_magnitude_px_per_step)) out.push(tile("Speed on screen", num(s.median_magnitude_px_per_step, 2), "not calibrated", "px/step"));
  if (cal && has(s.max_plume_top_m_above_vent)) {
    out.push(tile("Highest top seen", num(s.max_plume_top_m_above_vent), s.plume_top_left_frame ? "above crater, then left view" : "above crater", "m"));
  } else if (s.detector !== "none" && has(s.plume_present_percent)) {
    out.push(tile("Ash visible", num(s.plume_present_percent), "of the analysed time", "%"));
  }
  if (s.detector === "none") out.push(tile("Ash check", "Off", "measured all motion"));
  else if (s.first_plume_clock) out.push(tile("First seen", s.first_plume_clock, "camera clock"));
  else if (has(s.first_plume_time_s)) out.push(tile("First seen", clock(s.first_plume_time_s), "into the video"));
  return out.join("");
}

function buildStory(s) {
  const cal = !!s.metres_per_pixel;
  if (s.detector !== "none" && !s.steps_plume_present) {
    return "No ash cloud was found. Try moving the box right over the crater, or choose a part of the video where ash is visible.";
  }
  const parts = [];
  if (has(s.mean_direction_deg)) parts.push(`The ash moved <b>${DIR_LONG[dirIndex(s.mean_direction_deg)]}</b> in the picture.`);
  if (cal && has(s.median_top_rise_m_s)) parts.push(`Its top climbed about <b>${num(s.median_top_rise_m_s)} m every second</b>.`);
  if (cal && s.plume_top_left_frame) parts.push(`The top went out of view${s.plume_top_left_frame_clock ? " at " + s.plume_top_left_frame_clock : ""}, so the real cloud was even taller.`);
  if (!cal) parts.push("This video isn't calibrated, so speed is measured in screen pixels, not metres.");
  return parts.join(" ");
}

function clearResults() {
  charts.list = [];
  $("charts").innerHTML = "";
  $("results").hidden = true;
  $("graphs").hidden = true;
  $("tab-result").disabled = true;
  const vid = $("out-video");
  vid.pause();
  vid.removeAttribute("src");
  showTab("setup");
}

function showResults(job) {
  const s = job.summary, f = job.files;
  $("tiles").innerHTML = buildTiles(s);
  $("story").innerHTML = buildStory(s);
  $("results").hidden = false;
  $("dl-csv").href = f.csv + "?download";
  $("dl-summary").href = f.summary + "?download";

  if (f.video) {
    $("out-video").src = f.video + "?t=" + job.id;
    $("tab-result").disabled = false;
    showTab("result");
  }

  $("note").textContent = (s.metres_per_pixel
    ? "Heights and speeds in metres are rough estimates from the camera's distance to the volcano. " : "")
    + "This tool does not predict eruptions. Follow official PHIVOLCS advisories.";

  const labels = {
    plot_magnitude: "How fast it moved",
    plot_direction: "Which way it moved",
    plot_direction_rose: "Most common directions",
    plot_components: "Sideways and upward movement",
    plot_active_area: "How much of the box was moving",
    plot_presence: "When ash was visible",
    plot_plume_top: "Height of the cloud's top",
  };
  const plots = $("plots");
  plots.innerHTML = "";
  for (const p of f.plots) {
    const key = p.split("/").pop().replace(".png", "");
    const fig = document.createElement("figure");
    fig.innerHTML = `<img src="${p}" alt="" loading="lazy"><figcaption></figcaption>`;
    fig.querySelector("figcaption").textContent = labels[key] || key;
    fig.onclick = () => {
      $("lightbox").querySelector("img").src = p;
      $("lightbox").hidden = false;
    };
    plots.appendChild(fig);
  }
  $("graphs").hidden = false;
  drawCharts(f.csv, s);
}

// ----------------------------------------------------------------- charts --
const charts = { list: [], rows: [], fps: 30, step: 1 };

function parseCsv(text) {
  const [head, ...lines] = text.trim().split(/\r?\n/);
  const cols = head.split(",");
  return lines.map((l) => {
    const v = l.split(","), o = {};
    cols.forEach((c, i) => {
      const raw = v[i] ?? "";
      const n = Number(raw);
      o[c] = raw === "" ? NaN : raw === "True" ? true : raw === "False" ? false : Number.isNaN(n) ? raw : n;
    });
    return o;
  });
}

function rollingMedian(a, win = 9) {
  const h = Math.floor(win / 2);
  return a.map((v, i) => {
    if (!has(v)) return NaN;
    const w = a.slice(Math.max(0, i - h), i + h + 1).filter(has).sort((x, y) => x - y);
    return w.length ? w[Math.floor(w.length / 2)] : NaN;
  });
}

function niceMax(v) {
  if (!(v > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(v)), m = v / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p;
}

async function drawCharts(csvUrl, s) {
  const rows = parseCsv(await (await fetch(csvUrl)).text());
  charts.rows = rows;
  charts.fps = s.fps;
  charts.step = s.frame_step;
  const cal = !!s.metres_per_pixel;
  const label = (r) => r.clock || clock(r.time_s);
  const present = rows.map((r) => r.plume_present === true || s.detector === "none");
  const defs = [];
  if (cal) {
    defs.push({ title: "Height of the cloud's top", unit: "m above crater", d: 0,
      ys: rows.map((r) => r.plume_top_height_m_smooth), faint: rows.map((r) => r.plume_top_clipped === true),
      faintLabel: "top out of view (real top is higher)" });
    defs.push({ title: "How fast it drifted", unit: "m/s", d: 1, ys: rollingMedian(rows.map((r) => r.speed_m_s)) });
  } else {
    defs.push({ title: "How fast it moved on screen", unit: "px/step", d: 2, ys: rows.map((r) => r.median_mag_px_smooth) });
    if (s.detector !== "none") {
      defs.push({ title: "How much of the box is ash", unit: "%", d: 0, ys: rollingMedian(rows.map((r) => (has(r.ash_fraction) ? r.ash_fraction * 100 : NaN)), 9) });
    } else {
      defs.push({ title: "How much of the box is moving", unit: "%", d: 0, ys: rows.map((r) => r.active_fraction_smooth * 100) });
    }
  }
  const box = $("charts");
  box.innerHTML = "";
  charts.list = defs.map((def) => {
    const el = document.createElement("div");
    el.className = "chart";
    el.innerHTML = `<div class="chart-head"><div class="chart-title"></div><div class="chart-read"></div></div><svg></svg><div class="chart-key"></div>`;
    el.querySelector(".chart-title").textContent = def.title;
    box.appendChild(el);
    const c = { el, def, present, labels: rows.map(label) };
    const keys = [];
    if (s.detector !== "none" && present.some((p) => !p)) keys.push('<span><i class="k-noash"></i>no ash cloud</span>');
    if (def.faint && def.faint.some(Boolean)) keys.push(`<span><i class="k-faint"></i>${def.faintLabel}</span>`);
    el.querySelector(".chart-key").innerHTML = keys.join("");
    renderChart(c);
    bindChart(c);
    return c;
  });
}

function geom(c) {
  const svg = c.el.querySelector("svg");
  const W = svg.clientWidth || 500, H = 170, L = 44, R = 8, T = 8, B = 22;
  const n = c.def.ys.length;
  const vals = c.def.ys.filter(has);
  const ymax = niceMax(Math.max(...vals, 0) * 1.05);
  return { svg, W, H, L, R, T, B, n, ymax,
    x: (i) => L + (n > 1 ? (i / (n - 1)) * (W - L - R) : 0),
    y: (v) => T + (1 - v / ymax) * (H - T - B) };
}

function renderChart(c) {
  const g = geom(c), { svg, W, H, L, R, T, B, n, ymax } = g;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const parts = [];
  // no-ash bands
  let i = 0;
  while (i < n) {
    if (!c.present[i]) {
      let j = i;
      while (j + 1 < n && !c.present[j + 1]) j++;
      parts.push(`<rect class="noash" x="${g.x(i)}" y="${T}" width="${Math.max(2, g.x(j) - g.x(i))}" height="${H - T - B}"/>`);
      i = j + 1;
    } else i++;
  }
  // grid + y labels
  parts.push('<g class="grid">');
  for (let k = 0; k <= 4; k++) {
    const v = (ymax * k) / 4;
    parts.push(`<line x1="${L}" x2="${W - R}" y1="${g.y(v)}" y2="${g.y(v)}"/>`);
  }
  parts.push('</g><g class="axis">');
  for (let k = 0; k <= 4; k += 2) {
    const v = (ymax * k) / 4;
    parts.push(`<text x="${L - 6}" y="${g.y(v) + 3.5}" text-anchor="end">${num(v, v < 10 && v % 1 ? 1 : 0)}</text>`);
  }
  for (let k = 0; k < 5; k++) {
    const idx = Math.round((k / 4) * (n - 1));
    const anchor = k === 0 ? "start" : k === 4 ? "end" : "middle";
    parts.push(`<text x="${g.x(idx)}" y="${H - 6}" text-anchor="${anchor}">${esc(c.labels[idx] || "")}</text>`);
  }
  parts.push("</g>");
  // line segments (solid / faint)
  const ys = c.def.ys, faint = c.def.faint || [];
  let d = "", df = "";
  for (let k = 0; k < n; k++) {
    const ok = has(ys[k]);
    const prevOk = k > 0 && has(ys[k - 1]);
    const isF = !!faint[k];
    const p = `${g.x(k).toFixed(1)},${g.y(ys[k]).toFixed(1)}`;
    if (!ok) continue;
    if (isF) df += (prevOk && faint[k - 1] ? "L" : "M") + p;
    else d += (prevOk && !faint[k - 1] ? "L" : "M") + p;
    if (prevOk && faint[k - 1] !== isF) { // connect the switch
      const q = `${g.x(k - 1).toFixed(1)},${g.y(ys[k - 1]).toFixed(1)}`;
      if (isF) df += `M${q}L${p}`; else d += `M${q}L${p}`;
    }
  }
  parts.push(`<path class="line" d="${d}"/>`, `<path class="line faint" d="${df}"/>`);
  parts.push(`<line class="playhead" y1="${T}" y2="${H - B}" x1="-10" x2="-10"/>`);
  parts.push(`<line class="cursor" y1="${T}" y2="${H - B}" x1="-10" x2="-10" visibility="hidden"/>`);
  parts.push(`<circle class="dot" r="4" cx="-10" cy="-10" visibility="hidden"/>`);
  svg.innerHTML = parts.join("");
  c.g = g;
  setRead(c, null);
}

function setRead(c, k) {
  const read = c.el.querySelector(".chart-read");
  if (k === null) {
    const vals = c.def.ys.filter(has);
    read.innerHTML = vals.length ? `highest <b>${num(Math.max(...vals), c.def.d)}</b> ${esc(c.def.unit)}` : "no data";
    return;
  }
  const v = c.def.ys[k];
  read.innerHTML = `${esc(c.labels[k])} · ` + (has(v) ? `<b>${num(v, c.def.d)}</b> ${esc(c.def.unit)}` : (c.present[k] ? "no reading" : "no ash cloud"));
}

function indexAt(c, clientX) {
  const r = c.g.svg.getBoundingClientRect();
  const px = ((clientX - r.left) / r.width) * c.g.W;
  const k = Math.round(((px - c.g.L) / (c.g.W - c.g.L - c.g.R)) * (c.g.n - 1));
  return Math.max(0, Math.min(c.g.n - 1, k));
}

function bindChart(c) {
  const svg = c.el.querySelector("svg");
  svg.addEventListener("mousemove", (e) => {
    const k = indexAt(c, e.clientX);
    for (const o of charts.list) {
      const x = o.g.x(k), v = o.def.ys[k];
      const cur = o.g.svg.querySelector(".cursor"), dot = o.g.svg.querySelector(".dot");
      cur.setAttribute("x1", x); cur.setAttribute("x2", x); cur.setAttribute("visibility", "visible");
      if (has(v)) { dot.setAttribute("cx", x); dot.setAttribute("cy", o.g.y(v)); dot.setAttribute("visibility", "visible"); }
      else dot.setAttribute("visibility", "hidden");
      setRead(o, k);
    }
  });
  svg.addEventListener("mouseleave", () => {
    for (const o of charts.list) {
      o.g.svg.querySelector(".cursor").setAttribute("visibility", "hidden");
      o.g.svg.querySelector(".dot").setAttribute("visibility", "hidden");
      setRead(o, null);
    }
  });
  svg.addEventListener("click", (e) => {
    const k = indexAt(c, e.clientX);
    const vid = $("out-video");
    if ($("tab-result").disabled) return;
    showTab("result");
    vid.currentTime = (k * charts.step) / charts.fps + 0.001;
    vid.pause();
    $("setup").scrollIntoView({ behavior: "smooth", block: "start" });
  });
}

$("out-video").addEventListener("timeupdate", () => {
  if (!charts.list.length) return;
  const k = Math.min(charts.rows.length - 1, Math.round(($("out-video").currentTime * charts.fps) / charts.step));
  for (const o of charts.list) {
    const ph = o.g.svg.querySelector(".playhead");
    ph.setAttribute("x1", o.g.x(k)); ph.setAttribute("x2", o.g.x(k));
  }
});

let resizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => charts.list.forEach((c) => { renderChart(c); }), 120);
});

$("lightbox").onclick = () => ($("lightbox").hidden = true);
document.addEventListener("keydown", (e) => e.key === "Escape" && ($("lightbox").hidden = true));

loadSamples();
