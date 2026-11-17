const $ = (id) => document.getElementById(id);

const state = { samples: [], video: null, roi: null, busy: false, mode: "farneback" };

const MODE_INFO = {
  farneback: {
    btn: "Analyse with Farnebäck",
    desc: "Dense optical flow — measures motion at every pixel in the ash region.",
  },
  lucas_kanade: {
    btn: "Analyse with Lucas–Kanade",
    desc: "Sparse optical flow — tracks distinct corner features (usually faster).",
  },
  compare: {
    btn: "Compare Farnebäck vs. Lucas–Kanade",
    desc: "Runs both methods side-by-side with local flow vectors so you can see dense vs. sparse.",
  },
};

const clock = (sec) => {
  const s = Math.max(0, Math.round(sec));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
};
const num = (v, d = 0) => Number(v).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });
const has = (v) => v !== null && v !== undefined && !Number.isNaN(v);
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const sameBox = (a, b) => a && b && a.every((v, i) => v === b[i]);

// ------------------------------------------------------------- video list --
async function loadSamples() {
  const res = await fetch("/api/samples");
  state.samples = await res.json();
  const ul = $("samples");
  ul.innerHTML = "";
  for (const s of state.samples) {
    ul.appendChild(listItem("s:" + s.id, s.thumb_url,
      `${esc(s.volcano)} <span class="place">· ${esc(s.place)}</span>`,
      `${s.date} · ${Math.round(s.info.duration_s)} s`,
      () => selectVideo({ ...s, id: "s:" + s.id })));
  }
}

function listItem(id, thumb, titleHtml, sub, onclick) {
  const li = document.createElement("li");
  li.dataset.id = id;
  li.innerHTML = `<img src="${thumb}" alt=""><div><div class="t">${titleHtml}</div><div class="s"></div></div>`;
  li.querySelector(".s").textContent = sub;
  li.onclick = () => !state.busy && onclick();
  return li;
}

function markActive(id) {
  document.querySelectorAll("#samples li").forEach((li) => li.classList.toggle("active", li.dataset.id === id));
}

// ---------------------------------------------------------------- set up --
function selectVideo(v) {
  state.video = v;
  markActive(v.id);
  $("empty").hidden = true;
  $("setup").hidden = false;
  clearResults();
  $("status").textContent = "";

  $("v-name").textContent = v.volcano ? `${v.volcano} Volcano` : v.name;
  const meta = [v.place, v.date, `${Math.round(v.info.duration_s)} seconds`].filter(Boolean).map(esc).join(" · ");
  const cal = v.config && v.config.calibration;
  const badge = cal && cal.distance_m ? "Real heights in metres" : cal && cal.clock_ref_time ? "Real clock times" : "";
  $("v-meta").innerHTML = meta + (badge ? ` <span class="badge">${badge}</span>` : "");
  $("v-desc").textContent = v.description || "Your own video. Drag a box over the crater where the ash comes out, then run analysis.";
  $("v-desc").hidden = false;

  $("detector").querySelector('[value="colour"]').hidden = !(v.config && v.config.detection.method === "colour");
  applyOptions();
  state.roi = presetRoi();
  const f0 = v.setup_frame ?? 0;
  $("setup-frame").max = Math.max(0, v.info.frames - 1);
  $("setup-frame").value = f0;
  updateScrubberLabel(f0);
  showFrame(f0);
  syncRoi();
  if (!v.config) autoDetectBox();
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

function setStep(n) {
  const sel = $("step");
  if (![...sel.options].some((o) => Number(o.value) === n)) {
    const o = document.createElement("option");
    o.value = n;
    o.textContent = `Every ${n}th frame`;
    sel.appendChild(o);
  }
  sel.value = String(n);
}

function setMode(mode) {
  state.mode = mode;
  document.querySelectorAll("#mode-switch .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === mode);
  });
  const info = MODE_INFO[mode] || MODE_INFO.farneback;
  $("mode-desc").textContent = info.desc;
  if (!state.busy) $("run").textContent = info.btn;
  if (mode === "compare" && $("flow-viz").value === "summary") {
    $("flow-viz").value = "vectors";
  }
}

document.querySelectorAll("#mode-switch .seg-btn").forEach((b) => {
  b.onclick = () => !state.busy && setMode(b.dataset.mode);
});

function applyOptions() {
  const v = state.video, c = v.config, fps = v.info.fps;
  setMode((c && c.flow_method) || "farneback");
  $("flow-viz").value = (c && c.flow_viz) || "summary";
  $("detector").value = c ? c.detection.method : "heuristic";
  $("tracking").checked = c ? c.tracking.enabled : true;
  $("start").value = c ? +(c.start_frame / fps).toFixed(1) : 0;
  $("end").value = c && c.end_frame ? +(c.end_frame / fps).toFixed(1) : "";
  $("end").max = $("start").max = Math.floor(v.info.duration_s);
  setStep(c ? c.frame_step : v.info.frames > 1200 ? 4 : v.info.frames > 600 ? 2 : 1);
  $("overlay-full").checked = false;
  $("looking-down").checked = !!(c && c.looking_down);
}
$("reset").onclick = applyOptions;

function updateScrubberLabel(i) {
  const fps = (state.video && state.video.info.fps) || 30;
  $("setup-frame-label").textContent = `${clock(i / fps)} · f${i}`;
}

function showFrame(i) {
  $("frame").src = `/api/frame?video=${encodeURIComponent(state.video.id)}&i=${i}`;
}
$("frame").onload = drawBox;

let scrubTimer;
$("setup-frame").addEventListener("input", (e) => {
  if (!state.video || state.busy) return;
  const i = Number(e.target.value) || 0;
  updateScrubberLabel(i);
  clearTimeout(scrubTimer);
  scrubTimer = setTimeout(() => showFrame(i), 60);
});

// -------------------------------------------------------------------- box --
function scale() {
  return $("frame").clientWidth / state.video.info.width || 1;
}

function drawBox() {
  if (!state.roi) return;
  const s = scale();
  const [x, y, w, h] = state.roi;
  const box = $("box");
  Object.assign(box.style, { left: x * s + "px", top: y * s + "px", width: w * s + "px", height: h * s + "px" });
  box.classList.toggle("inside-tag", y * s < 26);
  box.hidden = !(w && h);
  $("box-dims").textContent = `${w} × ${h}`;
  $("roi-readout").textContent = `${w} × ${h} px @ (${x}, ${y})`;
}

function syncRoi() {
  drawBox();
  $("reset-box").hidden = sameBox(state.roi, presetRoi());
}

$("reset-box").onclick = () => { state.roi = presetRoi(); syncRoi(); };

async function autoDetectBox() {
  if (!state.video || state.busy) return;
  const vid = state.video.id;
  $("auto-box").textContent = "Detecting …";
  $("auto-box").disabled = true;
  try {
    const res = await fetch(`/api/auto-roi?video=${encodeURIComponent(vid)}`);
    const data = await res.json();
    if (res.ok && data.roi && state.video && state.video.id === vid) {
      state.roi = data.roi;
      syncRoi();
    }
  } finally {
    $("auto-box").textContent = "Auto-detect";
    $("auto-box").disabled = false;
  }
}
$("auto-box").onclick = autoDetectBox;

(() => {
  const stage = $("stage");
  let drag = null; // { type: "draw" | "move" | "resize", dir?, startPt, startRoi }
  const pt = (e) => {
    const r = $("frame").getBoundingClientRect();
    const s = scale(), i = state.video.info;
    return [
      Math.max(0, Math.min(i.width, (e.clientX - r.left) / s)),
      Math.max(0, Math.min(i.height, (e.clientY - r.top) / s)),
    ];
  };
  stage.addEventListener("pointerdown", (e) => {
    if (!state.video || state.busy) return;
    const handle = e.target.closest(".handle");
    const p = pt(e);
    if (handle && state.roi) {
      drag = { type: "resize", dir: handle.dataset.dir, startPt: p, startRoi: state.roi.slice() };
    } else if (e.target.closest("#box") && state.roi) {
      drag = { type: "move", startPt: p, startRoi: state.roi.slice() };
    } else {
      drag = { type: "draw", startPt: p, startRoi: null };
    }
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const [x, y] = pt(e);
    const i = state.video.info;
    if (drag.type === "draw") {
      const [sx, sy] = drag.startPt;
      state.roi = [Math.min(x, sx), Math.min(y, sy), Math.abs(x - sx), Math.abs(y - sy)].map(Math.round);
    } else if (drag.type === "move") {
      const [ox, oy, ow, oh] = drag.startRoi;
      const dx = x - drag.startPt[0], dy = y - drag.startPt[1];
      const nx = Math.max(0, Math.min(i.width - ow, Math.round(ox + dx)));
      const ny = Math.max(0, Math.min(i.height - oh, Math.round(oy + dy)));
      state.roi = [nx, ny, ow, oh];
    } else if (drag.type === "resize") {
      let [x0, y0, w0, h0] = drag.startRoi;
      let x1 = x0 + w0, y1 = y0 + h0;
      const d = drag.dir;
      const minSz = 16;
      if (d.includes("w")) x0 = Math.min(x1 - minSz, Math.max(0, Math.round(x)));
      if (d.includes("e")) x1 = Math.max(x0 + minSz, Math.min(i.width, Math.round(x)));
      if (d.includes("n")) y0 = Math.min(y1 - minSz, Math.max(0, Math.round(y)));
      if (d.includes("s")) y1 = Math.max(y0 + minSz, Math.min(i.height, Math.round(y)));
      state.roi = [x0, y0, x1 - x0, y1 - y0];
    }
    syncRoi();
  });
  stage.addEventListener("pointerup", () => {
    if (drag && drag.type === "draw" && (state.roi[2] < 8 || state.roi[3] < 8)) {
      const i = state.video.info;
      const w = Math.min(Math.max(state.roi[2], 48), i.width), h = Math.min(Math.max(state.roi[3], 48), i.height);
      state.roi = [Math.min(state.roi[0], i.width - w), Math.min(state.roi[1], i.height - h), w, h];
      syncRoi();
    }
    drag = null;
  });
  window.addEventListener("resize", drawBox);
})();

// ------------------------------------------------------------------- tabs --
function activeVideos() {
  return $("compare-wrap").hidden ? [$("out-video")] : [$("vid-fb"), $("vid-lk")];
}

function showTab(which) {
  $("tab-setup").classList.toggle("active", which === "setup");
  $("tab-result").classList.toggle("active", which === "result");
  $("pane-setup").hidden = which !== "setup";
  $("pane-result").hidden = which !== "result";
  for (const vid of activeVideos()) {
    if (which === "result") vid.play().catch(() => {});
    else vid.pause();
  }
  if (which === "setup") requestAnimationFrame(drawBox);
}
$("tab-setup").onclick = () => showTab("setup");
$("tab-result").onclick = () => showTab("result");

// ----------------------------------------------------------------- upload --
$("file").onchange = async (e) => {
  const f = e.target.files[0];
  if (!f || state.busy) return;
  $("upload-status").textContent = `Loading ${f.name} …`;
  try {
    const res = await fetch(`/api/upload?name=${encodeURIComponent(f.name)}`, { method: "POST", body: f });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error);
    $("upload-status").textContent = "";
    const name = data.name.replace(/\.[^.]+$/, "");
    const v = { id: data.id, name, info: data.info, config: null };
    $("samples").appendChild(listItem(data.id, `/api/frame?video=${encodeURIComponent(data.id)}&i=0`,
      esc(name), `Your video · ${Math.round(data.info.duration_s)} s`, () => selectVideo(v)));
    selectVideo(v);
  } catch (err) {
    $("upload-status").textContent = "Couldn't open that video: " + err.message;
  }
  e.target.value = "";
};

// -------------------------------------------------------------------- run --
async function startAnalysis() {
  const fps = state.video.info.fps;
  const startS = Math.max(0, Number($("start").value) || 0);
  const endS = $("end").value ? Number($("end").value) : null;
  if (endS !== null && endS <= startS) {
    $("status").textContent = "“Stop at” must be later than “Start at”.";
    $("advanced").open = true;
    return;
  }
  const compare = state.mode === "compare";
  const flowMethod = compare ? "farneback" : state.mode;
  const opts = {
    roi: state.roi,
    flow_method: flowMethod,
    flow_viz: $("flow-viz").value,
    compare,
    detector: $("detector").value,
    tracking: $("tracking").checked,
    start: Math.round(startS * fps),
    end: endS !== null ? Math.round(endS * fps) : null,
    step: Number($("step").value) || 1,
    overlay: $("overlay-full").checked ? "full" : "simple",
    looking_down: $("looking-down").checked,
  };
  clearResults();
  setBusy(true, compare ? "Comparing Farnebäck & Lucas–Kanade …" : "Starting …");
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
}

$("run").onclick = () => startAnalysis();

function setBusy(busy, msg) {
  state.busy = busy;
  $("run").disabled = busy;
  document.querySelectorAll("#mode-switch .seg-btn").forEach((b) => { b.disabled = busy; });
  $("setup-frame").disabled = busy;
  $("run").textContent = busy ? "Analysing …" : (MODE_INFO[state.mode] || MODE_INFO.farneback).btn;
  $("progress").hidden = !busy;
  $("busy").hidden = !busy;
  $("stage").classList.toggle("locked", busy);
  if (!busy) $("progress").firstElementChild.style.width = "0";
  $("status").textContent = busy ? "" : (msg || "");
  $("busy-text").textContent = msg || "Analysing …";
}

async function poll(jobId, videoId) {
  try {
    const res = await fetch(`/api/jobs/${jobId}`);
    const job = await res.json();
    if (!res.ok) throw new Error(job.error || `HTTP ${res.status}`);
    const pct = Math.round(job.progress * 100);
    $("progress").firstElementChild.style.width = pct + "%";
    if (job.status === "done") {
      setBusy(false, "");
      return showResults(job);
    }
    if (job.status === "error") {
      return setBusy(false, "Something went wrong: " + job.error);
    }
    const msg = job.status === "encoding" ? "Making the result video …"
      : job.status === "queued" ? "Waiting …" : `Following the ash cloud … ${pct}%`;
    $("busy-text").textContent = msg;
    setTimeout(() => poll(jobId, videoId), 400);
  } catch (err) {
    setBusy(false, "Something went wrong: " + err.message);
  }
}

// ---------------------------------------------------------------- results --
const DIRS = ["Right", "Up-right", "Up", "Up-left", "Left", "Down-left", "Down", "Down-right"];
const DIR_LONG = ["to the right", "up and to the right", "straight up", "up and to the left",
  "to the left", "down and to the left", "straight down", "down and to the right"];
const dirIndex = (deg) => Math.round((((deg % 360) + 360) % 360) / 45) % 8;
const steadiness = (j) => (!has(j) ? "" : j < 10 ? "very steady" : j < 30 ? "fairly steady" : "changes a lot");

function arrowSvg(deg) {
  return `<svg class="arrow" viewBox="0 0 24 24" style="transform: rotate(${-deg}deg)" aria-hidden="true">
    <path d="M3 12h15M13 6l6 6-6 6" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
}

function tile(k, v, sub = "", unit = "", cls = "") {
  return `<div class="tile ${cls}"><div class="k">${k}</div><div class="v">${v}${unit ? ` <span class="u">${unit}</span>` : ""}</div>${sub ? `<div class="sub">${sub}</div>` : ""}</div>`;
}

const screenSpeed = (s) => (has(s.median_magnitude_px_per_step) && s.seconds_per_step
  ? s.median_magnitude_px_per_step / s.seconds_per_step : NaN);

function buildTiles(s) {
  const cal = !!s.metres_per_pixel;
  const out = [];
  const dirs = s.directions || [];
  const part = (d) => `<span class="dirpart">${arrowSvg(d.deg)}${DIRS[dirIndex(d.deg)]}</span>`;
  if (s.direction_pattern === "several_at_once" && dirs.length >= 2) {
    out.push(tile("Moving several ways at once",
      dirs.map((d) => `${part(d)}<span class="pct">${num(d.share * 100)}%</span>`).join(""),
      `two or more directions at the same time, ${num(s.multi_direction_percent)}% of the time`, "", "wide"));
  } else if (s.direction_pattern === "changed_over_time" && dirs.length >= 2) {
    out.push(tile("Direction changed",
      dirs.map(part).join('<span class="then">then</span>'),
      dirs.slice(1).map((d) => `${DIRS[dirIndex(d.deg)].toLowerCase()} from ${esc(d.from_label || "?")}`).join(", "), "", "wide"));
  } else {
    out.push(has(s.mean_direction_deg)
      ? tile("Moving", `${arrowSvg(s.mean_direction_deg)}${DIRS[dirIndex(s.mean_direction_deg)]}`, steadiness(s.direction_jitter_deg))
      : tile("Moving", "—"));
  }
  const ap = s.approach || {};
  if (ap.detected) {
    out.push(tile("Coming towards the camera", "Yes", `from ${esc(ap.from_label)}, ${num(ap.percent_of_plume_time)}% of the time`, "", "closer"));
  }
  if (cal && has(s.median_speed_m_s)) out.push(tile("Drift speed", num(s.median_speed_m_s), `${num(s.median_speed_m_s * 3.6)} km/h`, "m/s"));
  else if (has(screenSpeed(s))) out.push(tile("Speed on screen", num(screenSpeed(s)), "pixels per second", "px/s"));
  if (cal && has(s.max_plume_top_m_above_vent)) {
    out.push(tile("Highest top seen", num(s.max_plume_top_m_above_vent), s.plume_top_left_frame ? "above crater, then out of view" : "above crater", "m"));
  } else if (s.detector !== "none" && has(s.plume_present_percent)) {
    out.push(tile("Ash visible", num(s.plume_present_percent), "of the time", "%"));
  }
  if (s.detector === "none") out.push(tile("Ash check", "Off", "measured all movement"));
  else if (s.first_plume_clock) out.push(tile("First seen", s.first_plume_clock, "camera clock"));
  else if (has(s.first_plume_time_s)) out.push(tile("First seen", clock(s.first_plume_time_s), "into the video"));
  return out.join("");
}

function buildStory(s) {
  const cal = !!s.metres_per_pixel;
  if (s.detector !== "none" && !s.steps_plume_present) {
    return "No ash cloud was found. Try moving the box right over the crater, or start at a moment when ash is coming out.";
  }
  const parts = [];
  const dirs = s.directions || [];
  const list = (ds) => ds.map((d, i) => `${i === ds.length - 1 && i ? "and " : ""}<b>${DIR_LONG[dirIndex(d.deg)]}</b> (${num(d.share * 100)}%)`).join(ds.length > 2 ? ", " : " ");
  if (s.direction_pattern === "several_at_once" && dirs.length >= 2) {
    parts.push(`The ash moved in more than one direction at the same time: ${list(dirs)}. `
      + "This happens when part of the cloud rises while other parts spread out or fall back. "
      + "The result video shows one arrow for each.");
  } else if (s.direction_pattern === "changed_over_time" && dirs.length >= 2) {
    parts.push(`The ash first moved <b>${DIR_LONG[dirIndex(dirs[0].deg)]}</b>, then `
      + dirs.slice(1).map((d) => `<b>${DIR_LONG[dirIndex(d.deg)]}</b> from ${esc(d.from_label || "later")}`).join(", then ")
      + ", probably because the wind changed.");
  } else if (has(s.mean_direction_deg)) {
    parts.push(`The ash moved <b>${DIR_LONG[dirIndex(s.mean_direction_deg)]}</b> in the picture.`);
  }
  const ap = s.approach || {};
  if (ap.detected) {
    parts.push(`From <b>${esc(ap.from_label)}</b> the ash was <b>coming towards the camera</b>: its lower edge kept moving down the picture, `
      + "and from a camera looking down, lower in the picture means closer. "
      + "Movement towards the camera hardly shows as a direction, so the arrows alone miss it.");
  } else if (ap.checked) {
    parts.push("The ash did not come noticeably closer to the camera.");
  }
  if (cal && has(s.median_top_rise_m_s)) parts.push(`Its top climbed about <b>${num(s.median_top_rise_m_s)} m every second</b>.`);
  if (cal && s.plume_top_left_frame) parts.push(`The top went out of view${s.plume_top_left_frame_clock ? " at " + s.plume_top_left_frame_clock : ""}, so the real cloud was taller.`);
  if (!cal) parts.push("This video has no distance information, so speed is in screen pixels, not metres.");
  return parts.join(" ");
}

function clearResults() {
  charts.list = [];
  $("charts").innerHTML = "";
  $("compare-box").innerHTML = "";
  $("compare-box").hidden = true;
  $("results").hidden = true;
  $("graphs").hidden = true;
  $("tabs").hidden = true;
  for (const vid of [$("out-video"), $("vid-fb"), $("vid-lk")]) {
    vid.pause();
    vid.removeAttribute("src");
  }
  $("out-video").hidden = false;
  $("compare-wrap").hidden = true;
  showTab("setup");
}

function renderComparison(c) {
  if (!c || !c.farneback || !c.lucas_kanade) return "";
  const fb = c.farneback, lk = c.lucas_kanade;
  const fmt = (v, u = "", d = 1) => (has(v) ? `${num(v, d)}${u}` : "—");
  const pills = [];
  if (has(c.direction_diff_deg)) pills.push(`<span class="compare-pill">Direction Δ <b>${num(c.direction_diff_deg, 1)}°</b></span>`);
  if (has(c.speed_ratio)) pills.push(`<span class="compare-pill">LK runtime speed <b>${num(c.speed_ratio, 2)}×</b></span>`);
  if (has(fb.median_magnitude_px_per_step) && has(lk.median_magnitude_px_per_step)) {
    const dv = Math.abs(fb.median_magnitude_px_per_step - lk.median_magnitude_px_per_step);
    pills.push(`<span class="compare-pill">|v| Δ <b>${num(dv, 2)} px</b></span>`);
  }
  return `<div class="compare-head">Farnebäck vs. Lucas–Kanade</div>
    <table class="compare-table">
      <tr><th>Metric</th><th>Farnebäck</th><th>Lucas–Kanade</th></tr>
      <tr><td>Rate</td><td>${fmt(fb.processing_steps_per_s, " st/s")}</td><td>${fmt(lk.processing_steps_per_s, " st/s")}</td></tr>
      <tr><td>Time</td><td>${fmt(fb.processing_time_s, " s", 2)}</td><td>${fmt(lk.processing_time_s, " s", 2)}</td></tr>
      <tr><td>Direction</td><td>${fmt(fb.mean_direction_deg, "°")}</td><td>${fmt(lk.mean_direction_deg, "°")}</td></tr>
      <tr><td>Jitter</td><td>${fmt(fb.direction_jitter_deg, "°")}</td><td>${fmt(lk.direction_jitter_deg, "°")}</td></tr>
      <tr><td>Median |v|</td><td>${fmt(fb.median_magnitude_px_per_step, " px", 2)}</td><td>${fmt(lk.median_magnitude_px_per_step, " px", 2)}</td></tr>
      <tr><td>Plume seen</td><td>${fmt(fb.plume_present_percent, "%")}</td><td>${fmt(lk.plume_present_percent, "%")}</td></tr>
    </table>
    ${pills.length ? `<div class="compare-note">${pills.join("")}</div>` : ""}`;
}

function showResults(job) {
  const s = job.summary, f = job.files;
  $("tiles").innerHTML = buildTiles(s);
  const cmp = renderComparison(job.comparison);
  $("compare-box").innerHTML = cmp;
  $("compare-box").hidden = !cmp;
  $("story").innerHTML = buildStory(s);
  $("legend-closer").hidden = !(s.approach && s.approach.detected);
  $("results").hidden = false;
  $("dl-csv").href = f.csv + "?download";
  $("v-desc").hidden = true;
  if (f.farneback_video && f.lucas_kanade_video && job.comparison) {
    const q = "?t=" + job.id;
    $("out-video").hidden = true;
    $("compare-wrap").hidden = false;
    $("vid-fb").src = f.farneback_video + q;
    $("vid-lk").src = f.lucas_kanade_video + q;
    const fb = job.comparison.farneback, lk = job.comparison.lucas_kanade;
    $("fb-badge").textContent = has(fb.processing_steps_per_s) ? `${num(fb.processing_steps_per_s, 1)} st/s` : "";
    $("lk-badge").textContent = has(lk.processing_steps_per_s) ? `${num(lk.processing_steps_per_s, 1)} st/s` : "";
    $("tabs").hidden = false;
    showTab("result");
  } else if (f.video) {
    $("compare-wrap").hidden = true;
    $("out-video").hidden = false;
    $("out-video").src = f.video + "?t=" + job.id;
    $("tabs").hidden = false;
    showTab("result");
  }
  $("note").textContent = (s.metres_per_pixel
    ? "Heights and speeds in metres are rough estimates from the camera's distance to the volcano. " : "")
    + "This tool does not predict eruptions. Follow official PHIVOLCS advisories.";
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
  const H = s.resolution_processed[1];
  const present = rows.map((r) => r.plume_present === true || s.detector === "none");
  const clipped = rows.map((r) => r.plume_top_clipped === true);
  const defs = [];
  if (cal) {
    defs.push({ title: "Height of the cloud's top", unit: "m above crater", d: 0,
      ys: rows.map((r) => r.plume_top_height_m_smooth), faint: clipped });
    defs.push({ title: "How fast it drifted", unit: "m/s", d: 1, ys: rollingMedian(rows.map((r) => r.speed_m_s)) });
  } else {
    defs.push({ title: "How fast it moved on screen", unit: "px/s", d: 0,
      ys: rollingMedian(rows.map((r) => r.median_mag_px_per_s)) });
    if (s.detector !== "none") {
      defs.push({ title: "How high the top reached in the picture", unit: "% of picture height", d: 0,
        ys: rows.map((r) => (has(r.plume_top_y_smooth) ? (1 - r.plume_top_y_smooth / H) * 100 : NaN)), faint: clipped, max: 100 });
    } else {
      defs.push({ title: "How much of the box is moving", unit: "%", d: 0, ys: rows.map((r) => r.active_fraction_smooth * 100), max: 100 });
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
    const c = { el, def, present, labels: rows.map((r) => r.clock || clock(r.time_s)) };
    const keys = [];
    if (s.detector !== "none" && present.some((p) => !p)) keys.push('<span><i class="k-noash"></i>no ash in the box</span>');
    if (def.faint && def.faint.some(Boolean)) keys.push('<span><i class="k-faint"></i>top out of view (real top is higher)</span>');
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
  const ymax = c.def.max || niceMax(Math.max(...vals, 0) * 1.05);
  return { svg, W, H, L, R, T, B, n, ymax,
    x: (i) => L + (n > 1 ? (i / (n - 1)) * (W - L - R) : 0),
    y: (v) => T + (1 - Math.max(0, Math.min(v, ymax)) / ymax) * (H - T - B) };
}

function renderChart(c) {
  const g = geom(c), { svg, W, H, L, R, T, B, n, ymax } = g;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const parts = [];
  for (let i = 0; i < n;) {
    if (!c.present[i]) {
      let j = i;
      while (j + 1 < n && !c.present[j + 1]) j++;
      parts.push(`<rect class="noash" x="${g.x(i)}" y="${T}" width="${Math.max(2, g.x(j) - g.x(i))}" height="${H - T - B}"/>`);
      i = j + 1;
    } else i++;
  }
  parts.push('<g class="grid">');
  for (let k = 0; k <= 4; k++) parts.push(`<line x1="${L}" x2="${W - R}" y1="${g.y((ymax * k) / 4)}" y2="${g.y((ymax * k) / 4)}"/>`);
  parts.push('</g><g class="axis">');
  for (let k = 0; k <= 4; k += 2) {
    const v = (ymax * k) / 4;
    parts.push(`<text x="${L - 6}" y="${g.y(v) + 3.5}" text-anchor="end">${num(v, v < 10 && v % 1 ? 1 : 0)}</text>`);
  }
  for (let k = 0; k < 5; k++) {
    const idx = Math.round((k / 4) * (n - 1));
    parts.push(`<text x="${g.x(idx)}" y="${H - 6}" text-anchor="${k === 0 ? "start" : k === 4 ? "end" : "middle"}">${esc(c.labels[idx] || "")}</text>`);
  }
  parts.push("</g>");
  const ys = c.def.ys, faint = c.def.faint || [];
  let d = "", df = "";
  for (let k = 0; k < n; k++) {
    if (!has(ys[k])) continue;
    const p = `${g.x(k).toFixed(1)},${g.y(ys[k]).toFixed(1)}`;
    const prevOk = k > 0 && has(ys[k - 1]);
    const q = prevOk ? `${g.x(k - 1).toFixed(1)},${g.y(ys[k - 1]).toFixed(1)}` : null;
    if (faint[k]) df += prevOk ? `M${q}L${p}` : `M${p}`;
    else d += prevOk && !faint[k - 1] ? `L${p}` : prevOk ? `M${q}L${p}` : `M${p}`;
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
  read.innerHTML = `${esc(c.labels[k])} · ` + (has(v) ? `<b>${num(v, c.def.d)}</b> ${esc(c.def.unit)}` : c.present[k] ? "no reading" : "no ash");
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
    if ($("tabs").hidden) return;
    const k = indexAt(c, e.clientX);
    showTab("result");
    const t = (k * charts.step) / charts.fps + 0.001;
    for (const vid of activeVideos()) {
      vid.currentTime = t;
      vid.pause();
    }
    $("setup").scrollIntoView({ behavior: "smooth", block: "start" });
  });
}

function updatePlayhead(vid) {
  if (!charts.list.length || !charts.rows.length) return;
  const k = Math.min(charts.rows.length - 1, Math.round((vid.currentTime * charts.fps) / charts.step));
  for (const o of charts.list) {
    const ph = o.g.svg.querySelector(".playhead");
    ph.setAttribute("x1", o.g.x(k)); ph.setAttribute("x2", o.g.x(k));
  }
}

$("out-video").addEventListener("timeupdate", () => updatePlayhead($("out-video")));
$("vid-fb").addEventListener("timeupdate", () => updatePlayhead($("vid-fb")));

(() => {
  let syncing = false;
  const sync = (src, dst) => {
    src.addEventListener("play", () => { if (!syncing) { syncing = true; dst.play().catch(() => {}); syncing = false; } });
    src.addEventListener("pause", () => { if (!syncing) { syncing = true; dst.pause(); syncing = false; } });
    src.addEventListener("seeked", () => {
      if (!syncing && Math.abs(dst.currentTime - src.currentTime) > 0.08) {
        syncing = true; dst.currentTime = src.currentTime; syncing = false;
      }
    });
  };
  sync($("vid-fb"), $("vid-lk"));
  sync($("vid-lk"), $("vid-fb"));
  $("compare-play").onclick = () => {
    const fb = $("vid-fb");
    if (fb.paused) fb.play().catch(() => {});
    else fb.pause();
  };
})();

let resizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => charts.list.forEach(renderChart), 120);
});

loadSamples();
