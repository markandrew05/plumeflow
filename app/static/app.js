const $ = (id) => document.getElementById(id);

const state = {
  samples: [], video: null, roi: null, busy: false, mode: "farneback",
  // real units: two points on the volcano's outline (pixel coords of the processed frame)
  cal: { on: false, summit: null, foot: null, outline: null, confidence: null },
};
const VOLCANO_ELEV = { Mayon: 2462, Kanlaon: 2435, Taal: 311 };

const MODE_INFO = {
  farneback: { btn: "Analyse", desc: "Dense: measures every ash pixel." },
  lucas_kanade: { btn: "Analyse", desc: "Sparse: follows key points. Faster." },
  compare: { btn: "Compare both", desc: "Runs both side by side, showing their flow vectors." },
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
  const badge = cal && cal.clock_ref_time ? "Real clock times" : "";
  $("v-meta").innerHTML = meta + (badge ? ` <span class="badge">${badge}</span>` : "");
  $("v-desc").textContent = v.description || "Your own video. Drag a box over the crater where the ash comes out, then run analysis.";
  $("v-desc").hidden = false;

  $("detector").querySelector('[value="colour"]').hidden = !(v.config && v.config.detection.method === "colour");
  applyOptions();
  state.roi = presetRoi();
  // one fixed still for the whole setup: the clip's chosen frame, or the first one
  state.frame = v.setup_frame ?? 0;
  showFrame(state.frame);
  syncRoi();
  resetCal();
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
  if (!state.busy) $("run").textContent = info.btn;
  // Compare shows the small flow vectors (that is where dense and sparse differ),
  // so the summary-only overlay is not offered there
  const summary = $("flow-viz").querySelector('[value="summary"]');
  summary.disabled = mode === "compare";
  if (mode === "compare" && $("flow-viz").value === "summary") $("flow-viz").value = "vectors";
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
  // the built-in clips already know their timing; an uploaded video may be sped up
  $("speed-row").hidden = !!c;
  $("speed").value = 1;
}
$("reset").onclick = applyOptions;

function showFrame(i) {
  $("frame").src = `/api/frame?video=${encodeURIComponent(state.video.id)}&i=${i}`;
}
$("frame").onload = drawBox;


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
  drawCal();
}

// ---------------------------------------------------------- real units --
// Scale from two marked points: the summit and the foot of one flank, both on the
// volcano's outline (so roughly the same distance away). Same maths as
// plumeflow.calibration.calibration_from_points, used here for the live readout.
function calNumbers() {
  const n = (id) => ($(id).value === "" ? NaN : Number($(id).value));
  const preset = $("cal-volcano").value;
  const cam = has(n("cal-cam-elev")) ? Math.max(0, n("cal-cam-elev")) : 0;
  return {
    dist: n("cal-dist") * 1000,
    summitElev: preset ? Number(preset) : n("cal-summit-elev"),
    camElev: cam,            // the foot is taken to be at the camera's ground level
  };
}

function calScale() {
  const c = state.cal, { dist, summitElev, camElev } = calNumbers();
  if (!c.summit || !c.foot || !(dist > 0) || !(summitElev > camElev)) return null;
  const dy = c.foot[1] - c.summit[1];
  if (dy < 5) return null;
  const aS = Math.atan2(summitElev - camElev, dist) * 180 / Math.PI;
  const pxPerDeg = dy / aS;
  return dist * Math.tan((Math.PI / 180) / pxPerDeg);                   // metres per pixel
}

function updateCalReadout() {
  const c = state.cal;
  if (!c.on) return;
  const mpp = calScale();
  const { dist, summitElev, camElev } = calNumbers();
  let msg, ok = false;
  if (!c.summit || !c.foot) msg = "Finding the summit …";
  else if (!(dist > 0)) msg = "Enter the distance to the summit.";
  else if (!(summitElev > camElev)) msg = "Enter the summit elevation.";
  else if (mpp === null) msg = "Move Foot below Summit.";
  else { msg = `Ready · 1 px ≈ ${num(mpp, 0)} m`; ok = true; }
  $("cal-readout").textContent = msg;
  $("cal-readout").classList.toggle("ok", ok);
}

function drawCal() {
  const c = state.cal, show = c.on && !!state.video;
  const s = scale();
  for (const key of ["summit", "foot"]) {
    const el = $("mk-" + key), p = c[key];
    el.hidden = !(show && p);
    if (show && p) Object.assign(el.style, { left: p[0] * s + "px", top: p[1] * s + "px" });
  }
  const svg = $("cal-outline");
  const showLine = show && c.outline && c.confidence === "good";
  svg.hidden = !showLine;
  if (showLine) {
    svg.innerHTML = `<polyline points="${c.outline.map(([x, y]) => `${(x * s).toFixed(1)},${(y * s).toFixed(1)}`).join(" ")}"/>`;
  }
}

function setVolcano(v) {
  $("cal-volcano").value = v;
  $("cal-summit-row").hidden = v !== "";
}

function resetCal() {
  state.cal = { on: false, summit: null, foot: null, outline: null, confidence: null };
  $("cal-on").checked = false;
  $("cal-fields").hidden = true;
  $("cal-find").hidden = true;
  const v = state.video, elev = v && VOLCANO_ELEV[v.volcano];
  setVolcano(elev ? String(elev) : "");
  $("cal-summit-elev").value = "";
  $("cal-dist").value = "";
  $("cal-cam-elev").value = "";
  drawCal();
}

async function findLandmarks() {
  if (!state.video) return;
  const vid = state.video.id, i = state.frame || 0;
  $("cal-find").disabled = true;
  state.cal.summit = state.cal.foot = null;
  updateCalReadout();
  try {
    const roi = state.roi ? `&roi=${state.roi.join(",")}` : "";
    const res = await fetch(`/api/landmarks?video=${encodeURIComponent(vid)}&i=${i}${roi}`);
    const data = await res.json();
    if (!state.video || state.video.id !== vid) return;
    const info = state.video.info;
    if (res.ok) {
      Object.assign(state.cal, { summit: data.summit, foot: data.foot, outline: data.outline, confidence: data.confidence });
    } else {
      // nothing found: put the markers where they are easy to grab
      const [x, y, w, h] = state.roi || [info.width / 2, info.height / 3, 0, 0];
      Object.assign(state.cal, {
        summit: [Math.round(x + w / 2), Math.round(y + h)],
        foot: [Math.round(Math.max(10, x + w / 2 - info.width * 0.25)), Math.round(Math.min(info.height - 10, y + h + info.height * 0.18))],
        outline: null, confidence: "low",
      });
    }
  } finally {
    $("cal-find").disabled = false;
    drawCal();
    updateCalReadout();
  }
}

$("cal-on").onchange = () => {
  const on = $("cal-on").checked;
  state.cal.on = on;
  $("cal-fields").hidden = !on;
  $("cal-find").hidden = !on;
  if (on) {
    showTab("setup");
    if (!state.cal.summit) findLandmarks();
  }
  drawCal();
  updateCalReadout();
};
$("cal-find").onclick = findLandmarks;
$("cal-volcano").onchange = () => { setVolcano($("cal-volcano").value); updateCalReadout(); };
for (const id of ["cal-dist", "cal-summit-elev", "cal-cam-elev"]) $(id).addEventListener("input", updateCalReadout);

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
    const marker = e.target.closest(".marker");
    const p = pt(e);
    if (marker) {
      drag = { type: "marker", key: marker.dataset.key };
      if ($("status").classList.contains("error")) { $("status").textContent = ""; $("status").classList.remove("error"); }
      updateCalReadout();
    } else if (handle && state.roi) {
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
    if (drag.type === "marker") {
      state.cal[drag.key] = [Math.round(x), Math.round(y)];
      drawCal();
      updateCalReadout();
      return;
    }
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
    showError("“Stop at” must be later than “Start at”.");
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
  if (!state.video.config) {
    const speed = Number($("speed").value);
    if (!(speed > 0)) {
      showError("Video speed must be above 0 (1 = real time).");
      $("advanced").open = true;
      $("speed").focus();
      return;
    }
    opts.seconds_per_frame = speed / fps;       // real seconds that pass per video frame
  }
  if (state.cal.on) {
    const { dist, summitElev, camElev } = calNumbers();
    if (calScale() === null) {
      const missing = !(dist > 0) ? "cal-dist" : !(summitElev > camElev) ? "cal-summit-elev" : null;
      showError(missing ? `Real units: ${$("cal-readout").textContent}` : "Real units: drag Foot below Summit.");
      if (missing) {
        $(missing).closest(".field").classList.add("invalid");
        $(missing).focus();
      }
      return;
    }
    opts.calibration = { distance_m: dist, summit_elev_m: summitElev, foot_elev_m: camElev, camera_elev_m: camElev,
      summit: state.cal.summit, foot: state.cal.foot };
  }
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

function showError(msg) {
  $("status").textContent = msg;
  $("status").classList.add("error");
}

for (const id of ["cal-dist", "cal-summit-elev"]) {
  $(id).addEventListener("input", () => {
    $(id).closest(".field").classList.remove("invalid");
    if ($("status").classList.contains("error")) { $("status").textContent = ""; $("status").classList.remove("error"); }
  });
}

function setBusy(busy, msg) {
  state.busy = busy;
  $("run").disabled = busy;
  document.querySelectorAll("#mode-switch .seg-btn").forEach((b) => { b.disabled = busy; });
  $("run").textContent = busy ? "Analysing …" : (MODE_INFO[state.mode] || MODE_INFO.farneback).btn;
  $("progress").hidden = !busy;
  $("busy").hidden = !busy;
  $("stage").classList.toggle("locked", busy);
  for (const id of ["mk-summit", "mk-foot", "cal-outline"]) $(id).style.visibility = busy ? "hidden" : "";
  if (!busy) $("progress").firstElementChild.style.width = "0";
  $("status").textContent = busy ? "" : (msg || "");
  $("status").classList.toggle("error", !busy && /wrong|must/i.test(msg || ""));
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

function buildTiles(s) {
  const cal = !!s.metres_per_pixel;
  const out = [];
  const dirs = s.directions || [];
  const part = (d) => `<span class="dirpart">${arrowSvg(d.deg)}${DIRS[dirIndex(d.deg)]}</span>`;
  if (s.direction_pattern === "several_at_once" && dirs.length >= 2) {
    out.push(tile("Moving several ways",
      dirs.map((d) => `${part(d)}<span class="pct">${num(d.share * 100)}%</span>`).join(""),
      `at once, ${num(s.multi_direction_percent)}% of the time`, "", "wide"));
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
  if (cal) {
    // drift and rise are reported apart: the rising column must not inflate the drift
    const drift = has(s.median_dx_m_s) ? Math.abs(s.median_dx_m_s) : NaN;
    if (has(drift)) out.push(tile("Sideways drift", num(drift, 1), `${num(drift * 3.6)} km/h · estimate`, "m/s"));
    if (has(s.median_top_rise_m_s)) out.push(tile("Top rising", num(s.median_top_rise_m_s, 1), "estimate", "m/s"));
    if (has(s.max_plume_top_m_above_vent)) {
      out.push(tile("Highest top seen", num(s.max_plume_top_m_above_vent),
        s.plume_top_left_frame ? "above crater, then out of view" : "above crater", "m"));
    }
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
  if (cal && has(s.median_dx_m_s)) parts.push(`It drifted sideways at about <b>${num(Math.abs(s.median_dx_m_s), 1)} m/s</b>.`);
  if (cal && has(s.median_top_rise_m_s)) parts.push(`Its top climbed about <b>${num(s.median_top_rise_m_s)} m every second</b>.`);
  if (cal && s.plume_top_left_frame) parts.push(`The top went out of view${s.plume_top_left_frame_clock ? " at " + s.plume_top_left_frame_clock : ""}, so the real cloud was taller.`);
  if (!cal) parts.push("Turn on <b>Real units</b> to measure height and speed in metres.");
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

function renderPaneSummary(m) {
  if (!m || !has(m.mean_direction_deg)) return "";
  const drift = m.metres_per_pixel && has(m.median_dx_m_s) ? ` · drift ${num(Math.abs(m.median_dx_m_s), 1)} m/s` : "";
  return `${arrowSvg(m.mean_direction_deg)}<b>${DIRS[dirIndex(m.mean_direction_deg)]}</b>${drift}`;
}

function renderComparison(c) {
  if (!c || !c.farneback || !c.lucas_kanade) return "";
  const fb = c.farneback, lk = c.lucas_kanade;
  const fmt = (v, u = "", d = 1) => (has(v) ? `${num(v, d)}${u}` : "—");
  const dir = (m) => (has(m.mean_direction_deg) ? `${DIRS[dirIndex(m.mean_direction_deg)]} (${num(m.mean_direction_deg, 0)}°)` : "—");
  const parts = [];
  if (has(c.direction_diff_deg)) {
    parts.push(`${c.direction_diff_deg < 10 ? "Same direction" : "Different directions"}, <b>${num(c.direction_diff_deg, 1)}°</b> apart.`);
  }
  if (has(c.speed_ratio) && c.speed_ratio !== 1) {
    parts.push(c.speed_ratio > 1 ? `Lucas–Kanade <b>${num(c.speed_ratio, 1)}× faster</b>.` : `Farnebäck <b>${num(1 / c.speed_ratio, 1)}× faster</b>.`);
  }
  return `<div class="compare-head">Farnebäck vs. Lucas–Kanade</div>
    ${parts.length ? `<div class="compare-verdict">${parts.join(" ")}</div>` : ""}
    <table class="compare-table">
      <tr><th></th><th>Farnebäck</th><th>Lucas–Kanade</th></tr>
      <tr><td>Direction</td><td>${dir(fb)}</td><td>${dir(lk)}</td></tr>
      <tr><td>Runtime</td><td>${fmt(fb.processing_time_s, " s")}</td><td>${fmt(lk.processing_time_s, " s")}</td></tr>
      <tr><td>Steadiness</td><td>${fmt(fb.direction_jitter_deg, "° jitter")}</td><td>${fmt(lk.direction_jitter_deg, "° jitter")}</td></tr>
    </table>`;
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
  $("v-desc").hidden = true;
  const isCompare = !!(f.farneback_video && f.lucas_kanade_video && job.comparison);
  if (isCompare) {
    const q = "?t=" + job.id;
    $("out-video").hidden = true;
    $("compare-wrap").hidden = false;
    $("vid-fb").src = f.farneback_video + q;
    $("vid-lk").src = f.lucas_kanade_video + q;
    const fb = job.comparison.farneback, lk = job.comparison.lucas_kanade;
    $("fb-summary").innerHTML = renderPaneSummary(fb);
    $("lk-summary").innerHTML = renderPaneSummary(lk);
    $("dl-csv").textContent = "Farnebäck CSV";
    $("dl-csv").href = (f.farneback_csv || f.csv) + "?download";
    if (f.lucas_kanade_csv) {
      $("dl-lk-csv").href = f.lucas_kanade_csv + "?download";
      $("dl-lk-csv").hidden = false;
    }
    $("tabs").hidden = false;
    showTab("result");
  } else if (f.video) {
    $("compare-wrap").hidden = true;
    $("out-video").hidden = false;
    $("out-video").src = f.video + "?t=" + job.id;
    $("dl-csv").textContent = "Download CSV";
    $("dl-csv").href = f.csv + "?download";
    $("dl-lk-csv").hidden = true;
    $("tabs").hidden = false;
    showTab("result");
  }
  $("note").textContent = (s.metres_per_pixel
    ? `Heights and speeds are estimates (about ±10%) from the camera distance and the two marked points `
      + `(${num(s.metres_per_pixel, 1)} m per pixel). They hold for motion across the view, not towards or away from the camera. `
    : "")
    + "This tool does not predict eruptions. Follow official PHIVOLCS advisories.";
  $("graphs").hidden = false;
  drawCharts(f.farneback_csv || f.csv, s, isCompare ? f.lucas_kanade_csv : null);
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

async function drawCharts(csvUrl, s, lkCsvUrl = null) {
  const rows = parseCsv(await (await fetch(csvUrl)).text());
  const rowsLk = lkCsvUrl ? parseCsv(await (await fetch(lkCsvUrl)).text()) : null;
  charts.rows = rows;
  charts.fps = s.fps;
  charts.step = s.frame_step;
  const cal = !!s.metres_per_pixel;
  const present = rows.map((r) => r.plume_present === true || s.detector === "none");
  const clipped = rows.map((r) => r.plume_top_clipped === true);
  const clippedLk = rowsLk ? rowsLk.map((r) => r.plume_top_clipped === true) : null;
  const defs = [];
  if (cal) {
    defs.push({
      title: "Height of the cloud's top", unit: "m above crater", d: 0,
      ys: rows.map((r) => r.plume_top_height_m_smooth),
      ys2: rowsLk ? rowsLk.map((r) => r.plume_top_height_m_smooth) : null,
      faint: clipped, faint2: clippedLk,
    });
    const absv = (v) => (has(v) ? Math.abs(v) : NaN);
    defs.push({
      title: "How fast it drifted sideways", unit: "m/s", d: 1,
      ys: rollingMedian(rows.map((r) => absv(r.dx_m_s))),
      ys2: rowsLk ? rollingMedian(rowsLk.map((r) => absv(r.dx_m_s))) : null,
    });
  }
  // without real units only the direction is charted: pixel speeds and heights
  // depend on the camera's zoom and distance, so they are not shown
  defs.push({
    title: "Motion direction over time", unit: "°", d: 0, max: 360, isAngle: true,
    ys: rows.map((r) => r.direction_deg_smooth),
    ys2: rowsLk ? rowsLk.map((r) => r.direction_deg_smooth) : null,
  });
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
    if (def.ys2) {
      keys.push('<span><i class="k-fb"></i>Farnebäck (dense)</span>');
      keys.push('<span><i class="k-lk"></i>Lucas–Kanade (sparse)</span>');
    }
    if (s.detector !== "none" && present.some((p) => !p)) keys.push('<span><i class="k-noash"></i>no ash in the box</span>');
    if (def.faint && def.faint.some(Boolean)) keys.push('<span><i class="k-faint"></i>top out of view (real top is higher)</span>');
    if (def.isAngle) keys.push('<span>90° = Up · 180° = Left · 270° = Down</span>');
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
  const vals = [...c.def.ys.filter(has), ...(c.def.ys2 ? c.def.ys2.filter(has) : [])];
  const ymax = c.def.max || niceMax(Math.max(...vals, 0) * 1.05);
  return { svg, W, H, L, R, T, B, n, ymax,
    x: (i) => L + (n > 1 ? (i / (n - 1)) * (W - L - R) : 0),
    y: (v) => T + (1 - Math.max(0, Math.min(v, ymax)) / ymax) * (H - T - B) };
}

function buildPath(g, ys, faint = [], isAngle = false) {
  let d = "", df = "";
  const n = ys.length;
  for (let k = 0; k < n; k++) {
    if (!has(ys[k])) continue;
    const p = `${g.x(k).toFixed(1)},${g.y(ys[k]).toFixed(1)}`;
    const prevOk = k > 0 && has(ys[k - 1]) && (!isAngle || Math.abs(ys[k] - ys[k - 1]) < 180);
    const q = prevOk ? `${g.x(k - 1).toFixed(1)},${g.y(ys[k - 1]).toFixed(1)}` : null;
    if (faint && faint[k]) df += prevOk ? `M${q}L${p}` : `M${p}`;
    else d += prevOk && !(faint && faint[k - 1]) ? `L${p}` : prevOk ? `M${q}L${p}` : `M${p}`;
  }
  return [d, df];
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
  if (c.def.isAngle) {
    for (const [v, lbl] of [[0, "0°"], [90, "90° Up"], [180, "180° L"], [270, "270°"], [360, "360°"]]) {
      parts.push(`<text x="${L - 6}" y="${g.y(v) + 3.5}" text-anchor="end">${lbl}</text>`);
    }
  } else {
    for (let k = 0; k <= 4; k += 2) {
      const v = (ymax * k) / 4;
      parts.push(`<text x="${L - 6}" y="${g.y(v) + 3.5}" text-anchor="end">${num(v, v < 10 && v % 1 ? 1 : 0)}</text>`);
    }
  }
  for (let k = 0; k < 5; k += 2) {   // three labels: five collide in the narrow charts
    const idx = Math.round((k / 4) * (n - 1));
    parts.push(`<text x="${g.x(idx)}" y="${H - 6}" text-anchor="${k === 0 ? "start" : k === 4 ? "end" : "middle"}">${esc(c.labels[idx] || "")}</text>`);
  }
  parts.push("</g>");
  const [d1, df1] = buildPath(g, c.def.ys, c.def.faint, c.def.isAngle);
  parts.push(`<path class="line" d="${d1}"/>`, `<path class="line faint" d="${df1}"/>`);
  if (c.def.ys2) {
    const [d2, df2] = buildPath(g, c.def.ys2, c.def.faint2, c.def.isAngle);
    parts.push(`<path class="line lk" d="${d2}"/>`, `<path class="line lk faint" d="${df2}"/>`);
  }
  parts.push(`<line class="playhead" y1="${T}" y2="${H - B}" x1="-10" x2="-10"/>`);
  parts.push(`<line class="cursor" y1="${T}" y2="${H - B}" x1="-10" x2="-10" visibility="hidden"/>`);
  parts.push(`<circle class="dot" r="4" cx="-10" cy="-10" visibility="hidden"/>`);
  parts.push(`<circle class="dot2" r="4" cx="-10" cy="-10" visibility="hidden"/>`);
  svg.innerHTML = parts.join("");
  c.g = g;
  setRead(c, null);
}

function fmtVal(c, v) {
  if (!has(v)) return "—";
  if (c.def.isAngle) return `${DIRS[dirIndex(v)]} (${num(v, 0)}°)`;
  return `${num(v, c.def.d)} ${esc(c.def.unit)}`;
}

function setRead(c, k) {
  const read = c.el.querySelector(".chart-read");
  if (k === null) {
    const vals = c.def.ys.filter(has);
    if (!vals.length) { read.textContent = "no data"; return; }
    if (c.def.isAngle) {
      const mid = vals[Math.floor(vals.length / 2)];
      read.innerHTML = `typical <b>${DIRS[dirIndex(mid)]} (${num(mid, 0)}°)</b>`;
    } else {
      read.innerHTML = `highest <b>${num(Math.max(...vals), c.def.d)}</b> ${esc(c.def.unit)}`;
    }
    return;
  }
  const v = c.def.ys[k];
  if (c.def.ys2) {
    const v2 = c.def.ys2[k];
    read.innerHTML = `${esc(c.labels[k])} · FB <b>${fmtVal(c, v)}</b> · LK <b>${fmtVal(c, v2)}</b>`;
    return;
  }
  read.innerHTML = `${esc(c.labels[k])} · ` + (has(v) ? `<b>${fmtVal(c, v)}</b>` : c.present[k] ? "no reading" : "no ash");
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
      const x = o.g.x(k), v = o.def.ys[k], v2 = o.def.ys2 ? o.def.ys2[k] : NaN;
      const cur = o.g.svg.querySelector(".cursor"), dot = o.g.svg.querySelector(".dot"), dot2 = o.g.svg.querySelector(".dot2");
      cur.setAttribute("x1", x); cur.setAttribute("x2", x); cur.setAttribute("visibility", "visible");
      if (has(v)) { dot.setAttribute("cx", x); dot.setAttribute("cy", o.g.y(v)); dot.setAttribute("visibility", "visible"); }
      else dot.setAttribute("visibility", "hidden");
      if (has(v2)) { dot2.setAttribute("cx", x); dot2.setAttribute("cy", o.g.y(v2)); dot2.setAttribute("visibility", "visible"); }
      else dot2.setAttribute("visibility", "hidden");
      setRead(o, k);
    }
  });
  svg.addEventListener("mouseleave", () => {
    for (const o of charts.list) {
      o.g.svg.querySelector(".cursor").setAttribute("visibility", "hidden");
      o.g.svg.querySelector(".dot").setAttribute("visibility", "hidden");
      o.g.svg.querySelector(".dot2").setAttribute("visibility", "hidden");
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
