const $ = (id) => document.getElementById(id);

const state = {
  samples: [],
  video: null,     // { id, name, description, info, config | null }
  roi: null,       // [x, y, w, h] in processed-frame pixels
  job: null,
};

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
    li.querySelector(".t").textContent = s.name;
    li.querySelector(".s").textContent = `${s.info.duration_s.toFixed(0)} s · ${s.info.width}×${s.info.height}`;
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
  $("results").hidden = true;
  $("v-name").textContent = v.name;
  $("v-desc").textContent = v.description || "Your video. Draw a box around the vent, then run.";
  const i = v.info;
  $("v-info").innerHTML = `${i.width}×${i.height} px<br>${i.fps} fps · ${i.frames} frames<br>${i.duration_s} s`;
  $("scrub").max = i.frames - 1;
  $("detector").querySelector('[value="colour"]').disabled = !(v.config && v.config.detection.method === "colour");
  applyPreset();
}

function applyPreset() {
  const v = state.video;
  const c = v.config;
  const i = v.info;
  if (c) {
    const r = c.roi;
    state.roi = r[2] && r[3] ? r.slice() : [0, 0, i.width, i.height];
    $("detector").value = c.detection.method;
    $("tracking").checked = c.tracking.enabled;
    $("start").value = c.start_frame;
    $("end").value = c.end_frame ?? "";
    $("step").value = c.frame_step;
    $("spf").value = c.calibration.seconds_per_frame ?? "";
  } else {
    const w = Math.round(i.width / 4), h = Math.round(i.height / 4);
    state.roi = [Math.round((i.width - w) / 2), Math.round(i.height / 2 - h / 2), w, h];
    $("detector").value = "heuristic";
    $("tracking").checked = true;
    $("start").value = 0;
    $("end").value = "";
    $("step").value = i.frames > 1200 ? 4 : i.frames > 600 ? 2 : 1;
    $("spf").value = "";
  }
  const preview = (v.config && v.thumb_frame) || Number($("start").value) || 0;
  $("scrub").value = preview;
  showFrame(preview);
  syncRoi();
  $("status").textContent = "";
}

let frameTimer;
function showFrame(i) {
  $("scrub-label").textContent = `frame ${i}`;
  clearTimeout(frameTimer);
  frameTimer = setTimeout(() => {
    $("frame").src = `/api/frame?video=${encodeURIComponent(state.video.id)}&i=${i}`;
  }, 60);
}
$("scrub").oninput = (e) => showFrame(e.target.value);
$("frame").onload = drawBox;

// ---------------------------------------------------------------- the box --
function scale() {
  const img = $("frame");
  return img.clientWidth / state.video.info.width || 1;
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

(() => {
  const stage = $("stage");
  let start = null;
  const pt = (e) => {
    const r = $("frame").getBoundingClientRect();
    const s = scale();
    const i = state.video.info;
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
  $("upload-status").textContent = `Uploading ${f.name} …`;
  try {
    const res = await fetch(`/api/upload?name=${encodeURIComponent(f.name)}`, { method: "POST", body: f });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error);
    $("upload-status").textContent = "";
    addUploaded(data);
  } catch (err) {
    $("upload-status").textContent = "Upload failed: " + err.message;
  }
  e.target.value = "";
};

function addUploaded(data) {
  const li = document.createElement("li");
  li.dataset.id = data.id;
  const v = { id: data.id, name: data.name, info: data.info, config: null };
  li.innerHTML = `<img src="/api/frame?video=${encodeURIComponent(data.id)}&i=0" alt=""><div><div class="t"></div><div class="s">uploaded</div></div>`;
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
  };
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
    setBusy(false, "Error: " + err.message);
  }
};

function setBusy(busy, msg) {
  $("run").disabled = busy;
  $("progress").hidden = !busy;
  if (!busy) $("progress").firstElementChild.style.width = "0";
  $("status").textContent = msg || "";
}

async function poll(jobId, videoId) {
  const res = await fetch(`/api/jobs/${jobId}`);
  const job = await res.json();
  $("progress").firstElementChild.style.width = Math.round(job.progress * 100) + "%";
  if (job.status === "done") {
    setBusy(false, "Done.");
    if (state.video && state.video.id === videoId) showResults(job);
    return;
  }
  if (job.status === "error") return setBusy(false, "Error: " + job.error);
  $("status").textContent =
    job.status === "encoding" ? "Writing video …" : job.status === "queued" ? "Waiting …" : `Analysing … ${Math.round(job.progress * 100)}%`;
  setTimeout(() => poll(jobId, videoId), 400);
}

// ---------------------------------------------------------------- results --
const fmt = (v, digits = 1, unit = "") => (v === null || v === undefined ? "—" : `${Number(v).toFixed(digits)}${unit}`);

function directionWords(deg) {
  if (deg === null || deg === undefined) return "—";
  const names = ["right", "up-right", "up", "up-left", "left", "down-left", "down", "down-right"];
  return `${Math.round(deg)}° (${names[Math.round((((deg % 360) + 360) % 360) / 45) % 8]})`;
}

function showResults(job) {
  const s = job.summary;
  const f = job.files;
  $("results").hidden = false;
  const vid = $("out-video");
  if (f.video) {
    vid.hidden = false;
    vid.src = f.video + "?t=" + job.id;
    vid.play().catch(() => {});
  } else vid.hidden = true;
  $("dl-csv").href = f.csv + "?download";
  $("dl-summary").href = f.summary + "?download";
  $("dl-config").href = f.config + "?download";

  const realTime = s.time_base && s.time_base.startsWith("real");
  const rows = [
    ["sep", "Detection"],
    ["Plume present", s.detector === "none" ? "not checked" : `${fmt(s.plume_present_percent, 0, "%")} of steps`],
    ["First seen", s.first_plume_clock || (s.first_plume_time_s != null ? fmt(s.first_plume_time_s, 1, " s") : "—")],
    ["sep", "Motion (median)"],
    ["Direction", directionWords(s.mean_direction_deg)],
    ["Direction jitter", fmt(s.direction_jitter_deg, 1, "°")],
    ["Speed", fmt(s.median_magnitude_px_per_step, 2, " px/step")],
    ["Sideways / up", `${fmt(s.median_dx_px_per_step, 2)} / ${fmt(s.median_up_px_per_step, 2)} px`],
  ];
  if (s.metres_per_pixel) {
    rows.push(
      ["sep", "Calibrated"],
      ["Drift speed", fmt(s.median_speed_m_s, 1, " m/s")],
      ["Plume top rise", fmt(s.median_top_rise_m_s, 1, " m/s")],
      ["Highest top above vent", fmt(s.max_plume_top_m_above_vent, 0, " m")],
      ["Top left the frame", s.plume_top_left_frame ? s.plume_top_left_frame_clock || "yes" : "no"],
      ["Scale", fmt(s.metres_per_pixel, 1, " m/px")],
    );
  } else if (s.median_top_rise_px_per_s != null) {
    rows.push(["Plume top rise", fmt(s.median_top_rise_px_per_s, 2, " px/s")]);
  }
  rows.push(
    ["sep", "Run"],
    ["Steps analysed", `${s.steps_total} (frames ${s.frames_analysed[0]}–${s.frames_analysed[1]})`],
    ["Time base", realTime ? `real, ${s.seconds_per_step} s/step` : "video"],
    ["Processing", `${fmt(s.processing_time_s, 1, " s")} (${fmt(s.processing_steps_per_s, 0)} steps/s)`],
  );
  const dl = $("stats");
  dl.innerHTML = "";
  for (const [k, v] of rows) {
    const d = document.createElement("div");
    if (k === "sep") {
      d.className = "sep";
      d.innerHTML = "<dt></dt>";
      d.firstChild.textContent = v;
    } else {
      d.innerHTML = "<dt></dt><dd></dd>";
      d.children[0].textContent = k;
      d.children[1].textContent = v;
    }
    dl.appendChild(d);
  }

  const labels = {
    plot_magnitude: "Speed over time",
    plot_direction: "Direction over time",
    plot_direction_rose: "Direction rose",
    plot_components: "Sideways and vertical motion",
    plot_active_area: "Moving area",
    plot_presence: "Plume presence",
    plot_plume_top: "Plume top height",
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
  $("results").scrollIntoView({ behavior: "smooth", block: "start" });
}

$("lightbox").onclick = () => ($("lightbox").hidden = true);
document.addEventListener("keydown", (e) => e.key === "Escape" && ($("lightbox").hidden = true));

loadSamples();
