const $ = (id) => document.getElementById(id);

const state = {
  samples: [],
  video: null,     // { id, name, description, info, config | null }
  roi: null,       // [x, y, w, h] in processed-frame pixels
};

const clock = (sec) => {
  const s = Math.max(0, Math.round(sec));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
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
    li.querySelector(".s").textContent = `${Math.round(s.info.duration_s)} seconds`;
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
  $("v-desc").textContent = v.description || "Your own video.";
  $("v-info").textContent = `${Math.round(v.info.duration_s)} seconds long`;
  $("scrub").max = v.info.frames - 1;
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
  $("scrub-label").textContent = clock(i / state.video.info.fps);
  clearTimeout(frameTimer);
  frameTimer = setTimeout(() => {
    $("frame").src = `/api/frame?video=${encodeURIComponent(state.video.id)}&i=${i}`;
  }, 60);
}
$("scrub").oninput = (e) => showFrame(e.target.value);
$("frame").onload = drawBox;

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
  li.innerHTML = `<img src="/api/frame?video=${encodeURIComponent(data.id)}&i=0" alt=""><div><div class="t"></div><div class="s">your video</div></div>`;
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
    setBusy(false, "Something went wrong: " + err.message);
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
    setBusy(false, "Done. Results are below.");
    if (state.video && state.video.id === videoId) showResults(job);
    return;
  }
  if (job.status === "error") return setBusy(false, "Something went wrong: " + job.error);
  $("status").textContent =
    job.status === "encoding" ? "Almost done, making the video …"
      : job.status === "queued" ? "Waiting …"
      : `Watching the ash cloud … ${Math.round(job.progress * 100)}%`;
  setTimeout(() => poll(jobId, videoId), 400);
}

// ---------------------------------------------------------------- results --
const num = (v, d = 0) => Number(v).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });
const has = (v) => v !== null && v !== undefined && !Number.isNaN(v);

function directionWords(deg) {
  if (!has(deg)) return null;
  const names = ["to the right", "up and to the right", "straight up", "up and to the left",
    "to the left", "down and to the left", "straight down", "down and to the right"];
  return names[Math.round((((deg % 360) + 360) % 360) / 45) % 8];
}

function steadiness(j) {
  if (!has(j)) return "—";
  return j < 10 ? "very steady" : j < 30 ? "fairly steady" : "changes a lot";
}

function firstSeen(s) {
  if (s.first_plume_clock) return `${s.first_plume_clock} (camera clock)`;
  if (has(s.first_plume_time_s)) return `${clock(s.first_plume_time_s)} into the video`;
  return null;
}

function buildStory(s) {
  const parts = [];
  const seen = firstSeen(s);
  const dir = directionWords(s.mean_direction_deg);
  const cal = !!s.metres_per_pixel;
  if (s.detector === "none") {
    parts.push("The tool measured all movement inside the box (it did not check whether it was ash).");
  } else if (!s.steps_plume_present) {
    return "No ash cloud was found. Try drawing the box right over the crater, or pick a part of the video where the ash is visible.";
  } else if (seen) {
    parts.push(`The ash cloud was first seen at <b>${seen}</b> and was visible ${num(s.plume_present_percent)}% of the time.`);
  }
  if (dir) parts.push(`Overall it moved <b>${dir}</b> in the picture, and its direction was ${steadiness(s.direction_jitter_deg)}.`);
  if (cal && has(s.median_speed_m_s)) {
    parts.push(`It drifted at about <b>${num(s.median_speed_m_s)} m/s</b> (${num(s.median_speed_m_s * 3.6)} km/h).`);
    if (has(s.median_top_rise_m_s)) parts.push(`Its top climbed about <b>${num(s.median_top_rise_m_s)} m every second</b>.`);
    if (has(s.max_plume_top_m_above_vent)) {
      let t = `The highest point it reached in view was about <b>${num(s.max_plume_top_m_above_vent)} m above the crater</b>`;
      t += s.plume_top_left_frame ? `, then the top went out of the picture${s.plume_top_left_frame_clock ? " at " + s.plume_top_left_frame_clock : ""}, so it went even higher.` : ".";
      parts.push(t);
    }
  } else if (s.steps_plume_present || s.detector === "none") {
    parts.push("This video isn't calibrated, so speeds are measured in screen pixels rather than metres.");
  }
  return parts.join(" ");
}

function showResults(job) {
  const s = job.summary;
  const f = job.files;
  const cal = !!s.metres_per_pixel;
  $("results").hidden = false;
  $("story").innerHTML = buildStory(s);

  const vid = $("out-video");
  if (f.video) {
    vid.hidden = false;
    vid.src = f.video + "?t=" + job.id;
    vid.play().catch(() => {});
  } else vid.hidden = true;
  $("dl-csv").href = f.csv + "?download";
  $("dl-summary").href = f.summary + "?download";
  $("dl-config").href = f.config + "?download";

  const dir = directionWords(s.mean_direction_deg);
  const rows = [];
  if (s.detector !== "none") {
    rows.push(["Ash cloud visible", has(s.plume_present_percent) ? `${num(s.plume_present_percent)}% of the time` : "—"]);
    rows.push(["First seen", firstSeen(s) || "—"]);
  }
  rows.push(["Moving", dir ? `${dir} (${num(s.mean_direction_deg)}°)` : "—"]);
  rows.push(["Direction", steadiness(s.direction_jitter_deg)]);
  if (cal) {
    rows.push(["Drift speed", has(s.median_speed_m_s) ? `${num(s.median_speed_m_s, 1)} m/s` : "—"]);
    rows.push(["Top climbs at", has(s.median_top_rise_m_s) ? `${num(s.median_top_rise_m_s, 1)} m/s` : "—"]);
    rows.push(["Highest top seen", has(s.max_plume_top_m_above_vent) ? `${num(s.max_plume_top_m_above_vent)} m above crater` : "—"]);
  } else {
    rows.push(["Speed (on screen)", has(s.median_magnitude_px_per_step) ? `${num(s.median_magnitude_px_per_step, 2)} pixels per step` : "—"]);
  }
  rows.push(["Analysis took", `${num(s.processing_time_s, 1)} seconds`]);

  const dl = $("stats");
  dl.innerHTML = "";
  for (const [k, v] of rows) {
    const d = document.createElement("div");
    d.innerHTML = "<dt></dt><dd></dd>";
    d.children[0].textContent = k;
    d.children[1].textContent = v;
    dl.appendChild(d);
  }

  $("note").textContent = cal
    ? "Heights and speeds in metres are rough estimates based on the camera's distance from the volcano. This tool does not predict eruptions; follow official PHIVOLCS advisories."
    : "This tool does not predict eruptions; follow official PHIVOLCS advisories.";

  const labels = {
    plot_magnitude: "How fast it moved over time",
    plot_direction: "Which way it moved over time",
    plot_direction_rose: "Directions, summed up (longer bar = more often)",
    plot_components: "Sideways and upward movement over time",
    plot_active_area: "How much of the box was moving",
    plot_presence: "When the ash cloud was visible",
    plot_plume_top: "Height of the top of the cloud",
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
