/* ============================================================================
 * warehouse-spatial-agent — vanilla front-end (no build step, no frameworks).
 *
 * Talks to the FastAPI backend in wsa/web/server.py:
 *   GET  /api/scenes                         -> {scenes:[id,...]}
 *   GET  /api/walks?scene=ID                 -> {walks:[{id,frames,fps},...]}
 *   GET  /api/video/{scene}/{walk}           -> mp4 (Range-capable; <video src>)
 *   POST /api/resolve {scene,walk,time,x,y}  -> {frame, candidates:[...]}
 *   POST /api/ask  {scene,walk,obj_id,prompt}-> SSE: step / done / error
 *   GET  /api/render/map?scene=&walk=&highlight=ID -> PNG (<img src>)
 *
 * x/y in /api/resolve are NATIVE video pixels; the canvas overlay is sized to
 * the native resolution so hull polygons frame the clicked object exactly.
 * ==========================================================================*/
"use strict";

/* ── tiny DOM helpers ─────────────────────────────────────────────────────*/
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};

/* ===========================================================================
 * 3-D box projector (ports wsa.geometry: quat→R, T_CW, obb_corners, project).
 * Lets the Point & Ask overlay RE-PROJECT a selected object's OBB onto each
 * video frame as it plays, instead of freezing the hull at the click frame.
 * Math matches the Python `gl` convention exactly (verified against it).
 * ==========================================================================*/
// Hamilton wxyz quaternion → 3×3 rotation (row-major).
function quatToR(q) {
  const w = q[0], x = q[1], y = q[2], z = q[3];
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ];
}

// The 12 edges of a box: corner pairs whose sign-combo index differs in one bit
// (corner ordering matches geometry.obb_corners: index = 4·[sx>0] + 2·[sy>0] + [sz>0]).
const BOX_EDGES = (() => {
  const e = [];
  for (let i = 0; i < 8; i++) for (const b of [1, 2, 4]) { const j = i ^ b; if (i < j) e.push([i, j]); }
  return e;
})();

// Project an OBB ({center, half, quat}) into a frame given K (3×3), camera pos (3) and
// camera quat (4, wxyz). Returns 8 {u, v, depth}; depth>0 means in front of the camera.
function projectOBB(obb, K, pos, quat) {
  const R = quatToR(obb.quat), Rc = quatToR(quat);   // object + camera rotations
  const c = obb.center, h = obb.half;
  const fx = K[0][0], fy = K[1][1], cx = K[0][2], cy = K[1][2];
  const out = [];
  for (let s = 0; s < 8; s++) {
    const sx = (s & 4) ? 1 : -1, sy = (s & 2) ? 1 : -1, sz = (s & 1) ? 1 : -1;
    const lx = sx * h[0], ly = sy * h[1], lz = sz * h[2];
    // local → world (corner = center + R·local)
    const wx = c[0] + R[0][0] * lx + R[0][1] * ly + R[0][2] * lz;
    const wy = c[1] + R[1][0] * lx + R[1][1] * ly + R[1][2] * lz;
    const wz = c[2] + R[2][0] * lx + R[2][1] * ly + R[2][2] * lz;
    // world → camera: Pc = Rcᵀ·(p − pos)
    const dx = wx - pos[0], dy = wy - pos[1], dz = wz - pos[2];
    const X = Rc[0][0] * dx + Rc[1][0] * dy + Rc[2][0] * dz;
    let Y = Rc[0][1] * dx + Rc[1][1] * dy + Rc[2][1] * dz;
    let Z = Rc[0][2] * dx + Rc[1][2] * dy + Rc[2][2] * dz;
    Y = -Y; Z = -Z;                                    // gl→cv flip [1,−1,−1]
    const depth = Z;
    out.push(depth > 1e-6
      ? { u: fx * X / Z + cx, v: fy * Y / Z + cy, depth }
      : { u: NaN, v: NaN, depth });
  }
  return out;
}

// Convex hull (Andrew's monotone chain) of 2-D points, for the translucent fill.
function hull2d(pts) {
  if (pts.length < 3) return pts.slice();
  const p = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], hi = [];
  for (const q of p) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
  for (let i = p.length - 1; i >= 0; i--) { const q = p[i]; while (hi.length >= 2 && cross(hi[hi.length - 2], hi[hi.length - 1], q) <= 0) hi.pop(); hi.push(q); }
  lo.pop(); hi.pop();
  return lo.concat(hi);
}

/* ===========================================================================
 * SSE over POST.
 *
 * EventSource can only GET, but /api/ask is POST + a streaming body, so we
 * fetch() and read the response body as a stream. The wire format is plain
 * SSE: records separated by a blank line ("\n\n"), each record a set of
 * "field: value" lines. We buffer the decoded text, split off complete records
 * on "\n\n", and for each record collect the `event:` name and `data:` JSON,
 * then dispatch to the matching callback.
 * ==========================================================================*/
async function sse(url, body, { onStep, onDone, onError, onPlan } = {}) {
  let resp;
  try {
    resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch (err) {
    onError && onError({ message: "Network error: " + err.message });
    return;
  }
  if (!resp.ok || !resp.body) {
    onError && onError({ message: "Server error (HTTP " + resp.status + ")" });
    return;
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";

  // Parse and dispatch one complete SSE record (a block of "field: value" lines).
  const dispatch = (record) => {
    let event = "message";
    const dataLines = [];
    for (const line of record.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
    }
    if (!dataLines.length) return;
    let data;
    try {
      data = JSON.parse(dataLines.join("\n"));
    } catch {
      return; // ignore malformed payloads rather than wedge the stream
    }
    if (event === "step") onStep && onStep(data);
    else if (event === "done") onDone && onDone(data);
    else if (event === "plan") onPlan && onPlan(data);
    else if (event === "error") onError && onError(data);
  };

  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let sep;
    // Records are delimited by a blank line; process every complete one.
    while ((sep = buf.indexOf("\n\n")) !== -1) {
      const record = buf.slice(0, sep);
      buf = buf.slice(sep + 2);
      if (record.trim()) dispatch(record);
    }
  }
  // Flush any trailing record without a closing blank line.
  if (buf.trim()) dispatch(buf);
}

/* ===========================================================================
 * Shared rendering: a reasoning trace (one card per step) + the final answer.
 * Both tabs reuse these; DOM updates are incremental (append per step).
 * ==========================================================================*/
const MAX_OBS = 600;

function clearResults(traceEl, answerEl, planEl) {
  traceEl.innerHTML = "";
  answerEl.hidden = true;
  answerEl.classList.remove("is-error");
  answerEl.innerHTML = "";
  if (planEl) planEl.innerHTML = "";
}

function appendStep(traceEl, step) {
  const card = el("div", "step-card");

  const n = traceEl.querySelectorAll(".step-card").length + 1;
  const head = el("div", "step-head");
  head.appendChild(el("span", "step-num", "Step " + n));
  card.appendChild(head);

  if (step.thought) {
    const t = el("div", "step-thought");
    t.appendChild(el("span", "step-tag", "Thought"));
    t.appendChild(el("span", "step-text", step.thought));
    card.appendChild(t);
  }
  if (step.reasoning) {
    // Extended thinking (e.g. the Claude SDK's thinking blocks), expanded by default (collapsible).
    const d = el("details", "step-thinking");
    d.open = true;
    d.appendChild(el("summary", "step-thinking-summary", "Thinking"));
    d.appendChild(el("pre", "step-thinking-text", step.reasoning));
    card.appendChild(d);
  }
  if (step.code) {
    const pre = el("pre", "step-code");
    pre.appendChild(el("code", null, step.code));
    card.appendChild(pre);
  }
  if (step.obs != null && step.obs !== "") {
    let obs = String(step.obs);
    if (obs.length > MAX_OBS) obs = obs.slice(0, MAX_OBS) + " …";
    const o = el("div", "step-obs");
    o.appendChild(el("span", "step-tag", "Observation"));
    o.appendChild(el("pre", "obs-text", obs));
    card.appendChild(o);
  }
  traceEl.appendChild(card);
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function showAnswer(answerEl, done) {
  answerEl.hidden = false;
  answerEl.classList.remove("is-error");
  answerEl.innerHTML = "";
  const head = el("div", "answer-head");
  head.appendChild(el("span", "answer-label", "Answer"));
  if (done.status) head.appendChild(el("span", "answer-status", done.status));
  answerEl.appendChild(head);
  answerEl.appendChild(el("div", "answer-body", done.answer || "(no answer)"));
  if (done.ids && done.ids.length) {
    const ids = el("div", "answer-ids");
    ids.appendChild(el("span", "answer-tag", "Objects"));
    ids.appendChild(el("span", null, done.ids.join(", ")));
    answerEl.appendChild(ids);
  }
}

function showError(answerEl, msg) {
  answerEl.hidden = false;
  answerEl.classList.add("is-error");
  answerEl.innerHTML = "";
  answerEl.appendChild(el("div", "answer-head", null));
  answerEl.firstChild.appendChild(el("span", "answer-label", "Error"));
  answerEl.appendChild(el("div", "answer-body", msg));
}

/* ===========================================================================
 * PLAN slideshow: one ego|map dual per plan state (root + each move/pick),
 * captioned by that step's note. Prev/Next wrap around; optional auto-play.
 * Image src is set on demand (lazy) so only the visible slide loads.
 * `steps` = [{note, ego: url|null, map: url}, …]; container is cleared/replaced.
 * ==========================================================================*/
function renderSlideshow(container, steps) {
  container.innerHTML = "";
  if (!steps || !steps.length) return;

  const card = el("div", "plan");
  card.appendChild(el("div", "plan-head", "Plan"));

  // ego | map row (ego omitted → map centred; see .plan-views.solo in CSS).
  const views = el("div", "plan-views");
  const egoImg = el("img", "plan-ego");
  egoImg.alt = "Egocentric view";
  const mapImg = el("img", "plan-map");
  mapImg.alt = "Top-down map";
  views.appendChild(egoImg);
  views.appendChild(mapImg);
  card.appendChild(views);

  const cap = el("div", "plan-cap");
  card.appendChild(cap);

  const nav = el("div", "plan-nav");
  const prev = el("button", "btn btn-ghost", "‹ Prev");
  const counter = el("span", "plan-counter");
  const playBtn = el("button", "btn btn-ghost", "Play");
  const next = el("button", "btn btn-ghost", "Next ›");
  prev.type = next.type = playBtn.type = "button";
  nav.appendChild(prev);
  nav.appendChild(counter);
  nav.appendChild(playBtn);
  nav.appendChild(next);
  card.appendChild(nav);

  let i = 0;
  let timer = null;

  const show = () => {
    const s = steps[i];
    mapImg.src = s.map;
    if (s.ego) {
      egoImg.src = s.ego;
      egoImg.hidden = false;
      views.classList.remove("solo");
    } else {
      egoImg.removeAttribute("src");
      egoImg.hidden = true;
      views.classList.add("solo");
    }
    cap.textContent = s.note || "";
    counter.textContent = i + 1 + " / " + steps.length;
  };
  const go = (d) => { i = (i + d + steps.length) % steps.length; show(); };

  prev.addEventListener("click", () => { stop(); go(-1); });
  next.addEventListener("click", () => { stop(); go(1); });

  const stop = () => {
    if (timer) { clearInterval(timer); timer = null; playBtn.textContent = "Play"; }
  };
  const play = () => {
    if (timer) { stop(); return; }
    playBtn.textContent = "Pause";
    timer = setInterval(() => go(1), 1500);
  };
  playBtn.addEventListener("click", play);

  // A single slide needs no navigation.
  if (steps.length < 2) nav.hidden = true;

  show();
  container.appendChild(card);
}

/* ===========================================================================
 * Connection banner: the agent needs the `claude` CLI on PATH (a logged-in
 * Claude Code account). GET /api/health reports it; if it's unavailable, show
 * setup help so the user knows why "Ask the agent" won't work.
 * ==========================================================================*/
async function checkConnection() {
  const banner = $("conn-banner");
  let ok = false;
  try {
    ok = (await (await fetch("/api/health")).json()).claude === true;
  } catch {
    ok = false;
  }
  CLAUDE_OK = ok;             // gates "Rerun live" on recorded examples
  if (ok) {
    banner.hidden = true;
    return;
  }
  banner.innerHTML = "";
  banner.appendChild(el("span", "conn-dot"));
  const msg = el("div", "conn-msg");
  msg.appendChild(el("strong", null, "The agent is not connected. "));
  msg.appendChild(el("span", null,
    "This demo runs on the Claude Code CLI. Install it and sign in with a Claude "
    + "account (run `claude` once to log in), then reload. You can still browse "
    + "walkthroughs and select objects, but asking the agent won't work until then."));
  banner.appendChild(msg);
  banner.hidden = false;
}

/* ===========================================================================
 * Plan placeholder: the slideshow images render server-side AFTER the answer is
 * sent (a few seconds), so the moment the answer appears we drop in a "rendering"
 * card. The real slideshow replaces it when the `plan` event arrives, so the user
 * never mistakes the answer for the whole result.
 * ==========================================================================*/
function renderPlanPlaceholder(container) {
  container.innerHTML = "";
  const card = el("div", "plan plan-pending");
  card.appendChild(el("div", "plan-head", "Plan"));
  const load = el("div", "plan-loading");
  load.appendChild(el("span", "spinner"));
  load.appendChild(el("span", null, "Rendering plan visualization…"));
  card.appendChild(load);
  container.appendChild(card);
}

/* ===========================================================================
 * Scene discovery (shared by both tabs).
 * ==========================================================================*/
async function loadScenes(...selects) {
  let scenes = [];
  try {
    const r = await fetch("/api/scenes");
    scenes = (await r.json()).scenes || [];
  } catch {
    scenes = [];
  }
  for (const sel of selects) {
    sel.innerHTML = "";
    if (!scenes.length) {
      sel.appendChild(new Option("(no scenes found)", ""));
      sel.disabled = true;
      continue;
    }
    for (const s of scenes) sel.appendChild(new Option(s, s));
    sel.disabled = false;
  }
  return scenes;
}

/* ===========================================================================
 * Example presets: one click sets up a full scenario (scene, walk, frame, pointed-at
 * object, query) so the user can just hit "Ask the agent" and watch it reason live.
 * ==========================================================================*/
// Example presets come from GET /api/examples (wsa/web/examples/manifest.json), the single
// source of truth. Each entry also carries `id` and a `recorded` flag: when true, a frozen
// reasoning trace + plan (examples/<id>/) is shown instantly on load, so the demo works with
// no claude CLI, and "Ask the agent" becomes "Rerun live".
let CLAUDE_OK = false;   // set by checkConnection(); gates the "Rerun live" button

/* ===========================================================================
 * MAIN view: video + point-to-select + ask.
 *
 * The video and canvas share the SAME css width (100%); the canvas backing
 * store is sized to the video's NATIVE resolution on loadedmetadata. A click
 * in css space is mapped back to native pixels (scale = native / css), so the
 * point we post and the hull we draw line up exactly with the rendered frame.
 * ==========================================================================*/
function initPoint() {
  const sceneSel = $("point-scene");
  const walkSel = $("point-walk");
  const video = $("video");
  const canvas = $("overlay");
  const ctx = canvas.getContext("2d");
  const statusEl = $("point-status");
  const nextBtn = $("next-candidate");
  const prompt = $("point-prompt");
  const askBtn = $("point-btn");
  const trace = $("point-trace");
  const answer = $("point-answer");
  const plan = $("point-plan");
  const paneResult = $("pane-result");
  const paneTrace = $("pane-trace");
  const tabResult = $("tab-result");
  const tabTrace = $("tab-trace");
  // The right column shows ONE pane at a time: the reasoning trace while a run streams, the result
  // once it is done. The tabs let you switch back to inspect either.
  function showPane(which) {                 // "result" | "trace"
    const isTrace = which === "trace";
    paneTrace.hidden = !isTrace;
    paneResult.hidden = isTrace;
    tabTrace.classList.toggle("is-active", isTrace);
    tabResult.classList.toggle("is-active", !isTrace);
  }
  tabResult.addEventListener("click", () => showPane("result"));
  tabTrace.addEventListener("click", () => showPane("trace"));
  const vplay = $("vplay");      // external player controls (canvas hides native ones)
  const vscrub = $("vscrub");
  const vtime = $("vtime");

  // Selection state for the most recent resolve.
  let candidates = [];
  let idx = 0;
  let marker = null; // {x, y} in native px, for the click dot
  let prepToken = 0; // cancels a stale "preparing video" poll loop when the user switches
  let scrubbing = false; // user is dragging the scrubber (don't fight it on timeupdate)
  let traj = null;   // {K, fps, pos:[F][3], quat:[F][4]} for re-projecting the box per frame

  // ── External player controls (play/pause + scrubber + time) ───────────────
  const fmt = (t) => {
    if (!isFinite(t)) t = 0;
    const m = Math.floor(t / 60), s = Math.floor(t % 60);
    return m + ":" + String(s).padStart(2, "0");
  };
  const syncTime = () => {
    const d = video.duration || 0;
    if (!scrubbing) vscrub.value = d ? Math.round((video.currentTime / d) * 1000) : 0;
    vtime.textContent = fmt(video.currentTime) + " / " + fmt(d);
  };
  vplay.addEventListener("click", () => {
    if (video.paused) video.play(); else video.pause();
  });
  video.addEventListener("play", () => {
    vplay.textContent = "Pause";
    // Resuming playback = clean slate: drop the click dot + object selection (they belong to
    // the paused frame). You're now in general-question mode; pause & click to select again.
    candidates = []; idx = 0; marker = null;
    nextBtn.hidden = true;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    setStatus();
  });
  video.addEventListener("pause", () => { vplay.textContent = "Play"; });
  video.addEventListener("timeupdate", syncTime);
  video.addEventListener("durationchange", syncTime);
  vscrub.addEventListener("input", () => {
    scrubbing = true;
    const d = video.duration || 0;
    if (d) video.currentTime = (Number(vscrub.value) / 1000) * d;
    vtime.textContent = fmt(video.currentTime) + " / " + fmt(d);
    drawOverlay(frameNow());   // track the box live while dragging the scrubber
  });
  vscrub.addEventListener("change", () => { scrubbing = false; });

  const current = () => (candidates.length ? candidates[idx] : null);

  function setStatus() {
    const c = current();
    if (!c) {
      // No object selected is a VALID state: you can ask a general question about the scene,
      // or click the video to select a specific object.
      statusEl.textContent = "No object selected — ask a general question, or click to select one.";
      statusEl.className = "status";
      return;
    }
    const label = c.id + " (" + c.cls + ")";
    if (c.fallback) {
      statusEl.textContent = "Nearest: " + label + " [no exact hit]";
      statusEl.className = "status status-fallback";
    } else {
      statusEl.textContent = "Resolved: " + label;
      statusEl.className = "status status-ok";
    }
  }

  // Current video frame index (clamped to the trajectory length).
  function frameNow() {
    if (!traj || !traj.fps) return 0;
    return Math.max(0, Math.min(traj.pos.length - 1, Math.round(video.currentTime * traj.fps)));
  }

  // Draw the selected object's RE-PROJECTED 3-D box at `frame` (so it tracks the object
  // as the video plays/scrubs) + the click marker. Falls back to nothing if we have no
  // trajectory/OBB yet. An edge is drawn only when both its corners are in front of the
  // camera; if none are, the box is simply hidden for this frame.
  function drawOverlay(frame) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const c = current();
    if (c && c.obb && traj && traj.pos[frame]) {
      const pts = projectOBB(c.obb, traj.K, traj.pos[frame], traj.quat[frame]);
      const front = pts.filter((p) => p.depth > 1e-6);
      if (front.length >= 2) {
        const hull = hull2d(front.map((p) => [p.u, p.v]));
        if (hull.length > 2) {
          ctx.beginPath();
          ctx.moveTo(hull[0][0], hull[0][1]);
          for (let i = 1; i < hull.length; i++) ctx.lineTo(hull[i][0], hull[i][1]);
          ctx.closePath();
          ctx.fillStyle = "rgba(56, 189, 248, 0.15)";
          ctx.fill();
        }
        ctx.lineWidth = Math.max(2, canvas.width / 360);
        ctx.strokeStyle = c.fallback ? "#fbbf24" : "#38bdf8";
        for (const [i, j] of BOX_EDGES) {
          if (pts[i].depth > 1e-6 && pts[j].depth > 1e-6) {
            ctx.beginPath();
            ctx.moveTo(pts[i].u, pts[i].v);
            ctx.lineTo(pts[j].u, pts[j].v);
            ctx.stroke();
          }
        }
      }
    }
    if (marker) {
      const r = Math.max(4, canvas.width / 160);
      ctx.beginPath();
      ctx.arc(marker.x, marker.y, r, 0, Math.PI * 2);
      ctx.fillStyle = "#f43f5e";
      ctx.fill();
      ctx.lineWidth = Math.max(1.5, r / 3);
      ctx.strokeStyle = "#fff";
      ctx.stroke();
    }
  }

  // Redraw the box at the current frame (after click / cycle / seek / scrub / metadata).
  // The selected object's box re-projects as you SCRUB a paused video; it is cleared on
  // play (see the play handler), so there is no per-frame loop during playback.
  const redraw = () => drawOverlay(frameNow());
  video.addEventListener("pause", redraw);
  video.addEventListener("seeked", redraw);

  // The dataset walkthroughs are HEVC (not browser-playable), so the server transcodes
  // each to H.264 once. Poll /api/video_ready until the cached copy exists, THEN point
  // <video> at it. The token cancels a stale poll loop if the user switches scene/walk.
  async function setSource() {
    const scene = sceneSel.value;
    const walk = walkSel.value;
    // Reset any prior selection + player controls.
    candidates = []; idx = 0; marker = null; traj = null;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    nextBtn.hidden = true;
    vplay.disabled = true; vscrub.disabled = true; vscrub.value = 0;
    vplay.textContent = "Play"; vtime.textContent = "0:00 / 0:00";
    video.removeAttribute("src"); video.load();
    if (!scene || !walk) return;
    const token = ++prepToken;
    const qs = "scene=" + encodeURIComponent(scene) + "&walk=" + encodeURIComponent(walk);

    // Camera intrinsics + per-frame poses (shipped once per walk) so the overlay can
    // re-project a selected object's 3-D box as the video plays.
    fetch("/api/trajectory?" + qs).then((r) => r.json()).then((t) => {
      if (token === prepToken) { traj = t; redraw(); }
    }).catch(() => {});

    while (token === prepToken) {
      let r;
      try {
        r = await (await fetch("/api/video_ready?" + qs)).json();
      } catch {
        statusEl.textContent = "Could not reach the server.";
        statusEl.className = "status status-empty";
        return;
      }
      if (token !== prepToken) return; // user switched scene/walk — abandon this loop
      if (r.ready || r.state === "no-ffmpeg") {
        video.src = "/api/video/" + scene + "/" + walk;
        video.load();
        if (r.state === "no-ffmpeg") {
          statusEl.textContent =
            "ffmpeg not found — the HEVC walkthrough may not play in this browser. " +
            "Install ffmpeg so the server can transcode to H.264.";
          statusEl.className = "status status-fallback";
        } else {
          statusEl.textContent = "Video ready — click on it to mark an object.";
          statusEl.className = "status";
        }
        return;
      }
      if (r.state === "error") {
        statusEl.textContent = "Video transcode failed (see server logs).";
        statusEl.className = "status status-empty";
        return;
      }
      statusEl.textContent = "Preparing video (one-time H.264 transcode, ~1–2 min)…";
      statusEl.className = "status";
      await new Promise((res) => setTimeout(res, 2000));
    }
  }

  // Walks for the chosen scene.
  async function loadWalks() {
    const scene = sceneSel.value;
    walkSel.innerHTML = "";
    if (!scene) return;
    let walks = [];
    try {
      const r = await fetch("/api/walks?scene=" + encodeURIComponent(scene));
      walks = (await r.json()).walks || [];
    } catch {
      walks = [];
    }
    if (!walks.length) {
      walkSel.appendChild(new Option("(no walkthroughs)", ""));
      walkSel.disabled = true;
      return;
    }
    walkSel.disabled = false;
    for (const w of walks) {
      walkSel.appendChild(new Option(w.id + " · " + w.frames + " frames", w.id));
    }
    // A scene is loaded: you can ask a GENERAL question right away, no need to wait for the
    // one-time video transcode. Pointing at an object just scopes the question once it's ready.
    prompt.disabled = false;
    askBtn.disabled = false;
    setSource();
  }

  sceneSel.addEventListener("change", loadWalks);
  walkSel.addEventListener("change", setSource);

  // Size the canvas backing store to the NATIVE video resolution so native-px
  // hull coordinates overlay 1:1. Both elements remain css width:100%.
  video.addEventListener("loadedmetadata", () => {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    vplay.disabled = false;
    vscrub.disabled = false;
    // Once the video is loaded you can ask even with NO object selected (a general question
    // about the scene); selecting an object just scopes the question to it.
    prompt.disabled = false;
    askBtn.disabled = false;
    setStatus();
    syncTime();
    redraw();
  });

  // Click → pause, map css px to native px, resolve.
  canvas.addEventListener("click", async (e) => {
    if (!canvas.width || !canvas.height) return;
    video.pause();
    const r = canvas.getBoundingClientRect();
    // css-space click → native pixels (canvas.width/height are native).
    const nx = (e.clientX - r.left) * (canvas.width / r.width);
    const ny = (e.clientY - r.top) * (canvas.height / r.height);
    marker = { x: nx, y: ny };

    statusEl.textContent = "Resolving…";
    statusEl.className = "status";
    redraw();

    let body;
    try {
      const resp = await fetch("/api/resolve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scene: sceneSel.value,
          walk: walkSel.value,
          time: video.currentTime,
          x: nx,
          y: ny,
        }),
      });
      body = await resp.json();
    } catch (err) {
      statusEl.textContent = "Resolve failed: " + err.message;
      statusEl.className = "status status-empty";
      return;
    }

    candidates = body.candidates || [];
    idx = 0;
    setStatus();
    redraw();

    nextBtn.hidden = candidates.length < 2;
    // Focus so you can type straight away, but preventScroll: after a reasoning trace the page is
    // taller than the viewport, and a plain focus() would jump it down on every object click.
    prompt.focus({ preventScroll: true });
  });

  // Cycle through candidates (front-most first).
  nextBtn.addEventListener("click", () => {
    if (candidates.length < 2) return;
    idx = (idx + 1) % candidates.length;
    setStatus();
    redraw();
  });

  // Ask about the selected object — or, with no selection, a GENERAL question (obj_id=null).
  askBtn.addEventListener("click", () => {
    const c = current();
    const text = prompt.value.trim();
    if (!text) {
      prompt.focus();
      return;
    }
    clearResults(trace, answer, plan);
    showPane("trace");                 // watch the reasoning stream; switches to Result when done
    askBtn.disabled = true;
    askBtn.textContent = "Thinking…";

    const finish = () => {
      askBtn.disabled = false;
      askBtn.textContent = "Ask the agent";
    };

    sse("/api/ask", {
      scene: sceneSel.value,
      walk: walkSel.value,
      obj_id: c ? c.id : null,   // null = general question, no pointed-at object
      frame: traj ? frameNow() : null,  // the exact frame the user is viewing → agent's `view`
      prompt: text,
    }, {
      onStep: (s) => appendStep(trace, s),
      onDone: (d) => {
        showAnswer(answer, d);
        if (d.has_plan) renderPlanPlaceholder(plan);   // the real slideshow replaces it on `plan`
        showPane("result");                            // run finished: show the result
        finish();
      },
      onPlan: (p) => {
        if (p.steps && p.steps.length) renderSlideshow(plan, p.steps);
        else plan.innerHTML = "";                      // no plan materialized: clear the placeholder
      },
      onError: (er) => { showError(answer, er.message || "Unknown error"); showPane("result"); finish(); },
    });
  });

  // ── Example presets: one click loads a scenario, then the user hits Ask. ──────────
  function waitSeekable(frame) {
    // Poll until the <video> has metadata AND enough duration to reach `frame`. Polling (rather
    // than a loadedmetadata listener) is robust to a scene/walk source-swap whose load completes
    // between calls, and to a first-time transcode; setSource() resets the element first, so we
    // never resolve against the previous source.
    return new Promise((resolve) => {
      const t0 = Date.now();
      const tick = () => {
        const fps = (traj && traj.fps) || 20;
        if (video.videoWidth > 0 && video.readyState >= 1 && video.duration > frame / fps) resolve(true);
        else if (Date.now() - t0 > 180000) resolve(false);   // 3 min cap (worst-case transcode)
        else setTimeout(tick, 250);
      };
      tick();
    });
  }
  function seekTo(t) {
    return new Promise((resolve) => {
      if (!isFinite(t) || !video.duration) { resolve(); return; }
      const done = () => { video.removeEventListener("seeked", done); resolve(); };
      video.addEventListener("seeked", done);
      video.currentTime = Math.min(t, video.duration - 0.01);
    });
  }
  function obbCenterPx(obb, frame) {
    if (!traj || !traj.pos[frame]) return null;
    const pts = projectOBB(obb, traj.K, traj.pos[frame], traj.quat[frame]).filter((p) => p.depth > 1e-6);
    if (!pts.length) return null;
    return { x: pts.reduce((a, p) => a + p.u, 0) / pts.length,
             y: pts.reduce((a, p) => a + p.v, 0) / pts.length };
  }

  async function runExample(ex) {
    // Switch scene/walk if needed; loadWalks()/setSource() reset + reload the <video>.
    if (sceneSel.value !== ex.scene) { sceneSel.value = ex.scene; await loadWalks(); }
    if (walkSel.value !== ex.walk) { walkSel.value = ex.walk; setSource(); }
    statusEl.textContent = "Loading example…"; statusEl.className = "status";
    if (!(await waitSeekable(ex.frame))) {
      statusEl.textContent = "Could not load the example video.";
      statusEl.className = "status status-empty";
      return;
    }
    video.pause();
    await seekTo(ex.frame / ((traj && traj.fps) || 20));
    // Point at the object if the example names one; a general (view) question points at nothing.
    if (ex.obj_id) {
      try {
        const qs = "scene=" + encodeURIComponent(ex.scene) + "&walk=" + encodeURIComponent(ex.walk)
                 + "&id=" + encodeURIComponent(ex.obj_id);
        const obj = await (await fetch("/api/object?" + qs)).json();
        candidates = [obj]; idx = 0; marker = obbCenterPx(obj.obb, frameNow());
      } catch { candidates = []; idx = 0; marker = null; }
    } else {
      candidates = []; idx = 0; marker = null;
    }
    nextBtn.hidden = true;
    setStatus(); redraw();
    prompt.value = ex.prompt;
    prompt.disabled = false; askBtn.disabled = false;
    // Recorded trace: show it instantly so the demo works with no claude CLI; the button
    // becomes "Rerun live". A non-recorded example clears results and stays live-only.
    if (ex.recorded && await showRecordedTrace(ex.id)) {
      askBtn.textContent = CLAUDE_OK ? "Rerun live" : "Ask the agent";
      askBtn.disabled = !CLAUDE_OK;
      askBtn.title = CLAUDE_OK ? "" : "Live rerun needs the claude CLI on this host";
    } else {
      clearResults(trace, answer, plan);
      showPane("result");
      askBtn.textContent = "Ask the agent"; askBtn.disabled = false; askBtn.title = "";
    }
    // The examples gallery is at the bottom of the page, so a preset click should scroll UP to the
    // loaded scenario (video + inputs + any recorded trace), not down to the button.
    document.querySelector(".layout").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // Render a recorded example's frozen trace (steps + answer + plan) with the same helpers
  // the live stream uses. Returns false if there is no recording, so the caller stays live.
  async function showRecordedTrace(exId) {
    let tr;
    try {
      const r = await fetch("/api/example/" + encodeURIComponent(exId));
      if (!r.ok) return false;
      tr = await r.json();
    } catch { return false; }
    clearResults(trace, answer, plan);
    (tr.steps || []).forEach((s) => appendStep(trace, s));
    if (tr.done) showAnswer(answer, tr.done);
    if (tr.plan && tr.plan.steps && tr.plan.steps.length) renderSlideshow(plan, tr.plan.steps);
    showPane("result");                              // recorded run is complete: show the result
    return true;
  }

  // Render the example cards from the manifest (GET /api/examples).
  const exWrap = $("examples");
  fetch("/api/examples").then((r) => r.json()).then(({ examples }) => {
    (examples || []).forEach((ex) => {
      const card = el("button", "example-card");
      card.type = "button";
      card.appendChild(el("span", "example-label", ex.label));
      if (ex.detail) {
        card.appendChild(el("span", "example-detail", ex.detail));
        card.title = ex.detail;          // detail is clamped to 2 lines; show full on hover
      }
      card.addEventListener("click", async () => {
        exWrap.querySelectorAll(".example-card").forEach((c) => c.classList.remove("is-active"));
        card.classList.add("is-active");
        card.disabled = true;
        try { await runExample(ex); } finally { card.disabled = false; }
      });
      exWrap.appendChild(card);
    });
  }).catch(() => {});

  return { sceneSel, loadWalks };
}

/* ===========================================================================
 * Boot.
 * ==========================================================================*/
window.addEventListener("DOMContentLoaded", async () => {
  checkConnection();
  const point = initPoint();

  const scenes = await loadScenes(point.sceneSel);
  if (scenes.length) {
    point.sceneSel.value = scenes[0];
    await point.loadWalks();
  }
});
