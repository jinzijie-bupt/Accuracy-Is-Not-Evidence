/* Accuracy Is Not Evidence: project page script.
   All numbers come from the camera-ready figure data:
     HERO, q68   figures/assets/fig1/example.json (Figure 1, mask edit); frames figures/assets/fig1/N3U9S_t*.png
     q157, q52   the per-question audit records and case manifest read by figures/src/make_fig_app_cases.py
                 (appendix case figure, swap edit); frames are the images embedded in figures/data/fig8_cases.pdf
   Built by camera_ready/release_extra/site_build/make_js.py; do not edit by hand. */
(function () {
  "use strict";

  var QUESTIONS = [{"id":"q68","source":"Figure 1","query":"person opens a cabinet door twice","edit":"mask","nframes":28,"nevent":9,"gt":[0.0,4.8],"base_pred":[0.0,6.92],"ours_pred":[0.0,6.9],"t0":0.0,"t1":14.3,"frames":[{"src":"static/frames/q68_00.jpg","t":0.0,"event":true,"other":false},{"src":"static/frames/q68_02.jpg","t":1.13,"event":true,"other":false},{"src":"static/frames/q68_04.jpg","t":2.19,"event":true,"other":false},{"src":"static/frames/q68_06.jpg","t":3.33,"event":true,"other":false},{"src":"static/frames/q68_08.jpg","t":4.39,"event":true,"other":false},{"src":"static/frames/q68_10.jpg","t":5.52,"event":false,"other":false},{"src":"static/frames/q68_12.jpg","t":6.58,"event":false,"other":false},{"src":"static/frames/q68_14.jpg","t":7.71,"event":false,"other":true},{"src":"static/frames/q68_16.jpg","t":8.78,"event":false,"other":true},{"src":"static/frames/q68_18.jpg","t":9.91,"event":false,"other":true},{"src":"static/frames/q68_20.jpg","t":10.97,"event":false,"other":false},{"src":"static/frames/q68_22.jpg","t":12.1,"event":false,"other":false},{"src":"static/frames/q68_24.jpg","t":13.17,"event":false,"other":false},{"src":"static/frames/q68_26.jpg","t":14.3,"event":false,"other":true}],"drops":{"base":{"event":0.1383,"other":-0.0116},"ours":{"event":1.5726,"other":0.0047}},"play_fps":2.8,"fw":480,"fh":270,"clip":{"webm":"static/video/clip_q68.webm","mp4":"static/video/clip_q68.mp4","dur":14.9,"w":480,"h":270}},{"id":"q157","source":"the appendix case figure, panel (a)","query":"a person was sitting on a bed","edit":"swap","nframes":36,"nevent":14,"gt":[0.0,6.8],"base_pred":[0.0,6.92],"ours_pred":[0.0,6.9],"t0":0.0,"t1":18.03,"frames":[{"src":"static/frames/q157_00.jpg","t":0.0,"event":true,"other":false},{"src":"static/frames/q157_01.jpg","t":2.04,"event":true,"other":false},{"src":"static/frames/q157_02.jpg","t":4.15,"event":true,"other":false},{"src":"static/frames/q157_03.jpg","t":6.19,"event":true,"other":false},{"src":"static/frames/q157_04.jpg","t":8.23,"event":false,"other":true},{"src":"static/frames/q157_05.jpg","t":9.79,"event":false,"other":false},{"src":"static/frames/q157_06.jpg","t":11.84,"event":false,"other":true},{"src":"static/frames/q157_07.jpg","t":13.88,"event":false,"other":false},{"src":"static/frames/q157_08.jpg","t":15.98,"event":false,"other":true},{"src":"static/frames/q157_09.jpg","t":18.03,"event":false,"other":true}],"drops":{"base":{"event":0.0627,"other":0.1134},"ours":{"event":3.8145,"other":0.0016}},"play_fps":3.6,"fw":124,"fh":93,"clip":{"webm":"static/video/clip_q157.webm","mp4":"static/video/clip_q157.mp4","dur":18.2,"w":270,"h":480}},{"id":"q52","source":"the appendix case figure, panel (b)","query":"the person throws shoes under the window","edit":"swap","nframes":72,"nevent":8,"gt":[1.0,5.0],"base_pred":[0.0,4.69],"ours_pred":[0.0,4.6],"t0":0.0,"t1":36.0,"frames":[{"src":"static/frames/q52_00.jpg","t":0.0,"event":false,"other":false},{"src":"static/frames/q52_01.jpg","t":4.07,"event":true,"other":false},{"src":"static/frames/q52_02.jpg","t":8.11,"event":false,"other":false},{"src":"static/frames/q52_03.jpg","t":12.18,"event":false,"other":false},{"src":"static/frames/q52_04.jpg","t":16.22,"event":false,"other":true},{"src":"static/frames/q52_05.jpg","t":19.79,"event":false,"other":false},{"src":"static/frames/q52_06.jpg","t":23.82,"event":false,"other":false},{"src":"static/frames/q52_07.jpg","t":27.89,"event":false,"other":false},{"src":"static/frames/q52_08.jpg","t":31.93,"event":false,"other":false},{"src":"static/frames/q52_09.jpg","t":36.0,"event":false,"other":false}],"drops":{"base":{"event":0.3132,"other":-0.0507},"ours":{"event":1.4397,"other":0.0705}},"play_fps":4.0,"fw":124,"fh":93,"clip":{"webm":"static/video/clip_q52.webm","mp4":"static/video/clip_q52.mp4","dur":36.13,"w":480,"h":270}}];
  var HERO = {"gt":[0.0,4.8],"play_fps":2.8,"clip":{"webm":"static/video/clip_q68.webm","mp4":"static/video/clip_q68.mp4","dur":14.9},"frames":[{"src":"static/frames/q68_00.jpg","t":0.0,"event":true,"other":false},{"src":"static/frames/q68_01.jpg","t":0.53,"event":true,"other":false},{"src":"static/frames/q68_02.jpg","t":1.13,"event":true,"other":false},{"src":"static/frames/q68_03.jpg","t":1.66,"event":true,"other":false},{"src":"static/frames/q68_04.jpg","t":2.19,"event":true,"other":false},{"src":"static/frames/q68_05.jpg","t":2.73,"event":true,"other":false},{"src":"static/frames/q68_06.jpg","t":3.33,"event":true,"other":false},{"src":"static/frames/q68_07.jpg","t":3.86,"event":true,"other":false},{"src":"static/frames/q68_08.jpg","t":4.39,"event":true,"other":false},{"src":"static/frames/q68_09.jpg","t":4.92,"event":false,"other":true},{"src":"static/frames/q68_10.jpg","t":5.52,"event":false,"other":false},{"src":"static/frames/q68_11.jpg","t":6.05,"event":false,"other":false},{"src":"static/frames/q68_12.jpg","t":6.58,"event":false,"other":false},{"src":"static/frames/q68_13.jpg","t":7.12,"event":false,"other":false},{"src":"static/frames/q68_14.jpg","t":7.71,"event":false,"other":true},{"src":"static/frames/q68_15.jpg","t":8.25,"event":false,"other":false},{"src":"static/frames/q68_16.jpg","t":8.78,"event":false,"other":true},{"src":"static/frames/q68_17.jpg","t":9.31,"event":false,"other":true},{"src":"static/frames/q68_18.jpg","t":9.91,"event":false,"other":true},{"src":"static/frames/q68_19.jpg","t":10.44,"event":false,"other":true},{"src":"static/frames/q68_20.jpg","t":10.97,"event":false,"other":false},{"src":"static/frames/q68_21.jpg","t":11.51,"event":false,"other":false},{"src":"static/frames/q68_22.jpg","t":12.1,"event":false,"other":false},{"src":"static/frames/q68_23.jpg","t":12.64,"event":false,"other":false},{"src":"static/frames/q68_24.jpg","t":13.17,"event":false,"other":false},{"src":"static/frames/q68_25.jpg","t":13.7,"event":false,"other":true},{"src":"static/frames/q68_26.jpg","t":14.3,"event":false,"other":true},{"src":"static/frames/q68_27.jpg","t":14.83,"event":false,"other":true}],"drops":{"base":{"event":0.1383,"other":-0.0116},"ours":{"event":1.5726,"other":0.0047}}};

  var root = document.documentElement;
  var REDUCED = /\brm\b/.test(root.className);
  // Videos play unless the reader asks for ?motion=off; the OS reduced-motion setting only stills decorative motion
  // (reveals, counters). Every video has a pause control.
  var STILL = /[?&]motion=off\b/.test(location.search);

  function fmt(v) {
    var s = Math.abs(v).toFixed(2);
    return (v < 0 && s !== "0.00" ? "−" : "") + s;
  }
  function sec(v) { return v.toFixed(1); }
  // A frame that fails to load (a dropped connection) is requested again, up to three times with a growing delay;
  // until then it shows as an empty tile, not as broken-image alt text.
  function setSrc(img, src) {
    var tries = 0;
    img.classList.add("ld");
    img.addEventListener("load", function () { img.classList.remove("ld", "err"); });
    img.addEventListener("error", function () {
      img.classList.add("err");
      if (tries >= 3) return;
      tries += 1;
      setTimeout(function () { img.src = src + (src.indexOf("?") < 0 ? "?" : "&") + "r=" + tries; }, 400 * tries);
    });
    img.src = src;
  }
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }
  function onView(node, cb, opts) {
    if (!("IntersectionObserver" in window)) { cb(true); return null; }
    var io = new IntersectionObserver(function (es) { es.forEach(function (e) { cb(e.isIntersecting, e); }); }, opts || {});
    io.observe(node);
    return io;
  }
  // playback speed of a clip of n frames: clamp(n / 10 s, 2, 4) fps; crossfade min(0.3 s, 0.5 / fps).
  // Same rule as site_build/playback.py; the build writes play_fps into the data, this is the fallback.
  function playFps(n) { return Math.max(2, Math.min(4, n / 10)); }
  function xfadeOf(fps) { return Math.min(0.3, 0.5 / fps); }
  // tween a number shown as text; decimals kept, sign shown with a true minus
  function tweenText(node, from, to, ms, dec, signed, delay, inout) {
    if (REDUCED) { node.textContent = signed ? fmt(to) : to.toFixed(dec); return; }
    var t0 = null;
    function step(ts) {
      if (t0 === null) t0 = ts + (delay || 0);
      var p = Math.max(0, Math.min(1, (ts - t0) / ms));
      var e = inout ? (p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2) : 1 - Math.pow(1 - p, 3);
      var v = from + (to - from) * e;
      node.textContent = signed ? fmt(p === 1 ? to : v) : v.toFixed(dec);
      if (p < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  }

  /* ------------------------------------------------------------ progress bar, sticky nav, scrollspy */
  var bar = document.querySelector(".progress span");
  var ticking = false;
  var pending = REDUCED ? [] : Array.prototype.slice.call(document.querySelectorAll(".reveal"));
  function onScroll() {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(function () {
      var h = document.documentElement.scrollHeight - window.innerHeight;
      if (bar) bar.style.transform = "scaleX(" + (h > 0 ? Math.min(1, window.scrollY / h) : 0) + ")";
      if (pending.length) {
        pending = pending.filter(function (n) {
          if (n.classList.contains("in")) return false;
          if (n.getBoundingClientRect().bottom < 0) { n.classList.add("in"); return false; }
          return true;
        });
      }
      ticking = false;
    });
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  var nav = document.getElementById("topnav");
  var hero = document.getElementById("top");
  if (nav && hero) {
    onView(hero, function (vis, e) {
      var past = !vis && e && e.boundingClientRect.top < 0;
      nav.classList.toggle("show", !!past);
    }, { threshold: 0 });
    var links = {};
    nav.querySelectorAll("a[href^='#']").forEach(function (a) { links[a.getAttribute("href").slice(1)] = a; });
    ["abstract", "findings", "example", "models", "bibtex-sec"].forEach(function (id) {
      var s = document.getElementById(id);
      if (!s) return;
      onView(s, function (vis) {
        if (!vis) return;
        Object.keys(links).forEach(function (k) { links[k].classList.toggle("on", k === id); });
      }, { rootMargin: "-45% 0px -50% 0px" });
    });
  }

  /* ------------------------------------------------------------ reveals and count-up */
  document.querySelectorAll(".reveal").forEach(function (n) {
    if (REDUCED) { n.classList.add("in"); return; }
    var io = onView(n, function (vis, e) {
      // reveal when it enters, or at once if the reader jumped past it
      if (vis || (e && e.boundingClientRect.top < 0)) { n.classList.add("in"); if (io) io.disconnect(); }
    }, { rootMargin: "0px 0px -8% 0px", threshold: 0.08 });
  });
  document.querySelectorAll(".count").forEach(function (n) {
    if (REDUCED) return;
    var to = parseFloat(n.getAttribute("data-to"));
    var dec = parseInt(n.getAttribute("data-dec"), 10) || 0;
    n.style.display = "inline-block";
    n.style.minWidth = n.textContent.length + "ch";
    n.textContent = (0).toFixed(dec);
    var io = onView(n, function (vis) {
      if (vis) { tweenText(n, 0, to, 1200, dec, false); if (io) io.disconnect(); }
    }, { threshold: 0.6 });
  });

  /* ------------------------------------------------------------ hero: the real clip, the audit's phases under it */
  // The clip plays unedited at native speed. Which frames each edit touches is shown only on the filmstrip,
  // where a whole group dims together over 0.6 s and stays dimmed for its phase (no flashing).
  (function heroAnim() {
    var stage = document.getElementById("hero");
    var video = document.getElementById("hero-video");
    var cellsBox = document.getElementById("hero-cells");
    var mark = document.getElementById("hero-mark");
    var phaseEl = document.getElementById("hero-phase");
    var timeEl = document.getElementById("hero-time");
    var pauseBtn = document.getElementById("hero-pause");
    var chip = document.getElementById("hero-chip");
    if (!stage || !video || !cellsBox) return;
    var heroEl = stage.closest(".hero") || stage;
    var F = HERO.frames, N = F.length, D = HERO.drops, VMAX = 1.75;

    // cells: real thumbnails of the 28 audited frames
    F.forEach(function (f) {
      var c = el("span", "hs-cell" + (f.event ? " ev" : "") + (f.other ? " pl" : ""));
      var im = el("img");
      setSrc(im, f.src); im.alt = ""; im.width = 480; im.height = 270; im.decoding = "async";
      c.appendChild(im); c.appendChild(el("span", "veil")); c.appendChild(el("span", "ring"));
      cellsBox.appendChild(c);
    });
    // annotated interval on the cells' time axis (cell centres sit at the frame times)
    var gt = stage.querySelector(".hs-track .gt");
    if (gt) {
      var t0 = F[0].t, t1 = F[N - 1].t, half = 50 / N;
      var x = function (t) { return half + (t - t0) / (t1 - t0) * (100 - 2 * half); };
      gt.style.left = "0%";
      gt.style.width = x(HERO.gt[1]) + "%";
    }
    var bars = {};
    stage.querySelectorAll(".hs-bar").forEach(function (b) {
      bars[b.getAttribute("data-m") + "-" + b.getAttribute("data-k")] = b;
    });
    function setBar(key, on, animate) {
      var b = bars[key], m = key.split("-")[0], k = key.split("-")[1];
      var v = D[m][k];
      b.querySelector(".fill").style.setProperty("--s", on ? Math.max(0, v) / VMAX : 0);
      b.classList.toggle("off", !on);
      var vEl = b.querySelector(".v");
      if (on && animate) tweenText(vEl, 0, v, 1200, 2, true, 600, true); else vEl.textContent = fmt(v);
    }
    // phase clock (seconds): 8 + 9 + 8 + 7 = 32, set by reading time; independent of the clip's length
    var PH = [
      { t: 0, cls: "", chip: "", html: "<b>Both models return 0.0–6.9 s.</b> We score the annotated answer, 0.0–4.8 s." },
      { t: 8, cls: "p-event", chip: "event frames masked", html: "<b>Mask the event's frames:</b> ours drops 1.57, the base 0.14." },
      { t: 17, cls: "p-other", chip: "as many frames elsewhere masked", html: "<b>Mask as many frames elsewhere:</b> neither drops." },
      { t: 25, cls: "", chip: "", html: "<b>Same correct interval, different evidence.</b> Accuracy cannot tell them apart." }
    ];
    var LOOP = 32;

    if (STILL) {
      Object.keys(bars).forEach(function (k) { setBar(k, true, false); });
      phaseEl.innerHTML = "<b>Same correct interval, different evidence.</b> Masking the event's frames costs our model 1.57 nats per token and the base 0.14; masking as many frames elsewhere costs neither.";
      if (pauseBtn) pauseBtn.hidden = true;
      if (chip) chip.hidden = true;
      video.removeAttribute("autoplay");
      video.setAttribute("controls", "");
      return;
    }

    var gap = 2, lastK = -1, lastT = "";
    function nearest(t) {
      var b = 0;
      for (var i = 1; i < N; i++) if (Math.abs(F[i].t - t) < Math.abs(F[b].t - t)) b = i;
      return b;
    }
    function track() {   // playhead on the filmstrip follows the clip
      var ct = video.currentTime || 0, s = sec(ct) + " s", k = nearest(ct);
      if (s !== lastT) { timeEl.textContent = s; lastT = s; }
      if (k !== lastK) { lastK = k; mark.style.transform = "translateX(calc(" + (k * 100) + "% + " + (k * gap) + "px))"; }
    }
    var start = null, paused = false, visible = true, pausedAt = 0, phase = -1, raf = 0;
    function setPhase(i) {
      phase = i;
      heroEl.classList.remove("p-event", "p-other");
      if (PH[i].cls) heroEl.classList.add(PH[i].cls);
      phaseEl.classList.add("fade");
      if (chip) chip.classList.add("fade");
      setTimeout(function () {
        phaseEl.innerHTML = PH[i].html; phaseEl.classList.remove("fade");
        if (chip) {
          chip.textContent = PH[i].chip;
          chip.className = "hs-chip" + (PH[i].cls === "p-event" ? " ev" : PH[i].cls === "p-other" ? " pl" : "") + (PH[i].chip ? "" : " fade");
        }
      }, 200);
      if (i === 0) Object.keys(bars).forEach(function (k) { setBar(k, false, false); });
      if (i === 1) { setBar("base-event", true, true); setBar("ours-event", true, true); }
      if (i === 2) { setBar("base-other", true, true); setBar("ours-other", true, true); }
    }
    function loop(ts) {
      raf = 0;
      if (paused || !visible) return;
      if (start === null) start = ts - pausedAt * 1000;
      var run = (ts - start) / 1000, t = run % LOOP, i = 0;
      for (var j = 0; j < PH.length; j++) if (t >= PH[j].t) i = j;
      if (i !== phase) setPhase(i);
      track();
      pausedAt = run;
      raf = requestAnimationFrame(loop);
    }
    function sync() {
      if (paused || !visible) { video.pause(); return; }
      var p = video.play();
      if (p && p.catch) p.catch(function () { video.setAttribute("controls", ""); });
      if (!raf) { start = null; raf = requestAnimationFrame(loop); }
    }
    gap = parseFloat(getComputedStyle(cellsBox).columnGap) || 2;
    window.addEventListener("resize", function () { gap = parseFloat(getComputedStyle(cellsBox).columnGap) || 2; lastK = -1; });
    video.addEventListener("seeked", track);
    onView(stage, function (vis) { visible = vis; sync(); }, { threshold: 0.05 });
    document.addEventListener("visibilitychange", function () { visible = !document.hidden; sync(); });
    if (pauseBtn) {
      pauseBtn.addEventListener("click", function () {
        paused = !paused;
        pauseBtn.setAttribute("aria-pressed", paused ? "true" : "false");
        pauseBtn.querySelector("span").textContent = paused ? "Play" : "Pause";
        sync();
      });
    }
    sync();
  })();

  /* ------------------------------------------------------------ narrated overview video */
  // Muted autoplay while in view; "Sound on" unmutes; captions are burned into the video; the section hides if the video fails.
  (function intro() {
    var box = document.getElementById("intro");
    var v = document.getElementById("intro-video");
    if (!box || !v) return;
    var btn = document.getElementById("intro-sound");
    var srcs = v.querySelectorAll("source");
    function fail() { box.hidden = true; try { v.pause(); } catch (e) {} }
    if (srcs.length) srcs[srcs.length - 1].addEventListener("error", fail);
    v.addEventListener("error", fail);
    v.addEventListener("loadedmetadata", function () {
      if (v.videoWidth && v.videoHeight) v.parentNode.style.aspectRatio = v.videoWidth + " / " + v.videoHeight;
    });
    function label() {
      if (!btn) return;
      btn.setAttribute("aria-pressed", v.muted ? "false" : "true");
      btn.querySelector("span").textContent = v.muted ? "Sound on" : "Sound off";
    }
    var userPaused = false, ours = false;
    v.addEventListener("play", function () { userPaused = false; });
    v.addEventListener("pause", function () { if (ours) ours = false; else userPaused = true; });
    if (btn) {
      btn.addEventListener("click", function () {
        v.muted = !v.muted;
        if (!v.muted && v.paused) { var p = v.play(); if (p && p.catch) p.catch(function () {}); }
        label();
      });
      v.addEventListener("volumechange", label);
    }
    label();
    if (STILL) return;   // ?motion=off: no autoplay; the native controls start it
    // muted autoplay from the moment the page opens; it keeps playing off screen and stops only on the reader's pause
    function go() { if (!userPaused && v.paused) { var p = v.play(); if (p && p.catch) p.catch(function () {}); } }
    v.setAttribute("preload", "auto");
    go();
    v.addEventListener("canplay", go);
    onView(v, function (vis) { if (vis) go(); }, { threshold: 0.35 });
  })();

  /* ------------------------------------------------------------ generated audit video (until the narrated one lands) */
  (function video() {
    var v = document.getElementById("audit-video");
    if (!v) return;
    if (STILL) { v.removeAttribute("autoplay"); v.pause(); return; }
    v.removeAttribute("controls");
    var userPaused = false;
    v.addEventListener("click", function () {
      if (v.paused) { userPaused = false; v.play(); } else { userPaused = true; v.pause(); }
    });
    v.setAttribute("tabindex", "0");
    v.addEventListener("keydown", function (e) {
      if (e.key === " " || e.key === "Enter") { e.preventDefault(); v.click(); }
    });
    v.title = "Click to pause or play";
    onView(v, function (vis) {
      if (vis && !userPaused) {
        v.preload = "auto";
        var p = v.play();
        if (p && p.catch) p.catch(function () { v.setAttribute("controls", ""); });
      } else if (!vis) v.pause();
    }, { threshold: 0.35 });
  })();

  /* ------------------------------------------------------------ interactive example */
  var SCALE_MAX = 4; // nats per token, shared by all questions
  var stageEl = document.getElementById("demo-stage");
  var live = document.getElementById("demo-live");
  var autoBtn = document.getElementById("demo-auto");
  var state = { q: QUESTIONS[0].id, where: "event" };
  var cur = null; // DOM handles of the rendered question

  function narrow() { return window.matchMedia("(max-width: 640px)").matches; }

  function build(q) {
    if (cur && cur.video) cur.video.pause();
    var n = q.frames.length;
    var cols = narrow() ? Math.ceil(n / 2) : (n > 10 ? Math.ceil(n / 2) : n);
    var oneRow = cols === n;
    var span = q.t1 - q.t0;
    var pos = function (t) { return Math.max(0, Math.min(100, (t - q.t0) / span * 100)); };

    stageEl.className = "stage " + q.edit + (oneRow ? "" : " wrap2");
    stageEl.style.setProperty("--inset", oneRow ? (50 / n).toFixed(3) + "%" : "0%");
    stageEl.textContent = "";
    var body = el("div", "stage-body");

    var g = el("div", "tl");
    // the real clip, unedited; the strip below marks which frames each edit touches
    var video = null;
    if (q.clip) {
      var box = el("div", "clip" + (q.clip.h > q.clip.w ? " tall" : ""));
      video = el("video");
      video.muted = true; video.loop = true; video.playsInline = true; video.controls = true;
      video.setAttribute("muted", ""); video.setAttribute("playsinline", "");
      video.preload = "metadata"; video.width = q.clip.w; video.height = q.clip.h;
      video.setAttribute("aria-label", "The test video of this question, unedited, " + sec(q.clip.dur) + " s");
      [["webm", "video/webm"], ["mp4", "video/mp4"]].forEach(function (s) {
        var so = el("source"); so.src = q.clip[s[0]]; so.type = s[1]; video.appendChild(so);
      });
      box.appendChild(video);
      g.appendChild(box);
      g.appendChild(el("p", "clip-cap", "The video plays unedited. The strip shows which frames each edit changes, and the line on the intervals follows the video."));
    }
    var strip = el("div", "strip");
    strip.style.setProperty("--cols", cols);
    var frameEls = [], nows = [];
    q.frames.forEach(function (f) {
      var fr = el("div", "frame" + (f.event ? " event" : "") + (f.other ? " other" : ""));
      var img = el("img");
      setSrc(img, f.src);
      img.width = q.fw; img.height = q.fh;
      img.alt = "Frame at " + sec(f.t) + " s" + (f.event ? ", inside the annotated interval" : "");
      fr.appendChild(img);
      fr.appendChild(el("span", "veil"));
      fr.appendChild(el("span", "ring"));
      fr.title = sec(f.t) + " s";
      strip.appendChild(fr);
      frameEls.push(fr);
    });
    g.appendChild(strip);
    [["annotated", "gt", q.gt], ["base", "base", q.base_pred], ["ours", "ours", q.ours_pred]].forEach(function (r) {
      var row = el("div", "ivrow");
      var lab = el("div", "ivlab");
      lab.appendChild(el("span", "rowname " + r[1], r[0]));
      lab.appendChild(el("span", "val " + r[1], sec(r[2][0]) + "–" + sec(r[2][1]) + " s"));
      row.appendChild(lab);
      var tr = el("div", "track");
      tr.setAttribute("aria-hidden", "true");
      var sp = el("div", "span");
      var iv = el("div", "iv " + r[1]);
      iv.style.left = pos(r[2][0]) + "%";
      iv.style.width = (pos(r[2][1]) - pos(r[2][0])) + "%";
      sp.appendChild(iv);
      var now = el("i", "now");
      sp.appendChild(now); nows.push(now);
      tr.appendChild(sp);
      row.appendChild(tr);
      g.appendChild(row);
    });
    var ax = el("div", "axis");
    ax.setAttribute("aria-hidden", "true");
    var axs = el("div", "span");
    axs.appendChild(el("b", "l", sec(q.t0) + " s"));
    axs.appendChild(el("b", "r", sec(q.t1) + " s"));
    ax.appendChild(axs);
    g.appendChild(ax);
    body.appendChild(g);

    var d = el("div", "drops");
    var h = el("h4");
    h.appendChild(document.createTextNode("Drop in the log-likelihood of the annotated answer, " +
      (q.edit === "mask" ? "masking" : "swapping") + " "));
    var which = el("span", "which");
    h.appendChild(which);
    d.appendChild(h);
    var g2 = el("div", "grid");
    var fills = {}, vals = {};
    ["base", "ours"].forEach(function (m) {
      g2.appendChild(el("div", "rowname " + m, m));
      var b = el("div", "bar");
      b.setAttribute("aria-hidden", "true");
      [1, 2, 3].forEach(function (k) {
        var t = el("span", "tick");
        t.style.left = (k / SCALE_MAX * 100) + "%";
        b.appendChild(t);
      });
      var fill = el("span", "fill " + m);
      b.appendChild(fill);
      g2.appendChild(b);
      var v = el("div", "val big " + m, "0.00");
      g2.appendChild(v);
      fills[m] = fill; vals[m] = v;
    });
    g2.appendChild(el("div"));
    var sc = el("div", "scale");
    sc.setAttribute("aria-hidden", "true");
    [0, 1, 2, 3, 4].forEach(function (k) { sc.appendChild(el("span", null, String(k))); });
    g2.appendChild(sc);
    g2.appendChild(el("div", "val", "nats / token"));
    d.appendChild(g2);
    var note = el("p", "note");
    d.appendChild(note);
    var src = el("p", "note");
    src.textContent = "Qwen2.5-VL-7B base and our model (α = 0.5). Test question from " + q.source + ".";
    d.appendChild(src);
    body.appendChild(d);
    stageEl.appendChild(body);
    var res = { q: q, n: n, body: body, which: which, fills: fills, vals: vals, note: note, shown: { base: 0, ours: 0 },
                video: video, frameEls: frameEls, nows: nows, pos: pos, lastK: -1 };
    attachPlayhead(res);
    return res;
  }

  // playhead: a line on the interval tracks and the strip frame nearest in time. It follows the clip; a question
  // without a clip steps through its strip at its own rate (playFps).
  var headRaf = 0, headT0 = 0;
  function nearestFrame(fs, t) {
    var b = 0;
    for (var i = 1; i < fs.length; i++) if (Math.abs(fs[i].t - t) < Math.abs(fs[b].t - t)) b = i;
    return b;
  }
  function drawHead(c, t) {
    var x = c.pos(t) + "%";
    c.nows.forEach(function (nw) { nw.style.left = x; });
    var k = nearestFrame(c.q.frames, t);
    if (k !== c.lastK) {
      if (c.lastK >= 0) c.frameEls[c.lastK].classList.remove("now");
      c.frameEls[k].classList.add("now");
      c.lastK = k;
    }
  }
  function headLoop(ts) {
    headRaf = 0;
    var c = cur;
    if (!c || !demoVisible) return;
    if (c.video) {
      drawHead(c, c.video.currentTime || 0);
      if (c.video.paused) return;
    } else {
      var fps = c.q.play_fps || playFps(c.q.nframes), n = c.q.frames.length;
      var step = Math.floor((ts - headT0) / 1000 * fps * n / c.q.nframes) % n;   // strip frames at the clip's rate
      drawHead(c, c.q.frames[step].t);
    }
    headRaf = requestAnimationFrame(headLoop);
  }
  function headStart() { if (!headRaf && !STILL) { headT0 = performance.now(); headRaf = requestAnimationFrame(headLoop); } }
  function attachPlayhead(c) {
    if (c.video) {
      c.video.addEventListener("play", headStart);
      c.video.addEventListener("seeked", function () { drawHead(c, c.video.currentTime || 0); });
      c.video.addEventListener("timeupdate", function () { if (STILL) drawHead(c, c.video.currentTime || 0); });
    }
    drawHead(c, c.video ? 0 : c.q.frames[0].t);
  }
  function clipPlay() {
    if (!cur || STILL) return;
    if (cur.video) {
      if (demoVisible) { var p = cur.video.play(); if (p && p.catch) p.catch(function () {}); } else cur.video.pause();
    } else if (demoVisible) headStart();
  }

  function update() {
    var q = cur.q, where = state.where, n = cur.n;
    stageEl.classList.toggle("w-event", where === "event");
    stageEl.classList.toggle("w-other", where === "other");
    cur.which.textContent = where === "event" ? "the event's frames" : "as many frames elsewhere";
    ["base", "ours"].forEach(function (m) {
      var v = q.drops[m][where];
      cur.fills[m].style.transform = "scaleX(" + (Math.max(0, v) / SCALE_MAX) + ")";
      tweenText(cur.vals[m], cur.shown[m], v, 1200, 2, true, 0, true);
      cur.shown[m] = v;
    });
    var editTxt = q.edit === "mask"
      ? "Masking sets the frames to black; here they are only darkened so that they stay visible."
      : "Swapping replaces the frames with frames of another video; the hatching marks them, and the replacement frames are not shown.";
    var note = cur.note;
    note.textContent = "";
    if (where === "event") {
      note.appendChild(document.createTextNode("The model sees " + q.nframes + " frames at 2 fps; "));
      note.appendChild(el("span", "ev", q.nevent + " lie inside the annotated interval"));
      note.appendChild(document.createTextNode(" (outlined). The strip shows " + n + " of the " + q.nframes + " frames. " + editTxt));
    } else {
      note.appendChild(document.createTextNode("The placebo edits " + q.nevent + " frames drawn at random outside the annotated interval, in three draws, and the drop is the mean over the draws. "));
      note.appendChild(el("span", "el", "Dashed"));
      note.appendChild(document.createTextNode(": frames of our model's first draw that appear in the strip. " + editTxt));
    }
    if (live) {
      live.textContent = (where === "event" ? "Editing the event's frames" : "Editing as many frames elsewhere") +
        ": drop of " + fmt(q.drops.base[where]) + " nats per token for the base and " +
        fmt(q.drops.ours[where]) + " for our model.";
    }
  }

  function show(qid, where, fromTour) {
    var qChanged = !cur || cur.q.id !== qid;
    state.q = qid; state.where = where;
    var rq = document.querySelector('input[name="demo-q"][value="' + qid + '"]');
    var rw = document.querySelector('input[name="demo-where"][value="' + where + '"]');
    if (rq) rq.checked = true;
    if (rw) rw.checked = true;
    if (!qChanged) { update(); return; }
    var q = QUESTIONS.filter(function (x) { return x.id === qid; })[0];
    if (cur && !STILL) {
      cur.body.classList.add("fade");
      setTimeout(function () { cur = build(q); update(); clipPlay(); }, 200);
    } else {
      cur = build(q); update(); clipPlay();
    }
  }

  if (stageEl) {
    // tour: step through the six question and edit pairs until the reader takes over
    var TOUR = [];
    QUESTIONS.forEach(function (q) { TOUR.push([q.id, "event"], [q.id, "other"]); });
    var tourOn = !STILL, tourIdx = 0, tourTimer = 0, demoVisible = false;
    function tourStep() {
      tourTimer = 0;
      if (!tourOn || !demoVisible) return;
      tourIdx = (tourIdx + 1) % TOUR.length;
      show(TOUR[tourIdx][0], TOUR[tourIdx][1], true);
      tourTimer = setTimeout(tourStep, 6000);
    }
    function stopTour() {
      tourOn = false;
      if (tourTimer) { clearTimeout(tourTimer); tourTimer = 0; }
      if (autoBtn) { autoBtn.setAttribute("aria-pressed", "false"); autoBtn.querySelector("span").textContent = "Play the tour"; }
    }
    function startTour() {
      tourOn = true;
      if (autoBtn) { autoBtn.setAttribute("aria-pressed", "true"); autoBtn.querySelector("span").textContent = "Stop the tour"; }
      if (!tourTimer && demoVisible) tourTimer = setTimeout(tourStep, 1600);
    }
    if (autoBtn) {
      autoBtn.addEventListener("click", function () { if (tourOn) stopTour(); else startTour(); });
      if (STILL) autoBtn.hidden = true;
    }
    document.querySelectorAll('input[name="demo-q"]').forEach(function (r) {
      r.addEventListener("change", function () { if (r.checked) { stopTour(); show(r.value, state.where); } });
    });
    document.querySelectorAll('input[name="demo-where"]').forEach(function (r) {
      r.addEventListener("change", function () { if (r.checked) { stopTour(); show(state.q, r.value); } });
    });
    stageEl.addEventListener("pointerdown", stopTour);
    var demoBox = stageEl.closest(".demo") || stageEl;
    onView(demoBox, function (vis) {
      demoVisible = vis;
      if (vis && tourOn && !tourTimer) tourTimer = setTimeout(tourStep, 2400);
      if (!vis && tourTimer) { clearTimeout(tourTimer); tourTimer = 0; }
      clipPlay();
    }, { threshold: 0.35 });
    var mq = window.matchMedia("(max-width: 640px)");
    var onMq = function () { if (cur) { cur = build(cur.q); cur.shown = { base: 0, ours: 0 }; update(); clipPlay(); } };
    if (mq.addEventListener) mq.addEventListener("change", onMq); else if (mq.addListener) mq.addListener(onMq);
    show(state.q, state.where);
  }

  /* ------------------------------------------------------------ lightbox for paper figures */
  var dlg = document.getElementById("lightbox");
  if (dlg && typeof dlg.showModal === "function") {
    var lbImg = document.getElementById("lb-img"), lbCap = document.getElementById("lb-cap");
    var opener = null;
    document.querySelectorAll(".zoom").forEach(function (b) {
      b.addEventListener("click", function () {
        var im = b.querySelector("img");
        var cap = b.closest("figure") && b.closest("figure").querySelector("figcaption");
        lbImg.src = im.currentSrc || im.src;
        lbImg.alt = im.alt;
        lbCap.textContent = cap ? cap.textContent : "";
        opener = b;
        dlg.showModal();
      });
    });
    document.getElementById("lb-close").addEventListener("click", function () { dlg.close(); });
    dlg.addEventListener("click", function (e) { if (e.target === dlg) dlg.close(); });
    dlg.addEventListener("close", function () { if (opener) setTimeout(function () { opener.focus(); }, 0); });
  } else {
    document.querySelectorAll(".zoom").forEach(function (b) { b.style.cursor = "default"; });
  }

  /* ------------------------------------------------------------ BibTeX copy */
  var btn = document.getElementById("copy-bib");
  var bib = document.getElementById("bibtex");
  if (btn && bib) {
    var label = btn.querySelector("span");
    btn.addEventListener("click", function () {
      var text = bib.textContent;
      var done = function () {
        label.textContent = "Copied";
        setTimeout(function () { label.textContent = "Copy"; }, 1600);
      };
      function fallback() {
        var ta = document.createElement("textarea");
        ta.value = text;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        try { document.execCommand("copy"); done(); } catch (e) { label.textContent = "Select and copy"; }
        document.body.removeChild(ta);
      }
      if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(done, fallback);
      else fallback();
    });
  }
})();
