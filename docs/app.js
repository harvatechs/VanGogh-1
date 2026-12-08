(() => {
  "use strict";

  // ---------------------------------------------------------------------------
  // 1. Mobile Navigation
  // ---------------------------------------------------------------------------
  const navToggle = document.getElementById("nav-toggle");
  const navLinks = document.getElementById("nav-links");
  if (navToggle && navLinks) {
    navToggle.addEventListener("click", () => {
      navLinks.classList.toggle("open");
    });
    navLinks.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => navLinks.classList.remove("open"));
    });
  }

  // ---------------------------------------------------------------------------
  // 2. Code Tabs & Copy Buttons
  // ---------------------------------------------------------------------------
  const tabButtons = document.querySelectorAll(".tab-btn[data-tab]");
  const codePanes = document.querySelectorAll(".code-pane[data-pane]");

  tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-tab");
      tabButtons.forEach((b) => b.classList.toggle("active", b === btn));
      codePanes.forEach((p) => {
        p.classList.toggle("active", p.getAttribute("data-pane") === target);
      });
    });
  });

  function wireCopy(buttonId, getTextFn) {
    const btn = document.getElementById(buttonId);
    if (!btn) return;
    btn.addEventListener("click", async () => {
      const original = btn.textContent;
      try {
        await navigator.clipboard.writeText(getTextFn());
        btn.textContent = "Copied";
      } catch {
        btn.textContent = "Copy failed";
      }
      setTimeout(() => {
        btn.textContent = original;
      }, 1500);
    });
  }

  wireCopy("copy-code-btn", () => {
    const active = document.querySelector(".code-pane.active code");
    return active ? active.textContent : "";
  });

  wireCopy("copy-bib-btn", () => {
    const bib = document.getElementById("bibtex-text");
    return bib ? bib.textContent.trim() : "";
  });

  // ---------------------------------------------------------------------------
  // 3. Synchronized 3-Panel Progressive SVG Demo Player
  // ---------------------------------------------------------------------------
  const canvas = document.getElementById("svg-paint-canvas");
  const ctx = canvas ? canvas.getContext("2d", { alpha: false }) : null;
  const codeViewport = document.getElementById("code-viewport");
  const loadingOverlay = document.getElementById("demo-loading");
  const loadingText = document.getElementById("loading-text");
  const loadingFill = document.getElementById("loading-bar-fill");

  const btnPlayPause = document.getElementById("btn-play-pause");
  const btnReset = document.getElementById("btn-reset");
  const scrubber = document.getElementById("timeline-scrubber");
  const speedButtons = document.querySelectorAll(".speed-btn[data-speed]");
  const phaseBadge = document.getElementById("phase-badge");
  const pathCounter = document.getElementById("path-counter");
  const lineCounter = document.getElementById("line-counter");
  const activeColorDot = document.getElementById("active-color-dot");
  const progressReadout = document.getElementById("progress-readout");
  const demoSection = document.getElementById("demo");

  if (!canvas || !ctx || !codeViewport) return;

  const CANVAS_BG = "#FAF6EE";
  const BASE_PATHS_PER_SEC = 195; // 1x ~ 90s for 17,574 elements

  let svgLines = [];
  let paths = [];
  let strokeGroupEndIndex = 0;
  let renderedCount = 0;
  let targetCount = 0;
  let isPlaying = false;
  let speedMultiplier = 1;
  let rafId = null;
  let lastFrameTime = 0;
  let autoStarted = false;

  // Offscreen checkpoint canvases at 25%, 50%, 75% for fast backward scrubbing
  const checkpoints = new Map();

  function clearCanvas() {
    ctx.fillStyle = CANVAS_BG;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }

  clearCanvas();

  function parseAttr(line, name) {
    const m = line.match(new RegExp(`\\b${name}="([^"]+)"`));
    return m ? m[1] : null;
  }

  function parseTransform(str) {
    if (!str) return null;
    let tx = 0;
    let ty = 0;
    let deg = 0;
    const tMatch = str.match(/translate\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)/);
    if (tMatch) {
      tx = parseFloat(tMatch[1]) || 0;
      ty = parseFloat(tMatch[2]) || 0;
    }
    const rMatch = str.match(/rotate\(\s*([-\d.]+)\s*\)/);
    if (rMatch) {
      deg = parseFloat(rMatch[1]) || 0;
    }
    return { tx, ty, rad: (deg * Math.PI) / 180 };
  }

  function parseSvgText(rawText) {
    svgLines = rawText.replace(/\r?\n$/, "").split(/\r?\n/);
    const total = svgLines.length;
    const parsed = [];
    let inStrokeGroup = false;
    let current = null;
    let dChunks = [];

    for (let i = 0; i < total; i++) {
      const line = svgLines[i];
      if (line.includes("<g ")) {
        inStrokeGroup = true;
        continue;
      }
      if (line.includes("</g>")) {
        inStrokeGroup = false;
        strokeGroupEndIndex = parsed.length;
        continue;
      }

      if (!current) {
        if (line.includes("<path ")) {
          const strokeColor = parseAttr(line, "stroke");
          const fillColor = parseAttr(line, "fill");
          const isStroke = Boolean(strokeColor) || (inStrokeGroup && !fillColor);
          const color = strokeColor || fillColor || "#182C4C";

          const dStartIdx = line.indexOf('d="');
          const dFirst = dStartIdx !== -1 ? line.slice(dStartIdx + 3) : "";

          current = {
            type: "path",
            startLine: i + 1,
            endLine: i + 1,
            isStroke,
            color,
            d: "",
            p2d: null,
          };
          dChunks = [dFirst];

          if (line.includes("</path>")) {
            const joined = dChunks.join(" ");
            const closeQuote = joined.indexOf('"');
            current.d = closeQuote !== -1 ? joined.slice(0, closeQuote) : joined;
            parsed.push(current);
            current = null;
            dChunks = [];
          }
        } else if (line.includes("<ellipse ")) {
          parsed.push({
            type: "ellipse",
            startLine: i + 1,
            endLine: i + 1,
            isStroke: false,
            color: parseAttr(line, "fill") || "#182C4C",
            cx: parseFloat(parseAttr(line, "cx")) || 0,
            cy: parseFloat(parseAttr(line, "cy")) || 0,
            rx: parseFloat(parseAttr(line, "rx")) || 0,
            ry: parseFloat(parseAttr(line, "ry")) || 0,
            transform: parseTransform(parseAttr(line, "transform")),
          });
        } else if (line.includes("<rect ")) {
          parsed.push({
            type: "rect",
            startLine: i + 1,
            endLine: i + 1,
            isStroke: false,
            color: parseAttr(line, "fill") || "#182C4C",
            x: parseFloat(parseAttr(line, "x")) || 0,
            y: parseFloat(parseAttr(line, "y")) || 0,
            width: parseFloat(parseAttr(line, "width")) || 0,
            height: parseFloat(parseAttr(line, "height")) || 0,
            rx: parseFloat(parseAttr(line, "rx")) || 0,
            transform: parseTransform(parseAttr(line, "transform")),
          });
        } else if (line.includes("<circle ")) {
          parsed.push({
            type: "circle",
            startLine: i + 1,
            endLine: i + 1,
            isStroke: false,
            color: parseAttr(line, "fill") || "#182C4C",
            cx: parseFloat(parseAttr(line, "cx")) || 0,
            cy: parseFloat(parseAttr(line, "cy")) || 0,
            r: parseFloat(parseAttr(line, "r")) || 0,
            transform: parseTransform(parseAttr(line, "transform")),
          });
        }
      } else {
        dChunks.push(line.trim());
        if (line.includes("</path>")) {
          current.endLine = i + 1;
          const joined = dChunks.join(" ");
          const closeQuote = joined.indexOf('"');
          current.d = closeQuote !== -1 ? joined.slice(0, closeQuote) : joined;
          parsed.push(current);
          current = null;
          dChunks = [];
        }
      }
    }

    paths = parsed;
  }

  function drawPathItem(item) {
    if (item.type === "path") {
      if (!item.p2d) {
        item.p2d = new Path2D(item.d);
      }
      if (item.isStroke) {
        ctx.strokeStyle = item.color;
        ctx.lineWidth = 2.0;
        ctx.lineCap = "butt";
        ctx.stroke(item.p2d);
      } else {
        ctx.fillStyle = item.color;
        ctx.fill(item.p2d);
      }
      return;
    }

    ctx.save();
    if (item.transform) {
      ctx.translate(item.transform.tx, item.transform.ty);
      if (item.transform.rad) ctx.rotate(item.transform.rad);
    }
    ctx.fillStyle = item.color;
    ctx.beginPath();

    if (item.type === "ellipse") {
      ctx.ellipse(item.cx, item.cy, item.rx, item.ry, 0, 0, Math.PI * 2);
    } else if (item.type === "rect") {
      if (item.rx > 0 && typeof ctx.roundRect === "function") {
        ctx.roundRect(item.x, item.y, item.width, item.height, item.rx);
      } else {
        ctx.rect(item.x, item.y, item.width, item.height);
      }
    } else if (item.type === "circle") {
      ctx.arc(item.cx, item.cy, item.r, 0, Math.PI * 2);
    }

    ctx.fill();
    ctx.restore();
  }

  function saveCheckpoint(count) {
    if (checkpoints.has(count)) return;
    const off = document.createElement("canvas");
    off.width = canvas.width;
    off.height = canvas.height;
    const octx = off.getContext("2d", { alpha: false });
    octx.drawImage(canvas, 0, 0);
    checkpoints.set(count, off);
  }

  function renderToCount(nextCount) {
    const clamped = Math.max(0, Math.min(paths.length, Math.floor(nextCount)));
    if (clamped === renderedCount) return;

    const quarter = Math.floor(paths.length * 0.25);
    const half = Math.floor(paths.length * 0.5);
    const threeQuarter = Math.floor(paths.length * 0.75);

    if (clamped < renderedCount) {
      // Find nearest checkpoint <= clamped
      let startFrom = 0;
      clearCanvas();
      for (const [cpCount, cpCanvas] of checkpoints.entries()) {
        if (cpCount <= clamped && cpCount > startFrom) {
          startFrom = cpCount;
          ctx.drawImage(cpCanvas, 0, 0);
        }
      }
      renderedCount = startFrom;
    }

    for (let i = renderedCount; i < clamped; i++) {
      drawPathItem(paths[i]);
      const done = i + 1;
      if (done === quarter || done === half || done === threeQuarter) {
        saveCheckpoint(done);
      }
    }

    renderedCount = clamped;
    updateReadouts();
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function highlightSvgLine(rawLine) {
    let escaped = escapeHtml(rawLine);
    // Highlight hex colors with inline swatch
    escaped = escaped.replace(
      /(#[0-9a-fA-F]{6})/g,
      '<span class="color-swatch" style="background:$1"></span><span class="tok-val">$1</span>'
    );
    // Highlight tags
    escaped = escaped.replace(/(&lt;\/?(?:svg|g|path|ellipse|rect|circle)\b|&gt;)/g, '<span class="tok-tag">$1</span>');
    // Highlight attribute names
    escaped = escaped.replace(
      /\b(stroke-width|stroke-linecap|vector-effect|xmlns|version|viewBox|transform|stroke|fill|width|height|cx|cy|rx|ry|r|x|y|d)=/g,
      '<span class="tok-attr">$1</span>='
    );
    // Highlight leading SVG path command letter
    escaped = escaped.replace(/^(\s*)([MLAQCSZ])\b/, '$1<span class="tok-cmd">$2</span>');
    return escaped;
  }

  let lastRenderedCodeEnd = -1;

  function getVisibleLineCount() {
    const h = codeViewport.clientHeight || 240;
    const lineH = 17;
    return Math.max(8, Math.floor((h - 16) / lineH));
  }

  function renderCodeWindow(currentLine, activeStartLine) {
    if (currentLine === lastRenderedCodeEnd) return;
    lastRenderedCodeEnd = currentLine;

    const visibleLines = getVisibleLineCount();
    const endIdx = Math.max(1, Math.min(svgLines.length, currentLine));
    const startIdx = Math.max(1, endIdx - visibleLines + 1);

    let html = "";
    for (let ln = startIdx; ln <= endIdx; ln++) {
      const isActive = ln >= activeStartLine && ln <= currentLine;
      const lineText = svgLines[ln - 1] || "";
      html +=
        `<div class="code-line${isActive ? " active-line" : ""}">` +
        `<span class="line-num">${ln}</span>` +
        `<span class="line-text">${highlightSvgLine(lineText)}</span>` +
        `</div>`;
    }
    codeViewport.innerHTML = html;
  }

  window.addEventListener("resize", () => {
    lastRenderedCodeEnd = -1;
    updateReadouts();
  });

  function updateReadouts() {
    const totalPaths = paths.length;
    const totalLines = svgLines.length;
    const pct = totalPaths > 0 ? (renderedCount / totalPaths) * 100 : 0;

    if (scrubber) scrubber.value = String(renderedCount);
    if (pathCounter) {
      pathCounter.textContent = `Element ${renderedCount.toLocaleString()} / ${totalPaths.toLocaleString()}`;
    }

    let currentLine = 1;
    let activeStart = 1;
    let activeColor = "#11253f";
    let phaseLabel = "Ready";

    if (renderedCount > 0) {
      const item = paths[renderedCount - 1];
      currentLine = renderedCount === totalPaths ? totalLines : item.endLine;
      activeStart = item.startLine;
      activeColor = item.color;
      if (renderedCount === totalPaths) {
        phaseLabel = "Complete (100%)";
      } else if (renderedCount <= strokeGroupEndIndex) {
        phaseLabel = "Phase 1: Contour Strokes";
      } else {
        phaseLabel = "Phase 2: Impasto Fills";
      }
    }

    if (lineCounter) {
      lineCounter.textContent = `L ${currentLine.toLocaleString()} / ${totalLines.toLocaleString()}`;
    }
    if (activeColorDot) {
      activeColorDot.style.background = activeColor;
    }
    if (phaseBadge) {
      phaseBadge.textContent = phaseLabel;
    }
    if (progressReadout) {
      progressReadout.textContent = `${pct.toFixed(1)}% complete · ${renderedCount.toLocaleString()} elements rendered`;
    }

    renderCodeWindow(currentLine, activeStart);
  }

  function stepAnimation(now) {
    if (!isPlaying) return;
    if (!lastFrameTime) lastFrameTime = now;
    const dt = Math.min(0.05, (now - lastFrameTime) / 1000);
    lastFrameTime = now;

    targetCount += dt * BASE_PATHS_PER_SEC * speedMultiplier;
    if (targetCount >= paths.length) {
      targetCount = paths.length;
      renderToCount(targetCount);
      pausePlayback();
      return;
    }

    renderToCount(targetCount);
    rafId = requestAnimationFrame(stepAnimation);
  }

  function startPlayback() {
    if (paths.length === 0) return;
    if (renderedCount >= paths.length) {
      targetCount = 0;
      renderToCount(0);
    }
    isPlaying = true;
    lastFrameTime = 0;
    if (btnPlayPause) btnPlayPause.textContent = "Pause";
    rafId = requestAnimationFrame(stepAnimation);
  }

  function pausePlayback() {
    isPlaying = false;
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (btnPlayPause) btnPlayPause.textContent = "Play";
  }

  if (btnPlayPause) {
    btnPlayPause.addEventListener("click", () => {
      if (isPlaying) pausePlayback();
      else startPlayback();
    });
  }

  if (btnReset) {
    btnReset.addEventListener("click", () => {
      pausePlayback();
      targetCount = 0;
      renderToCount(0);
    });
  }

  if (scrubber) {
    scrubber.addEventListener("input", () => {
      pausePlayback();
      targetCount = Number(scrubber.value);
      renderToCount(targetCount);
    });
  }

  speedButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      speedMultiplier = Number(btn.getAttribute("data-speed")) || 1;
      speedButtons.forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  async function loadSvgDemo() {
    try {
      const response = await fetch("assets/svg-demo.svg");
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }

      const contentLength = Number(response.headers.get("Content-Length") || 0);
      let rawText = "";

      if (response.body && response.body.getReader) {
        const reader = response.body.getReader();
        const chunks = [];
        let received = 0;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          chunks.push(value);
          received += value.byteLength;
          if (contentLength > 0 && loadingFill && loadingText) {
            const pct = Math.min(100, Math.round((received / contentLength) * 100));
            loadingFill.style.width = `${pct}%`;
            loadingText.textContent = `Fetching SVG Demo.svg... ${pct}%`;
          }
        }
        const merged = new Uint8Array(received);
        let offset = 0;
        for (const chunk of chunks) {
          merged.set(chunk, offset);
          offset += chunk.byteLength;
        }
        rawText = new TextDecoder("utf-8").decode(merged);
      } else {
        rawText = await response.text();
      }

      if (loadingText) loadingText.textContent = "Parsing 212,473 SVG lines...";
      await new Promise((r) => setTimeout(r, 16));

      parseSvgText(rawText);

      if (scrubber) {
        scrubber.max = String(paths.length);
        scrubber.disabled = false;
      }
      if (btnPlayPause) btnPlayPause.disabled = false;
      if (btnReset) btnReset.disabled = false;
      if (loadingOverlay) loadingOverlay.classList.add("hidden");

      const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      if (reduceMotion) {
        targetCount = paths.length;
        renderToCount(paths.length);
      } else {
        updateReadouts();
        if (demoSection && "IntersectionObserver" in window) {
          const observer = new IntersectionObserver(
            (entries) => {
              if (entries[0].isIntersecting && !autoStarted) {
                autoStarted = true;
                startPlayback();
                observer.disconnect();
              }
            },
            { threshold: 0.25 }
          );
          observer.observe(demoSection);
        } else {
          startPlayback();
        }
      }
    } catch (err) {
      if (loadingText) {
        loadingText.textContent = `Failed to load assets/svg-demo.svg (${err.message}). Serve over HTTP/HTTPS.`;
      }
    }
  }

  loadSvgDemo();
})();
