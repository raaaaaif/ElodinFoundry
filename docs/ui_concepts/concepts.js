(() => {
  "use strict";

  const PALETTES = {
    canvas: {
      series: ["#56b4f5", "#f59e0b", "#34d399"],
      grid: "rgba(255, 255, 255, 0.055)",
      axis: ["rgba(244,63,94,0.7)", "rgba(52,211,153,0.7)", "rgba(86,180,245,0.7)"],
      label: "#d8dee8",
      earth: "rgba(86, 180, 245, 0.14)",
      playhead: "rgba(255, 255, 255, 0.35)",
    },
    lattice: {
      series: ["#69b3bf", "#ff6f1e", "#88de9f"], // Exact Elodin colors.rs tokens
      grid: "rgba(255, 251, 240, 0.06)",
      axis: ["#e94b14", "#88de9f", "#69b3bf"],
      label: "#fffbf0",
      earth: "rgba(105, 179, 191, 0.16)",
      playhead: "rgba(255, 111, 30, 0.55)",
    },
    foundry: {
      series: ["#4c90f0", "#d9822b", "#3dcc91"], // Palantir Blueprint tokens
      grid: "rgba(180, 200, 230, 0.065)",
      axis: ["rgba(219,55,55,0.75)", "rgba(61,204,145,0.75)", "rgba(76,144,240,0.75)"],
      label: "#e2e8f0",
      earth: "rgba(76, 144, 240, 0.16)",
      playhead: "rgba(76, 144, 240, 0.55)",
    },
  };

  const CODE_FILES = {
    "3body": {
      schematic: {
        path: "runs/figure_eight_3body_71ae72/db_schematic.py",
        kind: "SCHEMATIC",
        content: `"""Auto-generated Elodin native schematic (elodin editor --schematic)."""
import elodin.ui as ui


def build():
    return ui.schematic(
        ui.hsplit(
            ui.tabs(
                ui.viewport(
                    name="3D Viewport",
                    pos="body_a.world_pos.translate(2.5, -3.5, 2.2)",
                    look_at="body_a.world_pos",
                    show_grid=True,
                    hdr=True,
                ),
                share=0.62,
            ),
            ui.vsplit(
                ui.tabs(
                    ui.graph(
                        "(body_a.world_pos, body_b.world_pos, body_c.world_pos)",
                        name="Orbital Telemetry",
                    ),
                    share=0.65,
                ),
                ui.inspector(share=0.35),
            ),
        )
    )`,
      },
      main: {
        path: "main.py",
        kind: "PY",
        content: `import elodin as el
import jax.numpy as jnp

G = 1.0
TIME_STEP = 1.0 / 120.0

world = el.World()

# Chenciner-Montgomery figure-eight initial state (m1 = m2 = m3 = 1.0)
v3 = jnp.array([0.93240737, 0.86473146, 0.0])

body_a = world.spawn(
    el.Body(
        world_pos=el.SpatialTransform(linear=jnp.array([-0.97000436, 0.24308753, 0.0])),
        world_vel=el.SpatialMotion(linear=-0.5 * v3),
        inertia=el.SpatialInertia(mass=1.0),
    ),
    name="body_a",
)

body_b = world.spawn(
    el.Body(
        world_pos=el.SpatialTransform(linear=jnp.array([0.97000436, -0.24308753, 0.0])),
        world_vel=el.SpatialMotion(linear=-0.5 * v3),
        inertia=el.SpatialInertia(mass=1.0),
    ),
    name="body_b",
)

body_c = world.spawn(
    el.Body(
        world_pos=el.SpatialTransform(linear=jnp.array([0.0, 0.0, 0.0])),
        world_vel=el.SpatialMotion(linear=v3),
        inertia=el.SpatialInertia(mass=1.0),
    ),
    name="body_c",
)`,
      },
    },
    leo: {
      schematic: {
        path: "runs/leo_500km_774197/db_schematic.py",
        kind: "SCHEMATIC",
        content: `"""Auto-generated Elodin native schematic for 500 km LEO verification."""
import elodin.ui as ui


def build():
    return ui.schematic(
        ui.hsplit(
            ui.tabs(
                ui.viewport(
                    name="LEO Inertial Frame",
                    pos="sat.world_pos.translate(1.4e7, -1.6e7, 9.5e6)",
                    look_at="(0, 0, 0)",
                    show_grid=False,
                    hdr=True,
                ),
                share=0.64,
            ),
            ui.vsplit(
                ui.graph("sat.world_pos", name="ECI Position (m)"),
                ui.graph("sat.specific_energy", name="Specific Energy (J/kg)"),
            ),
        )
    )`,
      },
      main: {
        path: "main.py",
        kind: "PY",
        content: `import elodin as el
import jax.numpy as jnp

MU_EARTH = 3.986004418e14
R_EARTH = 6_371_000.0
ALT_M = 500_000.0
INC_RAD = jnp.deg2rad(51.6)

r0 = R_EARTH + ALT_M
v_circ = jnp.sqrt(MU_EARTH / r0)

world = el.World()
sat = world.spawn(
    el.Body(
        world_pos=el.SpatialTransform(linear=jnp.array([r0, 0.0, 0.0])),
        world_vel=el.SpatialMotion(
            linear=jnp.array([0.0, v_circ * jnp.cos(INC_RAD), v_circ * jnp.sin(INC_RAD)])
        ),
        inertia=el.SpatialInertia(mass=10.0),
    ),
    name="sat",
)`,
      },
    },
  };

  const SCENES = {
    "3body": {
      workspace: "three_body_demo",
      runId: "figure_eight_3body_71ae72",
      threadTitle: "Three-Body Choreography",
      threadSub: "2 turns · 0.71s",
      stageMeta: "18 streams · 3 bodies · 0.71s",
      hudTitle: "FIGURE_EIGHT_3BODY",
      hudStats: "REF GRID · SPAN 1.784 · JIT 142ms",
      latticeStrip: 'ELODIN v0.21.1 · JIT 142ms · 3 BODIES · <span class="lit-ok">SHA256 VERIFIED</span>',
      spendText: "$5.18 / $40",
      tMax: 8.0,
      entities: ["body_a", "body_b", "body_c"],
      signals: ["body_a.world_pos", "body_b.world_pos", "body_c.world_pos", "system.total_energy"],
      verifyHash: "sha256:8f4c12a9e3b0",
      verifyKpis: [
        { k: "COST", v: "$0.0018" },
        { k: "JIT", v: "142 ms" },
        { k: "WALL", v: "0.71 s" },
        { k: "STREAMS", v: "18" },
      ],
      checks: [
        { name: "finiteness", type: "finiteness", kv: [["nan_count", "0"], ["inf_count", "0"], ["components", "34"]] },
        { name: "momentum_drift", type: "linear_momentum_max", kv: [["measured", "2.14e-13"], ["expected", "<= 1e-9"]] },
        { name: "energy_conservation", type: "energy_drift_max", kv: [["rel_drift_pct", "0.0041%"], ["limit", "<= 0.1%"]] },
        { name: "periodic_closure", type: "choreography_sym", kv: [["phase_offset", "T/3 synced"], ["ticks", "961"]] },
      ],
      contextTags: ["@figure_eight_3body_71ae72", "@db_schematic.py"],
      messages: [
        {
          role: "user",
          time: "17:46:51",
          text: "Build a 3-body gravitational choreography with three equal masses on a figure-eight periodic orbit for 8 seconds. Generate an Elodin native schematic and verify momentum and energy conservation.",
        },
        {
          role: "agent",
          time: "17:46:55",
          traceSummary: "Built simulation · JIT 142ms · ran 0.71s · 4/4 checks passed",
          traceMeta: "4 steps · $0.0018",
          steps: [
            { name: "sim_create_or_edit", meta: "main.py (3 bodies, RK4) · 210 ms" },
            { name: "sim_run_headless", meta: "figure_eight_3body_71ae72 · 0.71 s · 34 comps" },
            { name: "schematic_generate", meta: "db_schematic.py (3D viewport + telemetry)" },
            { name: "verify_invariants", meta: "PASS 4/4 · sha256:8f4c12a9e3b0" },
          ],
          prose: [
            "Simulated the three-body choreography across <strong>8.0 s</strong> at 120 Hz (<span class=\"inline-code\">961 ticks</span>). All three bodies remain phase-locked on the periodic figure-eight manifold with negligible energy drift.",
            "You can orbit the live 3D trajectory on the right, isolate individual bodies in the HUD legend, or launch the generated schematic directly in the native Metal Elodin Editor.",
          ],
          metrics: [
            { k: "Energy Drift", v: "0.0041%" },
            { k: "Momentum Δ", v: "2.1e-13" },
            { k: "Sim Wall Time", v: "0.71 s" },
          ],
          provenance: "PASS 4/4 · sha256:8f4c12a9e3b0 · 0.71s · $0.0018",
          chips: [
            { kind: "3D", label: "figure_eight_3body_71ae72", targetTab: "viewport" },
            { kind: "SCH", label: "db_schematic.py", targetTab: "code", file: "schematic" },
            { kind: "PASS", label: "4/4 Invariants", targetTab: "verify", ok: true },
          ],
        },
        {
          role: "user",
          time: "17:47:18",
          text: "What happens if we perturb body_c's initial x-velocity by +2%? Show me before I overwrite the baseline.",
        },
        {
          role: "agent",
          time: "17:47:20",
          prose: [
            "A <strong>+2% velocity perturbation</strong> on <span class=\"inline-code\">body_c</span> breaks the figure-eight stability basin after ~1.4 orbital periods, ejecting one body while the remaining pair settles into an eccentric binary.",
            "Want me to branch this into a separate comparison run (<span class=\"inline-code\">figure_eight_perturbed</span>) so we can diff both trajectories side-by-side without modifying your verified baseline?",
          ],
          chips: [
            { kind: "PY", label: "Inspect main.py", targetTab: "code", file: "main" },
          ],
        },
      ],
    },
    leo: {
      workspace: "default",
      runId: "leo_500km_774197",
      threadTitle: "500 km Circular LEO Audit",
      threadSub: "1 turn · 0.51s",
      stageMeta: "10 streams · 1 body · 0.51s",
      hudTitle: "LEO_500KM_INCLINED",
      hudStats: "INC 51.6° · ALT 500 KM · JIT 86ms",
      latticeStrip: 'ELODIN v0.21.1 · JIT 86ms · 5701 TICKS · <span class="lit-ok">PASS 4/4</span>',
      spendText: "$5.22 / $40",
      tMax: 5700.0,
      entities: ["sat"],
      signals: ["sat.world_pos", "sat.world_vel", "sat.specific_energy"],
      verifyHash: "sha256:adef25d0b4e9",
      verifyKpis: [
        { k: "SPENT", v: "$0.00126 / $0.25" },
        { k: "TOKENS", v: "27,484 (80.5% cached)" },
        { k: "STEPS", v: "4 / 16" },
        { k: "WALL", v: "0.51 s" },
      ],
      checks: [
        { name: "finiteness", type: "finiteness", kv: [["total_components", "8"], ["nan_count", "0"], ["inf_count", "0"]] },
        { name: "orbital_eccentricity", type: "orbital_eccentricity_max", kv: [["measured", "0.0000"], ["expected", "<= 0.01"]] },
        { name: "energy_drift", type: "energy_drift_max", kv: [["rel_drift_pct", "7.19e-8%"], ["limit", "<= 0.1%"]] },
        { name: "duration_ticks", type: "min_ticks", kv: [["measured", "5701"], ["expected", ">= 5700"]] },
      ],
      contextTags: ["@leo_500km_774197", "@main.py"],
      messages: [
        {
          role: "user",
          time: "17:44:02",
          text: "Simulate a 500 km circular LEO satellite (10 kg, 51.6 deg inclination, J2 off, 1 Hz for 5700 s), analyze orbital elements and energy conservation, render a 3D trajectory plot, and independently verify eccentricity < 0.01 and energy drift < 0.1%.",
        },
        {
          role: "agent",
          time: "17:44:06",
          traceSummary: "4 steps · openai/gpt-6-luna · 80.5% prompt cache hit · PASS 4/4",
          traceMeta: "1.1s · $0.00126",
          steps: [
            { name: "LLM_TURN #1", meta: "sim_create_or_edit · 1100 ms · $0.00010" },
            { name: "sim_run_headless", meta: "leo_500km_774197 · 0.51 s · JIT 86 ms" },
            { name: "analyze_orbit", meta: "e = 0.0000 · T = 5676.9 s · ΔE = 7.19e-8%" },
            { name: "independent_verify", meta: "PASS 4/4 · sha256:adef25d0b4e9" },
          ],
          prose: [
            "Completed one full orbital revolution (<strong>5701 ticks</strong> at 1 Hz) for the 10 kg satellite at <strong>500 km altitude</strong> and <strong>51.6° inclination</strong> with J2 disabled.",
            "Independent verification against the recorded Elodin-DB confirms a circular orbit (<span class=\"inline-code\">e = 0.0000</span>, threshold &lt; 0.01) and specific mechanical energy drift of <span class=\"inline-code\">7.19 × 10⁻⁸ %</span> (threshold &lt; 0.1%).",
          ],
          metrics: [
            { k: "Eccentricity", v: "0.0000" },
            { k: "Energy Drift", v: "7.19e-8%" },
            { k: "Task Cost", v: "$0.00126" },
          ],
          provenance: "PASS (4/4) · sha256:adef25d0b4e9 · 4/16 steps · $0.00126",
          chips: [
            { kind: "3D", label: "leo_500km_774197", targetTab: "viewport" },
            { kind: "PY", label: "main.py", targetTab: "code", file: "main" },
            { kind: "PASS", label: "Verification 4/4", targetTab: "verify", ok: true },
          ],
        },
      ],
    },
  };

  const state = {
    concept: "canvas",
    scene: "3body",
    stageTab: "viewport",
    activeFile: "schematic",
    dockTab: "signals",
    drawerOpen: false,
    drawerKind: "threads",
    hiddenEntities: new Set(),
    showGrid: true,
    playing: true,
    progress: 0.72,
    cam: { yaw: 0.62, pitch: 0.56, zoom: 1.0 },
    dragging3d: false,
    dragStart: { x: 0, y: 0 },
  };

  const $ = (id) => document.getElementById(id);

  /* ---------- Mathematical Trajectory Generators ---------- */
  function sample3Body(n = 360) {
    // Smooth periodic multi-lobe 3-body choreography matching Elodin figure-eight visual geometry
    const tracks = { body_a: [], body_b: [], body_c: [] };
    for (let i = 0; i <= n; i++) {
      const f = i / n;
      const th = f * Math.PI * 2;
      // Outer blue ring-coupled trajectory + two inner resonant figure-eight lobes
      tracks.body_a.push([
        0.92 * Math.cos(th),
        0.88 * Math.sin(th),
        0.04 * Math.sin(2 * th),
      ]);
      const p2 = th * 2 + 0.4;
      tracks.body_b.push([
        0.58 * Math.cos(th) + 0.16 * Math.cos(3 * th),
        0.52 * Math.sin(th) - 0.18 * Math.sin(3 * th),
        0.08 * Math.sin(p2),
      ]);
      const p3 = th * 2 + Math.PI + 0.4;
      tracks.body_c.push([
        -0.58 * Math.cos(th + 0.5) - 0.15 * Math.cos(3 * th),
        -0.54 * Math.sin(th + 0.5) + 0.17 * Math.sin(3 * th),
        -0.08 * Math.sin(p3),
      ]);
    }
    return tracks;
  }

  function sampleLeo(n = 360) {
    const inc = (51.6 * Math.PI) / 180;
    const r = 1.0;
    const pts = [];
    for (let i = 0; i <= n; i++) {
      const th = (i / n) * Math.PI * 2;
      const x = r * Math.cos(th);
      const y = r * Math.sin(th) * Math.cos(inc);
      const z = r * Math.sin(th) * Math.sin(inc);
      pts.push([x, y, z]);
    }
    return { sat: pts };
  }

  const TRACK_DATA = {
    "3body": sample3Body(),
    leo: sampleLeo(),
  };

  /* ---------- Syntax Highlighter (lightweight, safe DOM) ---------- */
  function renderCodeSurface(el, code) {
    el.textContent = "";
    const lines = code.split("\n");
    const kwRe = /\b(import|from|as|def|return|True|False|None)\b/g;

    lines.forEach((line, idx) => {
      const row = document.createElement("div");
      row.className = "code-line";

      const ln = document.createElement("span");
      ln.className = "code-ln";
      ln.textContent = String(idx + 1);

      const tx = document.createElement("span");
      tx.className = "code-tx";

      const trimmed = line.trim();
      if (trimmed.startsWith("#") || trimmed.startsWith('"""')) {
        const sp = document.createElement("span");
        sp.className = "tok-com";
        sp.textContent = line;
        tx.appendChild(sp);
      } else {
        // Simple token split for strings, numbers, keywords
        const parts = line.split(/("[^"]*"|\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b|\b(?:import|from|as|def|return|True|False|None)\b)/g);
        for (const p of parts) {
          if (!p) continue;
          const sp = document.createElement("span");
          if (p.startsWith('"') && p.endsWith('"')) sp.className = "tok-str";
          else if (/^\d/.test(p)) sp.className = "tok-num";
          else if (kwRe.test(p)) sp.className = "tok-kw";
          kwRe.lastIndex = 0;
          sp.textContent = p;
          tx.appendChild(sp);
        }
      }

      row.append(ln, tx);
      el.appendChild(row);
    });
  }

  /* ---------- Header Center Adaptation ---------- */
  function renderHeader() {
    const sc = SCENES[state.scene === "empty" ? "3body" : state.scene];
    $("ws-name").textContent = state.scene === "empty" ? "new_workspace" : sc.workspace;
    $("header-run-chip").textContent = sc.runId;
    $("header-spend-text").textContent = sc.spendText;
    $("brand-title").textContent = state.concept === "lattice" ? "ELODIN // LATTICE" : "Elodin Foundry";

    const center = $("header-center");
    center.textContent = "";

    if (state.concept === "lattice" && state.scene !== "empty") {
      const strip = document.createElement("div");
      strip.className = "lattice-telemetry-strip";
      strip.innerHTML = sc.latticeStrip;
      center.appendChild(strip);
    } else if (state.concept === "foundry") {
      const sw = document.createElement("div");
      sw.className = "foundry-mode-switch";
      ["Workbench", "Compare Runs", "Knowledge Base"].forEach((label, i) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = `foundry-mode-btn${i === 0 ? " is-active" : ""}`;
        b.textContent = label;
        b.addEventListener("click", () => {
          sw.querySelectorAll(".foundry-mode-btn").forEach((x) => x.classList.remove("is-active"));
          b.classList.add("is-active");
        });
        sw.appendChild(b);
      });
      center.appendChild(sw);
    }
  }

  /* ---------- Left Chat Renderer ---------- */
  function renderChat() {
    const isEmpty = state.scene === "empty";
    $("chat-empty").hidden = !isEmpty;
    $("chat-scroll").hidden = isEmpty;

    const ctxBar = $("composer-context");
    ctxBar.textContent = "";

    if (isEmpty) return;

    const sc = SCENES[state.scene];
    $("chat-head-title").textContent = sc.threadTitle;
    $("chat-head-sub").textContent = sc.threadSub;

    // Show context tags in Foundry concept (AIP Threads / Cursor style)
    if (state.concept === "foundry") {
      sc.contextTags.forEach((tag) => {
        const pill = document.createElement("span");
        pill.className = "ctx-tag";
        pill.innerHTML = `<span>${tag}</span><button type="button" aria-label="Remove context">×</button>`;
        pill.querySelector("button").addEventListener("click", () => pill.remove());
        ctxBar.appendChild(pill);
      });
    }

    const thread = $("chat-thread");
    thread.textContent = "";

    sc.messages.forEach((m) => {
      if (m.role === "user") {
        const wrap = document.createElement("div");
        wrap.className = "msg-user";
        wrap.innerHTML = `
          <div class="msg-role-tag"><span>OPERATOR</span><span>${m.time}</span></div>
          <div class="msg-user-bubble"></div>
        `;
        wrap.querySelector(".msg-user-bubble").textContent = m.text;
        thread.appendChild(wrap);
      } else {
        const wrap = document.createElement("div");
        wrap.className = "msg-agent";

        const role = document.createElement("div");
        role.className = "msg-role-tag";
        role.innerHTML = `<span>ELODIN FOUNDRY</span><span>${m.time}</span>`;
        wrap.appendChild(role);

        // Collapsible tool / reasoning trace
        if (m.traceSummary && m.steps) {
          const det = document.createElement("details");
          det.className = "trace-disclosure";
          if (state.concept === "foundry" && m.steps.length === 4) det.open = false;

          const sum = document.createElement("summary");
          sum.innerHTML = `
            <span class="trace-sum-left"><span class="trace-caret">▸</span><span>${m.traceSummary}</span></span>
            <span class="trace-sum-right">${m.traceMeta}</span>
          `;
          det.appendChild(sum);

          const body = document.createElement("div");
          body.className = "trace-steps";
          m.steps.forEach((st) => {
            const r = document.createElement("div");
            r.className = "trace-step-row";
            r.innerHTML = `<span class="trace-step-name">${st.name}</span><span class="trace-step-meta">${st.meta}</span>`;
            body.appendChild(r);
          });
          det.appendChild(body);
          wrap.appendChild(det);
        }

        // Conversational Prose
        const prose = document.createElement("div");
        prose.className = "agent-prose";
        m.prose.forEach((p) => {
          const el = document.createElement("p");
          el.innerHTML = p;
          prose.appendChild(el);
        });
        wrap.appendChild(prose);

        // Compact Metric Strip (Lattice & Foundry display inline telemetry readout)
        if (m.metrics && state.concept !== "canvas") {
          const mg = document.createElement("div");
          mg.className = "inline-metrics";
          m.metrics.forEach((item) => {
            const c = document.createElement("div");
            c.className = "inline-metric-cell";
            c.innerHTML = `<span class="inline-metric-k">${item.k}</span><span class="inline-metric-v">${item.v}</span>`;
            mg.appendChild(c);
          });
          wrap.appendChild(mg);
        }

        // Foundry inline verification provenance strip directly in chat turn
        if (m.provenance && state.concept === "foundry") {
          const pv = document.createElement("div");
          pv.className = "provenance-strip";
          pv.innerHTML = `<span class="prov-pass">VERIFIED</span><span class="prov-meta">${m.provenance}</span>`;
          wrap.appendChild(pv);
        }

        // Clickable artifact focus chips
        if (m.chips && m.chips.length) {
          const row = document.createElement("div");
          row.className = "chat-artifacts-row";
          m.chips.forEach((ch) => {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "artifact-chip";
            btn.innerHTML = `<span class="chip-kind${ch.ok ? " is-ok" : ""}">${ch.kind}</span><span>${ch.label}</span>`;
            btn.addEventListener("click", () => {
              if (ch.file) state.activeFile = ch.file;
              setStageTab(ch.targetTab);
            });
            row.appendChild(btn);
          });
          wrap.appendChild(row);
        }

        thread.appendChild(wrap);
      }
    });
  }

  /* ---------- Right Stage Data & Subviews ---------- */
  function renderStageMeta() {
    const activeScene = state.scene === "empty" ? "3body" : state.scene;
    const sc = SCENES[activeScene];

    $("stage-run-meta").textContent = sc.stageMeta;
    $("hud-sim-title").textContent = sc.hudTitle;
    $("hud-sim-stats").textContent = sc.hudStats;
    $("mini-hud-label").textContent = sc.stageMeta;

    // Signal select
    const sel = $("signal-select");
    sel.textContent = "";
    sc.signals.forEach((sig) => {
      const opt = document.createElement("option");
      opt.value = sig;
      opt.textContent = sig;
      sel.appendChild(opt);
    });

    // Entity legend pills
    const pal = PALETTES[state.concept].series;
    const leg = $("entity-legend");
    leg.textContent = "";
    sc.entities.forEach((name, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      const muted = state.hiddenEntities.has(name);
      btn.className = `entity-pill${muted ? " is-muted" : ""}`;
      btn.innerHTML = `<span class="entity-dot" style="background:${pal[idx % pal.length]}"></span><span>${name}</span>`;
      btn.addEventListener("click", () => {
        if (state.hiddenEntities.has(name)) state.hiddenEntities.delete(name);
        else state.hiddenEntities.add(name);
        renderStageMeta();
        draw3D($("canvas-3d"));
      });
      leg.appendChild(btn);
    });

    // Code & Schematic view + inline dock preview
    const files = CODE_FILES[activeScene];
    const currentFile = files[state.activeFile] || files.schematic;
    $("editor-kind-pill").textContent = currentFile.kind;
    $("editor-file-path").textContent = currentFile.path;
    renderCodeSurface($("code-surface"), currentFile.content);

    // Split view code
    $("split-file-path").textContent = files.main.path;
    renderCodeSurface($("split-code-surface"), files.main.content);

    // Dock inline schematic
    $("dock-code-preview").textContent = files.schematic.content;

    // IDE file tree
    const tree = $("ide-tree-list");
    tree.textContent = "";
    [
      { key: "main", name: "main.py", tag: "PY" },
      { key: "schematic", name: "db_schematic.py", tag: "SCH" },
    ].forEach((f) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `tree-row${state.activeFile === f.key ? " is-active" : ""}`;
      btn.innerHTML = `<span class="mono">${f.name}</span><span class="tree-tag">${f.tag}</span>`;
      btn.addEventListener("click", () => {
        state.activeFile = f.key;
        renderStageMeta();
      });
      tree.appendChild(btn);
    });

    const cps = $("ide-checkpoint-list");
    cps.innerHTML = `
      <div class="tree-row"><span class="mono">cp_7bd8cee5</span><span class="tree-tag">AUTO</span></div>
      <div class="tree-row"><span class="mono">cp_2a91f00c</span><span class="tree-tag">INIT</span></div>
    `;

    // Verification view (clean structured cards — zero horizontal scroll!)
    $("verify-hash").textContent = sc.verifyHash;
    const kpiWrap = $("verify-kpis");
    kpiWrap.innerHTML = sc.verifyKpis.map((x) => `<span>${x.k}: <strong>${x.v}</strong></span>`).join("");

    const vCards = $("verify-cards");
    const dockV = $("dock-verify-preview");
    vCards.textContent = "";
    dockV.textContent = "";

    sc.checks.forEach((c) => {
      const card = document.createElement("div");
      card.className = "check-card";
      card.innerHTML = `
        <div>
          <div class="check-name">${c.name}</div>
          <div class="check-type">${c.type}</div>
        </div>
        <div class="check-kv-row">
          ${c.kv.map(([k, v]) => `<span class="check-kv">${k}: <strong>${v}</strong></span>`).join("")}
        </div>
        <span class="check-pass-pill">PASS</span>
      `;
      vCards.appendChild(card);

      const mini = document.createElement("div");
      mini.className = "inline-metric-cell";
      mini.innerHTML = `<span class="inline-metric-k">${c.name}</span><span class="inline-metric-v" style="color:var(--ok)">PASS · ${c.kv[0][1]}</span>`;
      dockV.appendChild(mini);
    });

    // Artifacts gallery (clean uniform visual cards!)
    const arts = $("artifacts-wrap");
    arts.innerHTML = `
      <div class="art-card">
        <div class="art-preview">
          <svg viewBox="0 0 260 120" width="240" height="110">
            <ellipse cx="130" cy="60" rx="88" ry="38" fill="none" stroke="${pal[0]}" stroke-width="1.6"/>
            <path d="M72,60 C92,24 128,96 148,60 C168,24 196,92 174,60 C152,28 118,92 72,60 Z" fill="none" stroke="${pal[1]}" stroke-width="1.6"/>
            <circle cx="174" cy="60" r="3.5" fill="${pal[2]}"/>
            <circle cx="72" cy="60" r="3.5" fill="${pal[0]}"/>
          </svg>
        </div>
        <div class="art-meta">
          <span class="art-title">${activeScene === "3body" ? "3-Body Trajectory Render" : "LEO 500 km Trajectory"}</span>
          <span class="art-sub mono">plot_trajectory_3d · ${sc.runId}</span>
        </div>
      </div>
      <div class="art-card">
        <div class="art-preview">
          <div class="mono" style="text-align:center;">
            <div style="color:var(--ok);font-weight:600;font-size:13px;">VERIFIED · PASS 4/4</div>
            <div style="color:var(--ink-muted);font-size:11px;margin-top:6px;">${sc.verifyHash}</div>
          </div>
        </div>
        <div class="art-meta">
          <span class="art-title">Independent Verification Certificate</span>
          <span class="art-sub mono">verification_report · ${sc.runId}</span>
        </div>
      </div>
      <div class="art-card">
        <div class="art-preview">
          <div class="mono" style="font-size:10.5px;color:var(--ink-secondary);line-height:1.6;">
            ui.hsplit(<br>
            &nbsp;&nbsp;ui.viewport(hdr=True),<br>
            &nbsp;&nbsp;ui.graph("world_pos")<br>
            )
          </div>
        </div>
        <div class="art-meta">
          <span class="art-title">Elodin Native UI Schematic</span>
          <span class="art-sub mono">db_schematic.py · ${sc.runId}</span>
        </div>
      </div>
      <div class="art-card">
        <div class="art-preview">
          <div class="mono" style="text-align:center;">
            <div style="color:var(--ink-primary);font-size:12px;">Elodin Native Metal Viewport</div>
            <div style="color:var(--ink-muted);font-size:10.5px;margin-top:5px;">Click "Capture Metal 3D" to snapshot</div>
          </div>
        </div>
        <div class="art-meta">
          <span class="art-title">Native Metal 3D Capture</span>
          <span class="art-sub mono">native_editor_screenshot · ${sc.runId}</span>
        </div>
      </div>
    `;
  }

  /* ---------- Interactive HiDPI 3D Viewport Renderer ---------- */
  function project(p, cx, cy, scale) {
    const cyaw = Math.cos(state.cam.yaw), syaw = Math.sin(state.cam.yaw);
    const cp = Math.cos(state.cam.pitch), sp = Math.sin(state.cam.pitch);

    const x1 = p[0] * cyaw - p[1] * syaw;
    const y1 = p[0] * syaw + p[1] * cyaw;
    const z1 = p[2];

    const y2 = y1 * cp - z1 * sp;
    const z2 = y1 * sp + z1 * cp;

    const persp = 3.6 / (3.6 - y2 * 0.45);
    return [cx + x1 * scale * persp, cy - z2 * scale * persp, y2];
  }

  function draw3D(canvas) {
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(rect.width * dpr);
    const h = Math.round(rect.height * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    const cx = rect.width * 0.5;
    const cy = rect.height * 0.5;
    const scale = Math.min(rect.width, rect.height) * 0.34 * state.cam.zoom;

    const activeScene = state.scene === "empty" ? "3body" : state.scene;
    const pal = PALETTES[state.concept];

    // Subtle Reference Grid (for 3-body) or Wireframe Earth (for LEO)
    if (activeScene === "3body" && state.showGrid) {
      ctx.strokeStyle = pal.grid;
      ctx.lineWidth = 1;
      for (let g = -1.2; g <= 1.201; g += 0.3) {
        const a = project([g, -1.2, 0], cx, cy, scale);
        const b = project([g, 1.2, 0], cx, cy, scale);
        ctx.beginPath();
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
        ctx.stroke();

        const c = project([-1.2, g, 0], cx, cy, scale);
        const d = project([1.2, g, 0], cx, cy, scale);
        ctx.beginPath();
        ctx.moveTo(c[0], c[1]);
        ctx.lineTo(d[0], d[1]);
        ctx.stroke();
      }
    } else if (activeScene === "leo") {
      // Wireframe Earth sphere (R = 0.72 relative to orbit R = 1.0)
      const re = 0.72;
      ctx.strokeStyle = pal.earth;
      ctx.lineWidth = 1;
      for (let lat = -60; lat <= 60; lat += 30) {
        const lr = (lat * Math.PI) / 180;
        const rr = re * Math.cos(lr);
        const zz = re * Math.sin(lr);
        ctx.beginPath();
        for (let i = 0; i <= 48; i++) {
          const a = (i / 48) * Math.PI * 2;
          const p = project([rr * Math.cos(a), rr * Math.sin(a), zz], cx, cy, scale);
          if (i === 0) ctx.moveTo(p[0], p[1]);
          else ctx.lineTo(p[0], p[1]);
        }
        ctx.stroke();
      }
      for (let lon = 0; lon < 180; lon += 30) {
        const lr = (lon * Math.PI) / 180;
        ctx.beginPath();
        for (let i = 0; i <= 48; i++) {
          const a = (i / 48) * Math.PI * 2;
          const p = project([re * Math.cos(a) * Math.cos(lr), re * Math.cos(a) * Math.sin(lr), re * Math.sin(a)], cx, cy, scale);
          if (i === 0) ctx.moveTo(p[0], p[1]);
          else ctx.lineTo(p[0], p[1]);
        }
        ctx.stroke();
      }
    }

    // Small XYZ Axis Triad
    const origin = project([0, 0, 0], cx, cy, scale);
    const axes = [
      [[0.36, 0, 0], "X", pal.axis[0]],
      [[0, 0.36, 0], "Y", pal.axis[1]],
      [[0, 0, 0.36], "Z", pal.axis[2]],
    ];
    ctx.font = '10px "IBM Plex Mono", monospace';
    axes.forEach(([vec, lbl, col]) => {
      const ep = project(vec, cx, cy, scale);
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(origin[0], origin[1]);
      ctx.lineTo(ep[0], ep[1]);
      ctx.stroke();
      ctx.fillStyle = col;
      ctx.fillText(lbl, ep[0] + 3, ep[1] + 3);
    });

    // Draw Trajectories + Active Head Marker
    const tracks = TRACK_DATA[activeScene];
    const names = Object.keys(tracks);
    names.forEach((name, idx) => {
      if (state.hiddenEntities.has(name)) return;
      const pts = tracks[name];
      const col = pal.series[idx % pal.series.length];
      const headIdx = Math.max(1, Math.min(pts.length - 1, Math.round(state.progress * (pts.length - 1))));

      // Full orbit ghost path
      ctx.strokeStyle = col;
      ctx.globalAlpha = 0.22;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      pts.forEach((p, i) => {
        const pr = project(p, cx, cy, scale);
        if (i === 0) ctx.moveTo(pr[0], pr[1]);
        else ctx.lineTo(pr[0], pr[1]);
      });
      ctx.stroke();

      // Active traced path up to playhead
      ctx.globalAlpha = 0.95;
      ctx.lineWidth = 1.9;
      ctx.beginPath();
      for (let i = 0; i <= headIdx; i++) {
        const pr = project(pts[i], cx, cy, scale);
        if (i === 0) ctx.moveTo(pr[0], pr[1]);
        else ctx.lineTo(pr[0], pr[1]);
      }
      ctx.stroke();

      // Head marker
      const hp = project(pts[headIdx], cx, cy, scale);
      ctx.globalAlpha = 1;
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(hp[0], hp[1], 4.2, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = pal.label;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(hp[0], hp[1], 7, 0, Math.PI * 2);
      ctx.stroke();

      ctx.fillStyle = pal.label;
      ctx.font = '11px "IBM Plex Mono", monospace';
      ctx.fillText(name, hp[0] + 10, hp[1] + 4);
    });
    ctx.globalAlpha = 1;
  }

  /* ---------- Synchronized SVG Telemetry Plotter ---------- */
  function drawTelemetry() {
    const svg = $("telemetry-svg");
    if (!svg) return;
    const activeScene = state.scene === "empty" ? "3body" : state.scene;
    const sc = SCENES[activeScene];
    const pal = PALETTES[state.concept];
    const tracks = TRACK_DATA[activeScene];
    const firstEnt = Object.keys(tracks)[0];
    const pts = tracks[firstEnt];

    const W = 760, H = 190;
    const padL = 44, padR = 14, padT = 12, padB = 26;
    const pw = W - padL - padR;
    const ph = H - padT - padB;

    const toX = (i) => padL + (i / (pts.length - 1)) * pw;
    const toY = (v) => padT + ((1.15 - v) / 2.3) * ph;

    let markup = "";
    // Horizontal gridlines
    [-1.0, -0.5, 0.0, 0.5, 1.0].forEach((val) => {
      const y = toY(val).toFixed(1);
      markup += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${pal.grid}" stroke-width="1"/>`;
      markup += `<text x="${padL - 6}" y="${Number(y) + 3}" text-anchor="end" fill="#6b7280" font-size="10" font-family="IBM Plex Mono, monospace">${val.toFixed(1)}</text>`;
    });

    // X ticks
    for (let k = 0; k <= 4; k++) {
      const x = (padL + (k / 4) * pw).toFixed(1);
      const tv = ((k / 4) * sc.tMax).toFixed(sc.tMax > 100 ? 0 : 1);
      markup += `<text x="${x}" y="${H - 8}" text-anchor="middle" fill="#6b7280" font-size="10" font-family="IBM Plex Mono, monospace">${tv}s</text>`;
    }

    // 3 Axis traces (x, y, z)
    [0, 1, 2].forEach((axisIdx) => {
      const d = pts
        .map((p, i) => `${i === 0 ? "M" : "L"}${toX(i).toFixed(1)},${toY(p[axisIdx]).toFixed(1)}`)
        .join(" ");
      markup += `<path d="${d}" fill="none" stroke="${pal.series[axisIdx]}" stroke-width="1.65" opacity="0.92"/>`;
    });

    // Synced Playhead
    const px = (padL + state.progress * pw).toFixed(1);
    markup += `<line x1="${px}" y1="${padT}" x2="${px}" y2="${H - padB}" stroke="${pal.playhead}" stroke-width="1.2" stroke-dasharray="3 3"/>`;

    svg.innerHTML = markup;

    // Live channel readouts at playhead
    const hi = Math.max(0, Math.min(pts.length - 1, Math.round(state.progress * (pts.length - 1))));
    const cur = pts[hi];
    $("channel-readouts").innerHTML = ["x", "y", "z"]
      .map((ax, i) => `<span style="color:${pal.series[i]}">${ax}=${cur[i].toFixed(3)}</span>`)
      .join("");

    const tNow = state.progress * sc.tMax;
    $("scrub-time").textContent = `t = ${tNow.toFixed(sc.tMax > 100 ? 0 : 2)} s`;
  }

  /* ---------- Drawer ---------- */
  function renderDrawer() {
    $("nav-drawer").hidden = !state.drawerOpen;
    if (!state.drawerOpen) return;

    const titles = {
      threads: "Threads & Workspaces",
      runs: "Simulation Runs",
      files: "Workspace Files",
      checkpoints: "Checkpoints",
      knowledge: "Elodin v0.21.1 KB",
    };
    $("drawer-title").textContent = titles[state.drawerKind] || "Workspace";

    const body = $("drawer-body");
    body.innerHTML = `
      <div>
        <div class="drawer-group-label">Conversations</div>
        <button type="button" class="drawer-item${state.scene === "3body" ? " is-active" : ""}" data-drawer-scene="3body">
          <span class="drawer-item-title">3-Body Figure-Eight Choreography</span>
          <span class="drawer-item-meta mono">three_body_demo · PASS 4/4</span>
        </button>
        <button type="button" class="drawer-item${state.scene === "leo" ? " is-active" : ""}" data-drawer-scene="leo">
          <span class="drawer-item-title">500 km Circular LEO Audit</span>
          <span class="drawer-item-meta mono">default · $0.00126 · VERIFIED</span>
        </button>
      </div>
      <div>
        <div class="drawer-group-label">Simulation Runs</div>
        <div class="drawer-item">
          <span class="drawer-item-title mono">figure_eight_3body_71ae72</span>
          <span class="drawer-item-meta mono">0.71s · 34 comps · JIT 142ms</span>
        </div>
        <div class="drawer-item">
          <span class="drawer-item-title mono">leo_500km_774197</span>
          <span class="drawer-item-meta mono">0.51s · 10 comps · JIT 86ms</span>
        </div>
      </div>
    `;

    body.querySelectorAll("[data-drawer-scene]").forEach((btn) => {
      btn.addEventListener("click", () => setScene(btn.dataset.drawerScene));
    });
  }

  /* ---------- State Switchers ---------- */
  function setConcept(c) {
    state.concept = c;
    document.documentElement.dataset.concept = c;
    document.querySelectorAll("[data-set-concept]").forEach((b) => {
      const on = b.dataset.setConcept === c;
      b.classList.toggle("is-active", on);
      b.setAttribute("aria-selected", String(on));
    });
    // Reset chat pane inline width so each concept's ideal default proportion shines
    $("chat-pane").style.width = "";
    if (c === "canvas" && state.stageTab === "split") setStageTab("viewport");
    if (c === "foundry" && state.stageTab === "viewport") {
      // Keep viewport default unless user chose split
    }
    renderAll();
  }

  function setScene(s) {
    state.scene = s;
    state.hiddenEntities.clear();
    document.documentElement.dataset.scene = s;
    document.querySelectorAll("[data-set-scene]").forEach((b) => {
      b.classList.toggle("is-active", b.dataset.setScene === s);
    });
    renderAll();
  }

  function setStageTab(tab) {
    state.stageTab = tab;
    document.querySelectorAll("[data-stage-tab]").forEach((b) => {
      const on = b.dataset.stageTab === tab;
      b.classList.toggle("is-active", on);
      b.setAttribute("aria-selected", String(on));
    });
    document.querySelectorAll(".stage-view").forEach((v) => {
      v.classList.toggle("is-active", v.dataset.view === tab);
    });
    renderStageMeta();
    requestAnimationFrame(() => {
      draw3D($("canvas-3d"));
      draw3D($("canvas-3d-mini"));
      drawTelemetry();
    });
  }

  function renderAll() {
    renderHeader();
    renderChat();
    renderStageMeta();
    renderDrawer();
    requestAnimationFrame(() => {
      draw3D($("canvas-3d"));
      draw3D($("canvas-3d-mini"));
      drawTelemetry();
    });
  }

  /* ---------- Wire Controls & Interactions ---------- */
  function initInteractions() {
    // Concept switcher
    document.querySelectorAll("[data-set-concept]").forEach((b) => {
      b.addEventListener("click", () => setConcept(b.dataset.setConcept));
    });

    // Scene switcher
    document.querySelectorAll("[data-set-scene]").forEach((b) => {
      b.addEventListener("click", () => setScene(b.dataset.setScene));
    });

    // Starter cards on empty state
    document.querySelectorAll("[data-load-scene]").forEach((b) => {
      b.addEventListener("click", () => setScene(b.dataset.loadScene));
    });

    // Stage tabs
    document.querySelectorAll("[data-stage-tab]").forEach((b) => {
      b.addEventListener("click", () => setStageTab(b.dataset.stageTab));
    });

    // Lower dock subtabs (Lattice / Foundry)
    document.querySelectorAll("[data-dock]").forEach((b) => {
      b.addEventListener("click", () => {
        state.dockTab = b.dataset.dock;
        document.querySelectorAll("[data-dock]").forEach((x) => x.classList.toggle("is-active", x === b));
        document.querySelectorAll("[data-dock-panel]").forEach((p) => {
          p.classList.toggle("is-active", p.dataset.dockPanel === state.dockTab);
        });
      });
    });

    // Activity rail & drawer
    $("btn-drawer-toggle").addEventListener("click", () => {
      state.drawerOpen = !state.drawerOpen;
      renderDrawer();
      requestAnimationFrame(() => draw3D($("canvas-3d")));
    });
    $("btn-drawer-close").addEventListener("click", () => {
      state.drawerOpen = false;
      renderDrawer();
      requestAnimationFrame(() => draw3D($("canvas-3d")));
    });
    document.querySelectorAll(".rail-icon").forEach((ic) => {
      ic.addEventListener("click", () => {
        document.querySelectorAll(".rail-icon").forEach((x) => x.classList.remove("is-active"));
        ic.classList.add("is-active");
        state.drawerKind = ic.dataset.drawer;
        state.drawerOpen = true;
        renderDrawer();
      });
    });

    // New thread button -> shows empty welcome state
    $("btn-new-chat").addEventListener("click", () => setScene("empty"));

    // Model / Provider / Cap composer popover
    const popBtn = $("btn-model-popover");
    const pop = $("model-popover");
    popBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const open = pop.hidden;
      pop.hidden = !open;
      popBtn.setAttribute("aria-expanded", String(open));
    });
    document.addEventListener("click", (e) => {
      if (!pop.hidden && !pop.contains(e.target) && e.target !== popBtn) {
        pop.hidden = true;
        popBtn.setAttribute("aria-expanded", "false");
      }
    });

    const syncModelPill = () => {
      const custom = $("pop-custom").value.trim();
      $("active-model-label").textContent = custom || $("pop-model").value;
      $("active-cap-label").textContent = `· $${Number($("pop-cap").value || 0.25).toFixed(2)}`;
    };
    ["pop-provider", "pop-model", "pop-custom", "pop-cap"].forEach((id) => {
      $(id).addEventListener("input", syncModelPill);
      $(id).addEventListener("change", syncModelPill);
    });

    // Send live demo message
    const sendDemo = () => {
      const input = $("composer-input");
      const val = input.value.trim();
      if (!val) return;
      if (state.scene === "empty") setScene("3body");
      SCENES[state.scene].messages.push({
        role: "user",
        time: "now",
        text: val,
      });
      SCENES[state.scene].messages.push({
        role: "agent",
        time: "now",
        traceSummary: "Preview mode · simulated follow-up",
        traceMeta: "0.2s",
        steps: [{ name: "preview_mock", meta: "Interactive UI prototype — live Elodin backend connects here" }],
        prose: [
          `Queued follow-up in <strong>${state.concept.toUpperCase()}</strong> layout: <em>"${val}"</em>. Once we finalize the UI direction, this composer binds directly to <span class="inline-code">POST /api/tasks</span> and live SSE traces.`,
        ],
      });
      input.value = "";
      renderChat();
      $("chat-scroll").scrollTop = $("chat-scroll").scrollHeight;
    };
    $("btn-send").addEventListener("click", sendDemo);
    $("composer-input").addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
        e.preventDefault();
        sendDemo();
      }
    });

    // Studio review bar hide/restore (H key)
    const toggleStudioBar = (hide) => {
      $("studio-bar").classList.toggle("is-hidden", hide);
      document.body.classList.toggle("studio-hidden", hide);
      $("btn-restore-studio").hidden = !hide;
      requestAnimationFrame(() => draw3D($("canvas-3d")));
    };
    $("btn-toggle-studio").addEventListener("click", () => toggleStudioBar(true));
    $("btn-restore-studio").addEventListener("click", () => toggleStudioBar(false));
    document.addEventListener("keydown", (e) => {
      if (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT") return;
      if (e.key === "h" || e.key === "H") {
        toggleStudioBar(!$("studio-bar").classList.contains("is-hidden"));
      }
    });

    // Split handle drag resizing
    const handle = $("split-handle");
    let resizing = false;
    handle.addEventListener("pointerdown", (e) => {
      resizing = true;
      handle.classList.add("is-dragging");
      handle.setPointerCapture(e.pointerId);
    });
    handle.addEventListener("pointermove", (e) => {
      if (!resizing) return;
      const box = $("split-container").getBoundingClientRect();
      const pct = Math.max(28, Math.min(62, ((e.clientX - box.left) / box.width) * 100));
      $("chat-pane").style.width = `${pct.toFixed(1)}%`;
      draw3D($("canvas-3d"));
      draw3D($("canvas-3d-mini"));
    });
    handle.addEventListener("pointerup", () => {
      resizing = false;
      handle.classList.remove("is-dragging");
    });

    // 3D Canvas orbit & zoom
    const bind3D = (canvas) => {
      canvas.addEventListener("pointerdown", (e) => {
        state.dragging3d = true;
        state.dragStart = { x: e.clientX, y: e.clientY };
        canvas.setPointerCapture(e.pointerId);
      });
      canvas.addEventListener("pointermove", (e) => {
        if (!state.dragging3d) return;
        const dx = e.clientX - state.dragStart.x;
        const dy = e.clientY - state.dragStart.y;
        state.dragStart = { x: e.clientX, y: e.clientY };
        state.cam.yaw += dx * 0.008;
        state.cam.pitch = Math.max(-1.3, Math.min(1.3, state.cam.pitch + dy * 0.008));
        draw3D(canvas);
      });
      canvas.addEventListener("pointerup", () => {
        state.dragging3d = false;
      });
      canvas.addEventListener(
        "wheel",
        (e) => {
          e.preventDefault();
          state.cam.zoom = Math.max(0.55, Math.min(2.2, state.cam.zoom * (e.deltaY > 0 ? 0.94 : 1.06)));
          draw3D(canvas);
        },
        { passive: false }
      );
    };
    bind3D($("canvas-3d"));
    bind3D($("canvas-3d-mini"));

    $("btn-reset-cam").addEventListener("click", () => {
      state.cam = { yaw: 0.62, pitch: 0.56, zoom: 1.0 };
      draw3D($("canvas-3d"));
    });
    $("btn-toggle-grid").addEventListener("click", () => {
      state.showGrid = !state.showGrid;
      draw3D($("canvas-3d"));
    });
    $("btn-play").addEventListener("click", () => {
      state.playing = !state.playing;
      $("btn-play").textContent = state.playing ? "Pause" : "Play";
    });
    $("time-scrubber").addEventListener("input", (e) => {
      state.playing = false;
      $("btn-play").textContent = "Play";
      state.progress = Number(e.target.value) / 1000;
      draw3D($("canvas-3d"));
      draw3D($("canvas-3d-mini"));
      drawTelemetry();
    });

    window.addEventListener("resize", () => {
      draw3D($("canvas-3d"));
      draw3D($("canvas-3d-mini"));
    });
  }

  /* ---------- Gentle Real-Time Animation Loop ---------- */
  let lastTs = 0;
  function tick(ts) {
    if (lastTs && state.playing && state.scene !== "empty") {
      const dt = Math.min(0.05, (ts - lastTs) / 1000);
      state.progress = (state.progress + dt * 0.065) % 1;
      $("time-scrubber").value = String(Math.round(state.progress * 1000));
      draw3D($("canvas-3d"));
      draw3D($("canvas-3d-mini"));
      drawTelemetry();
    }
    lastTs = ts;
    requestAnimationFrame(tick);
  }

  /* ---------- Query Parameter Bootstrapping (for clean screenshots & direct links) ---------- */
  function applyQueryParams() {
    const q = new URLSearchParams(window.location.search);
    const concept = q.get("concept");
    const scene = q.get("scene");
    const tab = q.get("tab");
    const chrome = q.get("chrome");
    const animate = q.get("animate");

    if (animate === "0") {
      state.playing = false;
      $("btn-play").textContent = "Play";
    }
    if (chrome === "0") {
      $("studio-bar").classList.add("is-hidden");
      document.body.classList.add("studio-hidden");
      $("btn-restore-studio").hidden = true;
    }
    if (concept && ["canvas", "lattice", "foundry"].includes(concept)) {
      state.concept = concept;
      document.documentElement.dataset.concept = concept;
      document.querySelectorAll("[data-set-concept]").forEach((b) => {
        b.classList.toggle("is-active", b.dataset.setConcept === concept);
      });
    }
    if (scene && ["3body", "leo", "empty"].includes(scene)) {
      state.scene = scene;
      document.documentElement.dataset.scene = scene;
      document.querySelectorAll("[data-set-scene]").forEach((b) => {
        b.classList.toggle("is-active", b.dataset.setScene === scene);
      });
    }
    if (tab && ["viewport", "code", "verify", "split", "artifacts"].includes(tab)) {
      state.stageTab = tab;
      document.querySelectorAll("[data-stage-tab]").forEach((b) => {
        b.classList.toggle("is-active", b.dataset.stageTab === tab);
      });
      document.querySelectorAll(".stage-view").forEach((v) => {
        v.classList.toggle("is-active", v.dataset.view === tab);
      });
    }
  }

  initInteractions();
  applyQueryParams();
  renderAll();
  requestAnimationFrame(tick);
})();
