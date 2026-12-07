(() => {
  "use strict";

  const PALETTE = {
    series: ["#69b3bf", "#ff6f1e", "#88de9f"], // Authentic Elodin colors.rs: Turquoise, Pumpkin, Mint
    grid: "rgba(255, 251, 240, 0.055)",
    axis: ["#e94b14", "#88de9f", "#69b3bf"],
    label: "#f7f4ec",
    earth: "rgba(105, 179, 191, 0.17)",
    playhead: "rgba(255, 251, 240, 0.4)",
  };

  const FILES = {
    "3body": {
      main: {
        path: "main.py",
        name: "main.py",
        kind: "PY",
        lang: "Python",
        dirty: false,
        content: `import elodin as el
import jax.numpy as jnp
from physics.gravity import pairwise_gravity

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
)

sys = pairwise_gravity | el.six_dof(sys=pairwise_gravity, integrator=el.Integrator.Rk4)
world.run(sys, sim_time_step=TIME_STEP, max_ticks=960)`,
      },
      gravity: {
        path: "physics/gravity.py",
        name: "gravity.py",
        kind: "PY",
        lang: "Python",
        dirty: false,
        content: `"""Symplectic pairwise Newtonian gravity edge system."""
import elodin as el
import jax.numpy as jnp

G = 1.0
SOFTENING_EPS = 1e-9


@el.map
def pairwise_gravity(
    edge: el.Edge,
    p_a: el.WorldPos,
    p_b: el.WorldPos,
    m_b: el.Inertia,
) -> el.Force:
    r = p_b.linear() - p_a.linear()
    dist_sq = jnp.dot(r, r) + SOFTENING_EPS
    inv_r3 = dist_sq ** (-1.5)
    f = G * m_b.mass() * r * inv_r3
    return el.SpatialForce(linear=f)`,
      },
      schematic: {
        path: "runs/figure_eight_3body_71ae72/db_schematic.py",
        name: "db_schematic.py",
        kind: "SCH",
        lang: "Python (Schematic)",
        dirty: true,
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
      kdl: {
        path: "runs/figure_eight_3body_71ae72/layout.kdl",
        name: "layout.kdl",
        kind: "KDL",
        lang: "KDL Schematic",
        dirty: false,
        content: `// Declarative Elodin Editor workspace layout
tabs {
  viewport name="3D Choreography" show_grid=#true hdr=#true {
    pos "body_a.world_pos.translate(2.5, -3.5, 2.2)"
    look_at "body_a.world_pos"
  }
  graph "(body_a.world_pos, body_b.world_pos, body_c.world_pos)" name="Positions"
}`,
      },
      verification: {
        path: "artifacts/verification_figure_eight_3body_71ae72.json",
        name: "verification.json",
        kind: "JSON",
        lang: "JSON",
        dirty: false,
        content: `{
  "run_id": "figure_eight_3body_71ae72",
  "passed": true,
  "passed_checks": 4,
  "total_checks": 4,
  "evidence_hash": "8f4c12a9e3b0f184c92d3a701e56b9d2",
  "checks": [
    { "name": "finiteness", "passed": true, "nan_count": 0, "inf_count": 0 },
    { "name": "momentum_drift", "passed": true, "measured": 2.14e-13 },
    { "name": "energy_conservation", "passed": true, "rel_drift_pct": 0.0041 },
    { "name": "periodic_closure", "passed": true, "ticks": 961 }
  ]
}`,
      },
    },
    leo: {
      main: {
        path: "main.py",
        name: "main.py",
        kind: "PY",
        lang: "Python",
        dirty: false,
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
      schematic: {
        path: "runs/leo_500km_774197/db_schematic.py",
        name: "db_schematic.py",
        kind: "SCH",
        lang: "Python (Schematic)",
        dirty: false,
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
      verification: {
        path: "artifacts/verification_leo_500km_774197.json",
        name: "verification.json",
        kind: "JSON",
        lang: "JSON",
        dirty: false,
        content: `{
  "run_id": "leo_500km_774197",
  "passed": true,
  "passed_checks": 4,
  "total_checks": 4,
  "evidence_hash": "adef25d0b4e9c718a3f904b2d81e6c55",
  "checks": [
    { "name": "finiteness", "passed": true, "total_components": 8 },
    { "name": "orbital_eccentricity", "passed": true, "measured": 0.0 },
    { "name": "energy_drift", "passed": true, "rel_drift_pct": 7.19e-8 },
    { "name": "duration_ticks", "passed": true, "measured": 5701 }
  ]
}`,
      },
    },
  };

  const SCENES = {
    "3body": {
      workspace: "three_body_demo",
      runId: "figure_eight_3body_71ae72",
      chatTitle: "Three-Body Choreography",
      chatSub: "2 turns · 0.71s",
      ledger: "$5.18 / $40",
      stageStats: "18 streams · 3 bodies · 0.71s",
      hudName: "FIGURE_EIGHT_3BODY",
      hudMeta: "REF GRID · SPAN 1.784 · JIT 142ms",
      tMax: 8.0,
      entities: ["body_a", "body_b", "body_c"],
      signals: ["body_a.world_pos", "body_b.world_pos", "body_c.world_pos", "system.total_energy"],
      sha: "sha256:8f4c12a9e3b0",
      taskLabel: "task_9b2e41aa01 · openai / gpt-6-luna",
      kpis: [
        { k: "SPENT / CAP", v: "$0.0018 / $0.25" },
        { k: "JIT / WALL", v: "142ms / 0.71s" },
        { k: "STEPS", v: "4 / 16" },
        { k: "VERIFICATION", v: "PASS 4/4" },
      ],
      checks: [
        { name: "finiteness", type: "finiteness", kv: [["components", "34"], ["nan_count", "0"], ["inf_count", "0"]] },
        { name: "momentum_drift", type: "linear_momentum_max", kv: [["measured", "2.14e-13"], ["expected", "<= 1e-9"]] },
        { name: "energy_conservation", type: "energy_drift_max", kv: [["rel_drift_pct", "0.0041%"], ["limit", "<= 0.1%"]] },
        { name: "periodic_closure", type: "choreography_sym", kv: [["phase_offset", "T/3 synced"], ["ticks", "961"]] },
      ],
      messages: [
        {
          role: "user",
          text: "Build a 3-body gravitational choreography with three equal masses on a figure-eight periodic orbit for 8 seconds. Generate an Elodin native schematic and verify momentum and energy conservation.",
        },
        {
          role: "agent",
          traceSummary: "Built simulation · JIT 142ms · ran 0.71s · 4/4 checks passed",
          traceMeta: "4 steps · $0.0018",
          steps: [
            { fn: "sim_create_or_edit", meta: "main.py (3 bodies, RK4) · 210 ms" },
            { fn: "sim_run_headless", meta: "figure_eight_3body_71ae72 · 0.71 s · 34 comps" },
            { fn: "schematic_generate", meta: "db_schematic.py (3D viewport + telemetry)" },
            { fn: "verify_invariants", meta: "PASS 4/4 · sha256:8f4c12a9e3b0" },
          ],
          prose: [
            "Simulated the three-body choreography across <strong>8.0 s</strong> at 120 Hz (<span class=\"code-chip\">961 ticks</span>). All three bodies stay phase-locked on the periodic figure-eight manifold with <strong>0.0041%</strong> energy drift and <span class=\"code-chip\">2.14e-13</span> momentum residual.",
            "Orbit the 3D viewport on the right, isolate individual bodies in the HUD legend, or launch the generated layout in the native Metal Elodin Editor.",
          ],
          chips: [
            { kind: "PASS 4/4", label: "sha256:8f4c12a9", tab: "verify", verified: true },
            { kind: "3D", label: "figure_eight_3body_71ae72", tab: "viewport" },
            { kind: "SCH", label: "db_schematic.py", tab: "code", file: "schematic" },
          ],
        },
        {
          role: "user",
          text: "What happens if we perturb body_c's initial x-velocity by +2%? Explain before modifying my baseline.",
        },
        {
          role: "agent",
          prose: [
            "A <strong>+2% velocity perturbation</strong> on <span class=\"code-chip\">body_c</span> pushes the system outside the figure-eight stability basin after ~1.4 orbital periods, ejecting one body while the remaining pair collapses into an eccentric binary.",
            "Want me to fork this into a separate comparison run (<span class=\"code-chip\">figure_eight_perturbed</span>) so we can diff both runs side-by-side without touching your verified baseline?",
          ],
          chips: [
            { kind: "PY", label: "Inspect main.py", tab: "split", file: "main" },
          ],
        },
      ],
    },
    leo: {
      workspace: "default",
      runId: "leo_500km_774197",
      chatTitle: "500 km Circular LEO Audit",
      chatSub: "1 turn · 0.51s",
      ledger: "$5.22 / $40",
      stageStats: "10 streams · 1 body · 0.51s",
      hudName: "LEO_500KM_INCLINED",
      hudMeta: "INC 51.6° · ALT 500 KM · JIT 86ms",
      tMax: 5700.0,
      entities: ["sat"],
      signals: ["sat.world_pos", "sat.world_vel", "sat.specific_energy"],
      sha: "sha256:adef25d0b4e9",
      taskLabel: "task_c1f85bc3dd · openai / gpt-6-luna",
      kpis: [
        { k: "SPENT / CAP", v: "$0.00126 / $0.25" },
        { k: "INPUT TOKENS", v: "27,484 (80.5% cached)" },
        { k: "STEPS", v: "4 / 16" },
        { k: "WALL / JIT", v: "0.51s / 86ms" },
      ],
      checks: [
        { name: "finiteness", type: "finiteness", kv: [["total_components", "8"], ["nan_count", "0"], ["inf_count", "0"]] },
        { name: "orbital_eccentricity", type: "orbital_eccentricity_max", kv: [["measured", "0.0000"], ["expected", "<= 0.01"]] },
        { name: "energy_drift", type: "energy_drift_max", kv: [["rel_drift_pct", "7.19e-8%"], ["limit", "<= 0.1%"]] },
        { name: "duration_ticks", type: "min_ticks", kv: [["measured", "5701"], ["expected", ">= 5700"]] },
      ],
      messages: [
        {
          role: "user",
          text: "Simulate a 500 km circular LEO satellite (10 kg, 51.6 deg inclination, J2 off, 1 Hz for 5700 s), analyze orbital elements and energy conservation, render a 3D trajectory plot, and independently verify eccentricity < 0.01 and energy drift < 0.1%.",
        },
        {
          role: "agent",
          traceSummary: "4 steps · openai/gpt-6-luna · 80.5% prompt cache hit · PASS 4/4",
          traceMeta: "1.1s · $0.00126",
          steps: [
            { fn: "LLM_TURN #1", meta: "sim_create_or_edit · 1100 ms · $0.00010" },
            { fn: "sim_run_headless", meta: "leo_500km_774197 · 0.51 s · JIT 86 ms" },
            { fn: "analyze_orbit", meta: "e = 0.0000 · T = 5676.9 s · ΔE = 7.19e-8%" },
            { fn: "independent_verify", meta: "PASS 4/4 · sha256:adef25d0b4e9" },
          ],
          prose: [
            "Completed one full orbital revolution (<strong>5701 ticks</strong> at 1 Hz) for the 10 kg satellite at <strong>500 km altitude</strong> and <strong>51.6° inclination</strong> with J2 disabled.",
            "Independent verification against the recorded Elodin-DB confirms a circular orbit (<span class=\"code-chip\">e = 0.0000</span>, threshold &lt; 0.01) and specific energy drift of <span class=\"code-chip\">7.19 × 10⁻⁸ %</span> (threshold &lt; 0.1%).",
          ],
          chips: [
            { kind: "PASS 4/4", label: "sha256:adef25d0", tab: "verify", verified: true },
            { kind: "SPLIT", label: "3D + main.py", tab: "split", file: "main" },
            { kind: "SCH", label: "db_schematic.py", tab: "code", file: "schematic" },
          ],
        },
      ],
    },
  };

  const state = {
    scene: "3body",
    tab: "viewport",
    file: "schematic",
    openFiles: ["main", "schematic", "gravity", "verification"],
    dualCode: false,
    secondaryFile: "schematic",
    fileFilter: "",
    collapsedFolders: new Set(),
    drawerOpen: false,
    traceExpanded: false,
    modelPopoverOpen: false,
    ctxTags: [],
    hiddenEntities: new Set(),
    showGrid: true,
    playing: true,
    progress: 0.72,
    cam: { yaw: 0.62, pitch: 0.56, zoom: 1.0 },
    dragging3d: false,
    dragStart: { x: 0, y: 0 },
  };

  const $ = (id) => document.getElementById(id);

  function sample3Body(n = 360) {
    const tracks = { body_a: [], body_b: [], body_c: [] };
    for (let i = 0; i <= n; i++) {
      const th = (i / n) * Math.PI * 2;
      tracks.body_a.push([0.92 * Math.cos(th), 0.88 * Math.sin(th), 0.04 * Math.sin(2 * th)]);
      tracks.body_b.push([
        0.58 * Math.cos(th) + 0.16 * Math.cos(3 * th),
        0.52 * Math.sin(th) - 0.18 * Math.sin(3 * th),
        0.08 * Math.sin(2 * th + 0.4),
      ]);
      tracks.body_c.push([
        -0.58 * Math.cos(th + 0.5) - 0.15 * Math.cos(3 * th),
        -0.54 * Math.sin(th + 0.5) + 0.17 * Math.sin(3 * th),
        -0.08 * Math.sin(2 * th + Math.PI + 0.4),
      ]);
    }
    return tracks;
  }

  function sampleLeo(n = 360) {
    const inc = (51.6 * Math.PI) / 180;
    const pts = [];
    for (let i = 0; i <= n; i++) {
      const th = (i / n) * Math.PI * 2;
      pts.push([Math.cos(th), Math.sin(th) * Math.cos(inc), Math.sin(th) * Math.sin(inc)]);
    }
    return { sat: pts };
  }

  const TRACKS = { "3body": sample3Body(), leo: sampleLeo() };

  function renderCode(el, src) {
    el.textContent = "";
    const kwRe = /\b(import|from|as|def|return|True|False|None)\b/;
    src.split("\n").forEach((line, idx) => {
      const row = document.createElement("div");
      row.className = "code-ln-row";
      const num = document.createElement("span");
      num.className = "code-num";
      num.textContent = String(idx + 1);
      const code = document.createElement("span");
      code.className = "code-src";

      const tr = line.trim();
      if (tr.startsWith("#") || tr.startsWith('"""')) {
        const s = document.createElement("span");
        s.className = "t-com";
        s.textContent = line;
        code.appendChild(s);
      } else {
        const parts = line.split(/("[^"]*"|\b\d+(?:_\d+)*(?:\.\d+)?(?:e[+-]?\d+)?\b|\b(?:import|from|as|def|return|True|False|None)\b)/g);
        parts.forEach((p) => {
          if (!p) return;
          const s = document.createElement("span");
          if (p.startsWith('"') && p.endsWith('"')) s.className = "t-str";
          else if (/^\d/.test(p)) s.className = "t-num";
          else if (kwRe.test(p)) s.className = "t-kw";
          s.textContent = p;
          code.appendChild(s);
        });
      }
      row.append(num, code);
      el.appendChild(row);
    });
  }

  function renderChat() {
    const isEmpty = state.scene === "empty";
    $("welcome-stage").hidden = !isEmpty;
    $("chat-scroll").hidden = isEmpty;

    const active = SCENES[isEmpty ? "3body" : state.scene];
    $("ws-label").textContent = isEmpty ? "new_workspace" : active.workspace;
    $("ledger-text").textContent = active.ledger;
    $("chat-title").textContent = active.chatTitle;
    $("chat-sub").textContent = active.chatSub;

    // Optional @ Context pills when user attaches context
    const ctxRow = $("composer-ctx-row");
    ctxRow.textContent = "";
    state.ctxTags.forEach((tag) => {
      const el = document.createElement("span");
      el.className = "ctx-pill";
      el.innerHTML = `<span>${tag}</span><button type="button" aria-label="Remove">×</button>`;
      el.querySelector("button").addEventListener("click", () => {
        state.ctxTags = state.ctxTags.filter((x) => x !== tag);
        renderChat();
      });
      ctxRow.appendChild(el);
    });

    if (isEmpty) return;

    const stream = $("chat-stream");
    stream.textContent = "";
    active.messages.forEach((m) => {
      if (m.role === "user") {
        const row = document.createElement("div");
        row.className = "msg-user";
        const b = document.createElement("div");
        b.className = "user-bubble";
        b.textContent = m.text;
        row.appendChild(b);
        stream.appendChild(row);
      } else {
        const row = document.createElement("div");
        row.className = "msg-agent";

        if (m.traceSummary && m.steps) {
          const det = document.createElement("details");
          det.className = "trace-block";
          if (state.traceExpanded) det.open = true;
          det.innerHTML = `
            <summary>
              <span class="trace-left"><span class="trace-arrow">▸</span><span>${m.traceSummary}</span></span>
              <span class="trace-right">${m.traceMeta}</span>
            </summary>
            <div class="trace-list">
              ${m.steps.map((s) => `<div class="trace-row"><span class="trace-fn">${s.fn}</span><span class="trace-meta">${s.meta}</span></div>`).join("")}
            </div>
          `;
          row.appendChild(det);
        }

        const prose = document.createElement("div");
        prose.className = "agent-text";
        m.prose.forEach((p) => {
          const pel = document.createElement("p");
          pel.innerHTML = p;
          prose.appendChild(pel);
        });
        row.appendChild(prose);

        if (m.chips && m.chips.length) {
          const crow = document.createElement("div");
          crow.className = "turn-chips";
          m.chips.forEach((ch) => {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = `turn-chip${ch.verified ? " is-verified" : ""}`;
            btn.innerHTML = `<span class="chip-tag${ch.verified ? " chip-tag-mint" : ""}">${ch.kind}</span><span class="${ch.verified ? "chip-sha" : ""}">${ch.label}</span>`;
            btn.addEventListener("click", () => {
              if (ch.file) state.file = ch.file;
              setTab(ch.tab);
            });
            crow.appendChild(btn);
          });
          row.appendChild(crow);
        }

        stream.appendChild(row);
      }
    });
  }

  function renderStage() {
    const key = state.scene === "empty" ? "3body" : state.scene;
    const sc = SCENES[key];
    const files = FILES[key];

    $("stage-stats").textContent = sc.stageStats;
    $("hud-name").textContent = sc.hudName;
    $("hud-meta").textContent = sc.hudMeta;
    $("split-hud-name").textContent = sc.hudName;
    $("split-hud-meta").textContent = sc.stageStats;

    // Signal select
    const sel = $("signal-select");
    sel.textContent = "";
    sc.signals.forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s;
      opt.textContent = s;
      sel.appendChild(opt);
    });

    // Entity legend
    const erow = $("entity-row");
    erow.textContent = "";
    sc.entities.forEach((name, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `entity-pill${state.hiddenEntities.has(name) ? " is-off" : ""}`;
      btn.innerHTML = `<span class="entity-dot" style="background:${PALETTE.series[idx % 3]}"></span><span>${name}</span>`;
      btn.addEventListener("click", () => {
        if (state.hiddenEntities.has(name)) state.hiddenEntities.delete(name);
        else state.hiddenEntities.add(name);
        renderStage();
        draw3D($("canvas-main"));
      });
      erow.appendChild(btn);
    });

    // Multi-file Code IDE: hierarchical folder tree + open tabs + optional dual split
    renderCodeIDE(key, sc, files);

    const splitFile = files[state.file === "schematic" && state.tab === "split" ? "main" : state.file] || files.main;
    $("split-kind").textContent = splitFile.kind;
    $("split-path").textContent = splitFile.path;
    $("btn-split-switch-file").textContent = splitFile.kind === "PY" ? "db_schematic.py" : "main.py";
    renderCode($("split-code"), splitFile.content);

    // Verification page
    $("verify-sha").textContent = sc.sha;
    $("verify-model").textContent = sc.taskLabel;
    $("kpi-strip").innerHTML = sc.kpis
      .map((x) => `<div class="kpi-cell"><span class="kpi-k">${x.k}</span><span class="kpi-v">${x.v}</span></div>`)
      .join("");
    $("checks-list").innerHTML = sc.checks
      .map(
        (c) => `
      <div class="check-card">
        <div>
          <div class="check-name">${c.name}</div>
          <div class="check-type">${c.type}</div>
        </div>
        <div class="check-kvs">
          ${c.kv.map(([k, v]) => `<span class="check-kv">${k}: <strong>${v}</strong></span>`).join("")}
        </div>
        <span class="pass-tag">PASS</span>
      </div>`
      )
      .join("");

    // Artifacts gallery
    $("artifacts-grid").innerHTML = `
      <div class="art-card">
        <div class="art-thumb">
          <svg viewBox="0 0 260 120" width="236" height="108">
            <ellipse cx="130" cy="60" rx="88" ry="38" fill="none" stroke="${PALETTE.series[0]}" stroke-width="1.6"/>
            <path d="M72,60 C92,24 128,96 148,60 C168,24 196,92 174,60 C152,28 118,92 72,60 Z" fill="none" stroke="${PALETTE.series[1]}" stroke-width="1.6"/>
            <circle cx="174" cy="60" r="3.5" fill="${PALETTE.series[2]}"/>
            <circle cx="72" cy="60" r="3.5" fill="${PALETTE.series[0]}"/>
          </svg>
        </div>
        <div class="art-info">
          <span class="art-title">${key === "3body" ? "3-Body Trajectory Render" : "LEO 500 km Trajectory"}</span>
          <span class="art-sub mono">plot_trajectory_3d · ${sc.runId}</span>
        </div>
      </div>
      <div class="art-card">
        <div class="art-thumb">
          <div class="mono" style="text-align:center;">
            <div style="color:var(--mint);font-weight:600;font-size:13px;">VERIFIED · PASS 4/4</div>
            <div style="color:var(--ink-muted);font-size:11px;margin-top:6px;">${sc.sha}</div>
          </div>
        </div>
        <div class="art-info">
          <span class="art-title">Verification Certificate</span>
          <span class="art-sub mono">verification_report · ${sc.runId}</span>
        </div>
      </div>
      <div class="art-card">
        <div class="art-thumb">
          <div class="mono" style="font-size:10.5px;color:var(--ink-secondary);line-height:1.6;">
            ui.hsplit(<br>&nbsp;&nbsp;ui.viewport(hdr=True),<br>&nbsp;&nbsp;ui.graph("world_pos")<br>)
          </div>
        </div>
        <div class="art-info">
          <span class="art-title">Elodin Native Schematic</span>
          <span class="art-sub mono">db_schematic.py · ${sc.runId}</span>
        </div>
      </div>
      <div class="art-card">
        <div class="art-thumb">
          <div class="mono" style="text-align:center;">
            <div style="color:var(--ink-primary);font-size:12px;">Native Metal 3D Render</div>
            <div style="color:var(--ink-muted);font-size:10.5px;margin-top:5px;">Use "Capture Metal 3D" for native snapshot</div>
          </div>
        </div>
        <div class="art-info">
          <span class="art-title">Elodin Native Metal Capture</span>
          <span class="art-sub mono">native_editor_screenshot · ${sc.runId}</span>
        </div>
      </div>
    `;
  }

  /* ---------- Multi-File Folder Tree + Open Tabs IDE ---------- */
  function buildFolderTree(filesMap) {
    const root = { dirs: {}, files: [] };
    for (const [key, f] of Object.entries(filesMap)) {
      if (state.fileFilter && !f.path.toLowerCase().includes(state.fileFilter.toLowerCase())) continue;
      const parts = f.path.split("/");
      let node = root;
      for (let i = 0; i < parts.length - 1; i++) {
        const seg = parts[i];
        if (!node.dirs[seg]) node.dirs[seg] = { dirs: {}, files: [] };
        node = node.dirs[seg];
      }
      node.files.push({ key, ...f });
    }
    return root;
  }

  function renderTreeNode(container, node, prefix = "") {
    const dirNames = Object.keys(node.dirs).sort();
    dirNames.forEach((dname) => {
      const fullPath = prefix ? `${prefix}/${dname}` : dname;
      const collapsed = state.collapsedFolders.has(fullPath);
      const wrap = document.createElement("div");
      wrap.className = "tree-folder";

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "tree-folder-btn";
      btn.innerHTML = `<span class="tree-caret">${collapsed ? "▸" : "▾"}</span><span>${dname}/</span>`;
      btn.addEventListener("click", () => {
        if (state.collapsedFolders.has(fullPath)) state.collapsedFolders.delete(fullPath);
        else state.collapsedFolders.add(fullPath);
        renderStage();
      });
      wrap.appendChild(btn);

      if (!collapsed) {
        const ch = document.createElement("div");
        ch.className = "tree-folder-children";
        renderTreeNode(ch, node.dirs[dname], fullPath);
        wrap.appendChild(ch);
      }
      container.appendChild(wrap);
    });

    node.files.forEach((f) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `tree-file-btn${state.file === f.key ? " is-active" : ""}`;
      const badgeCls =
        f.kind === "SCH"
          ? "tree-badge-sch"
          : f.kind === "KDL"
            ? "tree-badge-kdl"
            : f.kind === "JSON"
              ? "tree-badge-json"
              : "tree-badge-py";
      btn.innerHTML = `<span class="tree-file-name">${f.name}</span><span class="tree-badge ${badgeCls}">${f.kind}</span>`;
      btn.addEventListener("click", () => openFileInIDE(f.key));
      container.appendChild(btn);
    });
  }

  function openFileInIDE(fileKey) {
    const key = state.scene === "empty" ? "3body" : state.scene;
    const files = FILES[key];
    if (!files[fileKey]) return;
    if (!state.openFiles.includes(fileKey)) state.openFiles.push(fileKey);
    state.file = fileKey;
    renderStage();
  }

  function renderCodeIDE(sceneKey, sc, files) {
    $("ide-root-folder").textContent = sc.workspace.toUpperCase();

    // Ensure openFiles only contains valid keys for this workspace
    state.openFiles = state.openFiles.filter((k) => Boolean(files[k]));
    if (state.openFiles.length === 0) state.openFiles = Object.keys(files).slice(0, 3);
    if (!files[state.file]) state.file = state.openFiles[0];

    // 1. Hierarchical Folder Tree
    const treeEl = $("ide-folder-tree");
    treeEl.textContent = "";
    const treeData = buildFolderTree(files);
    renderTreeNode(treeEl, treeData);

    // 2. Open File Tabs Strip
    const tabsEl = $("ide-open-tabs");
    tabsEl.textContent = "";
    state.openFiles.forEach((fk) => {
      const f = files[fk];
      const tab = document.createElement("button");
      tab.type = "button";
      tab.role = "tab";
      tab.className = `open-tab${state.file === fk ? " is-active" : ""}`;
      tab.innerHTML = `
        <span>${f.name}</span>
        ${f.dirty ? '<span class="tab-dirty-dot" title="Unsaved changes"></span>' : ""}
        <span class="open-tab-close" data-close-tab="${fk}" aria-label="Close ${f.name}">×</span>
      `;
      tab.addEventListener("click", (e) => {
        if (e.target.dataset.closeTab) {
          e.stopPropagation();
          if (state.openFiles.length > 1) {
            state.openFiles = state.openFiles.filter((x) => x !== fk);
            if (state.file === fk) state.file = state.openFiles[0];
            renderStage();
          }
          return;
        }
        state.file = fk;
        renderStage();
      });
      tabsEl.appendChild(tab);
    });

    // 3. Breadcrumb & Primary Code Surface
    const cur = files[state.file];
    const segs = [sc.workspace, ...cur.path.split("/")];
    $("ide-breadcrumb").innerHTML = segs
      .map((s, idx) => (idx === segs.length - 1 ? `<span class="crumb-file">${s}</span>` : `<span>${s}</span><span>›</span>`))
      .join("");
    renderCode($("full-code"), cur.content);

    // 4. Optional Side-by-Side Secondary Editor
    const secPane = $("ide-secondary-pane");
    const dualBtn = $("btn-toggle-dual-code");
    secPane.hidden = !state.dualCode;
    dualBtn.setAttribute("aria-pressed", String(state.dualCode));
    if (state.dualCode) {
      const secKey = files[state.secondaryFile] && state.secondaryFile !== state.file
        ? state.secondaryFile
        : Object.keys(files).find((k) => k !== state.file) || state.file;
      const secFile = files[secKey];
      $("secondary-file-label").textContent = secFile.path;
      renderCode($("secondary-code"), secFile.content);
    }

    // 5. Status Bar
    const lineCount = cur.content.split("\n").length;
    $("ide-status-left").textContent = `${cur.lang} · UTF-8 · ${lineCount} lines`;
    $("ide-status-right").textContent = cur.dirty ? "Modified · ⌘S to save" : "Synced with workspace";
  }

  /* ---------- 3D Canvas Projection & Drawing ---------- */
  function project(p, cx, cy, scale) {
    const cyaw = Math.cos(state.cam.yaw), syaw = Math.sin(state.cam.yaw);
    const cp = Math.cos(state.cam.pitch), sp = Math.sin(state.cam.pitch);
    const x1 = p[0] * cyaw - p[1] * syaw;
    const y1 = p[0] * syaw + p[1] * cyaw;
    const z1 = p[2];
    const y2 = y1 * cp - z1 * sp;
    const z2 = y1 * sp + z1 * cp;
    const persp = 3.6 / (3.6 - y2 * 0.45);
    return [cx + x1 * scale * persp, cy - z2 * scale * persp];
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
    const cy = rect.height * 0.48;
    const scale = Math.min(rect.width, rect.height) * 0.35 * state.cam.zoom;
    const key = state.scene === "empty" ? "3body" : state.scene;

    if (key === "3body" && state.showGrid) {
      ctx.strokeStyle = PALETTE.grid;
      ctx.lineWidth = 1;
      for (let g = -1.2; g <= 1.201; g += 0.3) {
        const a = project([g, -1.2, 0], cx, cy, scale);
        const b = project([g, 1.2, 0], cx, cy, scale);
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
        const c = project([-1.2, g, 0], cx, cy, scale);
        const d = project([1.2, g, 0], cx, cy, scale);
        ctx.beginPath(); ctx.moveTo(c[0], c[1]); ctx.lineTo(d[0], d[1]); ctx.stroke();
      }
    } else if (key === "leo") {
      const re = 0.72;
      ctx.strokeStyle = PALETTE.earth;
      ctx.lineWidth = 1;
      for (let lat = -60; lat <= 60; lat += 30) {
        const lr = (lat * Math.PI) / 180;
        const rr = re * Math.cos(lr), zz = re * Math.sin(lr);
        ctx.beginPath();
        for (let i = 0; i <= 48; i++) {
          const a = (i / 48) * Math.PI * 2;
          const p = project([rr * Math.cos(a), rr * Math.sin(a), zz], cx, cy, scale);
          if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
        }
        ctx.stroke();
      }
      for (let lon = 0; lon < 180; lon += 30) {
        const lr = (lon * Math.PI) / 180;
        ctx.beginPath();
        for (let i = 0; i <= 48; i++) {
          const a = (i / 48) * Math.PI * 2;
          const p = project([re * Math.cos(a) * Math.cos(lr), re * Math.cos(a) * Math.sin(lr), re * Math.sin(a)], cx, cy, scale);
          if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
        }
        ctx.stroke();
      }
    }

    // XYZ triad
    const o = project([0, 0, 0], cx, cy, scale);
    ctx.font = '10px "IBM Plex Mono", monospace';
    [
      [[0.36, 0, 0], "X", PALETTE.axis[0]],
      [[0, 0.36, 0], "Y", PALETTE.axis[1]],
      [[0, 0, 0.36], "Z", PALETTE.axis[2]],
    ].forEach(([v, lbl, col]) => {
      const ep = project(v, cx, cy, scale);
      ctx.strokeStyle = col; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(ep[0], ep[1]); ctx.stroke();
      ctx.fillStyle = col; ctx.fillText(lbl, ep[0] + 3, ep[1] + 3);
    });

    const tracks = TRACKS[key];
    Object.keys(tracks).forEach((name, idx) => {
      if (state.hiddenEntities.has(name)) return;
      const pts = tracks[name];
      const col = PALETTE.series[idx % 3];
      const hi = Math.max(1, Math.min(pts.length - 1, Math.round(state.progress * (pts.length - 1))));

      ctx.strokeStyle = col;
      ctx.globalAlpha = 0.22;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      pts.forEach((p, i) => {
        const pr = project(p, cx, cy, scale);
        if (i === 0) ctx.moveTo(pr[0], pr[1]); else ctx.lineTo(pr[0], pr[1]);
      });
      ctx.stroke();

      ctx.globalAlpha = 0.96;
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      for (let i = 0; i <= hi; i++) {
        const pr = project(pts[i], cx, cy, scale);
        if (i === 0) ctx.moveTo(pr[0], pr[1]); else ctx.lineTo(pr[0], pr[1]);
      }
      ctx.stroke();

      const hp = project(pts[hi], cx, cy, scale);
      ctx.globalAlpha = 1;
      ctx.fillStyle = col;
      ctx.beginPath(); ctx.arc(hp[0], hp[1], 4.2, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = PALETTE.label; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(hp[0], hp[1], 7, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = PALETTE.label;
      ctx.font = '11px "IBM Plex Mono", monospace';
      ctx.fillText(name, hp[0] + 10, hp[1] + 4);
    });
    ctx.globalAlpha = 1;
  }

  /* ---------- Synchronized SVG Telemetry ---------- */
  function drawTelemetry() {
    const svg = $("telem-svg");
    if (!svg) return;
    const key = state.scene === "empty" ? "3body" : state.scene;
    const sc = SCENES[key];
    const tracks = TRACKS[key];
    const pts = tracks[Object.keys(tracks)[0]];

    const W = 760, H = 200;
    const padL = 44, padR = 14, padT = 14, padB = 34;
    const pw = W - padL - padR;
    const ph = H - padT - padB;
    const toX = (i) => padL + (i / (pts.length - 1)) * pw;
    const toY = (v) => padT + ((1.12 - v) / 2.24) * ph;

    let out = "";
    [-1.0, -0.5, 0.0, 0.5, 1.0].forEach((val) => {
      const y = toY(val).toFixed(1);
      out += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${PALETTE.grid}" stroke-width="1"/>`;
      out += `<text x="${padL - 7}" y="${Number(y) + 3}" text-anchor="end" fill="#827e76" font-size="10.5" font-family="IBM Plex Mono, monospace">${val.toFixed(1)}</text>`;
    });

    for (let k = 0; k <= 4; k++) {
      const x = (padL + (k / 4) * pw).toFixed(1);
      const tv = ((k / 4) * sc.tMax).toFixed(sc.tMax > 100 ? 0 : 1);
      out += `<text x="${x}" y="${H - 12}" text-anchor="middle" fill="#827e76" font-size="10.5" font-family="IBM Plex Mono, monospace">${tv}s</text>`;
    }

    [0, 1, 2].forEach((ax) => {
      const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${toX(i).toFixed(1)},${toY(p[ax]).toFixed(1)}`).join(" ");
      out += `<path d="${d}" fill="none" stroke="${PALETTE.series[ax]}" stroke-width="1.75" opacity="0.94"/>`;
    });

    const px = (padL + state.progress * pw).toFixed(1);
    out += `<line x1="${px}" y1="${padT}" x2="${px}" y2="${H - padB}" stroke="${PALETTE.playhead}" stroke-width="1.2" stroke-dasharray="3 3"/>`;
    svg.innerHTML = out;

    const hi = Math.max(0, Math.min(pts.length - 1, Math.round(state.progress * (pts.length - 1))));
    const cur = pts[hi];
    $("telem-readouts").innerHTML = ["x", "y", "z"]
      .map((ax, i) => `<span style="color:${PALETTE.series[i]}">${ax}=${cur[i].toFixed(3)}</span>`)
      .join("");
    $("scrub-val").textContent = `t = ${(state.progress * sc.tMax).toFixed(sc.tMax > 100 ? 0 : 2)} s`;
  }

  /* ---------- State Helpers ---------- */
  function setScene(s) {
    state.scene = s;
    state.hiddenEntities.clear();
    document.documentElement.dataset.scene = s;
    renderAll();
  }

  function setTab(t) {
    state.tab = t;
    document.querySelectorAll("[data-tab]").forEach((b) => {
      const on = b.dataset.tab === t;
      b.classList.toggle("is-active", on);
      b.setAttribute("aria-selected", String(on));
    });
    document.querySelectorAll("[data-view]").forEach((v) => {
      v.classList.toggle("is-active", v.dataset.view === t);
    });
    renderStage();
    requestAnimationFrame(() => {
      draw3D($("canvas-main"));
      draw3D($("canvas-split"));
      drawTelemetry();
    });
  }

  function setDrawer(open) {
    state.drawerOpen = open;
    $("nav-drawer").hidden = !open;
    document.body.classList.toggle("drawer-open", open);
    $("btn-toggle-drawer").setAttribute("aria-expanded", String(open));
    requestAnimationFrame(() => {
      draw3D($("canvas-main"));
      draw3D($("canvas-split"));
    });
  }

  function setModelPopover(open) {
    state.modelPopoverOpen = open;
    $("model-popover").hidden = !open;
    $("btn-model-menu").setAttribute("aria-expanded", String(open));
  }

  function applyPreset(p) {
    document.querySelectorAll("[data-preset]").forEach((b) => b.classList.toggle("is-active", b.dataset.preset === p));
    state.traceExpanded = false;
    state.ctxTags = [];
    state.dualCode = false;
    state.fileFilter = "";
    if ($("ide-file-filter")) $("ide-file-filter").value = "";
    setModelPopover(false);
    setDrawer(false);

    if (p === "empty") {
      setScene("empty");
    } else if (p === "3body") {
      state.file = "schematic";
      setScene("3body");
      setTab("viewport");
    } else if (p === "leo-split") {
      state.traceExpanded = true;
      state.file = "main";
      state.ctxTags = ["@leo_500km_774197", "@main.py"];
      setScene("leo");
      setTab("split");
    } else if (p === "code-ide" || p === "code-drawer") {
      state.openFiles = ["main", "schematic", "gravity"];
      state.file = "schematic";
      state.dualCode = false;
      setScene("3body");
      setTab("code");
    } else if (p === "code-dual") {
      state.openFiles = ["main", "schematic", "gravity"];
      state.file = "main";
      state.secondaryFile = "schematic";
      state.dualCode = true;
      setScene("3body");
      setTab("code");
    } else if (p === "verify-pop") {
      setScene("leo");
      setTab("verify");
      setModelPopover(true);
    }
  }

  function renderAll() {
    renderChat();
    renderStage();
    requestAnimationFrame(() => {
      draw3D($("canvas-main"));
      draw3D($("canvas-split"));
      drawTelemetry();
    });
  }

  /* ---------- Event Wiring ---------- */
  function init() {
    document.querySelectorAll("[data-preset]").forEach((b) => {
      b.addEventListener("click", () => applyPreset(b.dataset.preset));
    });
    document.querySelectorAll("[data-start-scene]").forEach((b) => {
      b.addEventListener("click", () => {
        setScene(b.dataset.startScene);
        setTab("viewport");
      });
    });
    document.querySelectorAll("[data-tab]").forEach((b) => {
      b.addEventListener("click", () => setTab(b.dataset.tab));
    });
    document.querySelectorAll("[data-jump-tab]").forEach((b) => {
      b.addEventListener("click", () => setTab(b.dataset.jumpTab));
    });
    document.querySelectorAll("[data-nav-scene]").forEach((b) => {
      b.addEventListener("click", () => setScene(b.dataset.navScene));
    });
    document.querySelectorAll("[data-open-file]").forEach((b) => {
      b.addEventListener("click", () => {
        state.file = b.dataset.openFile;
        setTab("code");
      });
    });
    document.querySelectorAll("[data-open-tab]").forEach((b) => {
      b.addEventListener("click", () => setTab(b.dataset.openTab));
    });

    $("btn-toggle-drawer").addEventListener("click", () => setDrawer(!state.drawerOpen));
    $("btn-close-drawer").addEventListener("click", () => setDrawer(false));
    $("btn-new-thread").addEventListener("click", () => setScene("empty"));

    $("btn-model-menu").addEventListener("click", (e) => {
      e.stopPropagation();
      setModelPopover(!state.modelPopoverOpen);
    });
    document.addEventListener("click", (e) => {
      if (state.modelPopoverOpen && !$("model-popover").contains(e.target) && e.target !== $("btn-model-menu")) {
        setModelPopover(false);
      }
    });

    const syncChip = () => {
      const custom = $("pop-custom").value.trim();
      $("chip-model-name").textContent = custom || $("pop-model").value;
      $("chip-cap-val").textContent = `· $${Number($("pop-cap").value || 0.25).toFixed(2)}`;
    };
    ["pop-provider", "pop-model", "pop-custom", "pop-cap"].forEach((id) => {
      $(id).addEventListener("input", syncChip);
      $(id).addEventListener("change", syncChip);
    });

    $("btn-add-ctx").addEventListener("click", () => {
      const key = state.scene === "empty" ? "3body" : state.scene;
      const tag = `@${SCENES[key].runId}`;
      if (!state.ctxTags.includes(tag)) {
        state.ctxTags.push(tag);
        renderChat();
      }
    });

    $("btn-split-switch-file").addEventListener("click", () => {
      state.file = state.file === "main" ? "schematic" : "main";
      renderStage();
    });

    $("btn-toggle-dual-code").addEventListener("click", () => {
      state.dualCode = !state.dualCode;
      renderStage();
    });
    $("btn-close-dual").addEventListener("click", () => {
      state.dualCode = false;
      renderStage();
    });
    $("ide-file-filter").addEventListener("input", (e) => {
      state.fileFilter = e.target.value;
      renderStage();
    });

    const sendDemo = () => {
      const val = $("composer-input").value.trim();
      if (!val) return;
      if (state.scene === "empty") setScene("3body");
      SCENES[state.scene].messages.push({ role: "user", text: val });
      SCENES[state.scene].messages.push({
        role: "agent",
        traceSummary: "Preview mode · interactive flow check",
        traceMeta: "0.2s",
        steps: [{ fn: "preview_ready", meta: "Live Elodin Workbench backend connects here on implementation" }],
        prose: [`Received <em>"${val}"</em> in the Final Hybrid layout. Ready to build this directly into <span class="code-chip">elodin_workbench/ui/</span> once approved.`],
      });
      $("composer-input").value = "";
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

    // Review bar toggle
    const toggleReview = (hide) => {
      $("review-bar").classList.toggle("is-hidden", hide);
      document.body.classList.toggle("review-hidden", hide);
      $("btn-restore-review").hidden = !hide;
      requestAnimationFrame(() => {
        draw3D($("canvas-main"));
        draw3D($("canvas-split"));
      });
    };
    $("btn-hide-review").addEventListener("click", () => toggleReview(true));
    $("btn-restore-review").addEventListener("click", () => toggleReview(false));
    document.addEventListener("keydown", (e) => {
      if (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT") return;
      if (e.key === "h" || e.key === "H") toggleReview(!$("review-bar").classList.contains("is-hidden"));
    });

    // Split drag
    const div = $("split-divider");
    let dragging = false;
    div.addEventListener("pointerdown", (e) => {
      dragging = true;
      div.classList.add("is-dragging");
      div.setPointerCapture(e.pointerId);
    });
    div.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const box = $("split-root").getBoundingClientRect();
      const pct = Math.max(30, Math.min(60, ((e.clientX - box.left) / box.width) * 100));
      $("chat-col").style.width = `${pct.toFixed(1)}%`;
      draw3D($("canvas-main"));
      draw3D($("canvas-split"));
    });
    div.addEventListener("pointerup", () => {
      dragging = false;
      div.classList.remove("is-dragging");
    });

    // 3D interactions
    const bind3D = (c) => {
      c.addEventListener("pointerdown", (e) => {
        state.dragging3d = true;
        state.dragStart = { x: e.clientX, y: e.clientY };
        c.setPointerCapture(e.pointerId);
      });
      c.addEventListener("pointermove", (e) => {
        if (!state.dragging3d) return;
        const dx = e.clientX - state.dragStart.x;
        const dy = e.clientY - state.dragStart.y;
        state.dragStart = { x: e.clientX, y: e.clientY };
        state.cam.yaw += dx * 0.008;
        state.cam.pitch = Math.max(-1.3, Math.min(1.3, state.cam.pitch + dy * 0.008));
        draw3D(c);
      });
      c.addEventListener("pointerup", () => { state.dragging3d = false; });
      c.addEventListener("wheel", (e) => {
        e.preventDefault();
        state.cam.zoom = Math.max(0.55, Math.min(2.2, state.cam.zoom * (e.deltaY > 0 ? 0.94 : 1.06)));
        draw3D(c);
      }, { passive: false });
    };
    bind3D($("canvas-main"));
    bind3D($("canvas-split"));

    $("btn-reset-view").addEventListener("click", () => {
      state.cam = { yaw: 0.62, pitch: 0.56, zoom: 1.0 };
      draw3D($("canvas-main"));
    });
    $("btn-toggle-grid").addEventListener("click", () => {
      state.showGrid = !state.showGrid;
      draw3D($("canvas-main"));
    });
    $("btn-play").addEventListener("click", () => {
      state.playing = !state.playing;
      $("btn-play").textContent = state.playing ? "Pause" : "Play";
    });
    $("scrubber").addEventListener("input", (e) => {
      state.playing = false;
      $("btn-play").textContent = "Play";
      state.progress = Number(e.target.value) / 1000;
      draw3D($("canvas-main"));
      draw3D($("canvas-split"));
      drawTelemetry();
    });

    window.addEventListener("resize", () => {
      draw3D($("canvas-main"));
      draw3D($("canvas-split"));
    });
  }

  let lastTs = 0;
  function tick(ts) {
    if (lastTs && state.playing && state.scene !== "empty") {
      const dt = Math.min(0.05, (ts - lastTs) / 1000);
      state.progress = (state.progress + dt * 0.065) % 1;
      $("scrubber").value = String(Math.round(state.progress * 1000));
      draw3D($("canvas-main"));
      draw3D($("canvas-split"));
      drawTelemetry();
    }
    lastTs = ts;
    requestAnimationFrame(tick);
  }

  function applyQuery() {
    const q = new URLSearchParams(window.location.search);
    if (q.get("animate") === "0") {
      state.playing = false;
      $("btn-play").textContent = "Play";
    } else {
      $("btn-play").textContent = "Pause";
    }
    if (q.get("chrome") === "0") {
      $("review-bar").classList.add("is-hidden");
      document.body.classList.add("review-hidden");
      $("btn-restore-review").hidden = true;
    }
    if (q.get("shot") === "900") {
      document.body.classList.add("shot-900");
    }
    const preset = q.get("preset") || "3body";
    applyPreset(preset);
  }

  init();
  applyQuery();
  requestAnimationFrame(tick);
})();
