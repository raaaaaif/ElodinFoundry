/* Elodin Foundry Frontend
   - Option A conversational chat centerpiece + zero-chrome welcome state
   - Authentic Elodin Native warm-graphite & turquoise/pumpkin/mint palette
   - Multi-entity interactive 3D viewport + synced SVG telemetry playhead
   - Real multi-file folder-tree + open-tabs + dual-split IDE
   - Live SSE task trace + SHA-256 verification cards + multi-run compare
*/

// Authentic Elodin Native series palette (upstream/elodin/libs/elodin-editor/src/ui/colors.rs)
const COLORS = [
  "#69b3bf", // TURQUOISE_DEFAULT
  "#ff6f1e", // PUMPKIN_DEFAULT
  "#88de9f", // MINT_DEFAULT
  "#fec504", // YOLK_DEFAULT
  "#7f70ff", // SLATE_DEFAULT
  "#e94b14", // REDDISH_DEFAULT
  "#ffd7b3", // PEACH_DEFAULT
  "#145fcf", // HYPERBLUE_DEFAULT
];

const PROVIDER_PRESETS = {
  openai: {
    label: "OpenAI",
    baseUrl: "https://api.openai.com/v1",
    placeholder: "e.g. gpt-6-luna",
    models: [
      { id: "gpt-6-luna", label: "gpt-6-luna ($0.10/$0.50)" },
      { id: "gpt-5.4-nano", label: "gpt-5.4-nano ($0.20/$1.25)" },
      { id: "gpt-4.1-mini", label: "gpt-4.1-mini ($0.40/$1.60)" },
      { id: "gpt-6-sol", label: "gpt-6-sol ($2.00/$10.00)" },
      { id: "gpt-6-astra", label: "gpt-6-astra (Frontier)" },
    ],
  },
  gemini: {
    label: "Gemini",
    baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
    placeholder: "e.g. gemini-2.5-flash",
    models: [
      { id: "gemini-2.5-flash", label: "gemini-2.5-flash" },
      { id: "gemini-2.5-pro", label: "gemini-2.5-pro" },
      { id: "gemini-2.0-flash", label: "gemini-2.0-flash" },
    ],
  },
  grok: {
    label: "Grok (xAI)",
    baseUrl: "https://api.x.ai/v1",
    placeholder: "e.g. grok-3-mini",
    models: [
      { id: "grok-3-mini", label: "grok-3-mini" },
      { id: "grok-3", label: "grok-3" },
      { id: "grok-4", label: "grok-4" },
    ],
  },
  ollama: {
    label: "Ollama",
    baseUrl: "http://127.0.0.1:11434/v1",
    placeholder: "e.g. qwen3:14b",
    models: [
      { id: "qwen3:14b", label: "qwen3:14b" },
      { id: "qwen2.5-coder:14b", label: "qwen2.5-coder:14b" },
      { id: "llama3.3:70b", label: "llama3.3:70b" },
      { id: "deepseek-r1:14b", label: "deepseek-r1:14b" },
    ],
  },
  local: {
    label: "Local",
    baseUrl: "http://127.0.0.1:11434/v1",
    placeholder: "e.g. qwen3:14b",
    models: [
      { id: "qwen3:14b", label: "qwen3:14b" },
      { id: "local-model", label: "local-model" },
    ],
  },
  vllm: {
    label: "vLLM",
    baseUrl: "http://127.0.0.1:8000/v1",
    placeholder: "e.g. Qwen/Qwen2.5-Coder-14B",
    models: [
      { id: "Qwen/Qwen2.5-Coder-14B-Instruct", label: "Qwen2.5-Coder-14B" },
      { id: "meta-llama/Llama-3.3-70B-Instruct", label: "Llama-3.3-70B" },
    ],
  },
};

const state = {
  workspaceId: "default",
  tasks: [],
  taskDetails: new Map(), // task_id -> { task, steps, runs }
  runs: [],
  files: [],
  artifacts: [],
  checkpoints: [],
  activeTaskId: null,
  activeRunId: null,
  activeRunTelemetry: null,
  selectedCompareRuns: new Set(),
  hiddenEntities: new Set(),

  // Layout & UI state
  forceWelcome: false,
  drawerOpen: false,
  stageExpanded: false,
  modelPopoverOpen: false,
  attachedContexts: [], // array of { label, text }

  // Multi-file IDE state
  openTabs: new Map(), // relPath -> { path, content, savedContent, dirty, kind, suffix }
  activeFilePath: null,
  dualCodeOpen: false,
  secondaryFilePath: null,
  fileFilter: "",
  collapsedFolders: new Set(),

  // Server & SSE
  serverProviders: null,
  eventSource: null,

  // 3D viewport camera & playback
  showGrid: true,
  cam: { yaw: 0.72, pitch: 0.45, zoom: 1.0, dragging: false, lastX: 0, lastY: 0 },
  scrubFrac: 1.0,
  playing: false,
  playRaf: null,
};

const $ = (id) => document.getElementById(id);

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`HTTP ${res.status}: ${txt.slice(0, 260)}`);
  }
  return res.json();
}

function fmtNum(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  if (typeof v === "boolean") return String(v);
  const num = Number(v);
  if (!Number.isFinite(num)) return String(v);
  const a = Math.abs(num);
  if (a === 0) return "0";
  if (a >= 1e5 || (a > 0 && a < 1e-3)) return num.toExponential(3);
  if (Number.isInteger(num)) return String(num);
  return num.toFixed(3);
}

function fmtBytes(n) {
  const b = Number(n || 0);
  if (b >= 1048576) return `${(b / 1048576).toFixed(1)} MB`;
  if (b >= 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${b} B`;
}

function basename(relPath) {
  const parts = String(relPath || "").split("/");
  return parts[parts.length - 1] || relPath;
}

function isSchematicFile(relPath) {
  if (!relPath) return false;
  const low = String(relPath).toLowerCase();
  return low.endsWith(".kdl") || (low.endsWith(".py") && low.includes("schematic"));
}

function isImagePath(relPath) {
  const low = String(relPath || "").toLowerCase();
  return low.endsWith(".png") || low.endsWith(".jpg") || low.endsWith(".jpeg") || low.endsWith(".webp");
}

function isEditableFile(f) {
  const suf = String(f.suffix || "").toLowerCase();
  return [".py", ".kdl", ".json", ".toml", ".md", ".txt", ".yaml", ".yml", ".csv"].includes(suf);
}

function getEditableFiles() {
  return state.files.filter(isEditableFile);
}

function fileBadgeMeta(relPath, suffix = "") {
  const low = String(relPath || "").toLowerCase();
  const suf = String(suffix || "").toLowerCase();
  if (suf === ".kdl" || low.endsWith(".kdl")) return { label: "KDL", cls: "tree-badge-kdl", lang: "KDL Schematic" };
  if (isSchematicFile(relPath)) return { label: "SCH", cls: "tree-badge-sch", lang: "Python (Schematic)" };
  if (suf === ".py" || low.endsWith(".py")) return { label: "PY", cls: "tree-badge-py", lang: "Python" };
  if (suf === ".json" || low.endsWith(".json")) return { label: "JSON", cls: "tree-badge-json", lang: "JSON" };
  if (isImagePath(relPath)) return { label: "IMG", cls: "", lang: "Image" };
  return { label: (suf.replace(".", "") || "FILE").toUpperCase(), cls: "", lang: "Text" };
}

function statusClass(status, verPassed) {
  if (status === "completed") {
    if (verPassed === false) return "status-err";
    return "status-ok";
  }
  if (status === "executing" || status === "verifying" || status === "pending") return "status-run";
  if (status === "needs_clarification" || status === "paused") return "status-warn";
  if (status === "failed" || status === "cancelled") return "status-err";
  return "status-muted";
}

function formatInlineMath(expr) {
  const supMap = { "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹", "-": "⁻", "+": "⁺" };
  const toSup = (s) => s.split("").map((c) => supMap[c] || c).join("");
  return expr
    .replace(/\\mathrm\{([^}]+)\}/g, "$1")
    .replace(/\\text\{([^}]+)\}/g, "$1")
    .replace(/\\times/g, " × ")
    .replace(/\\%/g, "%")
    .replace(/\\,/g, " ")
    .replace(/\^\{([^}]+)\}/g, (_, g) => toSup(g))
    .replace(/\^(-?\d+)/g, (_, g) => toSup(g))
    .replace(/\s+/g, " ")
    .trim();
}

function renderSafeMarkdown(container, mdText) {
  container.textContent = "";
  const lines = String(mdText || "").split("\n");
  let listEl = null;
  for (const raw of lines) {
    const line = raw.trimEnd();
    if (!line.trim()) {
      listEl = null;
      continue;
    }
    if (/^#{1,3}\s+/.test(line)) {
      listEl = null;
      const h = document.createElement("div");
      h.className = "agent-heading";
      h.textContent = line.replace(/^#{1,3}\s+/, "");
      container.appendChild(h);
      continue;
    }
    const isBullet = /^[-*]\s+/.test(line.trim());
    let target;
    if (isBullet) {
      if (!listEl) {
        listEl = document.createElement("ul");
        container.appendChild(listEl);
      }
      target = document.createElement("li");
      listEl.appendChild(target);
    } else {
      listEl = null;
      target = document.createElement("p");
      container.appendChild(target);
    }
    const text = isBullet ? line.trim().replace(/^[-*]\s+/, "") : line;
    const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\\\([^)]+\\\)|\[[^\]]+\]\([^)]+\))/g);
    for (const part of parts) {
      if (!part) continue;
      if (part.startsWith("**") && part.endsWith("**")) {
        const strong = document.createElement("strong");
        strong.textContent = part.slice(2, -2);
        target.appendChild(strong);
      } else if (part.startsWith("`") && part.endsWith("`")) {
        const code = document.createElement("code");
        code.className = "code-chip";
        code.textContent = part.slice(1, -1);
        target.appendChild(code);
      } else if (part.startsWith("\\(") && part.endsWith("\\)")) {
        const math = document.createElement("span");
        math.className = "mono";
        math.textContent = formatInlineMath(part.slice(2, -2));
        target.appendChild(math);
      } else if (/^\[[^\]]+\]\([^)]+\)$/.test(part)) {
        const m = part.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
        const rawHref = m ? m[2].replace(/^sandbox:/, "") : "";
        const shortName = decodeURIComponent(basename(rawHref));
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "md-link-chip";
        btn.title = rawHref;
        btn.textContent = m ? `${m[1]} · ${shortName}` : part;
        btn.addEventListener("click", () => {
          if (isImagePath(shortName)) {
            const art = state.artifacts.find((a) => basename(a.path) === shortName);
            if (art) {
              $("lightbox-title").textContent = art.title;
              $("lightbox-img").src = `/api/artifacts/${encodeURIComponent(art.artifact_id)}/file`;
              $("dialog-lightbox").showModal();
              return;
            }
            selectStagePanel("panel-artifacts");
          } else {
            const matchFile = state.files.find((f) => basename(f.path) === shortName);
            if (matchFile) {
              openFile(matchFile.path).then(() => selectStagePanel("panel-code"));
            } else {
              selectStagePanel("panel-artifacts");
            }
          }
        });
        target.appendChild(btn);
      } else {
        target.appendChild(document.createTextNode(part));
      }
    }
  }
}

/* ---------- Layout & Tab Management ---------- */
function updateLayoutMode() {
  const hasContent = state.tasks.length > 0 || state.runs.length > 0;
  const isWelcome = state.forceWelcome || !hasContent;
  document.documentElement.dataset.layout = isWelcome ? "welcome" : "split";
  $("welcome-stage").hidden = !isWelcome;
  $("chat-scroll").hidden = isWelcome;
  if (!isWelcome) {
    requestAnimationFrame(() => {
      renderAll3D();
      renderPlot();
    });
  }
}

function selectStagePanel(panelId) {
  const tabs = Array.from(document.querySelectorAll('.stage-tabs [role="tab"]'));
  const panels = Array.from(document.querySelectorAll('.stage-content [role="tabpanel"]'));
  tabs.forEach((t) => t.setAttribute("aria-selected", String(t.dataset.panel === panelId)));
  panels.forEach((p) => {
    p.hidden = p.id !== panelId;
  });

  if (panelId === "panel-telemetry" || panelId === "panel-split") {
    requestAnimationFrame(() => {
      renderAll3D();
      if (panelId === "panel-telemetry") renderPlot();
    });
  }

  if ((panelId === "panel-code" || panelId === "panel-split") && !state.activeFilePath) {
    ensureDefaultOpenFile();
  } else if (panelId === "panel-split") {
    syncSplitCodeView();
  } else if (panelId === "panel-code") {
    renderCodeIDE();
  }
}

function setupTabs() {
  const tabs = Array.from(document.querySelectorAll('.stage-tabs [role="tab"]'));
  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => selectStagePanel(tab.dataset.panel));
    tab.addEventListener("keydown", (e) => {
      let next = null;
      if (e.key === "ArrowRight") next = tabs[(idx + 1) % tabs.length];
      if (e.key === "ArrowLeft") next = tabs[(idx - 1 + tabs.length) % tabs.length];
      if (e.key === "Home") next = tabs[0];
      if (e.key === "End") next = tabs[tabs.length - 1];
      if (next) {
        e.preventDefault();
        next.focus();
        selectStagePanel(next.dataset.panel);
      }
    });
  });
}

/* ---------- Provider, Model & Composer Popover ---------- */
function syncComposerModelChip() {
  const custom = ($("custom-model-input").value || "").trim();
  const model = custom || $("model-select").value || "gpt-6-luna";
  const cap = parseFloat($("budget-input").value) || 0.25;
  $("chip-model-name").textContent = model;
  $("chip-cap-val").textContent = `· $${cap.toFixed(2)}`;
}

function syncProviderModels(providerName) {
  const pname = (providerName || "openai").toLowerCase();
  const preset = PROVIDER_PRESETS[pname] || PROVIDER_PRESETS.openai;
  const serverInfo = state.serverProviders && state.serverProviders[pname];
  const sel = $("model-select");
  const prevVal = sel.value;
  sel.textContent = "";

  const presetMap = new Map(preset.models.map((m) => [m.id, m.label]));
  const ids =
    serverInfo && Array.isArray(serverInfo.suggested_models) && serverInfo.suggested_models.length > 0
      ? serverInfo.suggested_models
      : preset.models.map((m) => m.id);

  for (const id of ids) {
    const opt = document.createElement("option");
    opt.value = id;
    opt.textContent = presetMap.get(id) || id;
    sel.appendChild(opt);
  }
  if (ids.includes(prevVal)) sel.value = prevVal;

  const endpointUrl = (serverInfo && serverInfo.base_url) || preset.baseUrl;
  const envHint = serverInfo && serverInfo.env_var ? ` · key: ${serverInfo.env_var}` : " · local / no API key";
  $("provider-select").title = `${preset.label} endpoint: ${endpointUrl}${envHint}`;
  $("custom-model-input").placeholder = preset.placeholder || "Custom model...";
  syncComposerModelChip();
}

function setModelPopover(open) {
  state.modelPopoverOpen = open;
  $("model-popover").hidden = !open;
  $("btn-model-menu").setAttribute("aria-expanded", String(open));
}

function renderAttachedContexts() {
  const row = $("composer-ctx-row");
  row.textContent = "";
  state.attachedContexts.forEach((ctx, idx) => {
    const pill = document.createElement("span");
    pill.className = "ctx-pill";
    const lbl = document.createElement("span");
    lbl.textContent = ctx.label;
    const rm = document.createElement("button");
    rm.type = "button";
    rm.textContent = "×";
    rm.setAttribute("aria-label", `Remove ${ctx.label}`);
    rm.addEventListener("click", () => {
      state.attachedContexts.splice(idx, 1);
      renderAttachedContexts();
    });
    pill.append(lbl, rm);
    row.appendChild(pill);
  });
}

/* ---------- Data Loading ---------- */
async function refreshHeader() {
  try {
    const [health, ledger] = await Promise.all([api("/api/health"), api("/api/ledger")]);
    $("health-label").textContent = health.elodin_bin ? "Elodin Ready" : "No Binaries";
    $("health-dot").className = `dot ${health.elodin_bin ? "dot-ok" : "dot-err"}`;
    $("ledger-spent").textContent = `$${Number(ledger.total_spent_usd).toFixed(4)}`;
    $("ledger-cap").textContent = `$${Number(ledger.authorized_ceiling_usd).toFixed(2)}`;
    if (health.providers && !state.serverProviders) {
      state.serverProviders = health.providers;
      syncProviderModels($("provider-select").value);
    }
  } catch {
    $("health-label").textContent = "Offline";
    $("health-dot").className = "dot dot-err";
  }
}

async function refreshWorkspaces() {
  const data = await api("/api/workspaces");
  const sel = $("workspace-select");
  sel.textContent = "";
  const list = data.workspaces || [];
  for (const ws of list) {
    const opt = document.createElement("option");
    opt.value = ws.workspace_id;
    opt.textContent = `${ws.workspace_id} (${ws.run_count} runs)`;
    if (ws.workspace_id === state.workspaceId) opt.selected = true;
    sel.appendChild(opt);
  }
  if (!list.some((w) => w.workspace_id === state.workspaceId) && list.length > 0) {
    state.workspaceId = list[0].workspace_id;
    sel.value = state.workspaceId;
  }
}

async function refreshWorkspaceData() {
  const ws = encodeURIComponent(state.workspaceId);
  const [tData, rData, fData, aData, cpData] = await Promise.all([
    api(`/api/workspaces/${ws}/tasks`),
    api(`/api/workspaces/${ws}/runs`),
    api(`/api/workspaces/${ws}/files`),
    api(`/api/workspaces/${ws}/artifacts`),
    api(`/api/workspaces/${ws}/checkpoints`),
  ]);
  state.tasks = tData.tasks || [];
  state.runs = rData.runs || [];
  state.files = fData.files || [];
  state.artifacts = aData.artifacts || [];
  state.checkpoints = cpData.checkpoints || [];

  // Preload task details for recent tasks so the chat thread shows rich traces & badges
  const recentTasks = state.tasks.slice(0, 12);
  await Promise.all(
    recentTasks.map(async (t) => {
      try {
        const detail = await api(`/api/tasks/${encodeURIComponent(t.task_id)}`);
        state.taskDetails.set(t.task_id, detail);
      } catch {
        // ignore individual fetch failures
      }
    })
  );

  renderTaskDrawer();
  renderRunDrawer();
  renderCompareRunPicker();
  renderArtifacts();
  renderCheckpoints();
  renderCodeIDE();

  if (!state.activeTaskId && state.tasks.length > 0) {
    state.activeTaskId = state.tasks[0].task_id;
  }
  if (state.activeTaskId) {
    await loadTaskDetail(state.activeTaskId, { skipChatRefresh: true });
  } else {
    renderEmptyVerificationState();
  }

  if (!state.activeRunId && state.runs.length > 0) {
    const firstOk = state.runs.find((r) => r.success) || state.runs[0];
    if (firstOk && firstOk.success) await selectRun(firstOk.run_id);
  } else if (state.runs.length === 0) {
    resetRunViewport();
  }

  renderChatThread();
  updateLayoutMode();
  await refreshWorkspaces();
  await refreshHeader();
}

/* ---------- Slide-Out Drawer Rendering ---------- */
function setDrawer(open) {
  state.drawerOpen = open;
  $("nav-drawer").hidden = !open;
  $("btn-toggle-drawer").setAttribute("aria-expanded", String(open));
  requestAnimationFrame(() => renderAll3D());
}

function renderTaskDrawer() {
  const el = $("task-list");
  el.textContent = "";
  $("task-count").textContent = String(state.tasks.length);
  if (state.tasks.length === 0) {
    const empty = document.createElement("div");
    empty.className = "muted";
    empty.style.cssText = "font-size:11px;padding:4px 6px;";
    empty.textContent = "No conversations in this workspace yet.";
    el.appendChild(empty);
    return;
  }
  for (const t of state.tasks) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `drawer-row${t.task_id === state.activeTaskId ? " active" : ""}`;

    const line = document.createElement("div");
    line.className = "drawer-row-line";
    const tag = document.createElement("span");
    tag.className = `status-tag ${statusClass(t.status, t.verification_passed)}`;
    tag.textContent =
      t.status === "completed" && t.verification_passed === true
        ? "VERIFIED"
        : t.status === "completed" && t.verification_passed === false
          ? "VER FAIL"
          : t.status.replace("_", " ");
    const cost = document.createElement("span");
    cost.className = "mono muted";
    cost.style.fontSize = "10.5px";
    cost.textContent = `$${Number(t.spent_usd || 0).toFixed(4)}`;
    line.append(tag, cost);

    const title = document.createElement("div");
    title.className = "drawer-row-main";
    title.textContent = t.objective;
    title.title = t.objective;

    const sub = document.createElement("div");
    sub.className = "drawer-row-sub mono";
    const m = document.createElement("span");
    m.textContent = t.provider ? `${t.provider}/${t.model}` : t.model;
    const st = document.createElement("span");
    st.textContent = `${t.step_count} steps`;
    sub.append(m, st);

    btn.append(line, title, sub);
    btn.addEventListener("click", async () => {
      state.forceWelcome = false;
      await selectTask(t.task_id);
      updateLayoutMode();
    });
    el.appendChild(btn);
  }
}

function renderRunDrawer() {
  const el = $("run-list");
  el.textContent = "";
  $("run-count").textContent = String(state.runs.length);
  if (state.runs.length === 0) {
    const empty = document.createElement("div");
    empty.className = "muted";
    empty.style.cssText = "font-size:11px;padding:4px 6px;";
    empty.textContent = "No recorded Elodin DB runs yet.";
    el.appendChild(empty);
    return;
  }
  for (const r of state.runs) {
    const row = document.createElement("div");
    row.className = `drawer-row${r.run_id === state.activeRunId ? " active" : ""}`;

    const top = document.createElement("div");
    top.className = "drawer-row-line";

    const left = document.createElement("label");
    left.className = "run-check-label";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = state.selectedCompareRuns.has(r.run_id);
    cb.title = "Check run for comparison";
    cb.addEventListener("click", (e) => e.stopPropagation());
    cb.addEventListener("change", () => {
      if (cb.checked) state.selectedCompareRuns.add(r.run_id);
      else state.selectedCompareRuns.delete(r.run_id);
      renderCompareRunPicker();
    });
    const nm = document.createElement("span");
    nm.className = "drawer-row-main mono";
    nm.textContent = r.run_id;
    nm.title = r.run_id;
    left.append(cb, nm);

    const badge = document.createElement("span");
    badge.className = `status-tag ${r.success ? "status-ok" : "status-err"}`;
    badge.textContent = r.success ? `${Number(r.wall_time_s).toFixed(2)}s` : "ERR";
    top.append(left, badge);

    const sub = document.createElement("div");
    sub.className = "drawer-row-sub mono";
    const c1 = document.createElement("span");
    c1.textContent = `${(r.components || []).length} comps`;
    const c2 = document.createElement("span");
    c2.textContent = r.cranelift_ms ? `JIT ${r.cranelift_ms.toFixed(0)}ms` : "";
    sub.append(c1, c2);

    row.append(top, sub);
    row.addEventListener("click", () => {
      if (r.success) {
        state.forceWelcome = false;
        selectRun(r.run_id);
        updateLayoutMode();
      }
    });
    el.appendChild(row);
  }
}

function renderCompareRunPicker() {
  const picker = $("compare-run-picker");
  if (!picker) return;
  picker.textContent = "";
  if (state.runs.length === 0) {
    const m = document.createElement("span");
    m.className = "muted";
    m.style.fontSize = "12px";
    m.textContent = "Run at least 2 simulations in this workspace to compare trajectories.";
    picker.appendChild(m);
    return;
  }
  for (const r of state.runs) {
    if (!r.success) continue;
    const lbl = document.createElement("label");
    lbl.className = "compare-run-pill";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = state.selectedCompareRuns.has(r.run_id);
    cb.addEventListener("change", () => {
      if (cb.checked) state.selectedCompareRuns.add(r.run_id);
      else state.selectedCompareRuns.delete(r.run_id);
      renderRunDrawer();
    });
    lbl.append(cb, document.createTextNode(`${r.run_id} (${Number(r.wall_time_s).toFixed(2)}s)`));
    picker.appendChild(lbl);
  }
}

/* ---------- Conversational Left Chat Stream (Option A Ergonomics) ---------- */
function renderChatThread() {
  const stream = $("chat-stream");
  stream.textContent = "";

  // Update chat top bar metadata
  if (state.tasks.length > 0) {
    const active = state.tasks.find((t) => t.task_id === state.activeTaskId) || state.tasks[0];
    $("chat-title").textContent = active.objective.slice(0, 62) + (active.objective.length > 62 ? "…" : "");
    $("chat-sub").textContent = `${state.tasks.length} ${state.tasks.length === 1 ? "turn" : "turns"} · ${state.runs.length} ${state.runs.length === 1 ? "run" : "runs"}`;
  } else if (state.activeRunId) {
    $("chat-title").textContent = state.workspaceId;
    $("chat-sub").textContent = `${state.runs.length} recorded ${state.runs.length === 1 ? "run" : "runs"}`;
  } else {
    $("chat-title").textContent = state.workspaceId;
    $("chat-sub").textContent = "";
  }

  // Case 1: Workspace has pre-recorded simulation runs (e.g. three_body_demo) but no chat turns yet
  if (state.tasks.length === 0 && state.runs.length > 0) {
    const run = state.runs.find((r) => r.run_id === state.activeRunId) || state.runs[0];
    const card = document.createElement("div");
    card.className = "seed-card";

    const eyebrow = document.createElement("span");
    eyebrow.className = "seed-eyebrow";
    eyebrow.textContent = "ACTIVE SIMULATION LOADED";

    const p = document.createElement("div");
    p.className = "agent-text";
    renderSafeMarkdown(
      p,
      `Workspace \`${state.workspaceId}\` has a recorded Elodin-DB run (\`${run.run_id}\`, **${Number(run.wall_time_s || 0).toFixed(2)}s**, ${(run.components || []).length} components). You can inspect the live 3D trajectory and telemetry on the right, open the multi-file codebase in **Code**, or ask Elodin Foundry to modify physics, run sweeps, or verify invariants below.`
    );

    // Quick clickable artifact chips
    const chips = document.createElement("div");
    chips.className = "turn-chips";
    chips.appendChild(makeTurnChip("3D", run.run_id, () => selectStagePanel("panel-telemetry")));
    const sch = state.files.find((f) => isSchematicFile(f.path));
    if (sch) {
      chips.appendChild(
        makeTurnChip("SCH", basename(sch.path), async () => {
          await openFile(sch.path);
          selectStagePanel("panel-code");
        })
      );
    }
    const mainPy = state.files.find((f) => f.path === "main.py");
    if (mainPy) {
      chips.appendChild(
        makeTurnChip("PY", "main.py", async () => {
          await openFile("main.py");
          selectStagePanel("panel-split");
        })
      );
    }

    // Conversational follow-up prompt starters
    const sugg = document.createElement("div");
    sugg.className = "seed-suggestions";
    const prompts = [
      `Analyze the active run ${run.run_id} and independently verify energy and momentum conservation.`,
      `Modify main.py to perturb the initial velocity by +2%, run a comparison simulation, and compute trajectory RMSE.`,
      `Customize the Elodin native schematic to highlight velocity vectors alongside 3D position trajectories.`,
    ];
    for (const pr of prompts) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "seed-prompt-btn";
      b.textContent = pr;
      b.addEventListener("click", () => {
        $("objective-input").value = pr;
        $("objective-input").focus();
      });
      sugg.appendChild(b);
    }

    card.append(eyebrow, p, chips, sugg);
    stream.appendChild(card);
    return;
  }

  // Case 2: Chronological multi-turn conversation from workspace tasks
  const ordered = [...state.tasks].reverse();
  for (const tSummary of ordered) {
    const detail = state.taskDetails.get(tSummary.task_id);
    const t = (detail && detail.task) || tSummary;
    const steps = (detail && detail.steps) || [];
    const taskRuns = (detail && detail.runs) || [];
    const running = t.status === "executing" || t.status === "verifying" || t.status === "pending";

    const turn = document.createElement("div");
    turn.className = `chat-turn${t.task_id === state.activeTaskId ? " is-selected" : ""}`;

    // Right-aligned user bubble
    const uRow = document.createElement("div");
    uRow.className = "msg-user";
    const bubble = document.createElement("div");
    bubble.className = "user-bubble";
    bubble.textContent = t.objective;
    bubble.title = "Click to inspect verification & trace for this turn";
    bubble.addEventListener("click", () => selectTask(t.task_id));
    uRow.appendChild(bubble);
    turn.appendChild(uRow);

    // Left-aligned agent reply
    const aRow = document.createElement("div");
    aRow.className = "msg-agent";

    // Collapsible 1-line tool/reasoning disclosure
    const det = document.createElement("details");
    det.className = "trace-block";
    if (running) det.open = true;

    const ver = t.verification || {};
    const verText = ver.evidence_hash
      ? ` · ${ver.passed ? "PASS" : "FAIL"} ${ver.passed_checks}/${ver.total_checks}`
      : "";
    const cachePct = t.input_tokens > 0 ? ` · ${((t.cached_input_tokens / t.input_tokens) * 100).toFixed(0)}% cached` : "";
    const sumLabel = running
      ? `Executing with ${t.model || "runtime"}… (${steps.length} events)`
      : `${t.step_count || steps.length} steps · ${t.provider || "openai"}/${t.model}${cachePct}${verText}`;

    const summary = document.createElement("summary");
    const sLeft = document.createElement("span");
    sLeft.className = "trace-left";
    const arrow = document.createElement("span");
    arrow.className = "trace-arrow";
    arrow.textContent = "▸";
    const sTxt = document.createElement("span");
    sTxt.className = "trace-summary-text";
    sTxt.textContent = sumLabel;
    sLeft.append(arrow, sTxt);

    const sRight = document.createElement("span");
    sRight.className = "trace-right";
    sRight.textContent = `$${Number(t.spent_usd || 0).toFixed(5)}`;
    summary.append(sLeft, sRight);
    det.appendChild(summary);

    const stepList = document.createElement("div");
    stepList.className = "trace-list";
    if (steps.length === 0) {
      const r = document.createElement("div");
      r.className = "trace-row-mini";
      r.innerHTML = `<span class="trace-fn muted">${running ? "Waiting for tool events…" : "Click turn to load execution trace"}</span>`;
      stepList.appendChild(r);
    } else {
      for (const s of steps) {
        const r = document.createElement("div");
        r.className = "trace-row-mini";
        const fn = document.createElement("span");
        fn.className = "trace-fn";
        fn.textContent = s.kind === "tool_call" ? `TOOL · ${s.tool_name}` : `#${s.step_index} ${String(s.kind).toUpperCase()}`;
        const meta = document.createElement("span");
        meta.className = "trace-meta";
        const parts = [];
        if (s.latency_ms) parts.push(`${Number(s.latency_ms).toFixed(0)} ms`);
        if (s.cost_usd) parts.push(`$${Number(s.cost_usd).toFixed(5)}`);
        if (s.error) parts.push("ERROR");
        meta.textContent = parts.join(" · ");
        r.append(fn, meta);
        stepList.appendChild(r);
      }
    }
    det.appendChild(stepList);
    aRow.appendChild(det);

    // Agent Prose Answer
    const prose = document.createElement("div");
    prose.className = "agent-text";
    const answerText =
      t.final_answer ||
      t.error ||
      (t.status === "needs_clarification"
        ? t.clarification_question || "Additional parameters needed to continue."
        : running
          ? "Building and running your Elodin simulation…"
          : "Completed.");
    renderSafeMarkdown(prose, answerText);
    aRow.appendChild(prose);

    // Subtle Inline Verification + Clickable Artifact Chips
    const chips = document.createElement("div");
    chips.className = "turn-chips";

    if (ver.evidence_hash) {
      const ok = Boolean(ver.passed);
      const vChip = makeTurnChip(
        `${ok ? "PASS" : "FAIL"} ${ver.passed_checks}/${ver.total_checks}`,
        `sha256:${String(ver.evidence_hash).slice(0, 12)}`,
        async () => {
          await selectTask(t.task_id);
          selectStagePanel("panel-execution");
        },
        ok ? "verified" : "failed"
      );
      chips.appendChild(vChip);
    }

    const okRun = taskRuns.find((r) => r.success) || (t.task_id === state.activeTaskId && state.runs.find((r) => r.run_id === state.activeRunId));
    if (okRun) {
      chips.appendChild(
        makeTurnChip("3D", okRun.run_id, async () => {
          await selectRun(okRun.run_id);
          selectStagePanel("panel-telemetry");
        })
      );
    }

    const mainPy = state.files.find((f) => f.path === "main.py");
    if (mainPy) {
      chips.appendChild(
        makeTurnChip("SPLIT", "3D + main.py", async () => {
          await openFile("main.py");
          selectStagePanel("panel-split");
        })
      );
    }

    const sch = state.files.find((f) => isSchematicFile(f.path));
    if (sch) {
      chips.appendChild(
        makeTurnChip("SCH", basename(sch.path), async () => {
          await openFile(sch.path);
          selectStagePanel("panel-code");
        })
      );
    }

    if (chips.childNodes.length > 0) aRow.appendChild(chips);
    turn.appendChild(aRow);
    stream.appendChild(turn);
  }

  // Keep latest turn in view
  const scrollEl = $("chat-scroll");
  scrollEl.scrollTop = scrollEl.scrollHeight;
}

function makeTurnChip(kind, label, onClick, variant = "") {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = `turn-chip${variant === "verified" ? " is-verified" : variant === "failed" ? " is-failed" : ""}`;
  const k = document.createElement("span");
  k.className = `chip-tag${variant === "verified" ? " chip-tag-mint" : variant === "failed" ? " chip-tag-err" : ""}`;
  k.textContent = kind;
  const l = document.createElement("span");
  if (variant) l.className = "chip-sha";
  l.textContent = label;
  btn.append(k, l);
  btn.addEventListener("click", onClick);
  return btn;
}

/* ---------- Task Detail, SSE Live Stream, & Verification Evidence ---------- */
async function selectTask(taskId) {
  state.activeTaskId = taskId;
  renderTaskDrawer();
  await loadTaskDetail(taskId);
}

function renderEmptyVerificationState() {
  $("contract-task-id").textContent = "No task selected";
  $("contract-metrics").textContent = "";
  const vBadge = $("verification-badge");
  vBadge.textContent = "NO VERIFICATION YET";
  vBadge.className = "verify-pill mono";
  $("tab-verify-pill").hidden = true;
  $("verification-checks").innerHTML = '<div class="muted small-empty">Submit an objective to generate independent physics &amp; numerical verification evidence.</div>';
  $("trace-step-count").textContent = "0 events";
  $("trace-list").textContent = "";
  $("btn-cancel-task").hidden = true;
  $("btn-resume-task").hidden = true;
  $("clarify-banner").hidden = true;
}

function renderCheckKVBadges(val) {
  const badges = [];
  if (val && typeof val === "object" && !Array.isArray(val)) {
    for (const [k, v] of Object.entries(val)) {
      if (v === null || v === undefined) continue;
      if (Array.isArray(v) && v.length === 0) continue;
      badges.push([k, typeof v === "object" ? JSON.stringify(v) : fmtNum(v)]);
    }
  } else if (val !== null && val !== undefined && String(val) !== "") {
    badges.push(["value", String(val)]);
  }
  return badges;
}

async function loadTaskDetail(taskId, opts = {}) {
  let detail;
  try {
    detail = await api(`/api/tasks/${encodeURIComponent(taskId)}`);
  } catch {
    return;
  }
  state.taskDetails.set(taskId, detail);

  const t = detail.task;
  const steps = detail.steps || [];

  // Running / Cancel / Resume controls
  const running = t.status === "executing" || t.status === "verifying" || t.status === "pending";
  $("btn-cancel-task").hidden = !running;
  $("btn-resume-task").hidden = !(t.status === "paused" || t.status === "cancelled");

  // Clarification banner
  const clarBanner = $("clarify-banner");
  if (t.status === "needs_clarification") {
    clarBanner.hidden = false;
    $("clarify-question-text").textContent = t.clarification_question || t.final_answer || "Additional details needed.";
  } else {
    clarBanner.hidden = true;
  }

  // Contract & Economics KPIs
  $("contract-task-id").textContent = `${t.task_id} · ${t.provider || "openai"} / ${t.model}`;
  const cm = $("contract-metrics");
  cm.textContent = "";
  const cachePct = t.input_tokens > 0 ? ((t.cached_input_tokens / t.input_tokens) * 100).toFixed(1) : "0.0";
  const kpis = [
    ["STATUS", t.status.toUpperCase()],
    ["SPENT / CAP", `$${Number(t.spent_usd).toFixed(5)} / $${Number(t.budget_usd).toFixed(2)}`],
    ["INPUT TOKENS", `${Number(t.input_tokens || 0).toLocaleString()} (${cachePct}% cached)`],
    ["OUTPUT TOKENS", Number(t.output_tokens || 0).toLocaleString()],
    ["STEPS", `${t.step_count} / ${(t.contract && t.contract.max_steps) || 16}`],
    ["VERIFICATION", t.verification_passed === true ? "PASS" : t.verification_passed === false ? "FAIL" : "NONE"],
  ];
  for (const [k, v] of kpis) {
    const cell = document.createElement("div");
    cell.className = "kpi-cell";
    const ks = document.createElement("span");
    ks.className = "kpi-k";
    ks.textContent = k;
    const vs = document.createElement("span");
    vs.className = "kpi-v";
    vs.textContent = v;
    cell.append(ks, vs);
    cm.appendChild(cell);
  }

  // Independent Verification Cards (clean, zero horizontal scroll!)
  const ver = t.verification || {};
  const vBadge = $("verification-badge");
  const tabPill = $("tab-verify-pill");
  if (ver.evidence_hash) {
    const pass = Boolean(ver.passed);
    vBadge.textContent = `${pass ? "VERIFIED · PASS" : "VERIFY · FAIL"} (${ver.passed_checks}/${ver.total_checks}) · sha256:${String(ver.evidence_hash).slice(0, 12)}`;
    vBadge.className = `verify-pill mono ${pass ? "is-pass" : "is-fail"}`;
    tabPill.hidden = false;
    tabPill.textContent = `${ver.passed_checks}/${ver.total_checks}`;
    tabPill.className = `tab-pass mono${pass ? "" : " is-fail"}`;
  } else {
    vBadge.textContent = "NO VERIFICATION ARTIFACT YET";
    vBadge.className = "verify-pill mono";
    tabPill.hidden = true;
  }

  const checksWrap = $("verification-checks");
  checksWrap.textContent = "";
  const checks = ver.checks || [];
  if (checks.length === 0) {
    const d = document.createElement("div");
    d.className = "muted small-empty";
    d.textContent = "No independent verification checks recorded for this task.";
    checksWrap.appendChild(d);
  } else {
    for (const c of checks) {
      const card = document.createElement("div");
      card.className = "check-card";

      const left = document.createElement("div");
      const nm = document.createElement("div");
      nm.className = "check-name";
      nm.textContent = c.name;
      const tp = document.createElement("div");
      tp.className = "check-type";
      tp.textContent = c.check_type;
      left.append(nm, tp);

      const mid = document.createElement("div");
      mid.className = "check-kvs";
      const mPairs = renderCheckKVBadges(c.measured);
      for (const [k, v] of mPairs) {
        const sp = document.createElement("span");
        sp.className = "check-kv";
        sp.append(document.createTextNode(`${k === "value" ? "measured" : k}: `));
        const st = document.createElement("strong");
        st.textContent = v;
        sp.appendChild(st);
        mid.appendChild(sp);
      }
      const ePairs = renderCheckKVBadges(c.expected);
      for (const [k, v] of ePairs) {
        const sp = document.createElement("span");
        sp.className = "check-kv";
        sp.append(document.createTextNode(`${k === "value" ? "expected" : k}: `));
        const st = document.createElement("strong");
        st.textContent = v;
        sp.appendChild(st);
        mid.appendChild(sp);
      }

      const pill = document.createElement("span");
      pill.className = `status-tag ${c.passed ? "status-ok" : "status-err"}`;
      pill.textContent = c.passed ? "PASS" : "FAIL";

      card.append(left, mid, pill);

      if (c.detail) {
        const det = document.createElement("div");
        det.className = "check-detail";
        det.textContent = c.detail;
        card.appendChild(det);
      }
      checksWrap.appendChild(card);
    }
  }

  // Raw Execution Trace Archive
  $("trace-step-count").textContent = `${steps.length} events`;
  const traceEl = $("trace-list");
  traceEl.textContent = "";
  for (const s of steps) {
    const row = document.createElement("div");
    row.className = "trace-row";
    const head = document.createElement("div");
    head.className = "trace-row-head mono";
    const left = document.createElement("span");
    left.textContent = s.kind === "tool_call" ? `#${s.step_index} TOOL · ${s.tool_name}` : `#${s.step_index} ${s.kind.toUpperCase()}`;
    const right = document.createElement("span");
    right.className = "muted";
    const parts = [];
    if (s.latency_ms) parts.push(`${Number(s.latency_ms).toFixed(0)} ms`);
    if (s.cost_usd) parts.push(`$${Number(s.cost_usd).toFixed(5)}`);
    if (s.error) parts.push("ERROR");
    right.textContent = parts.join(" · ");
    head.append(left, right);
    row.appendChild(head);

    const bodyData = s.kind === "tool_call" ? { args: s.arguments, result: s.result, error: s.error } : s.result || s.error;
    if (bodyData) {
      const pre = document.createElement("pre");
      pre.className = "mono";
      pre.textContent = typeof bodyData === "string" ? bodyData : JSON.stringify(bodyData, null, 2).slice(0, 1400);
      row.appendChild(pre);
    }
    traceEl.appendChild(row);
  }

  if (!opts.skipChatRefresh) {
    renderChatThread();
  }

  // Auto-select latest run produced by this task
  if (detail.runs && detail.runs.length > 0) {
    const newest = detail.runs.find((r) => r.success);
    if (newest && newest.run_id !== state.activeRunId) {
      await selectRun(newest.run_id);
    }
  }
}

function subscribeTaskEvents(taskId) {
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }
  const es = new EventSource(`/api/tasks/${encodeURIComponent(taskId)}/events`);
  state.eventSource = es;
  es.onmessage = async (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      await loadTaskDetail(taskId);
      await refreshHeader();
      if (msg.type === "done") {
        es.close();
        state.eventSource = null;
        await refreshWorkspaceData();
      }
    } catch {
      // ignore keepalive frames
    }
  };
  es.onerror = () => {
    es.close();
    state.eventSource = null;
  };
}

/* ---------- Run Selection, 3D Viewport (Main + Split), & Synced SVG Telemetry ---------- */
function resetRunViewport() {
  state.activeRunId = null;
  state.activeRunTelemetry = null;
  $("active-run-label").textContent = "NO RUN";
  $("active-run-meta").textContent = "";
  $("split-run-label").textContent = "LIVE 3D PREVIEW";
  $("split-run-meta").textContent = "";
  $("btn-open-native-editor").disabled = true;
  $("btn-native-screenshot").disabled = true;
  $("btn-code-native-preview").disabled = true;
  $("traj-legend").hidden = true;
  $("component-select").textContent = "";
  $("channel-stats").textContent = "";
  $("telemetry-svg").textContent = "";
  $("empty-plot").style.display = "flex";
  renderAll3D();
}

function getNormalizedTrajectories(telemetry) {
  const out = {};
  if (!telemetry) return out;
  const t3d = telemetry.trajectories_3d || {};
  for (const [ent, tr] of Object.entries(t3d)) {
    if (!tr || !Array.isArray(tr.x) || !Array.isArray(tr.y) || !Array.isArray(tr.z)) continue;
    const x = [], y = [], z = [], t = [];
    const hasT = Array.isArray(tr.t) && tr.t.length === tr.x.length;
    for (let i = 0; i < tr.x.length; i++) {
      const xi = Number(tr.x[i]), yi = Number(tr.y[i]), zi = Number(tr.z[i]);
      if (Number.isFinite(xi) && Number.isFinite(yi) && Number.isFinite(zi)) {
        x.push(xi); y.push(yi); z.push(zi);
        if (hasT) t.push(Number(tr.t[i]));
      }
    }
    if (x.length > 0) out[ent] = { t, x, y, z };
  }
  const rawTrajs = telemetry.trajectories || {};
  for (const [ent, pts] of Object.entries(rawTrajs)) {
    if (out[ent] || !Array.isArray(pts) || pts.length === 0) continue;
    const x = [], y = [], z = [];
    for (const pt of pts) {
      if (Array.isArray(pt) && pt.length >= 3) {
        const xi = Number(pt[0]), yi = Number(pt[1]), zi = Number(pt[2]);
        if (Number.isFinite(xi) && Number.isFinite(yi) && Number.isFinite(zi)) {
          x.push(xi); y.push(yi); z.push(zi);
        }
      }
    }
    if (x.length > 0) out[ent] = { t: [], x, y, z };
  }
  return out;
}

function findSyncIndex(tr, targetT, scrubFrac) {
  const n = tr.x.length;
  if (n <= 1) return 0;
  if (tr.t && tr.t.length === n && Number.isFinite(targetT)) {
    let lo = 0, hi = n - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (tr.t[mid] <= targetT) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }
  return Math.max(0, Math.min(n - 1, Math.round((n - 1) * scrubFrac)));
}

function renderTrajLegend(entNames) {
  const legend = $("traj-legend");
  if (!legend) return;
  legend.textContent = "";
  if (entNames.length === 0) {
    legend.hidden = true;
    return;
  }
  legend.hidden = false;
  const count = document.createElement("span");
  count.className = "legend-count";
  count.textContent = `${entNames.length} ${entNames.length === 1 ? "BODY" : "BODIES"}`;
  legend.appendChild(count);

  entNames.forEach((name, idx) => {
    const col = COLORS[idx % COLORS.length];
    const hidden = state.hiddenEntities.has(name);
    const pill = document.createElement("button");
    pill.type = "button";
    pill.className = `legend-pill${hidden ? " is-hidden" : ""}`;
    pill.setAttribute("aria-pressed", String(!hidden));
    pill.title = hidden ? `Show ${name}` : `Hide ${name}`;
    const sw = document.createElement("span");
    sw.className = "legend-swatch";
    sw.style.background = col;
    pill.append(sw, document.createTextNode(name));
    pill.addEventListener("click", () => {
      if (state.hiddenEntities.has(name)) state.hiddenEntities.delete(name);
      else state.hiddenEntities.add(name);
      renderTrajLegend(entNames);
      renderAll3D();
    });
    legend.appendChild(pill);
  });
}

async function selectRun(runId) {
  state.activeRunId = runId;
  state.hiddenEntities.clear();
  renderRunDrawer();
  $("active-run-label").textContent = runId;
  $("split-run-label").textContent = runId;
  $("btn-open-native-editor").disabled = false;
  $("btn-native-screenshot").disabled = false;
  $("btn-code-native-preview").disabled = false;

  try {
    const data = await api(`/api/runs/${encodeURIComponent(runId)}/telemetry?points=260`);
    state.activeRunTelemetry = data;
    const comps = Object.keys(data.series || {});
    const trajs = getNormalizedTrajectories(data);
    const ents = Object.keys(trajs);
    const metaStr = `${comps.length} streams · ${ents.length} ${ents.length === 1 ? "body" : "bodies"} · ${Number(data.run.wall_time_s).toFixed(2)}s`;
    $("active-run-meta").textContent = metaStr;
    $("split-run-meta").textContent = metaStr;

    const sel = $("component-select");
    sel.textContent = "";
    for (const c of comps) {
      const opt = document.createElement("option");
      opt.value = c;
      opt.textContent = c;
      sel.appendChild(opt);
    }
    const defaultComp = comps.find((c) => c.endsWith(".world_pos")) || comps[0];
    if (defaultComp) sel.value = defaultComp;

    if (ents.length > 0 && !$("compare-entity").value) {
      $("compare-entity").value = ents[0];
    }

    state.scrubFrac = 1.0;
    $("time-scrubber").value = "100";
    renderTrajLegend(ents);
    renderAll3D();
    renderPlot();
  } catch (err) {
    $("active-run-meta").textContent = `Load error: ${err.message}`;
  }
}

function renderAll3D() {
  render3DToCanvas($("canvas-3d"), $("empty-3d"), true);
  render3DToCanvas($("canvas-3d-split"), $("empty-3d-split"), false);
}

function render3DToCanvas(canvas, emptyEl, updateReadout) {
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 10 || rect.height < 10) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);

  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);
  const w = rect.width;
  const h = rect.height;

  ctx.fillStyle = "#10100f";
  ctx.fillRect(0, 0, w, h);

  const trajs = getNormalizedTrajectories(state.activeRunTelemetry);
  const entNames = Object.keys(trajs);
  if (emptyEl) emptyEl.style.display = entNames.length > 0 ? "none" : "flex";
  if (entNames.length === 0) {
    if (updateReadout) renderTrajLegend([]);
    ctx.restore();
    return;
  }

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
  let minT = Infinity, maxT = -Infinity;
  let minOriginR = Infinity, maxOriginR = 0;

  for (const name of entNames) {
    const tr = trajs[name];
    for (let i = 0; i < tr.x.length; i++) {
      const xi = tr.x[i], yi = tr.y[i], zi = tr.z[i];
      if (xi < minX) minX = xi;
      if (xi > maxX) maxX = xi;
      if (yi < minY) minY = yi;
      if (yi > maxY) maxY = yi;
      if (zi < minZ) minZ = zi;
      if (zi > maxZ) maxZ = zi;
      const r0 = Math.hypot(xi, yi, zi);
      if (r0 < minOriginR) minOriginR = r0;
      if (r0 > maxOriginR) maxOriginR = r0;
    }
    if (tr.t && tr.t.length > 0) {
      if (tr.t[0] < minT) minT = tr.t[0];
      if (tr.t[tr.t.length - 1] > maxT) maxT = tr.t[tr.t.length - 1];
    }
  }
  if (!Number.isFinite(minT) || !Number.isFinite(maxT)) {
    minT = 0;
    maxT = 0;
  }
  const targetT = minT + (maxT - minT) * state.scrubFrac;

  const isOrbital = minOriginR > 1.0e6 && maxOriginR > 1.5e6;
  const R_EARTH = 6371000.0;
  const cx = isOrbital ? 0 : (minX + maxX) / 2;
  const cy = isOrbital ? 0 : (minY + maxY) / 2;
  const cz = isOrbital ? 0 : (minZ + maxZ) / 2;
  const spanX = maxX - minX, spanY = maxY - minY, spanZ = maxZ - minZ;
  const span = isOrbital ? Math.max(maxOriginR * 2.1, R_EARTH * 2.1, 1e-3) : Math.max(spanX, spanY, spanZ, 1e-3);
  const scale = (Math.min(w, h) * 0.62 * state.cam.zoom) / span;

  const cyaw = Math.cos(state.cam.yaw), syaw = Math.sin(state.cam.yaw);
  const cp = Math.cos(state.cam.pitch), sp = Math.sin(state.cam.pitch);

  function project(x, y, z) {
    const dx = x - cx, dy = y - cy, dz = z - cz;
    const rx = dx * cyaw - dy * syaw;
    const ry = dx * syaw + dy * cyaw;
    const rz = dz;
    const py = ry * cp - rz * sp;
    const pz = ry * sp + rz * cp;
    return [w / 2 + rx * scale, h / 2 - pz * scale, py];
  }

  const half = span * 0.54;
  const gridZ = isOrbital ? 0 : minZ;

  // Grid or Wireframe Earth Reference
  if (isOrbital) {
    if (state.showGrid) {
      const ringCount = 3;
      const maxRingR = span * 0.5;
      ctx.strokeStyle = "rgba(255, 251, 240, 0.055)";
      ctx.lineWidth = 1;
      for (let rIdx = 1; rIdx <= ringCount; rIdx++) {
        const rad = (maxRingR * rIdx) / ringCount;
        ctx.beginPath();
        for (let a = 0; a <= 64; a++) {
          const th = (a / 64) * Math.PI * 2;
          const [sx, sy] = project(rad * Math.cos(th), rad * Math.sin(th), 0);
          if (a === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        }
        ctx.stroke();
      }
    }
    if (maxOriginR >= R_EARTH * 0.9 && maxOriginR <= R_EARTH * 25.0) {
      ctx.strokeStyle = "rgba(105, 179, 191, 0.22)";
      ctx.lineWidth = 1.05;
      const drawCircle = (fn) => {
        ctx.beginPath();
        for (let a = 0; a <= 56; a++) {
          const th = (a / 56) * Math.PI * 2;
          const [px, py] = fn(th);
          if (a === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      };
      drawCircle((th) => project(R_EARTH * Math.cos(th), R_EARTH * Math.sin(th), 0));
      drawCircle((th) => project(R_EARTH * Math.cos(th), 0, R_EARTH * Math.sin(th)));
      drawCircle((th) => project(0, R_EARTH * Math.cos(th), R_EARTH * Math.sin(th)));
      const [ox, oy] = project(0, 0, 0);
      ctx.fillStyle = "rgba(105, 179, 191, 0.65)";
      ctx.font = '9.5px "IBM Plex Mono", ui-monospace, Menlo, monospace';
      ctx.fillText("EARTH REF", ox + 5, oy + 3);
    }
  } else if (state.showGrid) {
    const gSteps = 8;
    for (let i = -gSteps / 2; i <= gSteps / 2; i++) {
      const off = (i / (gSteps / 2)) * half;
      const isCenter = i === 0;
      ctx.strokeStyle = isCenter ? "rgba(255, 251, 240, 0.1)" : "rgba(255, 251, 240, 0.045)";
      ctx.lineWidth = isCenter ? 1.15 : 1;

      const p1 = project(cx - half, cy + off, gridZ);
      const p2 = project(cx + half, cy + off, gridZ);
      ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();

      const p3 = project(cx + off, cy - half, gridZ);
      const p4 = project(cx + off, cy + half, gridZ);
      ctx.beginPath(); ctx.moveTo(p3[0], p3[1]); ctx.lineTo(p4[0], p4[1]); ctx.stroke();
    }
  }

  // World Axes Triad (Elodin colors)
  const axLen = span * 0.18;
  const originPt = isOrbital ? [0, 0, 0] : [cx - half, cy - half, gridZ];
  const o = project(originPt[0], originPt[1], originPt[2]);
  const axDefs = [
    [project(originPt[0] + axLen, originPt[1], originPt[2]), "#e94b14", "X"],
    [project(originPt[0], originPt[1] + axLen, originPt[2]), "#88de9f", "Y"],
    [project(originPt[0], originPt[1], originPt[2] + axLen), "#69b3bf", "Z"],
  ];
  ctx.font = '10px "IBM Plex Mono", ui-monospace, Menlo, monospace';
  for (const [pt, col, lbl] of axDefs) {
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.3;
    ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(pt[0], pt[1]); ctx.stroke();
    ctx.fillStyle = col;
    ctx.fillText(lbl, pt[0] + 3, pt[1] + 3);
  }

  // Trajectories & synchronized head markers
  const markers = [];
  let visibleCount = 0;

  entNames.forEach((name, idx) => {
    if (state.hiddenEntities.has(name)) return;
    const tr = trajs[name];
    const n = tr.x.length;
    if (n === 0) return;
    visibleCount += 1;

    const col = COLORS[idx % COLORS.length];
    const endIdx = findSyncIndex(tr, targetT, state.scrubFrac);

    // Full preview path
    ctx.strokeStyle = col;
    ctx.globalAlpha = 0.24;
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const [sx, sy] = project(tr.x[i], tr.y[i], tr.z[i]);
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.stroke();

    // Active scrubbed path
    ctx.globalAlpha = 0.96;
    ctx.lineWidth = 2.1;
    ctx.beginPath();
    for (let i = 0; i <= endIdx; i++) {
      const [sx, sy] = project(tr.x[i], tr.y[i], tr.z[i]);
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    }
    ctx.stroke();

    // Start marker
    ctx.globalAlpha = 0.65;
    const [sx0, sy0] = project(tr.x[0], tr.y[0], tr.z[0]);
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(sx0, sy0, 2.5, 0, Math.PI * 2);
    ctx.stroke();
    ctx.globalAlpha = 1;

    // Depth stem
    const [mx, my, depth] = project(tr.x[endIdx], tr.y[endIdx], tr.z[endIdx]);
    if (!isOrbital && spanZ > span * 0.05 && Math.abs(tr.z[endIdx] - gridZ) > span * 0.01) {
      const [gx, gy] = project(tr.x[endIdx], tr.y[endIdx], gridZ);
      ctx.save();
      ctx.setLineDash([2, 3]);
      ctx.strokeStyle = col;
      ctx.globalAlpha = 0.35;
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(gx, gy); ctx.stroke();
      ctx.restore();
    }

    const tVal = tr.t && tr.t[endIdx] !== undefined ? tr.t[endIdx] : targetT;
    markers.push({ name, col, mx, my, depth, x: tr.x[endIdx], y: tr.y[endIdx], z: tr.z[endIdx], tVal });
  });

  // Depth-sorted body markers with warm bone halo
  markers.sort((a, b) => b.depth - a.depth);
  ctx.font = '10.5px "IBM Plex Mono", ui-monospace, Menlo, monospace';
  for (const m of markers) {
    ctx.strokeStyle = "#f7f4ec";
    ctx.globalAlpha = 0.65;
    ctx.lineWidth = 1.1;
    ctx.beginPath(); ctx.arc(m.mx, m.my, 7.2, 0, Math.PI * 2); ctx.stroke();
    ctx.globalAlpha = 1;

    ctx.fillStyle = m.col;
    ctx.beginPath(); ctx.arc(m.mx, m.my, 4.2, 0, Math.PI * 2); ctx.fill();

    const labelW = ctx.measureText(m.name).width + 8;
    ctx.fillStyle = "rgba(16, 16, 15, 0.82)";
    ctx.fillRect(m.mx + 8, m.my - 13, labelW, 14);
    ctx.fillStyle = "#f7f4ec";
    ctx.fillText(m.name, m.mx + 12, m.my - 3);
  }

  if (updateReadout) {
    $("hud-grid-meta").textContent = isOrbital
      ? `ORBITAL REF · R=${fmtNum(maxOriginR)} m`
      : `REF GRID · SPAN=${fmtNum(span)}`;

    let readoutText = `t = ${Number(targetT).toFixed(2)} s`;
    if (markers.length === 1) {
      const m = markers[0];
      readoutText = `t = ${Number(m.tVal).toFixed(2)} s`;
    } else if (markers.length > 1) {
      readoutText = `t = ${Number(targetT).toFixed(2)} s · ${visibleCount}/${entNames.length} synced`;
    }
    $("scrub-readout").textContent = readoutText;
  }
  ctx.restore();
}

function renderPlot() {
  const svg = $("telemetry-svg");
  const statsBar = $("channel-stats");
  svg.textContent = "";
  statsBar.textContent = "";

  const compName = $("component-select").value;
  const comp = state.activeRunTelemetry && state.activeRunTelemetry.series && state.activeRunTelemetry.series[compName];
  const ds = comp && (comp.downsampled || comp.downsample);
  $("empty-plot").style.display = ds && ds.t && ds.t.length >= 2 ? "none" : "flex";
  if (!ds || !ds.t || ds.t.length < 2) return;

  const t = ds.t;
  const seriesObj = ds.series || {};
  let chNames = Object.keys(seriesObj);
  const xyz = chNames.filter((k) => /(?:[._]|^)(x|y|z)$/.test(k));
  chNames = xyz.length >= 2 && chNames.length > 4 ? xyz : chNames.slice(0, 6);

  let yMin = Infinity, yMax = -Infinity;
  for (const ch of chNames) {
    for (const v of seriesObj[ch]) {
      if (Number.isFinite(v)) {
        if (v < yMin) yMin = v;
        if (v > yMax) yMax = v;
      }
    }
  }
  if (!Number.isFinite(yMin)) return;
  if (Math.abs(yMax - yMin) < 1e-9) {
    yMin -= 1;
    yMax += 1;
  }
  const pad = (yMax - yMin) * 0.08;
  yMin -= pad;
  yMax += pad;

  const W = 760, H = 200, ml = 58, mr = 16, mt = 14, mb = 36;
  const pw = W - ml - mr, ph = H - mt - mb;
  const tMin = t[0], tMax = Math.max(t[t.length - 1], tMin + 1e-6);
  const sx = (tv) => ml + ((tv - tMin) / (tMax - tMin)) * pw;
  const sy = (yv) => mt + ph - ((yv - yMin) / (yMax - yMin)) * ph;

  const ns = "http://www.w3.org/2000/svg";
  const add = (tag, attrs) => {
    const node = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    svg.appendChild(node);
    return node;
  };

  for (let i = 0; i <= 4; i++) {
    const yv = yMin + (i / 4) * (yMax - yMin);
    const yp = sy(yv);
    add("line", { x1: ml, y1: yp, x2: W - mr, y2: yp, stroke: "rgba(255,251,240,0.06)", "stroke-width": 1 });
    const txt = add("text", { x: ml - 7, y: yp + 3, fill: "#827e76", "font-size": 10, "font-family": "IBM Plex Mono, ui-monospace, monospace", "text-anchor": "end" });
    txt.textContent = fmtNum(yv);
  }
  for (let i = 0; i <= 4; i++) {
    const tv = tMin + (i / 4) * (tMax - tMin);
    const xp = sx(tv);
    add("line", { x1: xp, y1: mt, x2: xp, y2: H - mb, stroke: "rgba(255,251,240,0.04)", "stroke-width": 1 });
    const txt = add("text", { x: xp, y: H - 14, fill: "#827e76", "font-size": 10, "font-family": "IBM Plex Mono, ui-monospace, monospace", "text-anchor": "middle" });
    txt.textContent = `${tv.toFixed(tMax > 100 ? 0 : 1)}s`;
  }

  chNames.forEach((ch, idx) => {
    const arr = seriesObj[ch];
    const col = COLORS[idx % COLORS.length];
    const pts = [];
    for (let i = 0; i < t.length; i++) {
      if (Number.isFinite(arr[i])) pts.push(`${sx(t[i]).toFixed(1)},${sy(arr[i]).toFixed(1)}`);
    }
    add("polyline", { fill: "none", stroke: col, "stroke-width": 1.8, points: pts.join(" ") });

    const st = comp.columns && comp.columns[ch];
    const shortCh = ch.includes(".") ? ch.split(".").pop() : ch;
    const chip = document.createElement("span");
    chip.style.color = col;
    chip.textContent = st ? `${shortCh}=${fmtNum(st.final)}` : shortCh;
    chip.title = st ? `${ch}: min=${fmtNum(st.min)} max=${fmtNum(st.max)} final=${fmtNum(st.final)}` : ch;
    statsBar.appendChild(chip);
  });

  // Synchronized Playhead Cursor
  const playX = ml + state.scrubFrac * pw;
  add("line", {
    x1: playX.toFixed(1),
    y1: mt,
    x2: playX.toFixed(1),
    y2: H - mb,
    stroke: "rgba(255, 251, 240, 0.42)",
    "stroke-width": 1.2,
    "stroke-dasharray": "3 3",
  });
}

/* ---------- Multi-File Folder-Tree + Open-Tabs + Dual-Split IDE ---------- */
function syncLineGutter(textarea, gutter) {
  if (!textarea || !gutter) return;
  const lines = String(textarea.value || "").split("\n").length;
  let nums = "";
  for (let i = 1; i <= lines; i++) nums += `${i}\n`;
  gutter.textContent = nums;
  gutter.scrollTop = textarea.scrollTop;
}

function updateCursorStatus() {
  const ed = $("code-editor");
  const tab = state.activeFilePath && state.openTabs.get(state.activeFilePath);
  if (!tab) {
    $("ide-status-left").textContent = "No file open";
    return;
  }
  const before = ed.value.slice(0, ed.selectionStart || 0);
  const lines = before.split("\n");
  const ln = lines.length;
  const col = lines[lines.length - 1].length + 1;
  const totalLines = ed.value.split("\n").length;
  const meta = fileBadgeMeta(tab.path, tab.suffix);
  $("ide-status-left").textContent = `${meta.lang} · UTF-8 · ${totalLines} lines · Ln ${ln}, Col ${col}`;
}

function setCodeStatus(text, tone = "muted") {
  const el = $("code-save-status");
  if (el) {
    el.textContent = text;
    el.className = `mono code-status ${tone === "err" ? "is-err" : tone === "ok" ? "is-ok" : "muted"}`;
  }
  const sp = $("split-save-status");
  if (sp) {
    sp.textContent = text;
    sp.className = `mono code-status ${tone === "err" ? "is-err" : tone === "ok" ? "is-ok" : "muted"}`;
  }
}

function buildFolderTree(files) {
  const root = { dirs: {}, files: [] };
  const q = state.fileFilter.trim().toLowerCase();
  for (const f of files) {
    if (q && !f.path.toLowerCase().includes(q)) continue;
    const parts = f.path.split("/");
    let node = root;
    for (let i = 0; i < parts.length - 1; i++) {
      const seg = parts[i];
      if (!node.dirs[seg]) node.dirs[seg] = { dirs: {}, files: [] };
      node = node.dirs[seg];
    }
    node.files.push(f);
  }
  return root;
}

function renderTreeNodes(container, node, prefix = "") {
  const filterActive = state.fileFilter.trim().length > 0;
  const dirNames = Object.keys(node.dirs).sort();
  for (const dname of dirNames) {
    const fullDir = prefix ? `${prefix}/${dname}` : dname;
    const collapsed = !filterActive && state.collapsedFolders.has(fullDir);
    const wrap = document.createElement("div");
    wrap.className = "tree-folder";

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "tree-folder-btn";
    btn.title = `${fullDir}/`;
    const caret = document.createElement("span");
    caret.className = "tree-caret";
    caret.textContent = collapsed ? "▸" : "▾";
    const lbl = document.createElement("span");
    lbl.textContent = `${dname}/`;
    btn.append(caret, lbl);
    btn.addEventListener("click", () => {
      if (state.collapsedFolders.has(fullDir)) state.collapsedFolders.delete(fullDir);
      else state.collapsedFolders.add(fullDir);
      renderFolderTree();
    });
    wrap.appendChild(btn);

    if (!collapsed) {
      const children = document.createElement("div");
      children.className = "tree-folder-children";
      renderTreeNodes(children, node.dirs[dname], fullDir);
      wrap.appendChild(children);
    }
    container.appendChild(wrap);
  }

  const sortedFiles = [...node.files].sort((a, b) => {
    const score = (x) => (x.path === "main.py" ? 0 : isSchematicFile(x.path) ? 1 : 2);
    return score(a) - score(b) || a.path.localeCompare(b.path);
  });

  for (const f of sortedFiles) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `tree-file-btn${f.path === state.activeFilePath ? " is-active" : ""}`;
    btn.title = `${f.path} (${fmtBytes(f.size_bytes)})`;

    const nm = document.createElement("span");
    nm.className = "tree-file-name";
    nm.textContent = basename(f.path);

    const meta = fileBadgeMeta(f.path, f.suffix);
    const badge = document.createElement("span");
    badge.className = `tree-badge ${meta.cls}`;
    badge.textContent = meta.label;

    btn.append(nm, badge);
    btn.addEventListener("click", async () => {
      if (isImagePath(f.path)) {
        const matchArt = state.artifacts.find((a) => a.path === f.path || a.path.endsWith(basename(f.path)));
        if (matchArt) {
          $("lightbox-title").textContent = matchArt.title;
          $("lightbox-img").src = `/api/artifacts/${encodeURIComponent(matchArt.artifact_id)}/file`;
          $("dialog-lightbox").showModal();
        } else {
          selectStagePanel("panel-artifacts");
        }
        return;
      }
      await openFile(f.path);
    });
    container.appendChild(btn);
  }
}

function renderFolderTree() {
  $("ide-root-label").textContent = state.workspaceId.toUpperCase();
  $("file-count").textContent = String(state.files.length);
  const treeEl = $("ide-folder-tree");
  treeEl.textContent = "";
  if (state.files.length === 0) {
    const d = document.createElement("div");
    d.className = "muted";
    d.style.cssText = "font-size:11px;padding:8px;";
    d.textContent = "No workspace files yet.";
    treeEl.appendChild(d);
    return;
  }
  renderTreeNodes(treeEl, buildFolderTree(state.files));
}

function renderOpenTabsBar() {
  const bar = $("ide-open-tabs");
  bar.textContent = "";
  for (const [relPath, tab] of state.openTabs.entries()) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.role = "tab";
    btn.className = `open-tab${relPath === state.activeFilePath ? " is-active" : ""}`;
    btn.title = relPath;

    const nm = document.createElement("span");
    nm.textContent = basename(relPath);
    btn.appendChild(nm);

    if (tab.dirty) {
      const dot = document.createElement("span");
      dot.className = "tab-dirty-dot";
      dot.title = "Unsaved changes";
      btn.appendChild(dot);
    }

    const closeBtn = document.createElement("span");
    closeBtn.className = "open-tab-close";
    closeBtn.textContent = "×";
    closeBtn.setAttribute("aria-label", `Close ${basename(relPath)}`);
    closeBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      closeTab(relPath);
    });
    btn.appendChild(closeBtn);

    btn.addEventListener("click", () => {
      state.activeFilePath = relPath;
      renderCodeIDE();
    });
    bar.appendChild(btn);
  }
}

function closeTab(relPath) {
  state.openTabs.delete(relPath);
  if (state.activeFilePath === relPath) {
    const remaining = Array.from(state.openTabs.keys());
    state.activeFilePath = remaining.length > 0 ? remaining[remaining.length - 1] : null;
  }
  if (state.secondaryFilePath === relPath) {
    const other = Array.from(state.openTabs.keys()).find((p) => p !== state.activeFilePath);
    state.secondaryFilePath = other || null;
  }
  renderCodeIDE();
}

function syncSplitCodeView() {
  const editable = getEditableFiles();
  const sel = $("split-file-select");
  sel.textContent = "";
  for (const f of editable) {
    const opt = document.createElement("option");
    opt.value = f.path;
    opt.textContent = f.path;
    if (f.path === state.activeFilePath) opt.selected = true;
    sel.appendChild(opt);
  }
  const tab = state.activeFilePath && state.openTabs.get(state.activeFilePath);
  const ed = $("split-code-editor");
  if (tab) {
    ed.value = tab.content;
    ed.disabled = false;
    $("btn-split-save").disabled = false;
    $("split-file-kind").textContent = fileBadgeMeta(tab.path, tab.suffix).label;
  } else {
    ed.value = "";
    ed.disabled = true;
    $("btn-split-save").disabled = true;
    $("split-file-kind").textContent = "FILE";
  }
  syncLineGutter(ed, $("split-gutter"));
}

function renderSecondaryEditor() {
  const pane = $("ide-secondary-pane");
  const toggleBtn = $("btn-toggle-dual-code");
  pane.hidden = !state.dualCodeOpen;
  toggleBtn.setAttribute("aria-pressed", String(state.dualCodeOpen));
  if (!state.dualCodeOpen) return;

  const editable = getEditableFiles();
  const sel = $("secondary-file-select");
  sel.textContent = "";
  for (const f of editable) {
    const opt = document.createElement("option");
    opt.value = f.path;
    opt.textContent = f.path;
    if (f.path === state.secondaryFilePath) opt.selected = true;
    sel.appendChild(opt);
  }

  const tab = state.secondaryFilePath && state.openTabs.get(state.secondaryFilePath);
  const ed = $("secondary-code-editor");
  if (tab) {
    ed.value = tab.content;
    ed.disabled = false;
    $("btn-save-secondary").disabled = false;
  } else {
    ed.value = "";
    ed.disabled = true;
    $("btn-save-secondary").disabled = true;
  }
  syncLineGutter(ed, $("secondary-gutter"));
}

function renderCodeIDE() {
  renderFolderTree();
  renderOpenTabsBar();

  const tab = state.activeFilePath && state.openTabs.get(state.activeFilePath);
  const ed = $("code-editor");
  const crumb = $("ide-breadcrumb");
  crumb.textContent = "";

  if (tab) {
    const segs = [state.workspaceId, ...tab.path.split("/")];
    segs.forEach((seg, idx) => {
      const sp = document.createElement("span");
      if (idx === segs.length - 1) sp.className = "crumb-file";
      sp.textContent = seg;
      crumb.appendChild(sp);
      if (idx < segs.length - 1) {
        const sep = document.createElement("span");
        sep.textContent = "›";
        crumb.appendChild(sep);
      }
    });

    if (ed.value !== tab.content) ed.value = tab.content;
    ed.disabled = false;
    $("btn-save-file").disabled = false;
    $("btn-revert-file").disabled = !tab.dirty;
    $("btn-code-native-preview").disabled = !state.activeRunId;
    setCodeStatus(tab.dirty ? "Modified · ⌘S to save" : "Synced with workspace", tab.dirty ? "muted" : "ok");
  } else {
    crumb.innerHTML = '<span class="muted">Select any file from the workspace folder tree</span>';
    ed.value = "";
    ed.disabled = true;
    $("btn-save-file").disabled = true;
    $("btn-revert-file").disabled = true;
    $("btn-code-native-preview").disabled = !state.activeRunId;
    setCodeStatus("Ready", "muted");
  }

  syncLineGutter(ed, $("code-gutter"));
  updateCursorStatus();
  renderSecondaryEditor();
  syncSplitCodeView();
}

async function openFile(relPath, opts = {}) {
  if (!relPath) return;
  let tab = state.openTabs.get(relPath);
  if (!tab || opts.forceReload) {
    const ws = encodeURIComponent(state.workspaceId);
    const data = await api(`/api/workspaces/${ws}/file?path=${encodeURIComponent(relPath)}`);
    tab = {
      path: relPath,
      content: data.content || "",
      savedContent: data.content || "",
      dirty: false,
      kind: data.kind || "",
      suffix: data.suffix || "",
    };
    state.openTabs.set(relPath, tab);
  }
  if (opts.asSecondary) {
    state.secondaryFilePath = relPath;
  } else {
    state.activeFilePath = relPath;
  }
  renderCodeIDE();
}

async function ensureDefaultOpenFile() {
  const editable = getEditableFiles();
  if (editable.length === 0) return;
  const preferred =
    editable.find((f) => isSchematicFile(f.path)) ||
    editable.find((f) => f.path === "main.py") ||
    editable[0];
  await openFile(preferred.path).catch(() => {});
  // Pre-open a second file tab (main.py if schematic is active) so multi-file tabs shine immediately
  const second = editable.find((f) => f.path !== preferred.path && (f.path === "main.py" || isSchematicFile(f.path)));
  if (second && !state.openTabs.has(second.path)) {
    try {
      const ws = encodeURIComponent(state.workspaceId);
      const data = await api(`/api/workspaces/${ws}/file?path=${encodeURIComponent(second.path)}`);
      state.openTabs.set(second.path, {
        path: second.path,
        content: data.content || "",
        savedContent: data.content || "",
        dirty: false,
        kind: data.kind || "",
        suffix: data.suffix || "",
      });
      renderOpenTabsBar();
    } catch {
      // optional preload
    }
  }
}

async function saveFileTab(relPath) {
  const tab = relPath && state.openTabs.get(relPath);
  if (!tab) return false;
  const ws = encodeURIComponent(state.workspaceId);
  setCodeStatus("Saving...", "muted");
  try {
    const res = await api(`/api/workspaces/${ws}/file`, {
      method: "PUT",
      body: JSON.stringify({ path: tab.path, content: tab.content }),
    });
    tab.savedContent = tab.content;
    tab.dirty = false;
    setCodeStatus(`Saved · ${fmtBytes(res.size_bytes ?? tab.content.length)}`, "ok");
    renderOpenTabsBar();
    $("btn-revert-file").disabled = true;
    await refreshWorkspaceData();
    return true;
  } catch (err) {
    setCodeStatus(`Save blocked: ${err.message}`, "err");
    return false;
  }
}

/* ---------- Checkpoints, Artifacts & Knowledge Base ---------- */
function renderCheckpoints() {
  const el = $("checkpoint-list");
  el.textContent = "";
  if (state.checkpoints.length === 0) {
    const d = document.createElement("div");
    d.className = "muted";
    d.style.cssText = "font-size:10.5px;padding:4px 6px;";
    d.textContent = "Auto-created before workspace edits.";
    el.appendChild(d);
    return;
  }
  for (const cp of state.checkpoints) {
    const item = document.createElement("div");
    item.className = "ide-item mono";
    item.title = `${cp.checkpoint_id} · ${(cp.files || []).length} files · ${String(cp.created_at).slice(0, 19)}`;
    const left = document.createElement("span");
    left.textContent = cp.checkpoint_id;
    const tag = document.createElement("span");
    tag.className = "ide-tag";
    tag.textContent = (cp.label || "SNAP").slice(0, 6).toUpperCase();
    item.append(left, tag);
    el.appendChild(item);
  }
}

function renderArtifacts() {
  const grid = $("artifact-grid");
  grid.textContent = "";
  if (state.artifacts.length === 0) {
    const d = document.createElement("div");
    d.className = "muted small-empty";
    d.textContent = "No plots, native Elodin Editor screenshots, or verification artifacts yet.";
    grid.appendChild(d);
    return;
  }
  for (const a of state.artifacts) {
    const card = document.createElement("div");
    card.className = "artifact-card";
    if (isImagePath(a.path)) {
      const img = document.createElement("img");
      img.src = `/api/artifacts/${encodeURIComponent(a.artifact_id)}/file`;
      img.alt = a.title;
      img.addEventListener("click", () => {
        $("lightbox-title").textContent = a.title;
        $("lightbox-img").src = img.src;
        $("dialog-lightbox").showModal();
      });
      card.appendChild(img);
    } else {
      // Uniform structured preview header for verification & schematic artifacts (no empty black void!)
      const ph = document.createElement("div");
      ph.className = "artifact-placeholder mono";
      const isVer = String(a.kind).includes("verification");
      const isSch = String(a.kind).includes("schematic");
      const badge = document.createElement("span");
      badge.className = `status-tag ${isVer ? "status-ok" : "status-run"}`;
      badge.textContent = isVer ? "VERIFICATION EVIDENCE" : isSch ? "ELODIN UI SCHEMATIC" : String(a.kind).toUpperCase();
      const sub = document.createElement("span");
      sub.className = "muted";
      sub.style.fontSize = "11px";
      sub.textContent = basename(a.path);
      ph.append(badge, sub);
      ph.addEventListener("click", async () => {
        if (isVer) {
          selectStagePanel("panel-execution");
        } else {
          try {
            await openFile(a.path);
            selectStagePanel("panel-code");
          } catch {
            selectStagePanel("panel-code");
          }
        }
      });
      card.appendChild(ph);
    }

    const meta = document.createElement("div");
    meta.className = "artifact-meta";
    const title = document.createElement("strong");
    title.textContent = a.title;
    const sub = document.createElement("span");
    sub.className = "mono muted";
    sub.style.fontSize = "11px";
    sub.textContent = `${a.kind} · ${a.run_id || "workspace"}`;
    meta.append(title, sub);
    card.appendChild(meta);
    grid.appendChild(card);
  }
}

async function loadKnowledge() {
  try {
    const data = await api("/api/knowledge");
    const docList = $("kb-doc-list");
    docList.textContent = "";
    for (const d of data.docs || []) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "drawer-row";
      const top = document.createElement("div");
      top.className = "drawer-row-line";
      const title = document.createElement("span");
      title.className = "drawer-row-main";
      title.textContent = d.title;
      const ver = document.createElement("span");
      ver.className = "mono muted";
      ver.style.fontSize = "10.5px";
      ver.textContent = `v${d.elodin_version}`;
      top.append(title, ver);
      const sum = document.createElement("div");
      sum.className = "drawer-row-sub";
      sum.textContent = d.summary;
      btn.append(top, sum);
      btn.addEventListener("click", async () => {
        const full = await api(`/api/knowledge/${encodeURIComponent(d.id)}`);
        $("kb-doc-viewer").textContent = full.content;
      });
      docList.appendChild(btn);
    }

    const wfList = $("workflow-list");
    wfList.textContent = "";
    for (const wf of data.workflows || []) {
      const item = document.createElement("div");
      item.className = "drawer-row";
      const top = document.createElement("div");
      top.className = "drawer-row-line";
      const name = document.createElement("span");
      name.className = "drawer-row-main";
      name.textContent = `${wf.name} (${wf.id})`;
      const badge = document.createElement("span");
      badge.className = `status-tag ${wf.regression_verified ? "status-ok" : "status-warn"}`;
      badge.textContent = wf.regression_verified ? "VERIFIED" : "DRAFT";
      top.append(name, badge);
      const desc = document.createElement("div");
      desc.className = "drawer-row-sub";
      desc.textContent = wf.description;
      item.append(top, desc);
      wfList.appendChild(item);
    }
  } catch {
    // non-fatal
  }
}

/* ---------- Event Wiring ---------- */
function bindEditorEvents(textarea, gutter, getPath, onSave) {
  textarea.addEventListener("input", () => {
    const path = getPath();
    if (!path) return;
    const tab = state.openTabs.get(path);
    if (!tab) return;
    tab.content = textarea.value;
    tab.dirty = tab.content !== tab.savedContent;
    syncLineGutter(textarea, gutter);
    if (path === state.activeFilePath) {
      $("btn-revert-file").disabled = !tab.dirty;
      setCodeStatus(tab.dirty ? "Modified · ⌘S to save" : "Synced with workspace", "muted");
      // Keep primary & split editors mirrored if viewing same file
      if (textarea.id === "code-editor" && $("split-code-editor").value !== tab.content) {
        $("split-code-editor").value = tab.content;
        syncLineGutter($("split-code-editor"), $("split-gutter"));
      } else if (textarea.id === "split-code-editor" && $("code-editor").value !== tab.content) {
        $("code-editor").value = tab.content;
        syncLineGutter($("code-editor"), $("code-gutter"));
      }
    }
    renderOpenTabsBar();
  });

  textarea.addEventListener("scroll", () => {
    gutter.scrollTop = textarea.scrollTop;
  });

  textarea.addEventListener("click", updateCursorStatus);
  textarea.addEventListener("keyup", updateCursorStatus);

  textarea.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s") {
      e.preventDefault();
      onSave();
      return;
    }
    if (e.key === "Tab") {
      e.preventDefault();
      const start = textarea.selectionStart;
      const end = textarea.selectionEnd;
      textarea.value = textarea.value.slice(0, start) + "    " + textarea.value.slice(end);
      textarea.selectionStart = textarea.selectionEnd = start + 4;
      textarea.dispatchEvent(new Event("input"));
    }
  });
}

function bind3DCanvasControls(canvas) {
  canvas.addEventListener("pointerdown", (e) => {
    state.cam.dragging = true;
    state.cam.lastX = e.clientX;
    state.cam.lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!state.cam.dragging) return;
    state.cam.yaw += (e.clientX - state.cam.lastX) * 0.01;
    state.cam.pitch = Math.max(-1.45, Math.min(1.45, state.cam.pitch + (e.clientY - state.cam.lastY) * 0.01));
    state.cam.lastX = e.clientX;
    state.cam.lastY = e.clientY;
    renderAll3D();
  });
  canvas.addEventListener("pointerup", () => {
    state.cam.dragging = false;
  });
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      state.cam.zoom = Math.max(0.35, Math.min(5.0, state.cam.zoom * (e.deltaY < 0 ? 1.1 : 0.91)));
      renderAll3D();
    },
    { passive: false }
  );
}

function setupInteractions() {
  // Drawer toggles
  $("btn-toggle-drawer").addEventListener("click", () => setDrawer(!state.drawerOpen));
  $("btn-close-drawer").addEventListener("click", () => setDrawer(false));

  // Knowledge dialog triggers
  const kbDlg = $("dialog-knowledge");
  $("btn-open-kb").addEventListener("click", () => kbDlg.showModal());
  $("btn-open-workflows").addEventListener("click", () => kbDlg.showModal());

  // Expand workbench (hide chat for full-width IDE/3D)
  $("btn-toggle-expand-stage").addEventListener("click", () => {
    state.stageExpanded = !state.stageExpanded;
    document.documentElement.dataset.stageExpanded = String(state.stageExpanded);
    $("btn-toggle-expand-stage").classList.toggle("is-active", state.stageExpanded);
    $("btn-toggle-expand-stage").title = state.stageExpanded ? "Restore split chat view" : "Expand workbench (hide chat)";
    requestAnimationFrame(() => renderAll3D());
  });

  // New Thread -> calm welcome canvas
  $("btn-new-thread").addEventListener("click", () => {
    state.forceWelcome = true;
    updateLayoutMode();
    $("objective-input").focus();
  });

  // Provider / Model / Budget Popover
  $("btn-model-menu").addEventListener("click", (e) => {
    e.stopPropagation();
    setModelPopover(!state.modelPopoverOpen);
  });
  document.addEventListener("click", (e) => {
    if (state.modelPopoverOpen && !$("model-popover").contains(e.target) && e.target !== $("btn-model-menu")) {
      setModelPopover(false);
    }
  });
  $("provider-select").addEventListener("change", (e) => syncProviderModels(e.target.value));
  $("model-select").addEventListener("change", syncComposerModelChip);
  $("custom-model-input").addEventListener("input", syncComposerModelChip);
  $("budget-input").addEventListener("input", syncComposerModelChip);

  // @ Context button attaches active run or open file
  $("btn-attach-ctx").addEventListener("click", () => {
    const candidates = [];
    if (state.activeRunId) candidates.push({ label: `@${state.activeRunId}`, text: `Active simulation run: ${state.activeRunId}` });
    if (state.activeFilePath) candidates.push({ label: `@${basename(state.activeFilePath)}`, text: `Workspace file: ${state.activeFilePath}` });
    const next = candidates.find((c) => !state.attachedContexts.some((x) => x.label === c.label));
    if (next) {
      state.attachedContexts.push(next);
      renderAttachedContexts();
    }
  });

  // Workspace switcher
  $("workspace-select").addEventListener("change", async (e) => {
    state.workspaceId = e.target.value;
    state.forceWelcome = false;
    state.activeTaskId = null;
    state.activeRunId = null;
    state.activeRunTelemetry = null;
    state.openTabs.clear();
    state.activeFilePath = null;
    state.secondaryFilePath = null;
    state.dualCodeOpen = false;
    state.selectedCompareRuns.clear();
    state.hiddenEntities.clear();
    state.attachedContexts = [];
    renderAttachedContexts();
    await refreshWorkspaceData();
  });

  // New Workspace native <dialog>
  const newWsDlg = $("dialog-new-ws");
  $("btn-new-workspace").addEventListener("click", () => {
    $("new-ws-name").value = "";
    newWsDlg.showModal();
  });
  newWsDlg.addEventListener("close", async () => {
    const rv = newWsDlg.returnValue;
    newWsDlg.returnValue = "";
    if (rv === "create") {
      const nm = $("new-ws-name").value.trim();
      const tpl = $("new-ws-template").value || null;
      if (!nm) return;
      const res = await api("/api/workspaces", {
        method: "POST",
        body: JSON.stringify({ workspace_id: nm, template: tpl }),
      });
      state.workspaceId = res.workspace_id;
      state.forceWelcome = false;
      state.activeTaskId = null;
      state.activeRunId = null;
      state.openTabs.clear();
      state.activeFilePath = null;
      state.secondaryFilePath = null;
      state.hiddenEntities.clear();
      setDrawer(false);
      await refreshWorkspaces();
      await refreshWorkspaceData();
    }
  });

  // New File native <dialog>
  const newFileDlg = $("dialog-new-file");
  $("btn-new-file").addEventListener("click", () => {
    $("new-file-path").value = "";
    newFileDlg.showModal();
  });
  newFileDlg.addEventListener("close", async () => {
    const rv = newFileDlg.returnValue;
    newFileDlg.returnValue = "";
    if (rv === "create") {
      const relPath = $("new-file-path").value.trim().replace(/^\/+/, "");
      if (!relPath) return;
      const ws = encodeURIComponent(state.workspaceId);
      const stub = relPath.endsWith(".py")
        ? '"""Elodin module."""\nimport elodin as el\n'
        : relPath.endsWith(".kdl")
          ? "// Elodin schematic layout\n"
          : "";
      try {
        await api(`/api/workspaces/${ws}/file`, {
          method: "POST",
          body: JSON.stringify({ path: relPath, content: stub }),
        });
        await refreshWorkspaceData();
        await openFile(relPath, { forceReload: true });
      } catch (err) {
        setCodeStatus(`Create failed: ${err.message}`, "err");
      }
    }
  });

  // Starter prompt cards on Welcome Stage
  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      $("objective-input").value = chip.dataset.prompt || "";
      $("objective-input").focus();
    });
  });

  // Cmd/Ctrl+Enter submits objective
  $("objective-input").addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      $("objective-form").requestSubmit();
    }
  });

  // Submit engineering objective
  $("objective-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const rawObjective = $("objective-input").value.trim();
    if (!rawObjective) return;

    const ctxSuffix =
      state.attachedContexts.length > 0
        ? `\n\n[Context: ${state.attachedContexts.map((c) => c.text).join("; ")}]`
        : "";
    const objective = rawObjective + ctxSuffix;

    const provider = $("provider-select").value || "openai";
    const customModel = ($("custom-model-input").value || "").trim();
    const model = customModel || $("model-select").value;
    const budget = parseFloat($("budget-input").value) || 0.25;
    const allow_frontier = /^(gpt-6-astra|gpt-6\.2-astra|gpt-5\.5-pro|gpt-5\.4-pro)/i.test(model);

    setModelPopover(false);
    $("btn-run-objective").disabled = true;
    try {
      const res = await api(`/api/workspaces/${encodeURIComponent(state.workspaceId)}/tasks`, {
        method: "POST",
        body: JSON.stringify({ objective, provider, model, budget_usd: budget, allow_frontier }),
      });
      $("objective-input").value = "";
      state.attachedContexts = [];
      renderAttachedContexts();
      state.forceWelcome = false;
      state.activeTaskId = res.task_id;
      await refreshWorkspaceData();
      subscribeTaskEvents(res.task_id);
    } catch (err) {
      setCodeStatus(`Task start failed: ${err.message}`, "err");
      const stream = $("chat-stream");
      const errDiv = document.createElement("div");
      errDiv.className = "agent-text";
      errDiv.style.color = "var(--reddish)";
      errDiv.textContent = `Failed to start objective: ${err.message}`;
      stream.appendChild(errDiv);
    } finally {
      $("btn-run-objective").disabled = false;
    }
  });

  // Cancel, Resume & Clarify
  $("btn-cancel-task").addEventListener("click", async () => {
    if (!state.activeTaskId) return;
    await api(`/api/tasks/${encodeURIComponent(state.activeTaskId)}/cancel`, { method: "POST" });
    await loadTaskDetail(state.activeTaskId);
  });
  $("btn-resume-task").addEventListener("click", async () => {
    if (!state.activeTaskId) return;
    await api(`/api/tasks/${encodeURIComponent(state.activeTaskId)}/resume`, { method: "POST" });
    subscribeTaskEvents(state.activeTaskId);
  });
  $("clarify-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.activeTaskId) return;
    const reply = $("clarify-input").value.trim();
    if (!reply) return;
    $("clarify-input").value = "";
    await api(`/api/tasks/${encodeURIComponent(state.activeTaskId)}/clarify`, {
      method: "POST",
      body: JSON.stringify({ reply }),
    });
    subscribeTaskEvents(state.activeTaskId);
  });

  // Split divider drag resizing
  const divider = $("split-divider");
  let resizing = false;
  divider.addEventListener("pointerdown", (e) => {
    resizing = true;
    divider.classList.add("is-dragging");
    divider.setPointerCapture(e.pointerId);
  });
  divider.addEventListener("pointermove", (e) => {
    if (!resizing) return;
    const box = $("split-root").getBoundingClientRect();
    const pct = Math.max(28, Math.min(62, ((e.clientX - box.left) / box.width) * 100));
    $("chat-col").style.width = `${pct.toFixed(1)}%`;
    renderAll3D();
  });
  divider.addEventListener("pointerup", () => {
    resizing = false;
    divider.classList.remove("is-dragging");
  });

  // Telemetry & Native Elodin Editor Actions
  $("component-select").addEventListener("change", renderPlot);
  $("btn-open-native-editor").addEventListener("click", async () => {
    if (!state.activeRunId) return;
    const res = await api(`/api/runs/${encodeURIComponent(state.activeRunId)}/native-editor`, { method: "POST" });
    $("active-run-meta").textContent = res.ok ? `Native Editor launched (PID ${res.pid})` : `Launch failed: ${res.error}`;
  });
  $("btn-native-screenshot").addEventListener("click", async () => {
    if (!state.activeRunId) return;
    const btn = $("btn-native-screenshot");
    btn.disabled = true;
    btn.textContent = "Capturing…";
    try {
      const res = await api(`/api/runs/${encodeURIComponent(state.activeRunId)}/native-screenshot`, { method: "POST" });
      await refreshWorkspaceData();
      if (res.ok) selectStagePanel("panel-artifacts");
    } finally {
      btn.disabled = !state.activeRunId;
      btn.textContent = "Capture Metal 3D";
    }
  });

  // Multi-run comparison
  $("btn-run-compare").addEventListener("click", async () => {
    const ids = Array.from(state.selectedCompareRuns);
    const tbody = $("compare-tbody");
    if (ids.length < 2) {
      tbody.innerHTML = '<tr><td colspan="5" class="muted">Check at least 2 simulation runs above to compare.</td></tr>';
      return;
    }
    const entity = $("compare-entity").value.trim();
    const component = $("compare-component").value.trim() || "world_pos";
    const res = await api("/api/runs/compare", {
      method: "POST",
      body: JSON.stringify({ run_ids: ids, entity, component }),
    });
    tbody.textContent = "";
    const pairsObj = (res.comparison && res.comparison.pairwise) || {};
    const pairEntries = Array.isArray(pairsObj) ? pairsObj.map((p) => [p.pair || "pair", p]) : Object.entries(pairsObj);
    if (pairEntries.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 5;
      td.textContent = JSON.stringify(res.comparison || {});
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }
    for (const [pairKey, p] of pairEntries) {
      const label = p.run_a && p.run_b ? `${p.run_a} vs ${p.run_b}` : pairKey;
      if (p.l2_rmse !== undefined) {
        const trSum = document.createElement("tr");
        [label, "ALL (Vector L2)", fmtNum(p.l2_rmse), fmtNum(p.max_vec_err ?? p.linf_max_dev), "—"].forEach((v) => {
          const td = document.createElement("td");
          td.style.color = "var(--turquoise)";
          td.textContent = String(v);
          trSum.appendChild(td);
        });
        tbody.appendChild(trSum);
      }
      const colsObj = p.per_column || p.columns || {};
      for (const [col, metrics] of Object.entries(colsObj)) {
        const tr = document.createElement("tr");
        [label, col, fmtNum(metrics.rmse), fmtNum(metrics.max_abs_diff), fmtNum(metrics.final_delta)].forEach((v) => {
          const td = document.createElement("td");
          td.textContent = String(v);
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
      }
    }
  });

  // Multi-File IDE & Split 3D+Code Wiring
  $("ide-file-filter").addEventListener("input", (e) => {
    state.fileFilter = e.target.value;
    renderFolderTree();
  });

  bindEditorEvents($("code-editor"), $("code-gutter"), () => state.activeFilePath, () => saveFileTab(state.activeFilePath));
  bindEditorEvents($("split-code-editor"), $("split-gutter"), () => state.activeFilePath, () => saveFileTab(state.activeFilePath));
  bindEditorEvents($("secondary-code-editor"), $("secondary-gutter"), () => state.secondaryFilePath, () => saveFileTab(state.secondaryFilePath));

  $("btn-save-file").addEventListener("click", () => saveFileTab(state.activeFilePath));
  $("btn-split-save").addEventListener("click", () => saveFileTab(state.activeFilePath));
  $("btn-save-secondary").addEventListener("click", () => saveFileTab(state.secondaryFilePath));

  $("btn-revert-file").addEventListener("click", () => {
    const tab = state.activeFilePath && state.openTabs.get(state.activeFilePath);
    if (!tab) return;
    tab.content = tab.savedContent;
    tab.dirty = false;
    renderCodeIDE();
  });

  $("split-file-select").addEventListener("change", async (e) => {
    if (e.target.value) await openFile(e.target.value);
  });
  $("btn-split-open-ide").addEventListener("click", () => selectStagePanel("panel-code"));
  $("btn-expand-3d").addEventListener("click", () => selectStagePanel("panel-telemetry"));

  $("btn-toggle-dual-code").addEventListener("click", async () => {
    state.dualCodeOpen = !state.dualCodeOpen;
    if (state.dualCodeOpen && !state.secondaryFilePath) {
      const other = getEditableFiles().find((f) => f.path !== state.activeFilePath) || getEditableFiles()[0];
      if (other) await openFile(other.path, { asSecondary: true });
    }
    renderSecondaryEditor();
  });
  $("btn-close-dual").addEventListener("click", () => {
    state.dualCodeOpen = false;
    renderSecondaryEditor();
  });
  $("secondary-file-select").addEventListener("change", async (e) => {
    if (e.target.value) await openFile(e.target.value, { asSecondary: true });
  });

  $("btn-code-native-preview").addEventListener("click", async () => {
    if (!state.activeRunId) {
      setCodeStatus("Select a recorded simulation run first.", "err");
      return;
    }
    const btn = $("btn-code-native-preview");
    const activeTab = state.activeFilePath && state.openTabs.get(state.activeFilePath);
    const useOpenSchematic = isSchematicFile(state.activeFilePath);
    if (useOpenSchematic && activeTab && activeTab.dirty) {
      const ok = await saveFileTab(state.activeFilePath);
      if (!ok) return;
    }
    btn.disabled = true;
    btn.textContent = "Capturing…";
    setCodeStatus("Launching native Elodin 3D preview...", "muted");
    try {
      const body = useOpenSchematic ? { schematic_path: state.activeFilePath } : {};
      const res = await api(`/api/runs/${encodeURIComponent(state.activeRunId)}/native-screenshot`, {
        method: "POST",
        body: JSON.stringify(body),
      });
      await refreshWorkspaceData();
      if (res.ok) {
        setCodeStatus("Native 3D preview captured.", "ok");
        selectStagePanel("panel-artifacts");
      } else {
        setCodeStatus(`Preview failed: ${res.error || "unknown error"}`, "err");
      }
    } catch (err) {
      setCodeStatus(`Preview error: ${err.message}`, "err");
    } finally {
      btn.disabled = !state.activeRunId;
      btn.textContent = "Metal 3D";
    }
  });

  // 3D Viewport & Playback
  bind3DCanvasControls($("canvas-3d"));
  bind3DCanvasControls($("canvas-3d-split"));

  $("btn-reset-cam").addEventListener("click", () => {
    state.cam.yaw = 0.72;
    state.cam.pitch = 0.45;
    state.cam.zoom = 1.0;
    renderAll3D();
  });
  $("btn-toggle-grid").addEventListener("click", () => {
    state.showGrid = !state.showGrid;
    renderAll3D();
  });
  $("time-scrubber").addEventListener("input", (e) => {
    state.scrubFrac = Number(e.target.value) / 100;
    renderAll3D();
    renderPlot();
  });
  $("btn-play-pause").addEventListener("click", () => {
    state.playing = !state.playing;
    $("btn-play-pause").textContent = state.playing ? "Pause" : "Play";
    if (state.playing) {
      if (state.scrubFrac >= 0.99) state.scrubFrac = 0;
      const tick = () => {
        if (!state.playing) return;
        state.scrubFrac += 0.008;
        if (state.scrubFrac >= 1.0) {
          state.scrubFrac = 1.0;
          state.playing = false;
          $("btn-play-pause").textContent = "Play";
        }
        $("time-scrubber").value = String(Math.round(state.scrubFrac * 100));
        renderAll3D();
        renderPlot();
        if (state.playing) state.playRaf = requestAnimationFrame(tick);
      };
      state.playRaf = requestAnimationFrame(tick);
    }
  });

  window.addEventListener("resize", () => {
    renderAll3D();
    renderPlot();
  });
}

async function init() {
  setupTabs();
  setupInteractions();
  syncProviderModels($("provider-select").value);

  const q = new URLSearchParams(window.location.search);
  const qWs = q.get("workspace");
  const qTab = q.get("tab");
  if (qWs) state.workspaceId = qWs;
  if (q.get("welcome") === "1") state.forceWelcome = true;

  await refreshHeader();
  await refreshWorkspaces();
  await refreshWorkspaceData();
  await loadKnowledge();

  const tabMap = {
    viewport: "panel-telemetry",
    split: "panel-split",
    code: "panel-code",
    verify: "panel-execution",
    compare: "panel-compare",
    artifacts: "panel-artifacts",
  };
  if (qTab && tabMap[qTab]) {
    selectStagePanel(tabMap[qTab]);
  }
}

init();
