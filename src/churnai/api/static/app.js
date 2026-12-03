// ChurnAI dashboard. Talks to the same FastAPI service that serves this page, so every
// call uses a relative URL (../predict from /ui/) and works locally and on Azure alike.
"use strict";

const API = "..";

const PRESETS = {
  low: {
    credit_score: 720, geography: "France", gender: "Male", age: 32, tenure: 6, balance: 0,
    num_of_products: 2, has_cr_card: 1, is_active_member: 1, estimated_salary: 85000,
    satisfaction_score: 4, card_type: "GOLD", point_earned: 600,
  },
  high: {
    credit_score: 560, geography: "Germany", gender: "Female", age: 58, tenure: 2, balance: 125000,
    num_of_products: 3, has_cr_card: 1, is_active_member: 0, estimated_salary: 60000,
    satisfaction_score: 2, card_type: "SILVER", point_earned: 300,
  },
};

const NUMERIC = ["credit_score", "age", "tenure", "balance", "num_of_products", "has_cr_card",
  "is_active_member", "estimated_salary", "satisfaction_score", "point_earned"];

const $ = (id) => document.getElementById(id);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "style") node.style.cssText = v;
    else node.setAttribute(k, v);
  }
  for (const c of children) node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return node;
}

async function api(path, options = {}) {
  // Headers go last, so a caller's extra header (X-Customer-ID) never drops Content-Type.
  // no-store: live numbers (/stats, /drift/alerts) must never come from the browser cache.
  const res = await fetch(`${API}${path}`, {
    cache: "no-store",
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
  });
  let body = null;
  try { body = await res.json(); } catch { /* not JSON */ }
  if (!res.ok) {
    const err = new Error(explainError(res.status, body));
    err.status = res.status;
    throw err;
  }
  return body;
}

function explainError(status, body) {
  if (status === 422 && body && Array.isArray(body.detail)) {
    return body.detail.map((d) => `${(d.loc || []).slice(-1)[0]}: ${d.msg}`).join(" · ");
  }
  if (body && typeof body.detail === "string") return body.detail;
  return `The service answered ${status}.`;
}

const pct = (x) => `${(x * 100).toFixed(1)}%`;
const fmt = (x, d = 1) => (x === null || x === undefined ? "–" : Number(x).toFixed(d));

// ------------------------------------------------------------------ tabs ---
const loaders = {};
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => {
      t.classList.toggle("active", t === tab);
      t.setAttribute("aria-selected", t === tab ? "true" : "false");
    });
    document.querySelectorAll(".panel").forEach((p) => { p.hidden = p.id !== `panel-${tab.dataset.tab}`; });
    if (loaders[tab.dataset.tab]) loaders[tab.dataset.tab]();
  });
});

// ---------------------------------------------------------------- health ---
async function loadHealth() {
  try {
    const h = await api("/health");
    $("status-dot").className = `dot ${h.status === "ok" ? "ok" : "bad"}`;
    $("status-text").textContent = h.status === "ok"
      ? `Live · ${h.model_version} · build ${h.build}`
      : "Service up, model not loaded";
    return h;
  } catch {
    $("status-dot").className = "dot bad";
    $("status-text").textContent = "Service not reachable";
    return null;
  }
}

// --------------------------------------------------------------- predict ---
const form = $("customer-form");

function fillForm(values) {
  for (const [k, v] of Object.entries(values)) {
    if (form.elements[k]) form.elements[k].value = v;
  }
}

function readCustomer() {
  const data = {};
  for (const field of form.elements) {
    if (!field.name || field.name === "customer_id") continue;
    data[field.name] = NUMERIC.includes(field.name) ? Number(field.value) : field.value;
  }
  return data;
}

document.querySelectorAll("[data-preset]").forEach((b) =>
  b.addEventListener("click", () => fillForm(PRESETS[b.dataset.preset])));

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  $("form-error").textContent = "";
  if (!form.checkValidity()) {
    $("form-error").textContent = "Some values are out of range. Check the fields marked in orange.";
    return;
  }
  const button = $("predict-btn");
  button.disabled = true;
  button.textContent = "Predicting…";
  const customerId = form.elements.customer_id.value.trim();
  try {
    const result = await api("/explain", {
      method: "POST",
      headers: customerId ? { "X-Customer-ID": customerId } : {},
      body: JSON.stringify(readCustomer()),
    });
    showResult(result);
  } catch (err) {
    $("form-error").textContent = err.message;
  } finally {
    button.disabled = false;
    button.textContent = "Predict and explain";
  }
});

function showResult(r) {
  $("result-empty").hidden = true;
  $("result-body").hidden = false;

  const leave = r.churn_prediction;
  const verdict = $("verdict");
  verdict.className = `verdict ${leave ? "leave" : "stay"}`;
  verdict.textContent = leave ? "Likely to leave" : "Likely to stay";

  $("prob-num").textContent = pct(r.churn_probability);
  const fill = $("meter-fill");
  fill.style.width = `${(r.churn_probability * 100).toFixed(1)}%`;
  fill.classList.toggle("high", leave);
  $("meter-mark").style.left = `calc(${(r.threshold * 100).toFixed(1)}% - 1px)`;
  $("threshold").textContent = r.threshold.toFixed(2);
  $("model-version").textContent = r.model_version;
  $("variant").textContent = r.model_variant === "B" ? "Model B (challenger)" : "Model A (champion)";

  const list = $("shap-list");
  list.replaceChildren();
  const maxAbs = Math.max(...r.top_features.map((f) => Math.abs(f.shap_value)), 1e-9);
  for (const f of r.top_features) {
    const up = f.shap_value > 0;
    const width = (Math.abs(f.shap_value) / maxAbs) * 50; // half the bar each side
    list.append(el("li", {},
      el("div", { class: "feat" }, f.feature, el("small", {}, `value: ${f.value}`)),
      el("div", { class: "bar", title: up ? "increases churn risk" : "decreases churn risk" },
        el("span", { class: up ? "up" : "down", style: `width:${width}%` })),
      el("div", { class: `val ${up ? "up" : "down"}` }, `${up ? "+" : ""}${f.shap_value.toFixed(2)}`),
    ));
  }
}

// ------------------------------------------------------------ monitoring ---
function secondsToText(s) {
  if (s < 60) return `${Math.round(s)} s`;
  if (s < 3600) return `${Math.round(s / 60)} min`;
  if (s < 86400) return `${(s / 3600).toFixed(1)} h`;
  return `${(s / 86400).toFixed(1)} days`;
}

async function loadMonitor() {
  const [health, stats] = await Promise.all([loadHealth(), api("/stats").catch(() => null)]);
  if (health) {
    $("m-status").textContent = health.status === "ok" ? "OK" : "Down";
    $("m-build").textContent = `build ${health.build}`;
    $("m-uptime").textContent = secondsToText(health.uptime_seconds);
    $("m-model").textContent = health.model_version || "no model";
  }
  if (!stats) return;
  $("m-requests").textContent = stats.requests_total;
  $("m-errors").textContent = `${stats.errors_total} errors`;
  $("m-p50").textContent = stats.latency.p50_ms === null ? "–" : `${fmt(stats.latency.p50_ms)} ms`;
  $("m-p95").textContent = `p95 ${fmt(stats.latency.p95_ms)} ms · p99 ${fmt(stats.latency.p99_ms)} ms`;

  const body = $("route-table");
  body.replaceChildren();
  const routes = Object.keys(stats.requests_by_route).sort();
  if (!routes.length) {
    body.append(el("tr", {}, el("td", { colspan: "6", class: "muted" }, "No requests yet.")));
    return;
  }
  for (const route of routes) {
    const lat = (stats.latency_by_route || {})[route] || {};
    body.append(el("tr", {},
      el("td", {}, route),
      el("td", { class: "num" }, stats.requests_by_route[route]),
      el("td", { class: "num" }, (stats.errors_by_route || {})[route] || 0),
      el("td", { class: "num" }, fmt(lat.p50_ms)),
      el("td", { class: "num" }, fmt(lat.p95_ms)),
      el("td", { class: "num" }, fmt(lat.p99_ms)),
    ));
  }
}
loaders.monitor = loadMonitor;
$("monitor-refresh").addEventListener("click", loadMonitor);

// -------------------------------------------------------------------- A/B ---
const VERDICTS = {
  promote_B: "Promote B: the challenger is proven better",
  keep_A: "Keep A: B is not clearly better",
  inconclusive_underpowered: "Not enough data yet: keep collecting",
  insufficient_data: "Waiting for outcomes on /feedback",
};

function armCard(label, arm, cls) {
  const rows = [
    ["Customers", arm.customers], ["Churners", arm.churners],
    ["Recall", fmt(arm.recall, 3)], ["Precision", fmt(arm.precision, 3)],
    ["Cost per customer", fmt(arm.cost_per_customer, 2)],
  ];
  const dl = el("dl");
  for (const [k, v] of rows) dl.append(el("dt", {}, k), el("dd", {}, v));
  return el("div", { class: `arm ${cls}` }, el("h4", {}, label), dl);
}

async function loadAB() {
  try {
    const r = await api("/ab/results");
    $("ab-off").hidden = true;
    $("ab-on").hidden = false;
    $("ab-verdict").textContent = VERDICTS[r.verdict] || r.verdict;
    const arms = $("ab-arms");
    arms.replaceChildren();
    if (r.a && r.b) {
      arms.append(armCard("A · champion", r.a, "a"), armCard("B · challenger", r.b, "b"));
      arms.append(el("p", { class: "note", style: "grid-column:1/-1" },
        `Recall difference ${fmt(r.recall_diff, 3)}, p-value ${fmt(r.recall_p_value, 3)} ` +
        "(above 0.05 means the difference could be chance)."));
    } else if (r.reason) {
      arms.append(el("p", { class: "muted" }, `${r.customers} customers with outcomes so far: ${r.reason}.`));
    }
  } catch (err) {
    if (err.status === 404) {
      $("ab-off").hidden = false;
      $("ab-on").hidden = true;
    } else {
      $("ab-verdict").textContent = err.message;
    }
  }
}
loaders.ab = loadAB;
$("ab-refresh").addEventListener("click", loadAB);

$("ab-simulate").addEventListener("click", async () => {
  const button = $("ab-simulate");
  button.disabled = true;
  const counts = { A: [], B: [] };
  const base = PRESETS.low;
  const calls = Array.from({ length: 20 }, (_, i) => {
    const id = `demo-${Date.now().toString(36)}-${i}`;
    const customer = { ...base, age: 25 + ((i * 7) % 50), num_of_products: 1 + (i % 3) };
    return api("/predict", { method: "POST", headers: { "X-Customer-ID": id }, body: JSON.stringify(customer) })
      .then((r) => counts[r.model_variant === "B" ? "B" : "A"].push(id))
      .catch(() => {});
  });
  await Promise.all(calls);
  button.disabled = false;

  const box = $("ab-split");
  box.replaceChildren();
  const total = counts.A.length + counts.B.length || 1;
  for (const v of ["A", "B"]) {
    box.append(el("div", { class: "split-row" },
      el("strong", {}, v === "A" ? "Model A" : "Model B"),
      el("div", { class: `split-bar ${v.toLowerCase()}` },
        el("span", { style: `width:${(counts[v].length / total) * 100}%` })),
      el("span", {}, counts[v].length)));
  }
  box.append(el("p", { class: "split-ids" },
    "Send the same customer ID again on the Predict tab: it always goes to the same model."));
});

$("feedback-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const f = event.target;
  try {
    await api("/feedback", {
      method: "POST",
      body: JSON.stringify({ customer_id: f.elements.customer_id.value.trim(), exited: Number(f.elements.exited.value) }),
    });
    $("feedback-msg").textContent = "Recorded. Refresh to see it in the verdict.";
    f.reset();
  } catch (err) {
    $("feedback-msg").textContent = err.message;
  }
});

// ------------------------------------------------------------------ drift ---
function psiClass(v, warn, alert) {
  if (v > alert) return "drift";
  if (v > warn) return "warn";
  return "";
}

async function loadDrift() {
  try {
    const d = await api("/drift/alerts");
    const variant = d.variants.A || Object.values(d.variants)[0];
    // Too few customers to judge: no light is on, rather than a misleading green.
    const judged = variant && variant.status !== "insufficient_data";
    for (const lvl of ["drift", "warning", "ok"]) {
      $(`light-${lvl}`).classList.toggle("on", judged && d.level === lvl);
    }
    const list = $("psi-list");
    list.replaceChildren();
    if (!variant || !Object.keys(variant.feature_psi || {}).length) {
      $("drift-window").textContent = variant
        ? `${variant.window_size} recent customers seen; the check needs at least ${variant.min_samples}.`
        : "";
      list.append(el("li", { class: "muted" }, "Not enough live traffic yet to measure drift."));
    } else {
      $("drift-window").textContent = `Based on the last ${variant.window_size} customers.`;
      const entries = Object.entries(variant.feature_psi).sort((a, b) => b[1] - a[1]);
      for (const [name, v] of entries) {
        const width = Math.min(v / 0.4, 1) * 100;
        list.append(el("li", {},
          el("span", {}, name),
          el("div", { class: "psi-bar" },
            el("span", { class: psiClass(v, d.psi_warning_threshold, d.psi_alert_threshold), style: `width:${width}%` })),
          el("span", { class: "v" }, v.toFixed(3))));
      }
    }
  } catch (err) {
    $("drift-window").textContent = err.message;
  }
}
loaders.drift = loadDrift;
$("drift-refresh").addEventListener("click", loadDrift);

// Demo traffic for the drift check. "normal" customers are drawn from the training data's
// own deciles and category shares (data/processed/train.csv), so their PSI stays near 0.
// "drifted" customers are drawn mostly from the top deciles of the drift features (older,
// richer, higher credit scores), like the gradual-drift scenario.
// 300, not 100: with only ~100 customers, chance alone pushes some PSI values past 0.1.
const BATCH_SIZE = 300;
const PARALLEL = 10;

// Decile edges from the training split (0%, 10%, ..., 100%).
const DECILES = {
  credit_score: [350, 522, 566, 599, 627, 652, 678, 705, 735, 778, 850],
  age: [18, 27, 31, 33, 35, 37, 39, 42, 46, 53, 92],
  estimated_salary: [12, 20092, 40353, 60141, 79785, 99018, 118764, 138530, 159349, 179227, 199992],
  point_earned: [119, 295, 368, 451, 528, 604, 681, 762, 839, 922, 1000],
  balance: [12459, 80868, 95383, 104357, 112094, 119791, 127004, 134573, 144428, 157571, 238388],
};
const EVEN = Array(10).fill(1);
const HIGH = [0.2, 0.2, 0.3, 0.4, 0.6, 0.9, 1.3, 1.8, 2.4, 3]; // leans to the top deciles

const pick = (items, weights) => {
  let r = Math.random() * weights.reduce((a, b) => a + b, 0);
  for (let i = 0; i < items.length; i += 1) { r -= weights[i]; if (r <= 0) return items[i]; }
  return items[items.length - 1];
};

function fromDeciles(feature, weights, integer = true) {
  const edges = DECILES[feature];
  const i = pick([...Array(10).keys()], weights);
  const value = edges[i] + Math.random() * (edges[i + 1] - edges[i]);
  return integer ? Math.round(value) : Math.round(value * 100) / 100;
}

function sampleCustomer(drifted) {
  const w = drifted ? HIGH : EVEN;
  const zeroBalance = Math.random() < (drifted ? 0.15 : 0.361);
  return {
    credit_score: fromDeciles("credit_score", w),
    geography: pick(["France", "Germany", "Spain"], [0.5, 0.251, 0.248]),
    gender: pick(["Female", "Male"], [0.451, 0.549]),
    age: fromDeciles("age", w),
    tenure: pick([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
      [0.041, 0.102, 0.106, 0.104, 0.099, 0.1, 0.094, 0.104, 0.103, 0.1, 0.047]),
    balance: zeroBalance ? 0 : fromDeciles("balance", w, false),
    num_of_products: pick([1, 2, 3, 4], [0.508, 0.46, 0.026, 0.006]),
    has_cr_card: pick([0, 1], [0.292, 0.708]),
    is_active_member: pick([0, 1], [0.483, 0.517]),
    estimated_salary: fromDeciles("estimated_salary", w, false),
    satisfaction_score: pick([1, 2, 3, 4, 5], [0.195, 0.202, 0.203, 0.198, 0.202]),
    card_type: pick(["DIAMOND", "GOLD", "PLATINUM", "SILVER"], [0.247, 0.255, 0.25, 0.248]),
    point_earned: fromDeciles("point_earned", EVEN),
  };
}

async function sendBatch(drifted) {
  const buttons = [$("send-normal"), $("send-drifted")];
  buttons.forEach((b) => { b.disabled = true; });
  let sent = 0;
  let failed = 0;
  for (let start = 0; start < BATCH_SIZE; start += PARALLEL) {
    const calls = Array.from({ length: Math.min(PARALLEL, BATCH_SIZE - start) }, () =>
      api("/predict", { method: "POST", body: JSON.stringify(sampleCustomer(drifted)) })
        .then(() => { sent += 1; })
        .catch(() => { failed += 1; }));
    await Promise.all(calls);
    $("send-msg").textContent = `Sending… ${sent} of ${BATCH_SIZE}`;
  }
  $("send-msg").textContent = `Sent ${sent} ${drifted ? "drifted" : "normal"} customers` +
    (failed ? ` (${failed} failed)` : "") + ". The check looks at the last 500.";
  buttons.forEach((b) => { b.disabled = false; });
  await loadDrift();
}
$("send-normal").addEventListener("click", () => sendBatch(false));
$("send-drifted").addEventListener("click", () => sendBatch(true));

// ------------------------------------------------------- drift study stepper ---
// Steps through the results of our drift study (GET /drift/study): the 10,000 customers cut
// into groups; at each step a new group arrives, its PSI is measured, an alert is raised when
// a feature passes 0.2, and the model is retrained on every group seen so far.
const study = { results: null, scenario: null, step: 0, finished: false };
const fileUrl = (path) => `${API}/drift/study/files/${path}`;

function currentScenario() {
  if (!study.results) return null;
  const name = $("study-scenario").value;
  return study.results.scenarios.find((s) => s.name === name) || study.results.scenarios[0];
}

function renderSlices() {
  const s = study.scenario;
  const box = $("study-slices");
  box.replaceChildren();
  if (!s) return;
  const step = study.step ? s.steps[study.step - 1] : null;
  const trained = study.finished ? s.slices.map((x) => x.index) : (step ? step.train_slices : [1]);
  const fresh = !study.finished && step ? step.new_slice : null;
  for (const slice of s.slices) {
    const cls = slice.index === fresh ? "new" : (trained.includes(slice.index) ? "train" : "future");
    const tag = cls === "new" ? "new customers" : (cls === "train" ? "trained on" : "not arrived yet");
    const age = slice.stats && slice.stats.Age ? slice.stats.Age.mean.toFixed(1) : "–";
    box.append(el("div", { class: `slice ${cls}` },
      el("h4", {}, `Group ${slice.index}`),
      el("p", {}, `${slice.rows.toLocaleString()} customers`),
      el("p", {}, `avg age ${age} · churn ${(slice.churn_rate * 100).toFixed(0)}%`),
      el("span", { class: "tag" }, tag)));
  }
}

function groupsLabel(list) {
  return list.length === 1 ? `group ${list[0]}` : `groups ${list[0]}–${list[list.length - 1]}`;
}

function showAlert(kind, title, detail) {
  const box = $("study-alert");
  box.hidden = false;
  box.className = `alert ${kind}`;
  box.replaceChildren(document.createTextNode(title), el("small", {}, detail));
}

function renderStudy() {
  const s = study.scenario;
  renderSlices();
  const next = $("study-next");
  if (!s) return;
  const total = s.steps.length;

  if (study.finished) {
    const last = s.steps[total - 1];
    $("study-title").textContent = "Study finished";
    $("study-sub").textContent = `All ${s.slices.length} groups are now in the training data.`;
    if (s.first_drift_step) {
      showAlert("drift", `Drift was first detected at step ${s.first_drift_step}.`,
        `On the last group, the model we kept retraining scored ${last.retrained_metrics.roc_auc.toFixed(3)} ROC-AUC; ` +
        `the model trained once scored ${last.stale_metrics.roc_auc.toFixed(3)}. Drift is the signal to retrain.`);
    } else {
      showAlert("ok", "No drift in any step.",
        "This is the control: the published data is already shuffled, so every group looks the same and no alert is raised.");
    }
    $("study-detail").hidden = true;
    next.hidden = true;
    return;
  }

  next.hidden = false;
  if (!study.step) {
    $("study-title").textContent = "Ready";
    $("study-sub").textContent = `The model is trained on group 1 (${s.slices[0].rows.toLocaleString()} customers). Receive the next group to check it for drift.`;
    $("study-alert").hidden = true;
    $("study-detail").hidden = true;
    next.textContent = "Receive the next group (group 2)";
    return;
  }

  const step = s.steps[study.step - 1];
  const verb = step.train_slices.length === 1 ? "meets" : "meet";
  $("study-title").textContent = `Step ${step.step} of ${total}: model trained on ${groupsLabel(step.train_slices)} ${verb} group ${step.new_slice}`;
  $("study-sub").textContent = `The model was trained on ${step.train_rows.toLocaleString()} customers; ` +
    `${step.new_rows.toLocaleString()} new customers arrive.`;

  const levels = step.psi_levels || {};
  const drifted = step.drifted_features.filter((f) => levels[f] === "significant");
  const warned = Object.keys(levels).filter((f) => levels[f] === "moderate");
  const worst = Math.max(...Object.values(step.psi_vs_initial));
  if (drifted.length) {
    showAlert("drift", `DRIFT ALERT: ${drifted.join(", ")} passed PSI 0.2.`,
      `Highest PSI ${worst.toFixed(3)}. The new customers differ from the ones the model learned from. Time to retrain.`);
  } else if (warned.length) {
    showAlert("warning", `Warning: ${warned.join(", ")} between 0.1 and 0.2.`,
      `Highest PSI ${worst.toFixed(3)}. A small change: keep watching.`);
  } else {
    showAlert("ok", "No drift: every feature is below 0.1.", `Highest PSI ${worst.toFixed(3)}. The new customers look like the old ones.`);
  }

  const body = $("study-psi");
  body.replaceChildren();
  const rows = Object.entries(step.psi_vs_initial).sort((a, b) => b[1] - a[1]).slice(0, 7);
  for (const [feature, value] of rows) {
    const lvl = levels[feature] || "stable";
    const label = { significant: "drift", moderate: "warning", stable: "stable" }[lvl];
    body.append(el("tr", {},
      el("td", {}, feature),
      el("td", { class: "num" }, value.toFixed(3)),
      el("td", { class: "num" }, (step.psi_vs_training[feature] ?? 0).toFixed(3)),
      el("td", {}, el("span", { class: `lvl ${lvl}` }, label))));
  }

  const r = step.retrained_metrics.roc_auc;
  const st = step.stale_metrics.roc_auc;
  $("study-retrained").textContent = r.toFixed(3);
  $("study-retrained-sub").textContent = `trained on ${groupsLabel(step.train_slices)}`;
  $("study-stale").textContent = st.toFixed(3);
  $("study-gap").textContent = r - st > 0.005
    ? `Retraining is ${(r - st).toFixed(3)} better on these new customers.`
    : "Both models score about the same here.";
  const plot = $("study-plot");
  const dist = (step.plots || []).find((p) => p.includes("distributions")) || (step.plots || [])[0];
  plot.hidden = !dist;
  if (dist) plot.src = fileUrl(dist);
  $("study-detail").hidden = false;

  const nextGroups = [...step.train_slices, step.new_slice];
  if (study.step < total) {
    next.textContent = drifted.length
      ? `Retrain on ${groupsLabel(nextGroups)}, then receive group ${step.new_slice + 1}`
      : `Add group ${step.new_slice} to training, then receive group ${step.new_slice + 1}`;
  } else {
    next.textContent = drifted.length ? `Retrain on ${groupsLabel(nextGroups)} and finish` : "Finish the study";
  }
}

async function loadStudy() {
  try {
    study.results = await api("/drift/study");
    const img = $("drift-plot");
    img.src = fileUrl(study.results.comparison_plot || "scenario_comparison.png");
    img.hidden = false;
    $("drift-plot-missing").hidden = true;
    resetStudy();
  } catch {
    study.results = null;
    $("drift-plot").hidden = true;
    $("drift-plot-missing").hidden = false;
    $("study-title").textContent = "No drift study results on this service yet";
    $("study-sub").textContent = "Press “Run the study again” to run it now.";
    $("study-next").hidden = true;
  }
}

function resetStudy() {
  study.scenario = currentScenario();
  study.step = 0;
  study.finished = false;
  renderStudy();
}

$("study-next").addEventListener("click", () => {
  const total = study.scenario ? study.scenario.steps.length : 0;
  if (study.step < total) study.step += 1;
  else study.finished = true;
  renderStudy();
  $("study-step").scrollIntoView({ behavior: "smooth", block: "start" });
});
$("study-reset").addEventListener("click", resetStudy);
$("study-scenario").addEventListener("change", resetStudy);
loaders.study = () => { if (!study.results) loadStudy(); };

// Run our drift study code again on the server: POST /drift/study/run, then follow
// GET /drift/study/status until it finishes, and load the fresh results.
async function runStudyAgain() {
  const button = $("study-rerun");
  const msg = $("study-run-msg");
  button.disabled = true;
  try {
    await api("/drift/study/run", { method: "POST", body: JSON.stringify({}) });
  } catch (err) {
    if (err.status !== 409) { msg.textContent = err.message; button.disabled = false; return; }
  }
  const started = Date.now();
  const poll = async () => {
    const st = await api("/drift/study/status").catch(() => null);
    const secs = Math.round((Date.now() - started) / 1000);
    if (st && st.status === "running") {
      msg.textContent = `Running our drift study code on the server: slicing, measuring PSI and retraining… ${secs} s`;
      setTimeout(poll, 3000);
      return;
    }
    button.disabled = false;
    if (st && st.status === "succeeded") {
      msg.textContent = `Done in ${secs} s. Results reloaded; every step is also logged to MLflow.`;
      study.results = null;
      await loadStudy();
    } else {
      msg.textContent = `The study did not finish: ${st && st.error ? st.error : "unknown error"}`;
    }
  };
  poll();
}
$("study-rerun").addEventListener("click", runStudyAgain);

// --------------------------------------------------------- endpoint explorer ---
const ENDPOINTS = [
  { m: "GET", p: "/", d: "Landing page: where everything is" },
  { m: "GET", p: "/health", d: "Is the service up and the model loaded? Which build is live?" },
  { m: "POST", p: "/predict", d: "Churn probability for one customer (the form on the Predict tab)", body: () => readCustomer() },
  { m: "POST", p: "/explain", d: "Prediction plus the top 5 reasons (SHAP)", body: () => readCustomer() },
  { m: "POST", p: "/predict/batch", d: "Predictions for many customers at once", body: () => ({ customers: [PRESETS.low, PRESETS.high] }) },
  { m: "GET", p: "/model", d: "Which model is served: metrics, threshold and MLflow lineage" },
  { m: "GET", p: "/stats", d: "Request counts, errors, latency (p50/p95/p99) and live drift" },
  { m: "GET", p: "/metrics", d: "Same as /stats" },
  { m: "POST", p: "/feedback", d: "Report a customer's real outcome (needs the A/B test running)", body: () => ({ customer_id: "demo-1", exited: 1 }) },
  { m: "GET", p: "/ab/results", d: "A/B verdict so far (needs the A/B test running)" },
  { m: "GET", p: "/drift/alerts", d: "Live drift level and the latest alerts" },
  { m: "POST", p: "/drift/compare", d: "PSI and KS of 30 sample customers against the training data", body: () => ({ current: Array.from({ length: 30 }, () => sampleCustomer(true)) }) },
  { m: "GET", p: "/drift/study", d: "All results of the latest drift study" },
  { m: "GET", p: "/drift/study/scenarios/gradual_drift", d: "One scenario of the study: its groups and steps" },
  { m: "GET", p: "/drift/study/scenarios/gradual_drift/steps/3", d: "One step: PSI per feature, alert, retrained vs never-retrained" },
  { m: "GET", p: "/drift/study/plots", d: "Links to every graph of the study" },
  { m: "GET", p: "/drift/study/files/scenario_comparison.png", d: "One graph of the study", kind: "image" },
  { m: "GET", p: "/drift/study/report", d: "The study report (Markdown)", kind: "text" },
  { m: "GET", p: "/drift/study/mlflow-runs", d: "MLflow runs logged by the drift study" },
  { m: "GET", p: "/drift/study/status", d: "Is a drift study running right now?" },
  { m: "POST", p: "/drift/study/run", d: "Run the drift study again in the background (about 2 minutes)", body: () => ({}) },
];

function renderEndpoints() {
  const list = $("endpoint-list");
  if (list.childElementCount) return;
  for (const ep of ENDPOINTS) {
    const out = el("div", { class: "ep-out", hidden: "" });
    const button = el("button", { class: "ghost", type: "button" }, "Try it");
    button.addEventListener("click", () => tryEndpoint(ep, out, button));
    list.append(el("div", { class: "ep" },
      el("div", { class: "ep-head" },
        el("span", { class: `method ${ep.m.toLowerCase()}` }, ep.m),
        el("span", { class: "ep-path" }, ep.p),
        el("span", { class: "ep-desc" }, ep.d),
        button),
      out));
  }
}

async function tryEndpoint(ep, out, button) {
  button.disabled = true;
  out.hidden = false;
  out.replaceChildren(el("p", { class: "meta" }, "Calling…"));
  const options = { method: ep.m, cache: "no-store", headers: {} };
  let bodyText = "";
  if (ep.body) {
    bodyText = JSON.stringify(ep.body(), null, 2);
    options.body = bodyText;
    options.headers["Content-Type"] = "application/json";
  }
  const started = performance.now();
  try {
    const res = await fetch(`${API}${ep.p}`, options);
    const ms = Math.round(performance.now() - started);
    const parts = [el("p", { class: "meta" }, `${ep.m} ${ep.p} → ${res.status} ${res.statusText} · ${ms} ms`)];
    if (bodyText) {
      const shown = bodyText.length > 600 ? `${bodyText.slice(0, 600)}\n…` : bodyText;
      parts.push(el("p", { class: "meta" }, "Request body:"), el("pre", {}, shown));
      parts.push(el("p", { class: "meta" }, "Response:"));
    }
    if (ep.kind === "image" && res.ok) {
      const blob = await res.blob();
      parts.push(el("img", { src: URL.createObjectURL(blob), alt: `Response of ${ep.p}` }));
    } else {
      let text = await res.text();
      if (ep.kind !== "text") {
        try { text = JSON.stringify(JSON.parse(text), null, 2); } catch { /* keep text */ }
      }
      parts.push(el("pre", {}, text.length > 8000 ? `${text.slice(0, 8000)}\n… (cut for display)` : text));
    }
    out.replaceChildren(...parts);
  } catch (err) {
    out.replaceChildren(el("p", { class: "meta" }, `Could not reach the service: ${err.message}`));
  } finally {
    button.disabled = false;
  }
}
loaders.endpoints = renderEndpoints;

// ------------------------------------------------------------------ start ---
fillForm({ ...PRESETS.high });
loadHealth();
