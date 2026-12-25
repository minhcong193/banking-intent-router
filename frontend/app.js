// Frontend demo: gọi backend /api, hiển thị quyết định điều phối và kết quả thực nghiệm.
// Mở file trực tiếp (file://) thì gọi backend ở localhost:8000; có thể đổi bằng ?api=<địa chỉ>.

const API_BASE =
  new URLSearchParams(location.search).get("api") ??
  (location.protocol === "file:" ? "http://localhost:8000" : "");
const LOG_SIZE = 8;

const $ = (id) => document.getElementById(id);
const state = { models: [], model: null, threshold: null, requestId: 0, lastText: "", pending: null };

// ---------------------------------------------------------------- tiện ích

const pct = (x, digits = 1) => `${(x * 100).toFixed(digits).replace(".", ",")}%`;
const num = (x, digits = 2) => x.toFixed(digits).replace(".", ",");

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  node.append(...children); // chuỗi được thêm dưới dạng văn bản, không phải HTML
  return node;
}

async function api(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(body.detail) ? body.detail.map((d) => d.msg).join("; ") : body.detail;
    throw new Error(detail || `Lỗi ${response.status}`);
  }
  return body;
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}

// ---------------------------------------------------------------- hội thoại

function addBubble(kind, who, ...content) {
  const bubble = el("li", { class: `bubble ${kind}` }, el("span", { class: "who" }, who), ...content);
  $("chat").append(bubble);
  bubble.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

function agentReply(candidate) {
  return `Tôi đã tiếp nhận yêu cầu “${candidate.intent_vi}” và sẽ hỗ trợ bạn ngay.`;
}

function renderConversation(result) {
  if (result.action === "route") {
    addBubble("agent", `Trợ lý ${result.best.agent_vi} (mô phỏng)`, agentReply(result.best));
    return;
  }
  // Hỏi lại: khách chọn một trong ba ý định, hệ thống chuyển theo lựa chọn đó.
  const options = el("div", { class: "options" });
  const choose = (candidate) => {
    options.querySelectorAll("button").forEach((b) => (b.disabled = true));
    addBubble("customer", "Khách hàng", candidate.intent_vi);
    addBubble("agent", `Trợ lý ${candidate.agent_vi} (mô phỏng)`, agentReply(candidate));
  };
  result.candidates.forEach((c, i) =>
    options.append(el("button", { class: "option", type: "button", onclick: () => choose(c) }, `${i + 1}. ${c.intent_vi}`)),
  );
  addBubble("system", "Hệ thống", "Bạn có thể nói rõ hơn không? Có phải bạn muốn:", options);
}

// ---------------------------------------------------------------- kết quả điều phối

function renderDecision(result) {
  const box = $("decision");
  const best = result.best;
  box.className = `decision ${result.action}`;
  box.replaceChildren(
    result.action === "route"
      ? el("b", {}, `Chuyển đến trợ lý ${best.agent_vi}`)
      : el("b", {}, "Hỏi lại khách hàng"),
    result.action === "route"
      ? `Ý định “${best.intent_vi}” có độ tin cậy ${pct(best.score)} ≥ ngưỡng ${num(result.threshold)}.`
      : `Độ tin cậy cao nhất ${pct(best.score)} < ngưỡng ${num(result.threshold)}: chưa đủ chắc để chuyển.`,
  );

  const rows = result.candidates.map((c) =>
    el(
      "div",
      { class: "bar-row" },
      el("div", { class: "bar-label" }, el("strong", {}, c.intent_vi), el("span", {}, `${c.agent_vi} · ${pct(c.score)}`)),
      el(
        "div",
        { class: "bar-track", title: c.intent },
        el("div", { class: "bar-fill", style: `width:${(c.score * 100).toFixed(1)}%` }),
        el("div", { class: "bar-threshold", style: `left:${(result.threshold * 100).toFixed(1)}%`, title: "Ngưỡng" }),
      ),
    ),
  );
  $("candidates").replaceChildren(...rows);
}

function addLog(text, result) {
  const time = new Date().toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  const tag = el("span", { class: `tag ${result.action}` }, result.action === "route" ? `Chuyển · ${result.best.agent_vi}` : "Hỏi lại");
  const row = el(
    "tr",
    {},
    el("td", {}, time),
    el("td", {}, state.model.name),
    el("td", {}, text),
    el("td", {}, tag),
    el("td", {}, result.best.intent_vi),
    el("td", {}, pct(result.best.score)),
    el("td", {}, num(result.threshold)),
  );
  $("log").prepend(row);
  while ($("log").children.length > LOG_SIZE) $("log").lastChild.remove();
}

async function route(text, { newTurn }) {
  clearTimeout(state.pending);
  showError("");
  const button = $("ask-form").querySelector("button");
  const id = ++state.requestId;
  button.disabled = true;
  try {
    const result = await api("/api/route", {
      method: "POST",
      body: JSON.stringify({ text, model: state.model.id, threshold: state.threshold }),
    });
    if (id !== state.requestId) return;
    state.lastText = text;
    renderDecision(result);
    if (newTurn) {
      addBubble("customer", "Khách hàng", text);
      renderConversation(result);
      addLog(text, result);
    }
  } catch (error) {
    if (id === state.requestId) showError(`Không gọi được backend: ${error.message}`);
  } finally {
    if (id === state.requestId) button.disabled = false;
  }
}

function setThreshold(value) {
  state.threshold = Number(value);
  $("threshold").value = value;
  $("threshold-value").textContent = num(state.threshold);
  clearTimeout(state.pending);
  if (state.lastText) state.pending = setTimeout(() => route(state.lastText, { newTurn: false }), 150);
}

function selectModel(id) {
  ++state.requestId;
  $("ask-form").querySelector("button").disabled = false;
  state.model = state.models.find((m) => m.id === id);
  $("model").value = id;
  $("candidates").replaceChildren();
  $("decision").className = "decision empty";
  $("decision").textContent = state.lastText ? "Đang dự đoán…" : "Gửi một câu hỏi để xem quyết định điều phối.";
  setThreshold(state.model.threshold);
}

function fillTable(id, rows) {
  $(id).replaceChildren(...rows.map((cells) => el("tr", {}, ...cells.map((v) => el("td", {}, v)))));
}

async function loadResults() {
  const [data, examples] = await Promise.all([api("/api/experiments"), api("/api/examples")]);
  state.models = data.models;
  $("model").replaceChildren(...data.models.map((m) => el("option", { value: m.id }, m.name)));
  selectModel(state.model?.id ?? data.default_model);
  fillTable("comparison", data.comparison.map((r) => [r.experiment, r.config, pct(r.val_accuracy, 2),
    pct(r.val_macro_f1, 2), pct(r.test_accuracy, 2), pct(r.test_macro_f1, 2), num(r.latency_ms)]));
  fillTable("grid-results", data.grid.map((r) => [r.experiment, r.config, pct(r.accuracy, 2), pct(r.macro_f1, 2)]));
  $("examples").replaceChildren();
  for (const example of examples) {
    const fill = () => {
      $("query").value = example.text;
      route(example.text, { newTurn: true });
    };
    $("examples").append(el("button", { class: "chip", type: "button", onclick: fill }, example.text, el("small", {}, example.label)));
  }
  for (const id of ["results", "settings", "prediction", "history"]) $(id).hidden = false;
  $("api-status").textContent = "Backend sẵn sàng";
  $("api-status").className = "status ok";
}

async function checkTraining(action = "status") {
  $("retry-training").hidden = true;
  $("retrain").disabled = true;
  showError("");
  try {
    const path = action === "retrain" ? "/api/experiments" : "/api/training";
    const status = await api(path, { method: action === "status" ? "GET" : "POST", cache: "no-store" });
    $("training-status").textContent = status.message;
    if (status.state === "ready") {
      await loadResults();
      $("retrain").disabled = false;
    } else if (status.state === "error") {
      $("api-status").textContent = "Huấn luyện gặp lỗi";
      $("retry-training").hidden = false;
    } else {
      $("api-status").textContent = "Đang chuẩn bị mô hình";
      setTimeout(() => checkTraining(), 1500);
    }
  } catch (error) {
    $("api-status").textContent = "Lỗi kết nối";
    $("api-status").className = "status down";
    showError(error.message);
    $("retry-training").hidden = false;
  }
}

$("ask-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = $("query").value.trim();
  if (text) route(text, { newTurn: true });
});
$("model").addEventListener("change", (event) => selectModel(event.target.value));
$("threshold").addEventListener("input", (event) => setThreshold(event.target.value));
$("reset-threshold").addEventListener("click", () => setThreshold(state.model.threshold));
$("retrain").addEventListener("click", () => checkTraining("retrain"));
$("retry-training").addEventListener("click", () => checkTraining("retry"));
checkTraining();
