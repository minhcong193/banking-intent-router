// Frontend demo: gọi backend /api, hiển thị quyết định điều phối và đánh đổi theo ngưỡng.
// Mở file trực tiếp (file://) thì gọi backend ở localhost:8000; có thể đổi bằng ?api=<địa chỉ>.

const API_BASE =
  new URLSearchParams(location.search).get("api") ??
  (location.protocol === "file:" ? "http://localhost:8000" : "");
const LOG_SIZE = 8;

const $ = (id) => document.getElementById(id);
const state = { defaultThreshold: 0.48, threshold: 0.48, curve: null, lastText: "", pending: null };

// ---------------------------------------------------------------- tiện ích

const pct = (x, digits = 1) => `${(x * 100).toFixed(digits).replace(".", ",")}%`;
const num = (x, digits = 2) => x.toFixed(digits).replace(".", ",");
const count = (n) => n.toLocaleString("vi-VN");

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

function svgEl(tag, attrs = {}, text = "") {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text) node.textContent = text;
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
  showError("");
  const button = $("ask-form").querySelector("button");
  button.disabled = true;
  try {
    const result = await api("/api/route", {
      method: "POST",
      body: JSON.stringify({ text, threshold: state.threshold }),
    });
    state.lastText = text;
    renderDecision(result);
    if (newTurn) {
      addBubble("customer", "Khách hàng", text);
      renderConversation(result);
      addLog(text, result);
    }
  } catch (error) {
    showError(`Không gọi được backend: ${error.message}`);
  } finally {
    button.disabled = false;
  }
}

// ---------------------------------------------------------------- đánh đổi theo ngưỡng

function pointAt(threshold) {
  return state.curve.points.reduce((best, p) =>
    Math.abs(p.threshold - threshold) < Math.abs(best.threshold - threshold) ? p : best,
  );
}

function drawChart(svg, key, maxValue) {
  const W = 520, H = 240, left = 48, right = 16, top = 12, bottom = 36;
  const x = (t) => left + (t / 0.99) * (W - left - right);
  const y = (v) => top + (1 - v / maxValue) * (H - top - bottom);
  const nodes = [];
  for (let i = 0; i <= 4; i++) {
    const v = (maxValue * i) / 4;
    nodes.push(svgEl("line", { class: "grid-line", x1: left, x2: W - right, y1: y(v), y2: y(v) }));
    nodes.push(svgEl("text", { x: left - 6, y: y(v) + 4, "text-anchor": "end" }, pct(v, 0)));
  }
  for (const t of [0, 0.2, 0.4, 0.6, 0.8]) {
    nodes.push(svgEl("text", { x: x(t), y: H - bottom + 18, "text-anchor": "middle" }, num(t, 1)));
  }
  nodes.push(svgEl("text", { x: (left + W - right) / 2, y: H - 4, "text-anchor": "middle" }, "Ngưỡng tin cậy"));
  const path = state.curve.points.map((p, i) => `${i ? "L" : "M"}${x(p.threshold)},${y(p[key])}`).join("");
  nodes.push(svgEl("path", { class: "curve", d: path }));
  const current = pointAt(state.threshold);
  nodes.push(svgEl("line", { class: "marker", x1: x(current.threshold), x2: x(current.threshold), y1: top, y2: H - bottom }));
  nodes.push(svgEl("circle", { class: "dot", cx: x(current.threshold), cy: y(current[key]), r: 5 }));
  svg.replaceChildren(...nodes);
}

function renderThreshold() {
  $("threshold-value").textContent = num(state.threshold);
  if (!state.curve) return;
  const always = state.curve.points[0];
  const current = pointAt(state.threshold);
  const deltaPoints = (current.misroute_rate - always.misroute_rate) * 100;
  $("m-misroute").textContent = pct(current.misroute_rate, 2);
  $("m-misroute-delta").textContent =
    `${count(current.n_misrouted)} / ${count(current.n_routed)} câu được chuyển · ${deltaPoints >= 0 ? "+" : ""}${num(deltaPoints)} điểm % so với luôn chuyển (${pct(always.misroute_rate, 2)})`;
  $("m-clarify").textContent = pct(current.clarify_rate);
  $("m-clarify-delta").textContent = `${count(current.n_clarify)} / ${count(state.curve.n_total)} khách phải trả lời thêm`;
  drawChart($("chart-misroute"), "misroute_rate", 0.04);
  drawChart($("chart-clarify"), "clarify_rate", 1);
}

function setThreshold(value) {
  state.threshold = Math.round(value * 100) / 100;
  $("threshold").value = state.threshold;
  renderThreshold();
  clearTimeout(state.pending); // gọi lại câu gần nhất sau khi người dùng ngừng kéo
  if (state.lastText) state.pending = setTimeout(() => route(state.lastText, { newTurn: false }), 150);
}

// ---------------------------------------------------------------- khởi động

async function init() {
  $("ask-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const text = $("query").value.trim();
    if (text) route(text, { newTurn: true });
  });
  $("threshold").addEventListener("input", (event) => setThreshold(Number(event.target.value)));
  $("reset-threshold").addEventListener("click", () => setThreshold(state.defaultThreshold));

  try {
    const [health, curve, examples] = await Promise.all([api("/api/health"), api("/api/curve"), api("/api/examples")]);
    $("api-status").textContent = `Backend sẵn sàng · ${health.model} · ${health.n_intents} ý định, ${health.n_agents} trợ lý`;
    $("api-status").className = "status ok";
    state.defaultThreshold = health.default_threshold;
    state.curve = curve;
    for (const example of examples) {
      const fill = () => {
        $("query").value = example.text;
        route(example.text, { newTurn: true });
      };
      $("examples").append(el("button", { class: "chip", type: "button", onclick: fill }, example.text, el("small", {}, example.label)));
    }
    setThreshold(health.default_threshold);
  } catch (error) {
    $("api-status").textContent = "Không kết nối được backend";
    $("api-status").className = "status down";
    showError(`Không kết nối được backend (${error.message}). Hãy chạy: python -m api`);
  }
}

init();
