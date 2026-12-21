// Everything from the API (transcripts are caller speech!) goes through textContent.
const $ = (id) => document.getElementById(id);
const tenant = () => $("tenant").value.trim();
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) k === "class" ? (e.className = v) : e.setAttribute(k, v);
  for (const k of kids) if (k != null) e.append(k instanceof Node ? k : String(k));
  return e;
}
// Admin token (ADMIN_TOKEN on the server): asked once, kept for this browser tab only.
function token(reset = false) {
  let t = reset ? null : sessionStorage.getItem("adminToken");
  if (!t) {
    t = prompt("Admin token") || "";
    sessionStorage.setItem("adminToken", t);
  }
  return t;
}
async function api(path, opts = {}, retry = true) {
  const headers = { "content-type": "application/json", authorization: `Bearer ${token()}` };
  const r = await fetch(path, { ...opts, headers });
  if (r.status === 401 && retry) { token(true); return api(path, opts, false); }
  const body = await r.json().catch(() => null);
  if (!r.ok) throw new Error(body?.detail ? JSON.stringify(body.detail) : r.statusText);
  return body;
}
const time = (s) => s ? new Date(s).toLocaleString("en-GB", { dateStyle: "short", timeStyle: "medium" }) : "—";
const secs = (a, b) => (a && b) ? ((new Date(b) - new Date(a)) / 1000).toFixed(0) + " s" : "—";

document.querySelectorAll("nav [data-tab]").forEach((b) => b.onclick = () => {
  document.querySelectorAll("nav [data-tab]").forEach((x) => x.classList.toggle("active", x === b));
  for (const id of ["calls", "scenario", "kb"]) $(id).hidden = id !== b.dataset.tab;
  ({ calls: loadCalls, scenario: loadScenario, kb: loadKb })[b.dataset.tab]();
});

// --- calls ---------------------------------------------------------------------------
async function loadCalls() {
  const [calls, cost] = await Promise.all([
    api(`/calls?tenant=${encodeURIComponent(tenant())}`),
    api("/stats/cost?calls=50").catch(() => null),
  ]);
  const tb = $("callRows"); tb.replaceChildren();
  for (const c of calls) {
    const tr = el("tr", {}, el("td", {}, time(c.created_at)), el("td", {}, c.status),
      el("td", {}, c.turns), el("td", {}, c.cost_usd != null ? Number(c.cost_usd).toFixed(4) : "—"),
      el("td", {}, c.outcome ?? "", c.needs_human ? el("span", { class: "badge warn" }, " human") : null));
    tr.onclick = () => showCall(c.id);
    tb.append(tr);
  }
  $("stats").textContent = (cost?.by_llm ?? [])
    .map((r) => `${r.llm}: $${r.usd_per_minute}/min`).join(" · ");
}

async function showCall(id) {
  const c = await api(`/calls/${id}`);
  const d = $("detail"); d.replaceChildren();
  d.append(el("div", { class: "card" },
    el("div", {}, el("strong", {}, c.status), " · ", secs(c.started_at, c.ended_at), " · ",
      c.cost_usd != null ? `$${Number(c.cost_usd).toFixed(4)}` : "cost —", " · ",
      el("span", { class: "muted" }, c.end_reason ?? "")),
    el("div", { class: "muted" }, c.id)));

  // Decision API result (or a button to run it)
  const dec = c.outcome?.decision;
  const decCard = el("div", { class: "card" }, el("strong", {}, "Decision API "));
  if (dec) {
    decCard.append(el("span", { class: dec.needs_human ? "badge warn" : "badge" },
      `${dec.outcome} · ${dec.next_action} · confidence ${dec.confidence}`),
      el("p", {}, dec.summary));
    if (c.outcome.conflicts?.length) decCard.append(el("pre", { class: "ev guardrail" },
      "conflicts with the DB: " + JSON.stringify(c.outcome.conflicts, null, 1)));
  }
  const btn = el("button", {}, dec ? "Re-run" : "Decide");
  btn.onclick = async () => {
    btn.disabled = true; btn.textContent = "…";
    try { await api(`/calls/${id}/decision`, { method: "POST" }); showCall(id); }
    catch (e) { btn.textContent = "error: " + e.message; }
  };
  decCard.append(btn);
  d.append(decCard);

  // Timeline: turns and events merged by time
  const items = [
    ...c.turns.map((t) => ({ ts: t.started_at, turn: t })),
    ...c.events
      .filter((e) => e.type !== "tool_result" && !(e.type === "state_change" && e.payload?.user_state))
      .filter((e) => !(e.type === "metrics" && e.payload?.usage && !e.payload?.cost))
      .map((e) => ({ ts: e.ts, ev: e })),
  ].sort((a, b) => new Date(a.ts) - new Date(b.ts));
  const t0 = items.length ? new Date(items[0].ts) : 0;
  const tl = el("div", { class: "card" }, el("strong", {}, "Timeline"));
  for (const it of items) {
    const rel = ((new Date(it.ts) - t0) / 1000).toFixed(1) + " s";
    if (it.turn) {
      const t = it.turn;
      tl.append(el("div", { class: "row " + t.speaker }, el("span", { class: "t" }, rel),
        el("span", { class: "who" }, t.speaker === "user" ? "caller" : "agent"),
        el("span", {}, t.text,
          t.interrupted ? el("span", { class: "badge" }, " interrupted") : null,
          t.response_latency_ms != null ? el("span", { class: "muted" }, ` · ${t.response_latency_ms} ms`) : null)));
    } else {
      tl.append(el("div", { class: "row" }, el("span", { class: "t" }, rel),
        el("span", { class: "ev " + it.ev.type }, describe(it.ev))));
    }
  }
  d.append(tl);
}

function describe(e) {
  const p = e.payload || {};
  switch (e.type) {
    case "tool_call": return `🔧 ${p.tool ?? p.name ?? ""}(${JSON.stringify(p.args ?? p.arguments ?? (p.hits != null ? { hits: p.hits } : {})).slice(0, 120)})`;
    case "guardrail": return `🛡 ${p.action ?? ""} (${p.hook ?? ""}) ${JSON.stringify(p.scores ?? {}).slice(0, 100)}`;
    case "interruption": return "✋ interruption";
    case "metrics": {
      if (p.cost) return `💲 $${p.cost.total_usd} (${p.cost.items.map((i) => `${i.kind} $${i.usd}`).join(", ")})`;
      const f = (k, label) => p[k] != null ? `${label} ${Number(p[k]).toFixed(2)} s` : null;
      return "📊 " + [f("e2e_latency", "e2e"), f("llm_node_ttft", "LLM ttft"), f("tts_node_ttfb", "TTS ttfb"),
        f("end_of_turn_delay", "end of turn"), f("transcription_delay", "STT")].filter(Boolean).join(" · ");
    }
    case "provider_fallback": return `⚠ ${p.kind} ${p.provider} ${p.available ? "available again" : "unavailable"}`;
    case "error": return `❌ ${p.source ?? ""}: ${String(p.error ?? "").slice(0, 120)}`;
    default: return `${e.type} ${JSON.stringify(p).slice(0, 140)}`;
  }
}
$("reload").onclick = loadCalls;

// --- scenario ------------------------------------------------------------------------
async function loadScenario() {
  try {
    const s = await api(`/tenants/${tenant()}/scenario`);
    $("scenarioText").value = JSON.stringify(s.spec, null, 2);
    $("scenarioMsg").textContent = `version ${s.version}`;
  } catch (e) { $("scenarioMsg").textContent = e.message; }
}
$("saveScenario").onclick = async () => {
  try {
    const spec = JSON.parse($("scenarioText").value);
    const s = await api(`/tenants/${tenant()}/scenario`, { method: "PUT", body: JSON.stringify(spec) });
    $("scenarioMsg").textContent = `saved, version ${s.version}`;
  } catch (e) { $("scenarioMsg").textContent = "error: " + e.message; }
};

// --- knowledge base ------------------------------------------------------------------
async function loadKb() {
  const docs = await api(`/tenants/${tenant()}/kb`);
  const box = $("kbDocs"); box.replaceChildren();
  for (const d of docs) {
    const card = el("div", { class: "card" }, el("strong", {}, d.title),
      el("span", { class: "muted" }, ` · ${d.chunks} chunks · ${time(d.updated_at)}`));
    for (const q of d.quarantined) card.append(el("pre", { class: "ev guardrail" }, "🚫 quarantined: " + q));
    box.append(card);
  }
}
$("kbSearch").onclick = async () => {
  const { hits } = await api(`/tenants/${tenant()}/kb/search?q=${encodeURIComponent($("kbQuery").value)}`);
  $("kbHits").replaceChildren(...(hits.length ? hits : [null]).map((h) => h
    ? el("div", { class: "card" }, el("div", { class: "muted" }, JSON.stringify({ ...h, text: undefined })), el("pre", {}, h.text))
    : el("p", { class: "muted" }, "nothing — the agent will treat it as a known gap")));
};
$("kbUpload").onclick = async () => {
  $("kbMsg").textContent = "uploading (embeddings + injection screening)…";
  try {
    await api(`/tenants/${tenant()}/kb`, { method: "POST",
      body: JSON.stringify({ title: $("kbTitle").value, markdown: $("kbBody").value }) });
    $("kbMsg").textContent = "done"; loadKb();
  } catch (e) { $("kbMsg").textContent = "error: " + e.message; }
};

loadCalls();
