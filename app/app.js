"use strict";
/* Sends questions to POST /query and renders each answer as a card with numbered
   citations, an audit trail of every retrieved clause, and a record panel for the
   selected clause. All text is inserted with textContent / append(string), never
   innerHTML, so nothing in an answer can run as HTML or script. */

const thread = document.getElementById("thread");
const form = document.getElementById("composer");
const input = document.getElementById("question");
const askButton = document.getElementById("ask");
const welcome = document.getElementById("welcome");
const recordHeading = document.getElementById("record-heading");
const recordTabs = document.getElementById("record-tabs");
const recordBody = document.getElementById("record-body");
const modeLabel = document.getElementById("mode-label");
const wideScreen = window.matchMedia("(min-width: 64.01rem)");
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

const MODES = {
  hybrid_rerank: { label: "hybrid search with re-ranking", score: "Re-ranker score", digits: 2 },
  hybrid: { label: "hybrid search (vector + keyword)", score: "Fusion score", digits: 4 },
  vector: { label: "vector search", score: "Rank score", digits: 2 },
};

const turns = new Map(); // turn id -> { element, data }
let turnCount = 0;
let busy = false;

// ------------------------------------------------------------------ helpers

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function svgIcon(kind) {
  // Small stroke icons, built as DOM nodes (no innerHTML).
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("width", "16");
  svg.setAttribute("height", "16");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");
  const paths = {
    ok: ["M5 8.2l2 2 4-4.2"],
    warn: ["M8 4.5v4", "M8 11.2v.1"],
    danger: ["M5.5 5.5l5 5", "M10.5 5.5l-5 5"],
  }[kind];
  const circle = document.createElementNS(ns, "circle");
  circle.setAttribute("cx", "8");
  circle.setAttribute("cy", "8");
  circle.setAttribute("r", "6.5");
  svg.append(circle);
  for (const d of paths) {
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", d);
    svg.append(path);
  }
  return svg;
}

function badge(kind, text) {
  const span = el("span", `badge ${kind}`);
  span.append(svgIcon(kind), text);
  return span;
}

function formatDate(iso) {
  // "2024-05-09" -> "9 May 2024"; "2021-01" -> "January 2021"
  if (!iso) return null;
  const [year, month, day] = iso.split("-").map(Number);
  const date = new Date(Date.UTC(year, month - 1, day || 1));
  const options = day
    ? { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" }
    : { month: "long", year: "numeric", timeZone: "UTC" };
  return date.toLocaleDateString("en-GB", options);
}

// Display abbreviations for the long document names, so tables and tabs stay on one line.
const SHORT_NAMES = [
  ["Technology Risk Management Guidelines", "TRM Guidelines"],
  ["FAQ on Notice on Technology Risk Management", "TRM Notice FAQ"],
  ["FAQ on Notice on Cyber Hygiene", "Cyber Hygiene FAQ"],
  ["MAS Notices 911 and FSM-N15 (Cancellation) 2026", "FSM-N15 cancellation notice"],
];

function shortLabel(label) {
  for (const [long, short] of SHORT_NAMES) {
    if (label.startsWith(long)) return short + label.slice(long.length);
  }
  return label;
}

function shortAudience(item) {
  // "Notice to banks in Singapore" -> "Banks in Singapore"; guidelines and FAQs have none.
  if (item.applies_to) {
    const text = item.applies_to.replace(/^Notice to\s+/i, "");
    return text.charAt(0).toUpperCase() + text.slice(1);
  }
  return /guidelines/i.test(item.title || "") ? "All financial institutions (guidance)" : "All FIs subject to the notice";
}

// ------------------------------------------------------------------ answer text

/* The API returns text such as "Fact [FSM-N05, para 7]." plus its citations. Each known
   label becomes a marker numbered with the clause's rank (the same number as in the audit
   trail). Lines starting with "* " or "- " become a list; other lines become paragraphs. */
function renderAnswer(text, citations, turnId) {
  const byLabel = new Map(citations.map((c) => [c.label, c]));
  const fragment = document.createDocumentFragment();
  let list = null;
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line) { list = null; continue; }
    const bullet = line.match(/^[*-]\s+(.*)$/);
    let block;
    if (bullet) {
      if (!list) { list = el("ul"); fragment.append(list); }
      block = el("li");
      list.append(block);
    } else {
      list = null;
      block = el("p");
      fragment.append(block);
    }
    appendInline(block, bullet ? bullet[1] : line, byLabel, turnId);
  }
  return fragment;
}

function appendInline(parent, line, byLabel, turnId) {
  const pattern = /\[([^[\]]+)\]|\*\*(.+?)\*\*/g; // [citation label] or **bold**
  let last = 0;
  for (const match of line.matchAll(pattern)) {
    parent.append(line.slice(last, match.index));
    last = match.index + match[0].length;
    if (match[2] !== undefined) { parent.append(el("strong", null, match[2])); continue; }
    const citation = byLabel.get(match[1]);
    parent.append(citation ? citeMarker(citation, turnId) : match[0]);
  }
  parent.append(line.slice(last));
}

function citeMarker(citation, turnId) {
  const button = el("button", "cite", String(citation.number));
  button.type = "button";
  button.dataset.n = String(citation.number);
  button.title = citation.label;
  button.setAttribute("aria-label", `Source ${citation.number}: ${citation.label}`);
  button.setAttribute("aria-pressed", "false");
  button.addEventListener("click", () => selectCitation(turnId, citation.number));
  return button;
}

// ------------------------------------------------------------------ cited clause record

function clauseRecord(citation, headingTag) {
  const box = el("div", "clause-record");
  const heading = el(headingTag, null);
  heading.append(el("span", "num", String(citation.number)), shortLabel(citation.label).replace(", para ", ", paragraph "));
  box.append(heading);
  box.append(el("p", "doc", citation.title || citation.notice)); // the full document name, once

  const facts = el("dl");
  const add = (term, value) => { if (value) facts.append(el("dt", null, term), el("dd", null, value)); };
  add("Applies to", shortAudience(citation));
  add("Issued", formatDate(citation.issue_date));
  add("Section", citation.section);
  add("Source", `${citation.source_file}, page ${citation.page}`);
  box.append(facts);
  if (/^cancellation/i.test(citation.title || "")) box.append(el("span", "cancelled", "Cancellation notice"));

  const quote = el("blockquote", null, citation.text);
  box.append(quote);
  if (citation.text.length > 700) {
    quote.classList.add("is-clamped");
    const toggle = el("button", "toggle-clause", "Show full clause");
    toggle.type = "button";
    toggle.setAttribute("aria-expanded", "false");
    toggle.addEventListener("click", () => {
      const expanded = !quote.classList.toggle("is-clamped");
      toggle.textContent = expanded ? "Show less" : "Show full clause";
      toggle.setAttribute("aria-expanded", String(expanded));
    });
    box.append(toggle);
  }
  return box;
}

function showRecord(turnId, number) {
  const turn = turns.get(turnId);
  if (!turn) return;
  const { citations, refused } = turn.data;

  for (const [id, t] of turns) t.element.classList.toggle("is-dimmed", id !== turnId);

  recordTabs.replaceChildren();
  recordTabs.hidden = citations.length < 2;
  for (const c of citations) {
    const tab = el("button", null, `[${c.number}] ${shortLabel(c.label)}`);
    tab.type = "button";
    tab.setAttribute("aria-pressed", String(c.number === number));
    tab.addEventListener("click", () => selectCitation(turnId, c.number));
    recordTabs.append(tab);
  }

  const citation = citations.find((c) => c.number === number) || citations[0];
  recordHeading.textContent = citations.length > 1 ? `Cited clauses (${citations.length})` : "Cited clause";
  if (citation) {
    recordBody.replaceChildren(clauseRecord(citation, "h3"));
    if (citation.notice.startsWith("FSM-") && turn.data.retrieved.length > 1) { // sector notices have near-identical twins
      recordBody.append(el("p", "note", "Similar clauses for other institutions are listed in the audit trail. Check the notice that applies to yours."));
    }
  } else {
    recordBody.replaceChildren(el("p", "muted", refused
      ? "No clause cited. The documents don't cover this question."
      : "Select a numbered citation in an answer to see the full clause."));
  }
}

function selectCitation(turnId, number) {
  const turn = turns.get(turnId);
  for (const button of turn.element.querySelectorAll(".cite")) {
    button.setAttribute("aria-pressed", String(button.dataset.n === String(number)));
  }
  if (wideScreen.matches) {
    showRecord(turnId, number);
  } else {
    const details = turn.element.querySelector(".inline-records");
    if (details) {
      details.open = true;
      details.querySelector(`[data-n="${number}"]`)?.scrollIntoView({ block: "nearest", behavior: reducedMotion.matches ? "auto" : "smooth" });
    }
  }
}

// ------------------------------------------------------------------ audit trail

function auditTrail(data, turnId, open) {
  const mode = MODES[data.mode] || MODES.hybrid_rerank;
  const details = el("details", "audit");
  details.open = open;
  const summary = el("summary");
  summary.append(el("h3", null, "Audit trail"), el("span", null, `${data.retrieved.length} clauses retrieved, ranked by ${mode.label}`));
  details.append(summary);

  const scores = data.retrieved.map((r) => r.score);
  const max = Math.max(...scores);
  const min = Math.min(...scores);

  const table = el("table");
  const head = el("tr");
  for (const name of ["Rank", "Clause", "Applies to", mode.score, "Status"]) {
    const th = el("th", null, name);
    th.scope = "col";
    head.append(th);
  }
  table.append(el("thead"));
  table.tHead.append(head);
  const body = el("tbody");
  for (const r of data.retrieved) {
    const row = el("tr", r.cited ? "is-cited" : null);
    const clauseCell = el("td");
    if (r.cited) {
      const link = el("button", "link-btn", shortLabel(r.label));
      link.type = "button";
      link.addEventListener("click", () => selectCitation(turnId, r.number));
      clauseCell.append(link);
    } else {
      clauseCell.textContent = shortLabel(r.label);
    }
    const width = max === min ? 100 : 15 + (85 * (r.score - min)) / (max - min);
    const bar = el("span");
    bar.style.width = `${width.toFixed(0)}%`;
    const barTrack = el("div", "bar");
    barTrack.append(bar);
    const score = el("div", "score");
    score.append(barTrack, el("span", null, r.score.toFixed(mode.digits)));
    const scoreCell = el("td");
    scoreCell.append(score);
    const statusCell = el("td");
    statusCell.append(el("span", r.cited ? "tag cited" : "tag retrieved", r.cited ? "Cited" : "Retrieved"));
    row.append(el("td", null, String(r.number)), clauseCell, el("td", null, shortAudience(r)), scoreCell, statusCell);
    body.append(row);
  }
  table.append(body);
  const scroll = el("div", "audit-scroll");
  scroll.append(table);
  details.append(scroll);
  return details;
}

// ------------------------------------------------------------------ turns

function newTurn(question) {
  welcome.hidden = true;
  const turnId = ++turnCount;
  const item = el("li", "turn");
  const card = el("article", "card");
  card.append(el("div", "card-rule"));
  const body = el("div", "card-body");
  body.append(el("p", "question", question));
  card.append(body);
  item.append(card);
  thread.append(item);
  return { turnId, item, card, body };
}

function showLoading(body) {
  const box = el("div", "answer");
  box.setAttribute("aria-busy", "true");
  box.append(el("p", "muted", "Searching 555 clauses and drafting a cited answer…"));
  for (let i = 0; i < 3; i++) box.append(el("div", "loading-line"));
  body.append(box);
  return box;
}

function showResult(turn, loading, data) {
  const { turnId, item, card, body } = turn;
  loading.remove();
  turns.set(turnId, { element: item, data });

  if (data.refused) {
    card.classList.add("is-refusal");
    body.append(el("p", "refusal-text", data.answer));
    body.append(el("p", "hint", "Try a question about incident reporting, system availability and recovery, cyber hygiene controls, or the practices in the Technology Risk Management Guidelines."));
    const status = el("div", "status");
    status.append(badge("warn", "Not covered by the sources"), el("span", null, `${data.retrieved.length} clauses checked, none relevant enough to cite`));
    body.append(status);
  } else {
    const answer = el("div", "answer");
    answer.append(renderAnswer(data.answer, data.citations, turnId));
    body.append(answer);
    const status = el("div", "status");
    const n = data.citations.length;
    status.append(badge("ok", "Sourced answer"), el("span", null, `Cites ${n} of ${data.retrieved.length} retrieved clause${data.retrieved.length === 1 ? "" : "s"}`));
    body.append(status);

    const inline = el("details", "inline-records");
    inline.append(el("summary", null, `Cited clause${n === 1 ? "" : "s"} (${n})`));
    for (const c of data.citations) {
      const record = clauseRecord(c, "h4");
      record.dataset.n = String(c.number);
      inline.append(record);
    }
    card.append(inline);
  }

  if (data.retrieved.length) card.append(auditTrail(data, turnId, !data.refused));
  if (MODES[data.mode]) modeLabel.textContent = MODES[data.mode].label;

  card.addEventListener("click", (event) => {
    if (!event.target.closest("button, summary, a")) showRecord(turnId, data.citations[0]?.number);
  });
  showRecord(turnId, data.citations[0]?.number);
  if (data.citations[0]) {
    item.querySelector(`.cite[data-n="${data.citations[0].number}"]`)?.setAttribute("aria-pressed", "true");
  }
}

function showError(turn, loading, question, error) {
  const { item, card, body } = turn;
  loading.remove();
  card.classList.add("is-error");

  let title = "The assistant couldn't answer.";
  let help = error.message || "Try again in a moment.";
  if (!(error instanceof HttpError)) {
    title = "Can't reach the assistant.";
    help = "Check that the server is running, then try again.";
  } else if (error.status === 422) {
    title = "That question can't be sent.";
    help = "Questions need between 3 and 500 characters.";
  } else if (error.status === 503) {
    title = "The assistant can't answer right now.";
  }
  const heading = el("p", "refusal-text");
  heading.append(badge("danger", title));
  const retry = el("button", "retry", "Try again");
  retry.type = "button";
  retry.addEventListener("click", () => {
    item.remove();
    ask(question);
  });
  body.append(heading, el("p", "hint", help), retry);
}

// ------------------------------------------------------------------ asking

class HttpError extends Error {
  constructor(status, detail) {
    super(detail);
    this.status = status;
  }
}

async function readDetail(response) {
  try {
    const body = await response.json();
    return typeof body.detail === "string" ? body.detail : "";
  } catch {
    return "";
  }
}

function setBusy(value) {
  busy = value;
  askButton.disabled = value;
  askButton.textContent = value ? "Asking…" : "Ask";
}

async function ask(question) {
  const turn = newTurn(question);
  const loading = showLoading(turn.body);
  turn.item.scrollIntoView({ block: "start", behavior: reducedMotion.matches ? "auto" : "smooth" });
  setBusy(true);
  try {
    const response = await fetch("/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (!response.ok) throw new HttpError(response.status, await readDetail(response));
    showResult(turn, loading, await response.json());
  } catch (error) {
    showError(turn, loading, question, error);
  } finally {
    setBusy(false);
    input.focus();
  }
}

// ------------------------------------------------------------------ composer

function autosize() {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 160)}px`;
}

input.addEventListener("input", autosize);
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (busy || question.length < 3) return;
  input.value = "";
  autosize();
  ask(question);
});
