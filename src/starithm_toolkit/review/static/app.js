// Study review screen: the paper on the left, every value the study used on the right.
import * as pdfjsLib from "/static/vendor/pdfjs/pdf.min.mjs";
import { contextScore, contextTokens, findAll, markQuote, needlesFor } from "/static/find.js";

pdfjsLib.GlobalWorkerOptions.workerSrc = "/static/vendor/pdfjs/pdf.worker.min.mjs";

const $ = (id) => document.getElementById(id);
const S = {
  values: [], byId: new Map(), verdicts: {}, study: {}, active: null,
  filter: "all", source: "all", order: [],
  pdf: null, pages: [], zoom: 1, find: null,
};
const SOURCE_NAMES = { starithm: "Starithm", paper: "Paper", model: "Model", file: "User file", other: "Other" };
const KIND_NAMES = { upper_limit: "upper limit", lower_limit: "lower limit" };

// ---------- helpers ----------
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k != null && k !== false) e.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return e;
}
function toast(msg, err = false) {
  const t = $("toast");
  t.textContent = msg;
  t.className = "toast" + (err ? " err" : "");
  t.hidden = false;
  clearTimeout(toast.t);
  toast.t = setTimeout(() => (t.hidden = true), err ? 6000 : 2200);
}
function same(a, b) { return JSON.stringify(a) === JSON.stringify(b); }
function state(v) {
  const e = S.verdicts[v.id];
  if (!e || !e.verdict) return "unchecked";
  if (!same(e.value_seen, v.value)) return "stale";
  return e.verdict;
}
function fmtErr(e) {
  if (e == null || e === "") return null;
  if (Array.isArray(e)) return `−${e[0]} / +${e[1]}`;
  return `± ${e}`;
}
function sourceText(src) {
  if (src.circular) return `GCN ${src.circular}`;
  if (src.arxiv) return `arXiv:${src.arxiv}`;
  if (src.doi) return `doi:${src.doi}`;
  return src.name || src.file || src.url || SOURCE_NAMES[src.type];
}

// ---------- data ----------
async function loadValues() {
  const r = await fetch("/api/values", { cache: "no-store" });
  const j = await r.json();
  const banner = $("banner");
  if (!r.ok) {
    banner.hidden = false;
    banner.className = "banner error";
    banner.replaceChildren(el("b", {}, "values.json has problems; fix them and press Reload values."),
      el("ul", {}, (j.errors || [j.error]).map((x) => el("li", {}, x))));
    return false;
  }
  S.values = j.values;
  S.byId = new Map(j.values.map((v) => [v.id, v]));
  S.study = j.study || {};
  $("study-title").textContent = S.study.title || j.values_name;
  document.title = `Review · ${S.study.title || j.paper_name}`;
  $("paper-name").textContent = j.paper_name;
  $("paper-name").title = `Verdicts are saved to ${j.review_file}`;
  if (j.warnings && j.warnings.length) {
    banner.hidden = false;
    banner.className = "banner";
    banner.replaceChildren(el("details", {}, el("summary", {}, `${j.warnings.length} note(s) about values.json`),
      el("ul", {}, j.warnings.map((x) => el("li", {}, x)))));
  } else banner.hidden = true;
  const srcSel = $("source-filter");
  const types = [...new Set(j.values.map((v) => v.source.type))];
  srcSel.replaceChildren(el("option", { value: "all" }, "All sources"),
    ...types.map((t) => el("option", { value: t }, `${SOURCE_NAMES[t]} (${j.values.filter((v) => v.source.type === t).length})`)));
  if (!types.includes(S.source)) S.source = "all";
  srcSel.value = S.source;
  return true;
}
async function loadReview() {
  const r = await fetch("/api/review", { cache: "no-store" });
  if (r.ok) S.verdicts = (await r.json()).verdicts || {};
}

async function save(id, patch) {
  const prev = S.verdicts[id] ? { ...S.verdicts[id] } : null;
  const cur = { ...(prev || {}), ...patch };
  const body = { id, verdict: cur.verdict ?? null, note: cur.note || null,
    correct_value: cur.verdict === "wrong" ? (cur.correct_value ?? null) : null };
  S.verdicts[id] = { ...cur, value_seen: S.byId.get(id).value };
  refresh();
  const st = $("save-state");
  st.className = "save-state";
  st.textContent = "Saving…";
  try {
    const r = await fetch("/api/verdict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    if (j.entry) S.verdicts[id] = j.entry; else delete S.verdicts[id];
    st.textContent = "Saved";
    setTimeout(() => { if (st.textContent === "Saved") st.textContent = ""; }, 1500);
  } catch (e) {
    if (prev) S.verdicts[id] = prev; else delete S.verdicts[id];
    st.className = "save-state err";
    st.textContent = "Not saved";
    toast(`Could not save: ${e.message}`, true);
  }
  refresh();
}

// ---------- cards ----------
function visible(v) {
  const s = state(v);
  if (S.source !== "all" && v.source.type !== S.source) return false;
  if (S.filter === "all") return true;
  if (S.filter === "unchecked") return s === "unchecked" || s === "stale";
  return s === S.filter;
}

function renderProgress() {
  const c = { approved: 0, wrong: 0, unsure: 0, unchecked: 0, stale: 0 };
  for (const v of S.values) c[state(v)]++;
  const n = S.values.length;
  const checked = c.approved + c.wrong + c.unsure;
  const t = $("progress-text");
  t.replaceChildren(el("b", {}, `${checked} of ${n}`), " checked", c.wrong ? `, ${c.wrong} wrong` : "",
    c.unsure ? `, ${c.unsure} unsure` : "", c.stale ? `, ${c.stale} changed since checked` : "");
  const bar = $("progress-bar");
  for (const k of ["approved", "wrong", "unsure"]) bar.querySelector(`.seg.${k}`).style.width = n ? `${(100 * c[k]) / n}%` : "0";
  const counts = { all: n, unchecked: c.unchecked + c.stale, wrong: c.wrong, unsure: c.unsure, approved: c.approved };
  for (const b of $("status-filter").querySelectorAll("button")) {
    b.querySelector("b").textContent = counts[b.dataset.f];
    b.classList.toggle("on", b.dataset.f === S.filter);
  }
}

function quoteBlock(v) {
  const q = v.source.quote;
  if (!q) return el("div", { class: "no-quote" }, "No quote given for this value.");
  const { parts, found } = markQuote(q, v);
  return el("blockquote", { title: found ? null : "The value was not found in the quote" },
    parts.map((p) => (p.mark ? el("mark", {}, p.text) : p.text)));
}

function card(v) {
  const s = state(v);
  const e = S.verdicts[v.id] || {};
  const src = v.source;
  const links = v.links || {};
  const href = links.circular_url || links.arxiv_url || links.doi_url || links.url;
  const chips = [];
  if (v.band) chips.push(el("span", { class: "chip" }, `band ${v.band}`));
  if (v.time != null && v.time !== "") chips.push(el("span", { class: "chip" }, typeof v.time === "number" ? `t = ${v.time}` : v.time));
  if (v.event) chips.push(el("span", { class: "chip" }, v.event));
  if (v.quantity) chips.push(el("span", { class: "chip" }, v.quantity));
  if (v.kind) chips.push(el("span", { class: "chip kind" }, KIND_NAMES[v.kind] || v.kind));
  for (const u of v.used_in.slice(1)) chips.push(el("span", { class: "chip also" }, `also ${u.where}${u.page ? ` p.${u.page}` : ""}`));
  const badge = s === "unchecked" ? null
    : el("span", { class: `badge ${s}` }, s === "stale" ? `changed since ${e.verdict}` : s);
  const active = S.active === v.id;
  const vbtn = (cls, key, label, verdict) => el("button", {
    class: `vbtn ${cls}${s === verdict ? " on" : ""}`, title: `${label} (${key})`,
    onclick: (ev) => { ev.stopPropagation(); setVerdict(v.id, s === verdict ? null : verdict); },
  }, label, el("kbd", {}, key));

  const node = el("article", { class: `card ${s}${active ? " active" : ""}`, "data-id": v.id, tabindex: "-1",
    onclick: () => activate(v.id, { find: true }) },
  el("div", { class: "card-top" }, el("span", { class: "label" }, v.label || v.id), badge),
  el("div", { class: "value-row" }, el("span", { class: "value" }, String(v.value)),
    fmtErr(v.error) && el("span", { class: "err" }, fmtErr(v.error)), v.unit && el("span", { class: "unit" }, v.unit)),
  chips.length && el("div", { class: "chips" }, chips),
  el("div", { class: "source" },
    el("div", { class: "src-line" }, el("span", { class: `src-type ${src.type}` }, SOURCE_NAMES[src.type]),
      href ? el("a", { href, target: "_blank", rel: "noopener noreferrer", onclick: (ev) => ev.stopPropagation() }, `${sourceText(src)} ↗`)
        : el("span", { class: "src-name" }, sourceText(src)),
      src.name && (src.circular || src.arxiv) ? el("span", { class: "src-name" }, src.name) : null,
      links.arxiv_url && links.circular_url ? el("a", { href: links.arxiv_url, target: "_blank", rel: "noopener noreferrer" }, `arXiv:${src.arxiv} ↗`) : null),
    (src.type === "starithm" || src.type === "paper" || src.quote) ? quoteBlock(v) : null),
  v.notes && el("div", { class: "notes" }, v.notes),
  el("div", { class: "actions" }, vbtn("approve", "1", "Approve", "approved"), vbtn("wrong", "2", "Wrong", "wrong"),
    vbtn("unsure", "3", "Unsure", "unsure")));

  if (s === "wrong" || (e.verdict === "wrong" && s === "stale")) {
    const inp = el("input", { type: "text", placeholder: "the right value, e.g. 26.7", value: e.correct_value ?? "",
      "data-role": "fix", onclick: (ev) => ev.stopPropagation() });
    inp.addEventListener("change", () => save(v.id, { verdict: "wrong", correct_value: inp.value.trim() || null }));
    inp.addEventListener("keydown", (ev) => { if (ev.key === "Enter") inp.blur(); });
    node.append(el("div", { class: "fix-row" }, el("label", {}, "Right value"), inp));
  }
  if (active) {
    const note = el("input", { type: "text", placeholder: "Optional note for the assistant (n)", value: e.note || "",
      "data-role": "note", onclick: (ev) => ev.stopPropagation() });
    note.addEventListener("change", () => save(v.id, { note: note.value.trim() || null }));
    note.addEventListener("keydown", (ev) => { if (ev.key === "Enter") note.blur(); });
    node.append(el("div", { class: "note-row" }, el("label", {}, "Note"), note));
  } else if (e.note) node.append(el("div", { class: "note-text" }, e.note));
  return node;
}

function renderCards() {
  const box = $("cards");
  const scroll = box.scrollTop;
  const groups = new Map();
  for (const v of S.values) {
    if (!visible(v)) continue;
    const where = v.used_in[0] ? v.used_in[0].where : "Not placed";
    if (!groups.has(where)) groups.set(where, []);
    groups.get(where).push(v);
  }
  S.order = [];
  const out = [];
  for (const [where, vs] of groups) {
    const all = S.values.filter((v) => (v.used_in[0] ? v.used_in[0].where : "Not placed") === where);
    const left = all.filter((v) => ["unchecked", "stale"].includes(state(v))).length;
    const page = vs.find((v) => v.used_in[0] && v.used_in[0].page);
    out.push(el("div", { class: "group-head" }, el("h2", {}, where),
      el("span", { class: "meta" }, [page ? `p. ${page.used_in[0].page}` : null, `${all.length} value${all.length === 1 ? "" : "s"}`,
        left ? `${left} to check` : "all checked"].filter(Boolean).join(" · "))));
    for (const v of vs) { out.push(card(v)); S.order.push(v.id); }
  }
  if (!out.length) out.push(el("div", { class: "empty" }, S.values.length ? "No values match this filter." : "values.json has no values."));
  box.replaceChildren(...out);
  box.scrollTop = scroll;
}

function refresh() { renderProgress(); renderCards(); }

function setVerdict(id, verdict) {
  const patch = { verdict };
  if (verdict !== "wrong") patch.correct_value = null;
  return save(id, patch);
}

function activate(id, { find = false, scroll = true } = {}) {
  if (!id) return;
  S.active = id;
  renderCards();
  const node = $("cards").querySelector(`[data-id="${CSS.escape(id)}"]`);
  if (node && scroll) node.scrollIntoView({ block: "nearest" });
  if (find) findValue(S.byId.get(id));
}

function move(step) {
  if (!S.order.length) return;
  const i = S.order.indexOf(S.active);
  const j = i < 0 ? 0 : Math.max(0, Math.min(S.order.length - 1, i + step));
  activate(S.order[j], { find: true });
}

// ---------- PDF ----------
function mul(m1, m2) {
  return [m1[0] * m2[0] + m1[2] * m2[1], m1[1] * m2[0] + m1[3] * m2[1], m1[0] * m2[2] + m1[2] * m2[3],
    m1[1] * m2[2] + m1[3] * m2[3], m1[0] * m2[4] + m1[2] * m2[5] + m1[4], m1[1] * m2[4] + m1[3] * m2[5] + m1[5]];
}

async function openPdf() {
  S.pdf = await pdfjsLib.getDocument({ url: "/paper.pdf", isEvalSupported: false, enableXfa: false }).promise;
  const holder = $("pdf-pages");
  for (let n = 1; n <= S.pdf.numPages; n++) {
    const page = await S.pdf.getPage(n);
    const div = el("div", { class: "page", "data-page": n });
    const hits = el("div", { class: "hits" });
    div.append(hits, el("span", { class: "page-label" }, `${n}`));
    holder.append(div);
    S.pages.push({ n, page, div, hits, rendered: false, rendering: null, text: null });
  }
  layoutPages();
  // Text of every page, for finding values (cheap next to rendering).
  await Promise.all(S.pages.map(loadText));
  const io = new IntersectionObserver((entries) => {
    for (const en of entries) if (en.isIntersecting) renderPage(S.pages[+en.target.dataset.page - 1]);
  }, { root: $("pdf-scroll"), rootMargin: "800px 0px" });
  S.pages.forEach((p) => io.observe(p.div));
  $("pdf-scroll").addEventListener("scroll", updatePageNum, { passive: true });
  updatePageNum();
}

async function loadText(p) {
  const tc = await p.page.getTextContent();
  let str = "";
  const item = [], off = [];
  tc.items.forEach((it, idx) => {
    if (typeof it.str !== "string") return;
    for (let k = 0; k < it.str.length; k++) { item.push(idx); off.push(k); }
    str += it.str;
    if (it.hasEOL) { str += " "; item.push(-1); off.push(0); }
  });
  p.text = { str, item, off, items: tc.items, content: tc };
}

function baseScale() {
  const w = $("pdf-scroll").clientWidth - 40;
  const vp = S.pages[0].page.getViewport({ scale: 1 });
  return Math.max(0.4, (w / vp.width) * S.zoom);
}

function layoutPages() {
  if (!S.pages.length) return;
  const scale = baseScale();
  for (const p of S.pages) {
    p.viewport = p.page.getViewport({ scale });
    p.div.style.width = `${Math.floor(p.viewport.width)}px`;
    p.div.style.height = `${Math.floor(p.viewport.height)}px`;
    p.div.style.setProperty("--total-scale-factor", String(scale));
    p.div.style.setProperty("--scale-factor", String(scale));
    p.div.querySelectorAll("canvas, .textLayer").forEach((x) => x.remove());
    p.rendered = false;
  }
  for (const p of S.pages) {
    const r = p.div.getBoundingClientRect();
    const sr = $("pdf-scroll").getBoundingClientRect();
    if (r.bottom > sr.top - 800 && r.top < sr.bottom + 800) renderPage(p);
  }
  if (S.find) drawHits();
}

async function renderPage(p) {
  if (p.rendered || p.rendering) return;
  const vp = p.viewport;
  const ratio = window.devicePixelRatio || 1;
  const canvas = el("canvas");
  canvas.width = Math.floor(vp.width * ratio);
  canvas.height = Math.floor(vp.height * ratio);
  const task = p.page.render({ canvas, canvasContext: canvas.getContext("2d"), viewport: vp,
    transform: ratio !== 1 ? [ratio, 0, 0, ratio, 0, 0] : null });
  p.rendering = task;
  try {
    await task.promise;
  } catch (e) {
    p.rendering = null;
    return;
  }
  p.rendering = null;
  if (p.viewport !== vp) return; // zoom changed while rendering
  p.div.prepend(canvas);
  const tl = el("div", { class: "textLayer" });
  p.div.append(tl);
  try {
    await new pdfjsLib.TextLayer({ textContentSource: p.text ? p.text.content : p.page.streamTextContent(), container: tl, viewport: vp }).render();
  } catch (e) { /* the canvas is enough to read; selection is a bonus */ }
  p.rendered = true;
}

function updatePageNum() {
  const sr = $("pdf-scroll").getBoundingClientRect();
  const mid = sr.top + sr.height / 3;
  let cur = 1;
  for (const p of S.pages) if (p.div.getBoundingClientRect().top <= mid) cur = p.n;
  $("page-num").textContent = S.pdf ? `Page ${cur} of ${S.pdf.numPages}` : "";
}

function rectsFor(p, m) {
  // The match [start, end) in the page text -> boxes over the text items it covers (part of an item by its share of characters).
  const { item, off, items } = p.text;
  const spans = new Map();
  for (let i = m.start; i < m.end; i++) {
    const idx = item[i];
    if (idx < 0) continue;
    const s = spans.get(idx);
    if (!s) spans.set(idx, { a: off[i], b: off[i] + 1 });
    else s.b = off[i] + 1;
  }
  const rects = [];
  for (const [idx, { a, b }] of spans) {
    const it = items[idx];
    const len = it.str.length || 1;
    const tx = mul(p.viewport.transform, it.transform);
    const fh = Math.hypot(tx[2], tx[3]) || 10;
    const w = (it.width || 0) * p.viewport.scale;
    const x0 = tx[4] + (w * a) / len, x1 = tx[4] + (w * b) / len;
    rects.push({ left: x0 - 1, top: tx[5] - fh * 0.88, width: Math.max(4, x1 - x0 + 2), height: fh * 1.12 });
  }
  return rects;
}

function findValue(v) {
  if (!v || !S.pdf || !S.pages.every((p) => p.text)) return;
  const needles = needlesFor(v);
  const pref = new Set(v.used_in.map((u) => u.page).filter(Boolean));
  const tokens = contextTokens(v);
  const matches = [];
  for (const p of S.pages) {
    for (const m of findAll(p.text.str, needles)) {
      const score = (pref.has(p.n) ? 100 : 0) + contextScore(p.text.str, m, tokens);
      matches.push({ ...m, page: p.n, score });
    }
  }
  // Best first; ties keep reading order.
  const ranked = matches.map((m, i) => ({ m, i })).sort((a, b) => b.m.score - a.m.score || a.i - b.i).map((x) => x.m);
  S.find = { id: v.id, matches: ranked, cur: 0 };
  const status = $("find-status");
  if (!ranked.length) {
    status.className = "find-status miss";
    status.textContent = `“${needles.length ? needles[0].text : v.value}” not found in the PDF text`;
    drawHits();
    const page = [...pref][0];
    if (page && S.pages[page - 1]) S.pages[page - 1].div.scrollIntoView({ block: "start" });
    return;
  }
  showMatch();
}

function showMatch() {
  const f = S.find;
  if (!f || !f.matches.length) return;
  const m = f.matches[f.cur];
  const status = $("find-status");
  status.className = "find-status found";
  const rounded = m.needle.how === "rounded" ? ` (as ${m.needle.text}, rounded)` : "";
  status.textContent = `Page ${m.page}${rounded} · match ${f.cur + 1} of ${f.matches.length}`;
  drawHits();
  const p = S.pages[m.page - 1];
  const r = rectsFor(p, m)[0];
  const sc = $("pdf-scroll");
  if (r) {
    const top = p.div.offsetTop + r.top - sc.clientHeight / 3;
    const left = p.div.offsetLeft + r.left - sc.clientWidth / 2;
    sc.scrollTo({ top: Math.max(0, top), left: Math.max(0, left), behavior: "smooth" });
  }
}

function drawHits() {
  for (const p of S.pages) p.hits.replaceChildren();
  const f = S.find;
  if (!f) return;
  f.matches.forEach((m, i) => {
    const p = S.pages[m.page - 1];
    for (const r of rectsFor(p, m)) {
      const d = el("div", { class: `hit${i === f.cur ? " current" : ""}` });
      Object.assign(d.style, { left: `${r.left}px`, top: `${r.top}px`, width: `${r.width}px`, height: `${r.height}px` });
      p.hits.append(d);
    }
  });
}

function stepMatch(d) {
  const f = S.find;
  if (!f || !f.matches.length) return;
  f.cur = (f.cur + d + f.matches.length) % f.matches.length;
  showMatch();
}

// ---------- keyboard ----------
function onKey(ev) {
  const t = ev.target;
  const typing = t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable);
  if (typing) {
    if (ev.key === "Escape") t.blur();
    return;
  }
  if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
  const id = S.active;
  const next = () => {
    const i = S.order.indexOf(id);
    return S.order[i + 1] || null;
  };
  switch (ev.key) {
    case "j": case "ArrowDown": move(1); break;
    case "k": case "ArrowUp": move(-1); break;
    case "1": case "3": {
      if (!id) return;
      const after = next();
      setVerdict(id, ev.key === "1" ? "approved" : "unsure").then(() => {
        const to = after && S.order.includes(after) ? after : S.order.find((x) => x !== id) || id;
        if (to !== id) activate(to, { find: true });
      });
      break;
    }
    case "2":
      if (!id) return;
      setVerdict(id, "wrong").then(() => {
        const inp = $("cards").querySelector(`[data-id="${CSS.escape(id)}"] input[data-role="fix"]`);
        if (inp) inp.focus();
      });
      break;
    case "0": if (id) setVerdict(id, null); break;
    case "n": {
      const inp = $("cards").querySelector(`[data-id="${CSS.escape(id)}"] input[data-role="note"]`);
      if (inp) inp.focus();
      break;
    }
    case "f": stepMatch(1); break;
    case "F": stepMatch(-1); break;
    case "?": flashKeys(); break;
    default: return;
  }
  ev.preventDefault();
}
function flashKeys() {
  const k = $("keys-hint");
  k.classList.add("flash");
  setTimeout(() => k.classList.remove("flash"), 1200);
}

// ---------- start ----------
async function reload(quiet = false) {
  const ok = await loadValues();
  await loadReview();
  if (!ok) { S.values = []; S.byId = new Map(); }
  if (S.active && !S.byId.has(S.active)) S.active = null;
  refresh();
  if (!quiet) toast(ok ? `Loaded ${S.values.length} values` : "values.json has problems", !ok);
}

async function main() {
  $("status-filter").addEventListener("click", (ev) => {
    const b = ev.target.closest("button");
    if (!b) return;
    S.filter = b.dataset.f;
    refresh();
  });
  $("source-filter").addEventListener("change", (ev) => { S.source = ev.target.value; refresh(); });
  $("reload-btn").addEventListener("click", () => reload());
  $("help-btn").addEventListener("click", flashKeys);
  $("prev-match").addEventListener("click", () => stepMatch(-1));
  $("next-match").addEventListener("click", () => stepMatch(1));
  $("zoom-in").addEventListener("click", () => { S.zoom = Math.min(3, S.zoom * 1.2); layoutPages(); });
  $("zoom-out").addEventListener("click", () => { S.zoom = Math.max(0.4, S.zoom / 1.2); layoutPages(); });
  document.addEventListener("keydown", onKey);
  let rt;
  window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(layoutPages, 250); });

  await reload(true);
  if (S.order.length) activate(S.order[0], { scroll: false });
  try {
    await openPdf();
  } catch (e) {
    $("find-status").className = "find-status miss";
    $("find-status").textContent = `Could not open the PDF: ${e.message}`;
    return;
  }
  if (S.active) findValue(S.byId.get(S.active));
  window.__review = S; // for debugging and tests
}

main();

// Theme: dark like starithm.ai by default, light on request; remembered in this browser.
(() => {
  const btn = document.getElementById("theme-btn");
  if (!btn) return;
  const root = document.documentElement;
  const label = () => { btn.textContent = root.classList.contains("light") ? "Dark" : "Light"; };
  label();
  btn.addEventListener("click", () => {
    root.classList.toggle("light");
    try { localStorage.setItem("review-theme", root.classList.contains("light") ? "light" : "dark"); } catch (e) {}
    label();
  });
})();
