// Finding a value in text: the PDF's text layer, or a source quote. Tolerates numbers split across text items
// ("26" "." "2"), spaces inside them, and the different minus signs (U+2212, en dash, hyphen).

const MINUS = /[\u2212\u2012\u2013\u2014\uFE63\uFF0D]/g;
const SPACES = /[\u00A0\u2000-\u200B\u202F\u205F\u3000\u00AD]/g;

// Same length as the input, so an index in the normalised text is an index in the original.
export function normalise(s) {
  return String(s).replace(MINUS, "-").replace(SPACES, " ");
}

function esc(c) {
  return c.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function needleRegex(needle) {
  const chars = [...normalise(needle).replace(/\s+/g, "")];
  if (!chars.length) return null;
  const body = chars.map(esc).join("\\s*");
  const startsDigit = /[\d.]/.test(chars[0]);
  const endsDigit = /\d/.test(chars[chars.length - 1]);
  return new RegExp((startsDigit ? "(?<![\\d.])" : "") + body + (endsDigit ? "(?![\\d])" : ""), "gi");
}

function decimals(s) {
  const m = /\.(\d+)/.exec(s);
  return m ? m[1].length : 0;
}

// The strings to look for, best first. exact: written as in values.json (or paper_text); rounded: fewer decimals.
export function needlesFor(v) {
  const out = [];
  const add = (text, how) => {
    if (text == null) return;
    const t = String(text).trim();
    if (t && !out.some((n) => n.text === t)) out.push({ text: t, how });
  };
  if (v.paper_text) add(v.paper_text, "paper_text");
  const x = v.value;
  if (typeof x === "number" && isFinite(x)) {
    const s = String(x);
    add(s, "exact");
    if (Number.isInteger(x)) add(x.toFixed(1), "exact");
    else if (!/e/i.test(s)) {
      const d = decimals(s);
      const sig = s.replace(/^-?0*\.?0*/, "").replace(".", "").length;
      for (let k = d - 1; k >= 1 && sig - (d - k) >= 2; k--) add(x.toFixed(k), "rounded");
    }
  } else if (typeof x === "string") {
    add(x, "exact");
    const nums = normalise(x).match(/-?\d+(?:\.\d+)?/g) || [];
    if (nums.length === 1) add(nums[0], "exact");
  }
  return out;
}

// All matches of the needles in a text, as {start, end, needle}. Uses the first needle kind that matches at all.
export function findAll(text, needles) {
  const norm = normalise(text);
  // Exact forms are searched together; rounded forms one at a time, most decimals first.
  const groups = [needles.filter((n) => n.how === "paper_text"), needles.filter((n) => n.how === "exact"),
    ...needles.filter((n) => n.how === "rounded").map((n) => [n])];
  for (const group of groups) {
    const found = [];
    for (const n of group) {
      const re = needleRegex(n.text);
      if (!re) continue;
      let m;
      while ((m = re.exec(norm))) {
        if (!found.some((f) => m.index < f.end && m.index + m[0].length > f.start))
          found.push({ start: m.index, end: m.index + m[0].length, needle: n });
        if (m[0].length === 0) re.lastIndex++;
      }
    }
    if (found.length) return found.sort((a, b) => a.start - b.start);
  }
  return [];
}

// Words near a match that make it more likely to be the right one: the event's name, the circular number.
export function contextTokens(v) {
  const t = [];
  if (v.event) {
    const name = normalise(v.event).replace(/^(grb|frb|sn|at|gw|ep|s)\s*/i, "");
    if (name.length >= 4) t.push(name.toLowerCase());
  }
  if (v.source && v.source.circular) t.push(String(v.source.circular));
  if (v.band && v.band.length >= 2) t.push(v.band.toLowerCase());
  return t;
}

export function contextScore(text, match, tokens, span = 260) {
  if (!tokens.length) return 0;
  const lo = Math.max(0, match.start - span);
  const win = normalise(text.slice(lo, match.end + span)).toLowerCase();
  const at = match.start - lo;
  let score = 0;
  for (const tok of tokens) {
    let i = win.indexOf(tok);
    let best = -1;
    while (i >= 0) {
      const d = Math.abs(i - at);
      if (best < 0 || d < best) best = d;
      i = win.indexOf(tok, i + 1);
    }
    if (best >= 0) score += 10 + (span - Math.min(best, span)) / 26;
  }
  return score;
}

// The quote with the value marked, as HTML-safe pieces [{text, mark}].
export function markQuote(quote, v) {
  const hits = findAll(quote, needlesFor(v));
  const parts = [];
  let i = 0;
  for (const h of hits) {
    if (h.start > i) parts.push({ text: quote.slice(i, h.start), mark: false });
    parts.push({ text: quote.slice(h.start, h.end), mark: true });
    i = h.end;
  }
  if (i < quote.length) parts.push({ text: quote.slice(i), mark: false });
  return { parts, found: hits.length > 0 };
}
