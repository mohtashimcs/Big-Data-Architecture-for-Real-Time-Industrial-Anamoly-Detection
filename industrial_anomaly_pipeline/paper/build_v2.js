/**
 * Builds research_paper_v2.docx and research_paper_v2.html from the single
 * source research_paper_v2.md. render_pdfs.sh turns the HTML into the PDF.
 *
 *   npm install && node build_v2.js
 *
 * Supports only the Markdown and LaTeX that the paper uses; unknown LaTeX
 * commands stop the build instead of being printed wrongly.
 */
const fs = require("fs");
const path = require("path");
const temml = require("temml");
const D = require("docx");

const md = fs.readFileSync(path.join(__dirname, "research_paper_v2.md"), "utf8").replace(/\r\n/g, "\n");

// ------------------------------------------------------------ Markdown blocks
const blocks = [];
for (const raw of md.split(/\n\s*\n/)) {
  const t = raw.trim();
  if (!t || t.startsWith(">")) continue; // the supersession note is for repository readers
  let m;
  if ((m = t.match(/^(#{1,3}) (.+)$/))) blocks.push({ k: "h" + m[1].length, t: m[2] });
  else if (t.startsWith("$$")) blocks.push({ k: "eq", t: t.slice(2, -2).trim() });
  else if (t.startsWith("|")) {
    const rows = t.split("\n").map((r) => r.replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
    blocks.push({ k: "table", head: rows[0], right: rows[1].map((c) => c.endsWith(":")), rows: rows.slice(2) });
  } else if (/^(- |\d+\. )/.test(t)) {
    blocks.push({ k: /^\d/.test(t) ? "ol" : "ul", items: t.split("\n").map((l) => l.replace(/^(- |\d+\. )/, "")) });
  } else blocks.push({ k: "p", t: t.replace(/\n/g, " ") });
}
const title = blocks.shift().t;
const authors = blocks.shift().t.split(" · ");

/** Split inline Markdown into {type, text} pieces. */
function pieces(s) {
  const out = [];
  const re = /\*\*(.+?)\*\*|`(.+?)`|\$(.+?)\$|(?<!\\)\*(.+?)(?<!\\)\*/g;
  let last = 0, m;
  const plain = (x) => x && out.push({ type: "text", text: x.replace(/\\\*/g, "*") });
  while ((m = re.exec(s))) {
    plain(s.slice(last, m.index));
    const i = [1, 2, 3, 4].find((j) => m[j] !== undefined);
    out.push({ type: ["", "bold", "code", "math", "italic"][i], text: m[i] });
    last = re.lastIndex;
  }
  plain(s.slice(last));
  return out;
}

// ----------------------------------------------------------------------- HTML
const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const tex = (s, displayMode) => temml.renderToString(s, { displayMode, throwOnError: true });
const html = (s) => pieces(s).map((p) => ({
  text: () => esc(p.text), bold: () => `<b>${html(p.text)}</b>`, italic: () => `<i>${esc(p.text)}</i>`,
  code: () => `<code>${esc(p.text)}</code>`, math: () => tex(p.text, false),
}[p.type]())).join("");

let eq = 0, tbl = 0;
const ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"];
const body = blocks.map((b) => {
  if (b.k === "h2") return `<h2>${html(b.t)}</h2>`;
  if (b.k === "h3") return `<h3>${html(b.t)}</h3>`;
  if (b.k === "p") return `<p${/^\[\d+\]/.test(b.t) ? ' class="ref"' : ""}>${html(b.t)}</p>`;
  if (b.k === "eq") return `<div class="eq">${tex(b.t, true)}<span>(${++eq})</span></div>`;
  if (b.k === "ul" || b.k === "ol") return `<${b.k}>${b.items.map((i) => `<li>${html(i)}</li>`).join("")}</${b.k}>`;
  const row = (r, tag) => `<tr>${r.map((c, i) => `<${tag}${b.right[i] ? ' class="r"' : ""}>${html(c)}</${tag}>`).join("")}</tr>`;
  return `<div class="tbl${b.rows.length > 8 ? " long" : ""}"><div class="cap">TABLE ${ROMAN[tbl++]}</div><table><thead>${row(b.head, "th")}</thead><tbody>${b.rows.map((r) => row(r, "td")).join("")}</tbody></table></div>`;
}).join("\n");
fs.writeFileSync(path.join(__dirname, "research_paper_v2.html"), `<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>${esc(title)}</title><style>
@page { size: letter; margin: 0.75in 0.62in; }
body { font: 10pt/1.17 "Times New Roman", "Liberation Serif", serif; margin: 0; }
h1 { font-size: 21pt; text-align: center; margin: 0 0 8pt; line-height: 1.12; }
.by { text-align: center; margin: 0 0 12pt; font-size: 11pt; }
.cols { column-count: 2; column-gap: 0.28in; }
p { text-align: justify; margin: 0 0 6pt; } .ref { font-size: 8.5pt; padding-left: 14pt; text-indent: -14pt; text-align: left; }
h2 { font-size: 10pt; font-variant: small-caps; text-align: center; margin: 10pt 0 5pt; break-after: avoid; }
h3 { font-size: 10pt; font-style: italic; margin: 8pt 0 3pt; break-after: avoid; }
ul, ol { margin: 0 0 6pt; padding-left: 15pt; } li { margin-bottom: 2pt; text-align: justify; }
code { font: 8.4pt Consolas, "Liberation Mono", monospace; overflow-wrap: anywhere; }
math { font-family: "Cambria Math", "STIX Two Math", "Latin Modern Math", math; }
.eq { display: flex; align-items: center; margin: 4pt 0 8pt; font-size: 9pt; } .eq > math { flex: 1; } 
.tbl { column-span: all; break-inside: avoid; } .tbl.long { break-inside: auto; } tr { break-inside: avoid; }
.tbl { margin: 8pt 0 10pt; } .cap { text-align: center; font-size: 8.5pt; margin-bottom: 3pt; }
table { border-collapse: collapse; width: 100%; font-size: 8.2pt; border-top: 1pt solid; border-bottom: 1pt solid; }
th { border-bottom: .6pt solid; text-align: left; } th, td { padding: 2pt 4pt; vertical-align: top; } .r { text-align: right; }
</style></head><body><h1>${esc(title)}</h1><div class="by">${authors.map(esc).join("<br>")}</div>
<div class="cols">${body}</div></body></html>`);

// ------------------------------------------------- LaTeX subset -> Word equation
const SYM = { in: "∈", top: "⊤", Lambda: "Λ", lambda: "λ", rho: "ρ", kappa: "κ", alpha: "α", tau: "τ", sim: " ∼ ",
  times: "×", le: " ≤ ", lceil: "⌈", rceil: "⌉", lVert: "‖", rVert: "‖", max: " max", qquad: "    ", big: "",
  "{": "{", "}": "}", ",": " ", " ": " " };
function wordMath(src) {
  const tok = src.match(/\\[a-zA-Z]+|\\.|[\s\S]/g).filter((t) => !/^\s$/.test(t));
  let i = 0;
  const run = (t) => new D.MathRun(t);
  const group = () => {
    if (tok[i] !== "{") return [atom()];
    i++;
    const r = list("}");
    i++;
    return r;
  };
  const words = () => { let s = ""; i++; while (tok[i] !== "}") s += tok[i++]; i++; return s; };
  function atom() {
    const t = tok[i++];
    if (t[0] !== "\\") return run(t === "-" ? "−" : t);
    const c = t.slice(1);
    if (c === "frac") return new D.MathFraction({ numerator: group(), denominator: group() });
    if (c === "mathrm") return run(" " + words());
    if (c === "hat" || c === "bar") return run(tok[i++] + (c === "hat" ? "\u0302" : "\u0304"));
    if (c === "sum") return run("∑");
    if (!(c in SYM)) throw new Error(`unsupported LaTeX \\${c} in: ${src}`);
    return run(SYM[c]);
  }
  function list(end) {
    const out = [];
    while (i < tok.length && tok[i] !== end) {
      const a = atom();
      let sub, sup;
      while (tok[i] === "_" || tok[i] === "^") { const s = tok[i++] === "_"; const g = group(); if (s) sub = g; else sup = g; }
      if (sub && sup) out.push(new D.MathSubSuperScript({ children: [a], subScript: sub, superScript: sup }));
      else if (sub) out.push(new D.MathSubScript({ children: [a], subScript: sub }));
      else if (sup) out.push(new D.MathSuperScript({ children: [a], superScript: sup }));
      else out.push(a);
    }
    return out;
  }
  return new D.Math({ children: list(null) });
}

// ----------------------------------------------------------------------- DOCX
const FONT = "Times New Roman";
const inline = (s, base = {}) => pieces(s).flatMap((p) => {
  const o = { font: FONT, size: 20, ...base };
  if (p.type === "math") return [wordMath(p.text)];
  if (p.type === "bold") return inline(p.text, { ...o, bold: true });
  if (p.type === "code") return [new D.TextRun({ ...o, text: p.text, font: "Consolas", size: o.size - 3 })];
  return [new D.TextRun({ ...o, text: p.text, italics: p.type === "italic" || o.italics })];
});
const J = D.AlignmentType;
const para = (s, o = {}, base) => new D.Paragraph({ alignment: J.JUSTIFIED, spacing: { after: 110 }, children: inline(s, base), ...o });
const page = { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1080, left: 900, right: 900 } };
const WIDTH = 12240 - 1800;
const sections = [];
let cur = [];
const close = (children, count) => children.length && sections.push({
  properties: { type: D.SectionType.CONTINUOUS, page, ...(count === 2 ? { column: { count: 2, space: 360 } } : {}) }, children });

const line = (size) => ({ style: D.BorderStyle.SINGLE, size, color: "000000" });
const none = { style: D.BorderStyle.NONE, size: 0, color: "FFFFFF" };
function table(b) {
  const strip = (c) => c.replace(/[*`$\\]/g, "");
  const want = b.head.map((h, i) => {
    const cells = [h, ...b.rows.map((r) => r[i])].map(strip);
    const word = Math.max(...cells.flatMap((c) => c.split(/\s+/)).map((w) => w.length));
    return Math.max(word + 2, Math.min(40, Math.max(...cells.map((c) => c.length))));
  });
  const sum = want.reduce((a, c) => a + c, 0);
  const w = want.map((x) => Math.floor((x / sum) * WIDTH));
  const size = b.head.length > 9 ? 15 : 17;
  const row = (r, head, last) => new D.TableRow({ cantSplit: true, tableHeader: head, children: r.map((c, i) => new D.TableCell({
    width: { size: w[i], type: D.WidthType.DXA }, margins: { top: 30, bottom: 30, left: 50, right: 50 },
    borders: { left: none, right: none, top: head ? line(8) : none, bottom: head ? line(4) : last ? line(8) : none },
    children: [new D.Paragraph({ alignment: b.right[i] ? J.RIGHT : J.LEFT, keepNext: !last, children: inline(c, { size, bold: head }) })],
  })) });
  return new D.Table({ width: { size: WIDTH, type: D.WidthType.DXA }, columnWidths: w,
    rows: [row(b.head, true), ...b.rows.map((r, i) => row(r, false, i === b.rows.length - 1))] });
}

close([para(title, { alignment: J.CENTER, spacing: { after: 160 } }, { size: 38, bold: true }),
  ...authors.map((a, i) => para(a, { alignment: J.CENTER, spacing: { after: i === authors.length - 1 ? 200 : 0 } }, { size: 22 }))], 1);
eq = 0; tbl = 0;
for (const b of blocks) {
  if (b.k === "h2") cur.push(para(b.t, { alignment: J.CENTER, keepNext: true, spacing: { before: 200, after: 90 } }, { bold: true, smallCaps: true }));
  else if (b.k === "h3") cur.push(para(b.t, { alignment: J.LEFT, keepNext: true, spacing: { before: 140, after: 60 } }, { bold: true, italics: true }));
  else if (b.k === "p") cur.push(/^\[\d+\]/.test(b.t) ? para(b.t, { alignment: J.LEFT, indent: { left: 280, hanging: 280 }, spacing: { after: 50 } }, { size: 17 }) : para(b.t));
  else if (b.k === "eq") {
    for (const part of b.t.split("\\qquad")) { // one relation per line: columns are narrow
      cur.push(new D.Paragraph({ alignment: J.CENTER, spacing: { after: 60 }, children: [wordMath(part.trim().replace(/[,.]$/, "").replace(/\\$/, ""))] }));
    }
    cur.push(new D.Paragraph({ alignment: J.RIGHT, spacing: { after: 100 }, children: inline(`(${++eq})`) }));
  } else if (b.k === "ul" || b.k === "ol") b.items.forEach((t, i) => cur.push(
    para(`${b.k === "ul" ? "•" : i + 1 + "."}  ${t}`, { indent: { left: 280, hanging: 280 }, spacing: { after: 50 } })));
  else {
    close(cur, 2); cur = [];
    close([para(`TABLE ${ROMAN[tbl++]}`, { alignment: J.CENTER, keepNext: true, spacing: { before: 120, after: 50 } }, { size: 17 }),
      table(b), para("", { spacing: { after: 80 } })], 1);
  }
}
close(cur, 2);
D.Packer.toBuffer(new D.Document({ title, creator: authors[0], sections })).then((buf) => {
  fs.writeFileSync(path.join(__dirname, "research_paper_v2.docx"), buf);
  console.log(`built research_paper_v2.html and .docx (${blocks.length} blocks, ${tbl} tables, ${eq} equations)`);
});
