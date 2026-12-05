// Render the report specs written by bandit/final_reports.py into Word documents.
//
//   npm install docx            (once, in any folder on NODE_PATH)
//   node bandit/render_docx.js bandit/output/final/specs final
//
// Each spec is {file, title, subtitle, blocks: [...]}. Block types: callout, kpis, h1, h2, p,
// bullets, formula, table, image, note, pagebreak. Text may mark bold spans with **...**.

const fs = require("fs");
const path = require("path");
const {
  AlignmentType, BorderStyle, Document, Footer, Header, HeadingLevel, ImageRun, LevelFormat,
  Packer, PageBreak, PageNumber, Paragraph, ShadingType, Table, TableCell, TableRow, TextRun,
  VerticalAlign, WidthType,
} = require("docx");

const FONT = "Calibri";
const INK = "1F2328";
const MUTED = "5F6B76";
const LINE = "D0D5DD";
const HEAD_FILL = "F2F4F7";
const MARK_FILL = "E8F1FC";
const ACCENT = "257DE0";
const PAGE_WIDTH = 11906; // A4
const PAGE_HEIGHT = 16838;
const MARGIN = 1247; // 0.87 in
const CONTENT = PAGE_WIDTH - 2 * MARGIN;

function runs(text, base = {}) {
  const out = [];
  String(text).split(/(\*\*[^*]+\*\*)/).forEach((part) => {
    if (!part) return;
    const bold = part.startsWith("**") && part.endsWith("**");
    out.push(new TextRun({ text: bold ? part.slice(2, -2) : part, bold: bold || base.bold, font: FONT,
      size: base.size, color: base.color, italics: base.italics }));
  });
  return out;
}

const hairline = { style: BorderStyle.SINGLE, size: 4, color: LINE };
const cellBorders = { top: hairline, bottom: hairline, left: hairline, right: hairline };

function table(block) {
  const fractions = block.widths || block.header.map(() => 1);
  const total = fractions.reduce((a, b) => a + b, 0);
  const widths = fractions.map((f) => Math.floor((CONTENT * f) / total));
  widths[widths.length - 1] += CONTENT - widths.reduce((a, b) => a + b, 0);
  const align = block.align || block.header.map((_, i) => (i === 0 ? "left" : "right"));
  const marked = new Set(block.highlight || []);
  const size = block.size || 18;
  const last = block.rows.length - 1;
  const makeRow = (cells, header, index) => new TableRow({
    tableHeader: header,
    cantSplit: true,
    children: cells.map((value, i) => new TableCell({
      width: { size: widths[i], type: WidthType.DXA },
      borders: cellBorders,
      verticalAlign: VerticalAlign.CENTER,
      margins: { top: 50, bottom: 50, left: 90, right: 90 },
      shading: header ? { fill: HEAD_FILL, type: ShadingType.CLEAR, color: "auto" }
        : marked.has(index) ? { fill: MARK_FILL, type: ShadingType.CLEAR, color: "auto" } : undefined,
      children: [new Paragraph({
        alignment: header ? (i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER)
          : align[i] === "right" ? AlignmentType.RIGHT : align[i] === "center" ? AlignmentType.CENTER : AlignmentType.LEFT,
        spacing: { before: 0, after: 0 },
        keepNext: (index < last || Boolean(block.note)) && block.rows.length <= 14,
        children: runs(value, { size, bold: header || marked.has(index), color: INK }),
      })],
    })),
  });
  const out = [new Table({
    width: { size: CONTENT, type: WidthType.DXA },
    columnWidths: widths,
    rows: [makeRow(block.header, true, -1), ...block.rows.map((row, i) => makeRow(row, false, i))],
  })];
  if (block.note) {
    out.push(new Paragraph({ spacing: { before: 60, after: 160 }, children: runs(block.note, { size: 17, color: MUTED }) }));
  } else {
    out.push(new Paragraph({ spacing: { before: 0, after: 120 }, children: [] }));
  }
  return out;
}

function kpis(block) {
  const n = block.items.length;
  const width = Math.floor(CONTENT / n);
  const widths = block.items.map((_, i) => (i === n - 1 ? CONTENT - width * (n - 1) : width));
  const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const white = { style: BorderStyle.SINGLE, size: 24, color: "FFFFFF" };
  return [new Table({
    width: { size: CONTENT, type: WidthType.DXA },
    columnWidths: widths,
    rows: [new TableRow({
      cantSplit: true,
      children: block.items.map((item, i) => new TableCell({
        width: { size: widths[i], type: WidthType.DXA },
        borders: { top: none, bottom: none, left: i ? white : none, right: i < n - 1 ? white : none },
        shading: { fill: HEAD_FILL, type: ShadingType.CLEAR, color: "auto" },
        margins: { top: 110, bottom: 110, left: 140, right: 140 },
        children: [
          new Paragraph({ spacing: { before: 0, after: 20 }, children: runs(item.value, { size: 30, bold: true, color: INK }) }),
          new Paragraph({ spacing: { before: 0, after: 0 }, children: runs(item.label, { size: 16, color: MUTED }) }),
        ],
      })),
    })],
  }), new Paragraph({ spacing: { before: 0, after: 120 }, children: [] })];
}

function block(b) {
  switch (b.t) {
    case "h1":
      return [new Paragraph({ heading: HeadingLevel.HEADING_1, children: runs(b.text) })];
    case "h2":
      return [new Paragraph({ heading: HeadingLevel.HEADING_2, children: runs(b.text) })];
    case "p":
      return [new Paragraph({ spacing: { before: 0, after: 120, line: 276 }, children: runs(b.text, { size: b.size }) })];
    case "note":
      return [new Paragraph({ spacing: { before: 0, after: 120 }, children: runs(b.text, { size: 17, color: MUTED }) })];
    case "bullets":
      return b.items.map((item) => new Paragraph({
        numbering: { reference: "bullets", level: 0 }, spacing: { before: 0, after: 80, line: 270 }, children: runs(item),
      }));
    case "formula":
      return [new Paragraph({
        alignment: AlignmentType.CENTER, spacing: { before: 60, after: 140 },
        children: [new TextRun({ text: b.text, font: "Cambria Math", size: 21, color: INK })],
      })];
    case "callout":
      return [new Paragraph({
        spacing: { before: 60, after: 200, line: 280 },
        indent: { left: 120, right: 120 },
        border: { left: { style: BorderStyle.SINGLE, size: 24, color: ACCENT, space: 8 } },
        shading: { fill: MARK_FILL, type: ShadingType.CLEAR, color: "auto" },
        children: [...runs(`${b.title}  `, { bold: true, color: ACCENT }), ...runs(b.text, { color: INK })],
      })];
    case "kpis":
      return kpis(b);
    case "table":
      return table(b);
    case "image": {
      const data = fs.readFileSync(b.path);
      const out = [new Paragraph({
        alignment: AlignmentType.CENTER, spacing: { before: 60, after: 60 }, keepNext: true,
        children: [new ImageRun({ type: "png", data, transformation: { width: Math.round(b.w_in * 96), height: Math.round(b.h_in * 96) },
          altText: { title: b.caption, description: b.caption, name: path.basename(b.path) } })],
      })];
      if (b.caption) out.push(new Paragraph({ spacing: { before: 0, after: 180 }, children: runs(b.caption, { size: 17, color: MUTED }) }));
      return out;
    }
    case "pagebreak":
      return [new Paragraph({ children: [new PageBreak()] })];
    default:
      throw new Error(`Unknown block type ${b.t}`);
  }
}

function render(spec) {
  const children = [
    new Paragraph({ heading: HeadingLevel.TITLE, children: runs(spec.title) }),
    new Paragraph({ spacing: { before: 0, after: 200 }, border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: LINE, space: 6 } },
      children: runs(spec.subtitle, { size: 18, color: MUTED }) }),
    ...spec.blocks.flatMap(block),
  ];
  return new Document({
    creator: "LLM routing experiments",
    title: spec.title,
    description: spec.subtitle,
    styles: {
      default: { document: { run: { font: FONT, size: 21, color: INK } } },
      paragraphStyles: [
        { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", quickFormat: true,
          run: { font: FONT, size: 40, bold: true, color: INK }, paragraph: { spacing: { before: 0, after: 60 }, keepNext: true } },
        { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
          run: { font: FONT, size: 27, bold: true, color: INK }, paragraph: { spacing: { before: 260, after: 100 }, keepNext: true, outlineLevel: 0 } },
        { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
          run: { font: FONT, size: 23, bold: true, color: INK }, paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 1 } },
      ],
    },
    numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
      alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 240 } } } }] }] },
    sections: [{
      properties: { page: { size: { width: PAGE_WIDTH, height: PAGE_HEIGHT }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
      headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
        children: runs(spec.header || spec.title, { size: 16, color: MUTED }) })] }) },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [
        new TextRun({ children: ["Page ", PageNumber.CURRENT, " of ", PageNumber.TOTAL_PAGES], font: FONT, size: 16, color: MUTED }),
      ] })] }) },
      children,
    }],
  });
}

async function main() {
  const [specDir, outDir] = process.argv.slice(2);
  fs.mkdirSync(outDir, { recursive: true });
  for (const name of fs.readdirSync(specDir).filter((f) => f.endsWith(".json")).sort()) {
    const spec = JSON.parse(fs.readFileSync(path.join(specDir, name), "utf8"));
    const target = path.join(outDir, spec.file);
    fs.writeFileSync(target, await Packer.toBuffer(render(spec)));
    console.log(target);
  }
}

main().catch((error) => { console.error(error); process.exit(1); });
