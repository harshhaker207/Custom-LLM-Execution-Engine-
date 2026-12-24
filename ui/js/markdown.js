// Safe Markdown renderer: tables, h1-h6, strikethrough, task lists, unclosed streaming fences, safe links, Save/Copy code actions.

import { escapeHtml } from "./core.js";

function isBlockedSvgUrl(rawUrl) {
  const low = String(rawUrl || "").toLowerCase().trim();
  if (low.startsWith("data:image/svg")) return true;
  const basePath = low.split(/[?#]/)[0];
  return basePath.endsWith(".svg") || basePath.endsWith(".svgz");
}

function isTableSeparatorLine(line) {
  const trimmed = String(line || "").trim();
  if (!trimmed.includes("-")) return false;
  if (trimmed.includes("|")) {
    return /^\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?$/.test(trimmed) ||
      /^\|\s*:?-{3,}:?\s*\|$/.test(trimmed);
  }
  return false;
}

function splitTableRow(line) {
  let trimmed = String(line || "").trim();
  if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
  if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
  return trimmed.split("|").map((cell) => cell.trim());
}

function parseTableAlignments(sepLine) {
  return splitTableRow(sepLine).map((cell) => {
    const left = cell.startsWith(":");
    const right = cell.endsWith(":");
    if (left && right) return "center";
    if (right) return "right";
    if (left) return "left";
    return "";
  });
}

function renderCodeBlock(rawLang, rawCode, stripTrailingNewline = true) {
  const lang = escapeHtml(rawLang || "text");
  const cleanCode = stripTrailingNewline ? String(rawCode || "").replace(/\n$/, "") : String(rawCode || "");
  const code = escapeHtml(cleanCode);
  return `
      <div class="code-block" data-lang="${lang}">
        <div class="code-header">
          <span>${lang}</span>
          <div class="code-header-actions">
            <button class="code-act-btn save-code-btn" type="button" data-code-lang="${lang}" title="Save code snippet">Save</button>
            <button class="copy-btn" type="button">Copy</button>
          </div>
        </div>
        <pre><code>${code}</code></pre>
      </div>
    `;
}

export function formatInline(escaped) {
  // Inline code first using placeholders so bold/italic/strike/links won't touch inside backticks
  const codes = [];
  let s = escaped.replace(/`([^`\n]+)`/g, (_, code) => {
    const idx = codes.length;
    codes.push(`<code class="inline-code">${code}</code>`);
    return `\x00IC${idx}\x00`;
  });

  // Safe markdown images: block SVG refs; allow local /api/attachments/ images lazily
  const imgs = [];
  s = s.replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, (_, alt, url) => {
    const decoded = url.replace(/&amp;/g, "&");
    const idx = imgs.length;
    if (isBlockedSvgUrl(decoded)) {
      const label = alt ? `: ${alt}` : "";
      imgs.push(`<span class="md-blocked-img">[SVG image blocked${label}]</span>`);
      return `\x00IM${idx}\x00`;
    }
    if (decoded.startsWith("/api/attachments/")) {
      imgs.push(`<img class="md-inline-img" src="${url}" alt="${alt}" loading="lazy" data-lightbox-src="${url}" />`);
      return `\x00IM${idx}\x00`;
    }
    if (/^https?:\/\//i.test(decoded)) {
      imgs.push(`<a href="${url}" target="_blank" rel="noopener noreferrer">${alt || url}</a>`);
      return `\x00IM${idx}\x00`;
    }
    imgs.push(alt || "");
    return `\x00IM${idx}\x00`;
  });

  s = s.replace(/~~([^~\n]+)~~/g, "<del>$1</del>");
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/__([^_]+)__/g, "<strong>$1</strong>");
  s = s.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");

  // Safe markdown links: allow only http:, https:, mailto:
  s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, url) => {
    const decoded = url.replace(/&amp;/g, "&");
    if (/^(https?:\/\/|mailto:)/i.test(decoded)) {
      return `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`;
    }
    return label;
  });

  s = s.replace(/\x00IM(\d+)\x00/g, (_, i) => imgs[Number(i)]);
  s = s.replace(/\x00IC(\d+)\x00/g, (_, i) => codes[Number(i)]);
  return s;
}

export function renderMarkdownBlocks(text) {
  const escaped = escapeHtml(text).replace(/\r\n/g, "\n");
  const lines = escaped.split("\n");
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    if (/^\s*$/.test(line)) {
      i++;
      continue;
    }
    if (/^\s*---+\s*$/.test(line)) {
      out.push("<hr />");
      i++;
      continue;
    }
    const hMatch = line.match(/^(#{1,6})\s+(.*)$/);
    if (hMatch) {
      const lvl = hMatch[1].length;
      out.push(`<h${lvl}>${formatInline(hMatch[2])}</h${lvl}>`);
      i++;
      continue;
    }
    // Markdown table
    if (line.includes("|") && i + 1 < lines.length && isTableSeparatorLine(lines[i + 1])) {
      const headers = splitTableRow(line);
      const aligns = parseTableAlignments(lines[i + 1]);
      i += 2;
      const thead = headers.map((h, idx) => {
        const alignAttr = aligns[idx] ? ` style="text-align:${aligns[idx]}"` : "";
        return `<th${alignAttr}>${formatInline(h)}</th>`;
      }).join("");
      const bodyRows = [];
      while (
        i < lines.length &&
        lines[i].includes("|") &&
        !/^\s*$/.test(lines[i]) &&
        !/^(#{1,6})\s+/.test(lines[i]) &&
        !/^\s*---+\s*$/.test(lines[i])
      ) {
        const cells = splitTableRow(lines[i]);
        const tds = headers.map((_, idx) => {
          const alignAttr = aligns[idx] ? ` style="text-align:${aligns[idx]}"` : "";
          return `<td${alignAttr}>${formatInline(cells[idx] ?? "")}</td>`;
        }).join("");
        bodyRows.push(`<tr>${tds}</tr>`);
        i++;
      }
      const tbodyHtml = bodyRows.length > 0 ? `<tbody>${bodyRows.join("")}</tbody>` : "";
      out.push(`<div class="md-table-wrap"><table class="md-table"><thead><tr>${thead}</tr></thead>${tbodyHtml}</table></div>`);
      continue;
    }
    if (/^&gt;\s?/.test(line)) {
      const bq = [];
      while (i < lines.length && /^&gt;\s?/.test(lines[i])) {
        bq.push(formatInline(lines[i].replace(/^&gt;\s?/, "")));
        i++;
      }
      out.push(`<blockquote>${bq.join("<br />")}</blockquote>`);
      continue;
    }
    if (/^\s*[-*]\s+/.test(line)) {
      const items = [];
      let hasTask = false;
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        const body = lines[i].replace(/^\s*[-*]\s+/, "");
        const taskMatch = body.match(/^\[([ xX])\]\s*(.*)$/);
        if (taskMatch) {
          hasTask = true;
          const checked = taskMatch[1].toLowerCase() === "x";
          items.push(
            `<li class="md-task-item"><input type="checkbox" class="md-task-checkbox"${checked ? " checked" : ""} disabled /><span>${formatInline(taskMatch[2])}</span></li>`
          );
        } else {
          items.push(`<li>${formatInline(body)}</li>`);
        }
        i++;
      }
      const cls = hasTask ? ` class="md-task-list"` : "";
      out.push(`<ul${cls}>${items.join("")}</ul>`);
      continue;
    }
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(`<li>${formatInline(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ol>${items.join("")}</ol>`);
      continue;
    }
    const para = [];
    while (
      i < lines.length &&
      !/^\s*$/.test(lines[i]) &&
      !/^(#{1,6})\s+/.test(lines[i]) &&
      !/^\s*---+\s*$/.test(lines[i]) &&
      !/^&gt;\s?/.test(lines[i]) &&
      !/^\s*[-*]\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i]) &&
      !(lines[i].includes("|") && i + 1 < lines.length && isTableSeparatorLine(lines[i + 1]))
    ) {
      para.push(formatInline(lines[i]));
      i++;
    }
    out.push(`<p>${para.join("<br />")}</p>`);
  }
  return out.join("");
}

export function renderMarkdown(rawText) {
  if (!rawText) return "";
  const fenceRe = /```([a-zA-Z0-9_+\-.]*)\n?([\s\S]*?)```/g;
  let html = "";
  let lastIdx = 0;
  let match;

  while ((match = fenceRe.exec(rawText)) !== null) {
    if (match.index > lastIdx) {
      html += renderMarkdownBlocks(rawText.slice(lastIdx, match.index));
    }
    html += renderCodeBlock(match[1], match[2], true);
    lastIdx = fenceRe.lastIndex;
  }

  if (lastIdx < rawText.length) {
    const rest = rawText.slice(lastIdx);
    // Handle unclosed streaming fence gracefully
    const openFence = rest.match(/```([a-zA-Z0-9_+\-.]*)\n?([\s\S]*)$/);
    if (openFence) {
      const before = rest.slice(0, openFence.index);
      if (before) html += renderMarkdownBlocks(before);
      html += renderCodeBlock(openFence[1], openFence[2], false);
    } else {
      html += renderMarkdownBlocks(rest);
    }
  }
  return html;
}
