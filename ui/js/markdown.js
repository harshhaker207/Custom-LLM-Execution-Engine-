// Safe Markdown renderer: unclosed streaming fences, safe links only, blocks inline SVG image refs.

import { escapeHtml } from "./core.js";

function isBlockedSvgUrl(rawUrl) {
  const low = String(rawUrl || "").toLowerCase().trim();
  if (low.startsWith("data:image/svg")) return true;
  const basePath = low.split(/[?#]/)[0];
  return basePath.endsWith(".svg") || basePath.endsWith(".svgz");
}

export function formatInline(escaped) {
  // Inline code first using placeholders so bold/italic/links won't touch inside backticks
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
    const hMatch = line.match(/^(#{1,3})\s+(.*)$/);
    if (hMatch) {
      const lvl = hMatch[1].length;
      out.push(`<h${lvl}>${formatInline(hMatch[2])}</h${lvl}>`);
      i++;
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
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push(`<li>${formatInline(lines[i].replace(/^\s*[-*]\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ul>${items.join("")}</ul>`);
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
      !/^(#{1,3})\s+/.test(lines[i]) &&
      !/^\s*---+\s*$/.test(lines[i]) &&
      !/^&gt;\s?/.test(lines[i]) &&
      !/^\s*[-*]\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i])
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
    const lang = escapeHtml(match[1] || "text");
    const code = escapeHtml(match[2].replace(/\n$/, ""));
    html += `
      <div class="code-block">
        <div class="code-header">
          <span>${lang}</span>
          <button class="copy-btn" type="button">Copy</button>
        </div>
        <pre><code>${code}</code></pre>
      </div>
    `;
    lastIdx = fenceRe.lastIndex;
  }

  if (lastIdx < rawText.length) {
    const rest = rawText.slice(lastIdx);
    // Handle unclosed streaming fence gracefully
    const openFence = rest.match(/```([a-zA-Z0-9_+\-.]*)\n?([\s\S]*)$/);
    if (openFence) {
      const before = rest.slice(0, openFence.index);
      if (before) html += renderMarkdownBlocks(before);
      const lang = escapeHtml(openFence[1] || "text");
      const code = escapeHtml(openFence[2]);
      html += `
        <div class="code-block">
          <div class="code-header">
            <span>${lang}</span>
            <button class="copy-btn" type="button">Copy</button>
          </div>
          <pre><code>${code}</code></pre>
        </div>
      `;
    } else {
      html += renderMarkdownBlocks(rest);
    }
  }
  return html;
}
