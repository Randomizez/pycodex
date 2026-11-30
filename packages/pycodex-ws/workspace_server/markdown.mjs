import {
  DOMPurify as bundledDOMPurify,
  isWorkspaceLink,
  markdownit as bundledMarkdownit,
} from "./content_views.mjs";
import {element, isNearBottom, scrollToBottom} from "./workspace_dom.mjs";

const mathDelimiters = [
  {left: "$$", right: "$$", display: true},
  {left: "\\[", right: "\\]", display: true},
  {left: "\\(", right: "\\)", display: false},
  {left: "$", right: "$", display: false},
];
const mathTokenPrefix = "\uE000math";
const mathTokenSuffix = "\uE001";
const KATEX_CDN_BASE = "https://cdn.jsdelivr.net/npm/katex@0.16.22/dist";
let katexPromise = null;
let katexRetry = 0;

function loadKatex() {
  if (typeof window === "undefined") return Promise.resolve(null);
  if (window.katex?.render) return Promise.resolve(window.katex);
  if (!katexPromise) {
    const cssHref = `${KATEX_CDN_BASE}/katex.min.css`;
    if (!document.querySelector(`link[href="${cssHref}"]`)) {
      document.head.appendChild(Object.assign(document.createElement("link"), {
        rel: "stylesheet", href: cssHref,
      }));
    }
    const url = `${KATEX_CDN_BASE}/katex.mjs${katexRetry ? `?retry=${katexRetry}` : ""}`;
    katexPromise = import(url)
      .then(mod => {
        window.katex = mod.default || mod;
        return window.katex;
      })
      .catch(error => {
        katexPromise = null;
        katexRetry += 1;
        throw error;
      });
  }
  return katexPromise;
}

function renderMathNode(katex, node, {delimiter, body}) {
  if (katex?.render) {
    if (delimiter.left === "$") {
      try {
        katex.render(body, node, {displayMode: false, throwOnError: true, trust: false});
      } catch {
        node.textContent = delimiter.left + body + delimiter.right;
      }
      return;
    }
    katex.render(body, node, {displayMode: delimiter.display, throwOnError: false, trust: false});
  } else if (window.renderMathInElement) {
    node.textContent = delimiter.left + body + delimiter.right;
    window.renderMathInElement(node, {delimiters: [{...delimiter}], throwOnError: false, trust: false});
  }
}

const renderMermaidSvg = (() => {
  let rendererPromise = null;
  let diagramId = 0;
  return async (source) => {
    if (!rendererPromise) {
      rendererPromise = import(
        "https://cdn.jsdelivr.net/npm/mermaid@11.12.0/dist/mermaid.esm.min.mjs"
      ).then(({default: renderer}) => {
        renderer.initialize({
          startOnLoad: false,
          securityLevel: "strict",
          suppressErrorRendering: true,
          htmlLabels: false,
          flowchart: {htmlLabels: false},
          theme: "neutral",
          fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
        });
        return renderer;
      }).catch(error => {
        rendererPromise = null;
        throw error;
      });
    }
    const renderer = await rendererPromise;
    const measure = document.createElement("div");
    measure.style.cssText =
      "position:fixed;left:0;top:0;visibility:hidden;pointer-events:none";
    document.body.appendChild(measure);
    try {
      diagramId += 1;
      return await renderer.render("workspace-diagram-" + diagramId, source, measure);
    } finally {
      measure.remove();
    }
  };
})();

function isEscapedAt(source, index) {
  let slashCount = 0;
  for (let cursor = index - 1; cursor >= 0 && source[cursor] === "\\"; cursor -= 1) {
    slashCount += 1;
  }
  return slashCount % 2 === 1;
}

function countBackticks(source, index) {
  let count = 0;
  while (source[index + count] === "`") count += 1;
  return count;
}

const textCommandPattern = /\\(?:text|mathrm|mathbf|mathit|mathsf|mathtt|operatorname|mbox|hbox|textbf|textit)\s*\{[^{}]*\}/g;
const cjkPunctuationPattern = /[，。；：！？（）【】《》、]/;
const cjkCharPattern = /[\u4e00-\u9fff]/;

function isLikelyInlineMath(body) {
  const stripped = body.replace(textCommandPattern, "");
  if (cjkPunctuationPattern.test(stripped)) return false;
  if (cjkCharPattern.test(stripped) && !/[\\=<>^_]/.test(stripped)) return false;
  return true;
}

function matchFenceStart(source, index) {
  if (index > 0 && source[index - 1] !== "\n") return null;
  let cursor = index;
  while (cursor < source.length && (source[cursor] === " " || source[cursor] === "\t")) {
    cursor += 1;
  }
  const marker = source[cursor];
  if (marker !== "`" && marker !== "~") return null;
  let count = 0;
  while (source[cursor + count] === marker) count += 1;
  if (count < 3) return null;
  let lineEnd = source.indexOf("\n", cursor + count);
  if (lineEnd < 0) lineEnd = source.length;
  // CommonMark: backtick fence info strings cannot contain backticks.
  if (marker === "`" && source.slice(cursor + count, lineEnd).includes("`")) return null;
  return {marker, count, lineEnd};
}

function findFenceClose(source, fence) {
  let lineStart = fence.lineEnd < source.length ? fence.lineEnd + 1 : source.length;
  while (lineStart < source.length) {
    let lineEnd = source.indexOf("\n", lineStart);
    if (lineEnd < 0) lineEnd = source.length;
    let cursor = lineStart;
    while (cursor < lineEnd && (source[cursor] === " " || source[cursor] === "\t")) {
      cursor += 1;
    }
    let count = 0;
    while (cursor + count < lineEnd && source[cursor + count] === fence.marker) {
      count += 1;
    }
    if (count >= fence.count) {
      let tail = cursor + count;
      while (tail < lineEnd && (source[tail] === " " || source[tail] === "\t" || source[tail] === "\r")) {
        tail += 1;
      }
      if (tail === lineEnd) {
        return lineEnd < source.length ? lineEnd + 1 : lineEnd;
      }
    }
    lineStart = lineEnd < source.length ? lineEnd + 1 : source.length;
  }
  return source.length;
}

function findCodeSpanEnd(source, start, tickCount) {
  let cursor = start + tickCount;
  while (cursor < source.length) {
    const next = source.indexOf("`", cursor);
    if (next < 0) return -1;
    const run = countBackticks(source, next);
    if (run === tickCount) return next + run;
    cursor = next + run;
  }
  return -1;
}

function findInlineDollarEnd(source, start) {
  if (start > 0 && source[start - 1] === "$") return -1;
  const first = source[start + 1];
  if (!first || first === "$" || /\s/.test(first)) return -1;
  let pos = start + 1;
  while (pos < source.length) {
    const ch = source[pos];
    if (ch === "\n" || ch === "\r" || ch === "`") return -1;
    if (ch === "\\") {
      if (pos + 1 < source.length && source[pos + 1] !== "\n" && source[pos + 1] !== "\r") {
        pos += 2;
        continue;
      }
      return -1;
    }
    if (ch === "$") {
      if (source[pos + 1] === "$") return -1;
      if (pos === start + 1 || /\s/.test(source[pos - 1])) return -1;
      if (/[0-9]/.test(source[pos + 1] || "")) return -1;
      const body = source.slice(start + 1, pos);
      return isLikelyInlineMath(body) ? pos : -1;
    }
    pos += 1;
  }
  return -1;
}

function findMathEnd(source, start, delimiter) {
  if (delimiter.left === "$") return findInlineDollarEnd(source, start);
  if (delimiter.left === "$$" && start > 0 && source[start - 1] === "$") return -1;
  let searchFrom = start + delimiter.left.length;
  while (searchFrom < source.length) {
    const end = source.indexOf(delimiter.right, searchFrom);
    if (end < 0) return -1;
    if (!isEscapedAt(source, end)) {
      const between = source.slice(start + delimiter.left.length, end);
      if (/(?:^|\n)[ \t]*(?:`{3,}|~{3,})/.test(between)) return -1;
      if (!delimiter.display && /\r?\n[ \t]*\r?\n/.test(between)) return -1;
      return end;
    }
    searchFrom = end + delimiter.right.length;
  }
  return -1;
}

export function protectMath(source) {
  const expressions = [];
  let protectedSource = "";
  let index = 0;
  while (index < source.length) {
    const fence = matchFenceStart(source, index);
    if (fence) {
      const end = findFenceClose(source, fence);
      protectedSource += source.slice(index, end);
      index = end;
      continue;
    }

    if (source[index] === "`") {
      const tickCount = countBackticks(source, index);
      const end = findCodeSpanEnd(source, index, tickCount);
      if (end >= 0) {
        protectedSource += source.slice(index, end);
        index = end;
        continue;
      }
      protectedSource += source.slice(index, index + tickCount);
      index += tickCount;
      continue;
    }

    let matched = null;
    if (!isEscapedAt(source, index)) {
      for (const delimiter of mathDelimiters) {
        if (
          !source.startsWith(delimiter.left, index) ||
          (delimiter.left === "$" && source[index + 1] === "$")
        ) {
          continue;
        }
        const end = findMathEnd(source, index, delimiter);
        if (end > index + delimiter.left.length) {
          matched = {
            delimiter,
            start: index,
            end,
          };
          break;
        }
      }
    }

    if (matched) {
      const expressionIndex = expressions.length;
      expressions.push({
        body: source.slice(
          matched.start + matched.delimiter.left.length,
          matched.end,
        ),
        delimiter: matched.delimiter,
      });
      protectedSource += mathTokenPrefix + expressionIndex + mathTokenSuffix;
      index = matched.end + matched.delimiter.right.length;
      continue;
    }

    protectedSource += source[index];
    index += 1;
  }
  return {
    source: protectedSource,
    expressions,
  };
}

function renderProtectedMath(root, expressions, log) {
  if (!expressions.length) return;
  const expressionByToken = new Map(expressions.map((expression, index) => [
    mathTokenPrefix + index + mathTokenSuffix, expression,
  ]));
  const pending = [];
  const textWalker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const textNodes = [];
  let textNode = textWalker.nextNode();
  while (textNode) {
    textNodes.push(textNode);
    textNode = textWalker.nextNode();
  }
  for (const textNode of textNodes) {
    const value = textNode.nodeValue || "";
    let cursor = 0;
    let tokenIndex = value.indexOf(mathTokenPrefix, cursor);
    if (tokenIndex < 0) continue;
    const fragment = document.createDocumentFragment();
    while (tokenIndex >= 0) {
      const tokenEnd = value.indexOf(mathTokenSuffix, tokenIndex);
      if (tokenEnd < 0) break;
      const token = value.slice(tokenIndex, tokenEnd + mathTokenSuffix.length);
      const expression = expressionByToken.get(token);
      if (!expression) break;
      if (tokenIndex > cursor) {
        fragment.appendChild(
          document.createTextNode(value.slice(cursor, tokenIndex)),
        );
      }
      const mathNode = document.createElement("span");
      mathNode.dataset.mathSource = expression.delimiter.left + expression.body + expression.delimiter.right;
      if (window.katex?.render || window.renderMathInElement) {
        renderMathNode(window.katex, mathNode, expression);
      } else {
        mathNode.textContent = expression.body;
        pending.push({node: mathNode, expression});
      }
      fragment.appendChild(mathNode);
      cursor = tokenEnd + mathTokenSuffix.length;
      tokenIndex = value.indexOf(mathTokenPrefix, cursor);
    }
    if (cursor > 0) {
      if (cursor < value.length) {
        fragment.appendChild(document.createTextNode(value.slice(cursor)));
      }
      if (textNode.parentNode) {
        textNode.parentNode.replaceChild(fragment, textNode);
      }
    }
  }
  restoreUnrenderedMathTokens(root, expressionByToken);
  if (pending.length) {
    loadKatex().then(katex => {
      if (!katex?.render) return;
      const stickToBottom = log && root.isConnected && isNearBottom(log);
      let rendered = false;
      for (const {node, expression} of pending) {
        if (!node.isConnected) continue;
        renderMathNode(katex, node, expression);
        rendered = true;
      }
      if (rendered && stickToBottom) scrollToBottom(log);
    }).catch(() => {});
  }
}

function restoreUnrenderedMathTokens(root, expressionByToken) {
  const textWalker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  let textNode = textWalker.nextNode();
  while (textNode) {
    let value = textNode.nodeValue || "";
    expressionByToken.forEach((expression, token) => {
      const {delimiter, body} = expression;
      value = value.split(token).join(delimiter.left + body + delimiter.right);
    });
    textNode.nodeValue = value;
    textNode = textWalker.nextNode();
  }
}

function showMermaidDiagram(svg) {
  const copy = svg.cloneNode(true);
  copy.style.removeProperty("width");
  copy.style.removeProperty("max-width");
  copy.setAttribute("width", svg.viewBox.baseVal.width);
  copy.setAttribute("height", svg.viewBox.baseVal.height);
  const imageUrl = URL.createObjectURL(new Blob(
    [new XMLSerializer().serializeToString(copy)],
    {type: "image/svg+xml"},
  ));
  const dialog = element("dialog", "mermaid-viewer");
  dialog.setAttribute("aria-label", "Expanded diagram");
  const header = element("div", "mermaid-viewer-header");
  const zoom = element("button", "", "Actual size");
  const close = element("button", "", "Close");
  const content = element("div", "mermaid-viewer-content");
  const image = document.createElement("img");
  image.src = imageUrl;
  image.alt = "Diagram";
  content.appendChild(image);
  header.append(element("strong", "", "Diagram"), zoom, close);
  dialog.append(header, content);
  zoom.addEventListener("click", () => {
    const actualSize = content.classList.toggle("actual-size");
    zoom.textContent = actualSize ? "Fit width" : "Actual size";
  });
  close.addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", event => {
    if (event.target === dialog) dialog.close();
  });
  dialog.addEventListener("close", () => {
    URL.revokeObjectURL(imageUrl);
    dialog.remove();
  }, {once: true});
  document.body.appendChild(dialog);
  dialog.showModal();
}

export function createMarkdownRenderer(log) {
  const markdownFactory = (typeof window !== "undefined" && window.markdownit) || bundledMarkdownit || null;
  const getPurifier = () => (typeof window !== "undefined" && window.DOMPurify) || bundledDOMPurify || null;
  const markdownRenderer = markdownFactory
    ? markdownFactory({html: false, linkify: true, breaks: false})
    : null;
  if (markdownRenderer) {
    // Bare filenames such as TODO.md must not become http://TODO.md.
    markdownRenderer.linkify.set({fuzzyLink: false});
    function workspaceFilePath(href) {
      if (!/^file:\/\/\/(?!\/|%2f|%5c)/i.test(href)) return null;
      const path = href.slice("file://".length)
        .replace(/^\/([a-z]:\/)/i, "$1")
        .replace(/#(L[1-9]\d*)-L[1-9]\d*$/i, "#$1");
      return isWorkspaceLink(path) ? path : null;
    }
    const validateLink = markdownRenderer.validateLink;
    markdownRenderer.validateLink = href => validateLink(href) || workspaceFilePath(href) !== null;
    const renderImage = markdownRenderer.renderer.rules.image;
    markdownRenderer.renderer.rules.image = (tokens, index, options, env, renderer) => {
      const token = tokens[index];
      const src = token.attrGet("src");
      if (src) token.attrSet("data-markdown-src", src);
      if (/^(?:\/(?![/\\])|[a-z]:(?:[\\/]|%5c))/i.test(src) && /\.(?:png|jpe?g|gif|webp)$/i.test(src)) {
        // markdown-it already percent-encoded the path. Escape query delimiters without encoding it twice.
        token.attrSet("src", "api/images?path=" + src.replace(/[&+#]/g, encodeURIComponent));
      } else if (env.imageBase && src && !/^(?:[a-z][a-z\d+.-]*:|[/\\?#])/i.test(src)) {
        token.attrSet("src", env.imageBase + src);
      }
      return renderImage(tokens, index, options, env, renderer);
    };
    markdownRenderer.renderer.rules.link_open = (tokens, index, options, env, renderer) => {
      const token = tokens[index];
      const href = token.attrGet("href");
      if (href) token.attrSet("data-markdown-href", href);
      const destination = workspaceFilePath(href) || href;
      if (isWorkspaceLink(destination)) {
        token.attrSet("data-workspace-link", destination);
        // Preserve file/URI destinations without widening DOMPurify's protocol allowlist.
        token.attrSet("href", "#");
      }
      return renderer.renderToken(tokens, index, options);
    };
  }

  function renderMarkdownInto(root, source, imageBase = null) {
    const purifier = getPurifier();
    if (!markdownRenderer || !purifier) {
      root.dataset.plainText = "true";
      root.textContent = source || "";
      return;
    }
    delete root.dataset.plainText;
    const protectedMath = protectMath(String(source || ""));
    const dirtyHtml = markdownRenderer.render(protectedMath.source, {imageBase});
    root.innerHTML = purifier.sanitize(dirtyHtml, {
      USE_PROFILES: {html: true},
      ADD_ATTR: ["target", "rel"],
    });
    renderProtectedMath(root, protectedMath.expressions, log);
    const doc = root.ownerDocument || document;
    root.querySelectorAll("table").forEach((table) => {
      if (table.parentElement?.classList.contains("table-wrap")) return;
      const wrap = doc.createElement("div");
      wrap.className = "table-wrap";
      table.replaceWith(wrap);
      wrap.appendChild(table);
    });
    root.querySelectorAll("a").forEach((anchor) => {
      const link = anchor.getAttribute("data-workspace-link");
      if (isWorkspaceLink(link)) {
        anchor.setAttribute("href", link);
      } else if (!(anchor.getAttribute("href") || "").startsWith("#")) {
        anchor.target = "_blank";
        anchor.rel = "noopener noreferrer";
      }
    });
    renderMermaidInto(root);
  }

  async function renderMermaidInto(root) {
    for (const code of root.querySelectorAll("pre > code.language-mermaid")) {
      if (!root.contains(code)) return;
      const source = code.textContent;
      const pre = code.parentElement;
      const figure = element("figure", "mermaid-figure");
      const diagram = element("div", "mermaid-diagram", "Rendering diagram…");
      const details = element("details", "mermaid-source");
      details.open = true;
      details.appendChild(element("summary", "", "Diagram source"));
      pre.replaceWith(figure);
      details.appendChild(pre);
      const controls = element("div", "mermaid-controls");
      controls.appendChild(details);
      figure.append(diagram, controls);
      try {
        const result = await renderMermaidSvg(source);
        // Cached conversations may finish rendering while detached.
        if (!root.contains(figure)) return;
        const stickToBottom = root.isConnected && isNearBottom(log);
        const purifier = getPurifier();
        if (!purifier) throw new Error("DOMPurify is unavailable");
        diagram.innerHTML = purifier.sanitize(result.svg, {
          USE_PROFILES: {svg: true, svgFilters: true},
        });
        const svg = diagram.querySelector("svg");
        svg.style.width = svg.viewBox.baseVal.width + "px";
        svg.style.maxWidth = "100%";
        const expand = element("button", "", "Expand");
        expand.addEventListener("click", () => showMermaidDiagram(svg));
        controls.appendChild(expand);
        details.open = false;
        if (stickToBottom) scrollToBottom(log);
      } catch (error) {
        if (!root.contains(figure)) return;
        diagram.textContent = "Diagram could not be rendered. Source is shown below.";
        details.open = true;
        console.warn("Mermaid diagram rendering failed", error);
      }
    }
  }
  return {renderMarkdownInto, renderMermaidInto};
}

export function createViewLinkHandlers({getActiveSessionId, openView, showToast}) {
  function followViewLink(event, href) {
    if (event.defaultPrevented || event.button !== 0) return;
    event.preventDefault();
    const source = event.target.closest(".snapshot-markdown[data-src-path]");
    const srcPath = source ? source.getAttribute("data-src-path") : undefined;
    const sessionId = event.target.closest(".transcript")?.dataset.sessionId || getActiveSessionId();
    openView(href, srcPath, sessionId).catch(error => showToast("Unable to open view: " + error.message));
  }

  function followMarkdownLink(event) {
    const anchor = event.target.closest("a[data-workspace-link]");
    if (anchor) followViewLink(event, anchor.getAttribute("data-workspace-link"));
  }

  function followCanvasLink(event) {
    const anchor = event.target.closest("a[href]");
    if (anchor && isWorkspaceLink(anchor.getAttribute("href"))) {
      followViewLink(event, anchor.getAttribute("href"));
    }
  }
  return {followMarkdownLink, followCanvasLink};
}

function closestElement(node, selector) {
  if (!node) return null;
  const target = node.nodeType === 1 ? node : node.parentElement;
  return target && typeof target.closest === "function" ? target.closest(selector) : null;
}

function extractMathSource(node) {
  const stored = node.getAttribute && node.getAttribute("data-math-source");
  if (stored) return stored;
  const annotation = node.querySelector && node.querySelector('annotation[encoding="application/x-tex"]');
  const tex = annotation && annotation.textContent ? annotation.textContent.trim() : "";
  if (!tex) return "";
  const isDisplay = Boolean(
    (node.classList && node.classList.contains("katex-display")) ||
    (node.querySelector && node.querySelector(".katex-display")) ||
    closestElement(node, ".katex-display")
  );
  return isDisplay ? "$$" + tex + "$$" : "$" + tex + "$";
}

function serializeMarkdownChildren(parent, indent) {
  let out = "";
  for (const child of Array.from(parent.childNodes)) {
    out += serializeMarkdownNode(child, indent);
  }
  return out;
}

function serializeMarkdownTable(table, indent) {
  const rows = [];
  for (const tr of Array.from(table.querySelectorAll("tr"))) {
    const cells = Array.from(tr.children).filter(cell => cell.tagName === "TH" || cell.tagName === "TD");
    if (!cells.length) continue;
    rows.push(cells.map(cell =>
      serializeMarkdownChildren(cell, indent)
        .replace(/\s*\n\s*/g, " ")
        .replace(/\|/g, "\\|")
        .trim()
    ));
  }
  if (!rows.length) return "";
  const width = Math.max(...rows.map(row => row.length));
  const normalize = row => Array.from({length: width}, (_, idx) => row[idx] || "");
  const formatRow = row => "| " + normalize(row).join(" | ") + " |";
  const lines = [formatRow(rows[0]), "| " + Array(width).fill("---").join(" | ") + " |"];
  for (let i = 1; i < rows.length; i += 1) {
    lines.push(formatRow(rows[i]));
  }
  return "\n\n" + lines.join("\n") + "\n\n";
}

function serializeMarkdownNode(node, indent = "") {
  if (node.nodeType === 3) return node.nodeValue || "";
  if (node.nodeType !== 1) return "";
  const tag = node.tagName;
  if (tag === "BR") return "\n";
  if (tag === "HR") return "\n\n---\n\n";
  if (tag === "TABLE") return serializeMarkdownTable(node, indent);
  if (tag === "PRE") {
    const code = node.querySelector("code");
    const langMatch = code && (code.className || "").match(/\blanguage-([\w-]+)\b/);
    const lang = langMatch ? langMatch[1] : "";
    const text = (code ? code.textContent : node.textContent || "").replace(/\n$/, "");
    return "\n\n```" + lang + "\n" + text + "\n```\n\n";
  }
  if (tag === "CODE") {
    const text = node.textContent || "";
    const fence = text.includes("`") ? "``" : "`";
    const pad = text.startsWith("`") || text.endsWith("`") ? " " : "";
    return fence + pad + text + pad + fence;
  }
  if (tag === "IMG") {
    const alt = (node.getAttribute("alt") || "").trim();
    const src = (node.getAttribute("data-markdown-src") || node.getAttribute("src") || "").trim();
    return src ? "![" + alt + "](" + src + ")" : (alt ? "[image: " + alt + "]" : "");
  }
  if (tag === "A") {
    const text = serializeMarkdownChildren(node, indent).trim();
    const href = (node.getAttribute("data-markdown-href") || node.getAttribute("href") || "").trim();
    if (href && href !== "#" && text && text !== href) return "[" + text + "](" + href + ")";
    return text || (href !== "#" ? href : "");
  }
  if (tag === "STRONG" || tag === "B") {
    const inner = serializeMarkdownChildren(node, indent);
    return inner.trim() ? "**" + inner + "**" : inner;
  }
  if (tag === "EM" || tag === "I") {
    const inner = serializeMarkdownChildren(node, indent);
    return inner.trim() ? "*" + inner + "*" : inner;
  }
  if (tag === "DEL" || tag === "S") {
    const inner = serializeMarkdownChildren(node, indent);
    return inner.trim() ? "~~" + inner + "~~" : inner;
  }
  if (/^H[1-6]$/.test(tag)) {
    const level = Number(tag[1]);
    return "\n\n" + "#".repeat(level) + " " + serializeMarkdownChildren(node, indent).trim() + "\n\n";
  }
  if (tag === "P") {
    const inner = serializeMarkdownChildren(node, indent).trim();
    return inner ? "\n\n" + inner + "\n\n" : "";
  }
  if (tag === "BLOCKQUOTE") {
    const inner = serializeMarkdownChildren(node, indent).trim();
    if (!inner) return "";
    return "\n\n" + inner.split("\n").map(line => (line ? "> " + line : ">")).join("\n") + "\n\n";
  }
  if (tag === "UL" || tag === "OL") {
    const ordered = tag === "OL";
    const start = ordered ? Math.max(1, Number(node.getAttribute("start") || 1)) : 1;
    const lines = [];
    let index = 0;
    for (const li of Array.from(node.children)) {
      if (li.tagName !== "LI") continue;
      const marker = ordered ? (start + index) + ". " : "- ";
      const childIndent = indent + " ".repeat(marker.length);
      index += 1;
      const parts = [];
      const nested = [];
      for (const child of Array.from(li.childNodes)) {
        if (child.nodeType === 1 && (child.tagName === "UL" || child.tagName === "OL")) {
          nested.push(serializeMarkdownNode(child, childIndent).trimEnd());
        } else {
          parts.push(serializeMarkdownNode(child, indent));
        }
      }
      const head = parts.join("").replace(/\n{2,}/g, "\n").trim();
      const firstBlock = head
        .split("\n")
        .map((line, lineIdx) => (lineIdx === 0 ? indent + marker + line : childIndent + line))
        .join("\n");
      lines.push(nested.length ? firstBlock + "\n" + nested.join("\n") : firstBlock);
    }
    const block = lines.join("\n");
    return indent ? block : "\n\n" + block + "\n\n";
  }
  return serializeMarkdownChildren(node, indent);
}

export function prepareMarkdownCopy(container) {
  const doc = container.ownerDocument;
  for (const figure of Array.from(container.querySelectorAll(".mermaid-figure"))) {
    const code = figure.querySelector(".mermaid-source pre code");
    const pre = doc.createElement("pre");
    const nextCode = doc.createElement("code");
    nextCode.className = "language-mermaid";
    nextCode.textContent = code ? code.textContent : "";
    pre.appendChild(nextCode);
    figure.replaceWith(pre);
  }
  for (const math of Array.from(container.querySelectorAll("[data-math-source], .katex"))) {
    if (!container.contains(math)) continue;
    const source = extractMathSource(math);
    if (source) math.replaceWith(doc.createTextNode(source));
  }
  for (const noise of Array.from(container.querySelectorAll(".message-time, .mermaid-controls, button, script, style"))) {
    noise.remove();
  }
  for (const tr of Array.from(container.querySelectorAll("tr"))) {
    if (!tr.querySelector("th, td")) tr.remove();
  }
  return serializeMarkdownChildren(container, "")
    .replace(/[ \t]+\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function coversWholeElement(root, range) {
  const before = root.ownerDocument.createRange();
  before.setStart(root, 0);
  before.setEnd(range.startContainer, range.startOffset);
  if (before.toString().trim() || before.cloneContents().querySelector("img, svg, hr")) return false;
  const after = root.ownerDocument.createRange();
  after.setStart(range.endContainer, range.endOffset);
  after.setEnd(root, root.childNodes.length);
  return !after.toString().trim() && !after.cloneContents().querySelector("img, svg, hr");
}

function wrapPartialFragment(doc, fragment, commonAncestor) {
  const container = doc.createElement("div");
  container.appendChild(fragment);
  const directChildren = Array.from(container.children);
  if (directChildren.length && directChildren.every(el => el.tagName === "LI")) {
    const listAncestor = closestElement(commonAncestor, "ul, ol");
    if (listAncestor) {
      const list = doc.createElement(listAncestor.tagName.toLowerCase());
      list.append(...Array.from(container.childNodes));
      container.replaceChildren(list);
      return container;
    }
  }
  if (closestElement(commonAncestor, "td, th")) return container;
  const tableAncestor = closestElement(commonAncestor, "table");
  if (!tableAncestor || container.querySelector("table")) return container;
  const table = doc.createElement("table");
  if (closestElement(commonAncestor, "tr")) {
    const tbody = doc.createElement("tbody");
    const tr = doc.createElement("tr");
    tr.append(...Array.from(container.childNodes));
    tbody.appendChild(tr);
    table.appendChild(tbody);
  } else if (closestElement(commonAncestor, "thead")) {
    const thead = doc.createElement("thead");
    thead.append(...Array.from(container.childNodes));
    table.appendChild(thead);
  } else if (closestElement(commonAncestor, "tbody")) {
    const tbody = doc.createElement("tbody");
    tbody.append(...Array.from(container.childNodes));
    table.appendChild(tbody);
  } else {
    table.append(...Array.from(container.childNodes));
  }
  container.replaceChildren(table);
  return container;
}

export function installMarkdownCopyHandler(target = document) {
  target.addEventListener("copy", event => {
    if (!event.clipboardData) return;
    const selection = window.getSelection();
    if (!selection || selection.isCollapsed || selection.rangeCount === 0) return;
    const range = selection.getRangeAt(0);
    const markdownRoot = closestElement(range.commonAncestorContainer, ".markdown, .snapshot-markdown");
    if (!markdownRoot && !closestElement(range.commonAncestorContainer, "#log")) return;
    // Keep selections strictly inside a single <pre> block verbatim so code indentation stays intact.
    if (closestElement(range.commonAncestorContainer, "pre")) return;
    const expanded = range.cloneRange();
    const startMath = closestElement(expanded.startContainer, "[data-math-source], .katex");
    if (startMath) expanded.setStartBefore(startMath);
    const endMath = closestElement(expanded.endContainer, "[data-math-source], .katex");
    if (endMath) expanded.setEndAfter(endMath);
    if (markdownRoot) {
      const entry = markdownRoot.parentElement;
      if (entry && typeof entry.renderedSource === "string" && coversWholeElement(markdownRoot, expanded)) {
        event.preventDefault();
        event.clipboardData.setData("text/plain", entry.renderedSource);
        return;
      }
    }
    const fragment = expanded.cloneContents();
    if (!markdownRoot && !fragment.querySelector(".markdown")) return;
    const container = wrapPartialFragment(document, fragment, expanded.commonAncestorContainer);
    const text = prepareMarkdownCopy(container);
    if (!text) return;
    event.preventDefault();
    event.clipboardData.setData("text/plain", text);
  });
}
