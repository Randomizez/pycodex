export function relativeUrl(path) {
  return new URL(path, window.location.href).toString();
}

export function frontendUrl(builtin) {
  const raw = stripSessionUrlParam(window.location.href);
  const url = new URL(raw || window.location.href, window.location.href);
  if (builtin) url.searchParams.set("builtin", "1");
  else url.searchParams.delete("builtin");
  return url.toString();
}

export function parseRequestedSessionId(href) {
  if (!href) return "";
  try {
    const url = new URL(href);
    const queryValue = (url.searchParams.get("session") || "").trim();
    if (queryValue) return queryValue;
    if (url.hash) {
      const rawHash = url.hash.slice(1);
      if (rawHash.startsWith("session=") || rawHash.includes("&session=")) {
        const hashValue = (new URLSearchParams(rawHash).get("session") || "").trim();
        if (hashValue) return hashValue;
      }
    }
  } catch (_error) {
    // Ignore malformed or synthetic test URLs.
  }
  return "";
}

export function stripSessionUrlParam(href) {
  if (!href) return null;
  try {
    const url = new URL(href);
    let changed = false;
    if (url.searchParams.has("session")) {
      url.searchParams.delete("session");
      changed = true;
    }
    if (url.hash) {
      const rawHash = url.hash.slice(1);
      const parts = rawHash.split("&");
      const filtered = parts.filter(part => part !== "session" && !part.startsWith("session="));
      if (filtered.length !== parts.length) {
        const nextHash = filtered.join("&");
        url.hash = nextHash ? `#${nextHash}` : "";
        changed = true;
      }
    }
    return changed ? `${url.pathname}${url.search}${url.hash}` : null;
  } catch (_error) {
    return null;
  }
}

export function encodeViewPath(path) {
  return String(path).split("/").map(encodeURIComponent).join("/");
}

export function element(tag, className = "", text = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  if (tag === "button") node.type = "button";
  return node;
}

export function isNearBottom(log) {
  return log.scrollHeight - log.scrollTop - log.clientHeight < 80;
}

export function scrollToBottom(log) {
  log.scrollTop = log.scrollHeight;
}

export function readStorage(kind, key, fallback = "") {
  try {
    const value = window[kind]?.getItem(key);
    return value == null ? fallback : value;
  } catch (_error) {
    return fallback;
  }
}

export function writeStorage(kind, key, value) {
  try {
    window[kind]?.setItem(key, String(value));
  } catch (_error) {
    // Storage can be disabled in privacy-restricted or sandboxed webviews.
  }
}

/** Make `container` hold exactly `nodes`, in order, moving only misplaced children. */
export function reconcileChildren(container, nodes) {
  const retained = new Set(nodes);
  for (const child of Array.from(container.children)) {
    if (!retained.has(child)) child.remove();
  }
  nodes.forEach((node, index) => {
    if (container.children[index] !== node) container.insertBefore(node, container.children[index] || null);
  });
}
