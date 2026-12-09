// Run manually: node packages/pycodex-ws/tests/workspace_extra_context_dialog.mjs
import assert from "node:assert/strict";
import {setupContextDetails} from "../workspace_server/dialogs.mjs";

class FakeElement {
  constructor(tag, id = "") {
    this.tagName = tag.toUpperCase();
    this.id = id;
    this.className = "";
    this.hidden = false;
    this.open = false;
    this.textContent = "";
    this.value = "";
    this.dataset = {};
    this.style = {};
    this.attributes = new Map();
    this.children = [];
    this.parentElement = null;
    this.listeners = new Map();
    this.focused = false;
    this.selected = false;
  }
  addEventListener(type, fn) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(fn);
  }
  dispatch(type, event = {}) {
    const payload = {target: this, preventDefault() {}, ...event};
    for (const fn of this.listeners.get(type) || []) {
      fn(payload);
    }
  }
  setAttribute(name, value) { this.attributes.set(name, String(value)); }
  getAttribute(name) { return this.attributes.get(name) ?? null; }
  append(...nodes) {
    for (const node of nodes) {
      node.parentElement = this;
      this.children.push(node);
    }
  }
  replaceChildren(...nodes) {
    for (const child of this.children) child.parentElement = null;
    this.children = [];
    this.append(...nodes);
  }
  remove() {
    if (!this.parentElement) return;
    this.parentElement.children = this.parentElement.children.filter(c => c !== this);
    this.parentElement = null;
  }
  contains(node) {
    let cur = node;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentElement;
    }
    return false;
  }
  querySelector(selector) {
    if (selector === "[data-close-dialog]") {
      return this.children.find(c => c.attributes.has("data-close-dialog")) || null;
    }
    return null;
  }
  focus() {
    this.focused = true;
    document.activeElement = this;
  }
  select() { this.selected = true; }
  showModal() { this.open = true; }
  close() {
    if (!this.open) return;
    this.open = false;
    this.dispatch("close");
  }
}

const byId = new Map();
const make = (tag, id = "") => {
  const el = new FakeElement(tag, id);
  if (id) byId.set(id, el);
  return el;
};

const contextMeter = make("button", "contextMeter");
const control = make("div", "contextControl");
const details = make("div", "contextDetails");
details.hidden = true;
const tree = make("ul", "contextAgents");
const summary = make("div", "contextAgentsSummary");
const status = make("p", "contextAgentsStatus");
const viewExtraContext = make("button", "viewExtraContext");
const extraContextDialog = make("dialog", "extraContextDialog");
const closeBtn = make("button");
closeBtn.setAttribute("data-close-dialog", "");
const extraContextStatus = make("p", "extraContextStatus");
extraContextStatus.hidden = true;
const extraContextList = make("div", "extraContextList");
extraContextDialog.append(closeBtn, extraContextStatus, extraContextList);
make("div", "tabs");
make("button", "newTab");
const body = make("body");

let execCopyResult = true;
let execCopyHost = null;
let execCopyValue = null;
const docListeners = new Map();
globalThis.document = {
  body,
  hidden: false,
  activeElement: null,
  getElementById: id => byId.get(id) || null,
  createElement: tag => new FakeElement(tag),
  addEventListener(type, fn) {
    if (!docListeners.has(type)) docListeners.set(type, []);
    docListeners.get(type).push(fn);
  },
  execCommand(cmd) {
    if (cmd !== "copy") return false;
    const helper = extraContextDialog.children.find(c => c.tagName === "TEXTAREA")
      || body.children.find(c => c.tagName === "TEXTAREA");
    execCopyHost = helper?.parentElement || null;
    execCopyValue = helper?.value ?? null;
    return execCopyResult;
  },
};
globalThis.window = {
  location: {href: "https://workspace.test/"},
  addEventListener() {},
};
let clipboardImpl = async () => {};
Object.defineProperty(globalThis, "navigator", {
  configurable: true,
  value: {
    clipboard: {
      writeText: text => clipboardImpl(text),
    },
  },
});

let currentMessages = null;
const toasts = [];
const frontendEvents = new EventTarget();
const ctrl = setupContextDetails({
  getActiveSessionId: () => "s1",
  getExtraContextualUserMessages: () => currentMessages,
  frontendEvents,
  openTranscript() {},
  fillRuntimeInfo() {},
  showToast: text => toasts.push(text),
});

// 1. Opening with loading state (null) shows loading text and closes popover.
details.hidden = false;
viewExtraContext.dispatch("click", {detail: 1});
assert.equal(details.hidden, true);
assert.equal(extraContextDialog.open, true);
assert.equal(extraContextList.children.length, 1);
assert.match(extraContextList.children[0].textContent, /Loading extra context/);

// 2. Sync updates to populated items safely via textContent (no HTML parsing).
currentMessages = ["Canvas prompt", "<img src=x onerror=alert(1)>"];
ctrl.syncExtraContext();
assert.equal(extraContextList.children.length, 2);
const firstItem = extraContextList.children[0];
const secondItem = extraContextList.children[1];
assert.equal(firstItem.children[1].textContent, "Canvas prompt");
assert.equal(secondItem.children[1].textContent, "<img src=x onerror=alert(1)>");

// 3. Repeated poll with identical content does NOT replace DOM nodes.
ctrl.syncExtraContext();
assert.equal(extraContextList.children[0], firstItem);

// 4. Clipboard API rejection falls back to execCommand inside the open dialog top layer.
clipboardImpl = async () => { throw new Error("NotAllowedError"); };
const copyBtn2 = secondItem.children[0].children[1];
copyBtn2.focus();
copyBtn2.dispatch("click");
await new Promise(r => setTimeout(r, 10));
assert.equal(execCopyHost, extraContextDialog);
assert.equal(execCopyValue, "<img src=x onerror=alert(1)>");
assert.equal(copyBtn2.textContent, "Copied");
assert.equal(document.activeElement, copyBtn2);
assert.equal(extraContextStatus.hidden, true);

// 5. When both clipboard and execCommand fail, inline status is shown inside the dialog.
execCopyResult = false;
copyBtn2.dispatch("click");
await new Promise(r => setTimeout(r, 10));
assert.equal(copyBtn2.textContent, "Copy failed");
assert.equal(extraContextStatus.hidden, false);
assert.match(extraContextStatus.textContent, /Unable to copy/);

// 6. Drag-selecting from inside dialog onto backdrop does NOT close dialog.
extraContextDialog.dispatch("pointerdown", {target: secondItem});
extraContextDialog.dispatch("click", {target: extraContextDialog});
assert.equal(extraContextDialog.open, true);

// 7. Genuine backdrop click (pointerdown + click on dialog) closes dialog and clears status.
extraContextDialog.dispatch("pointerdown", {target: extraContextDialog});
extraContextDialog.dispatch("click", {target: extraContextDialog});
assert.equal(extraContextDialog.open, false);
assert.equal(extraContextStatus.hidden, true);
assert.equal(contextMeter.focused, false);

// 8. Opening via keyboard (detail === 0) restores focus to contextMeter on close.
currentMessages = [];
viewExtraContext.dispatch("click", {detail: 0});
assert.equal(extraContextDialog.open, true);
assert.match(extraContextList.children[0].textContent, /No extra contextual user messages/);
closeBtn.dispatch("click");
assert.equal(extraContextDialog.open, false);
assert.equal(contextMeter.focused, true);

// 9. Session change while open updates dialog contents.
viewExtraContext.dispatch("click", {detail: 1});
currentMessages = ["Switched session context"];
frontendEvents.dispatchEvent(new Event("sessionchange"));
assert.equal(extraContextList.children.length, 1);
assert.equal(extraContextList.children[0].children[1].textContent, "Switched session context");
extraContextDialog.close();

console.log("Extra context dialog UI checks passed.");
