// Run manually: node packages/pycodex-ws/tests/workspace_session_url.mjs
import assert from "node:assert/strict";
import {frontendUrl, parseRequestedSessionId, stripSessionUrlParam} from "../workspace_server/workspace_dom.mjs";
import {createSessionsUI} from "../workspace_server/sessions_ui.mjs";

// 1. Pure URL parsing & stripping checks
assert.equal(parseRequestedSessionId("https://host/w/demo/?session=sid-2"), "sid-2");
assert.equal(parseRequestedSessionId("https://host/n/abcde/w/demo/?builtin=1&session=sid-2&x=9#top"), "sid-2");
assert.equal(parseRequestedSessionId("https://host/w/demo/#session=sid-hash"), "sid-hash");
assert.equal(parseRequestedSessionId("https://host/w/demo/#foo=1&session=sid-hash2"), "sid-hash2");
assert.equal(parseRequestedSessionId("https://host/w/demo/?session=from-q#session=from-h"), "from-q");
assert.equal(parseRequestedSessionId("https://host/w/demo/?session=a%2Fb"), "a/b");
assert.equal(parseRequestedSessionId("https://host/w/demo/#ordinary-anchor"), "");
assert.equal(parseRequestedSessionId("https://host/w/demo/?other=1"), "");

assert.equal(stripSessionUrlParam("https://host/w/demo/?session=sid-2"), "/w/demo/");
assert.equal(
  stripSessionUrlParam("https://host/n/abcde/w/demo/?builtin=1&session=sid-2&x=9#top"),
  "/n/abcde/w/demo/?builtin=1&x=9#top",
);
assert.equal(stripSessionUrlParam("https://host/w/demo/#session=sid-hash"), "/w/demo/");
assert.equal(stripSessionUrlParam("https://host/w/demo/#foo=1&session=sid-hash"), "/w/demo/#foo=1");
assert.equal(stripSessionUrlParam("https://host/w/demo/#foo&session=sid-hash"), "/w/demo/#foo");
assert.equal(stripSessionUrlParam("https://host/w/demo/?session=q#session=h"), "/w/demo/");
assert.equal(stripSessionUrlParam("https://host/w/demo/#ordinary-anchor"), null);

globalThis.window = {location: {href: "https://host/w/demo/?builtin=1&session=sid-2&x=1#top"}};
assert.equal(frontendUrl(false), "https://host/w/demo/?x=1#top");

function runScenario({href, storedId, serverTabs}) {
  const replaced = [];
  let currentHref = href;
  const polls = [];
  const log = {
    children: [],
    scrollHeight: 100,
    clientHeight: 100,
    scrollTop: 0,
    replaceChildren(...nodes) { this.children = nodes; },
    getBoundingClientRect: () => ({top: 0}),
  };
  const cwdName = {};
  const cwdLabel = {dataset: {defaultCwd: "/a"}, querySelector: () => cwdName};
  const sessionRefresh = {hidden: false, dataset: {}, textContent: ""};
  const contentTabs = {dataset: {boardTitle: "", boardPath: "/board.html"}, querySelector: () => ({})};
  globalThis.document = {
    title: "Workspace",
    getElementById: id => id === "sessionRefresh" ? sessionRefresh
      : id === "sessionCwd" ? cwdLabel : contentTabs,
  };
  globalThis.requestAnimationFrame = () => {};
  globalThis.window = {
    location: {
      get href() { return currentHref; },
    },
    history: {
      state: {kept: true},
      replaceState(state, _title, url) {
        replaced.push({state, url});
        currentHref = new URL(url, currentHref).toString();
      },
    },
    sessionStorage: {
      getItem: () => storedId ?? null,
    },
  };
  globalThis.fetch = async url => {
    const parsed = new URL(url);
    const requested = parsed.searchParams.get("session_id") || "";
    polls.push(requested);
    const match = requested
      ? serverTabs.find(tab => tab.id === requested)
      : serverTabs[0];
    if (!match) {
      return {ok: false, status: 404, json: async () => ({detail: "session not found"})};
    }
    return {
      ok: true,
      status: 200,
      json: async () => ({
        session_id: match.id,
        sessions: serverTabs.slice(),
        snapshot: {cwd: "/a", turns: [], spinner: "", queued_inputs: []},
      }),
    };
  };
  const ui = createSessionsUI({
    log,
    composer: {read: () => ({parts: []}), set() {}},
    activeSessionKey: "ws-key",
    renderTabs() {},
    updatePromptPlaceholder() {},
    updateContextMeter() {},
    updateSpinnerNotifyUi() {},
    notifySessionDone() {},
    setSpinner() {},
    renderQueueHint() {},
    markVisibleFinalRead() {},
    renderConversation() {},
    addEntry() {},
    dismissSessionsDrawer() {},
    closeContextBlock() {},
    resizePrompt() {},
  });
  return {ui, polls, replaced, getHref: () => currentHref};
}

const tabs = [{id: "s1", cwd: "/a"}, {id: "s2", cwd: "/a"}, {id: "s3", cwd: "/a"}];

// 2. ?session=s2 overrides sessionStorage (s1) and strips only session param via replaceState.
{
  const s = runScenario({
    href: "https://router.test/n/abcde/w/demo/?builtin=1&session=s2&keep=ok#section",
    storedId: "s1",
    serverTabs: tabs,
  });
  await s.ui.pollSession();
  assert.equal(s.ui.activeId, "s2");
  assert.deepEqual(s.polls, ["s2"]);
  assert.deepEqual(s.replaced, [{state: {kept: true}, url: "/n/abcde/w/demo/?builtin=1&keep=ok#section"}]);
  assert.equal(s.getHref(), "https://router.test/n/abcde/w/demo/?builtin=1&keep=ok#section");
  // Subsequent poll does NOT call replaceState again.
  await s.ui.pollSession();
  assert.equal(s.replaced.length, 1);
}

// 3. #session=s3 overrides sessionStorage (s1) and strips hash session while preserving other hash params.
{
  const s = runScenario({
    href: "https://host.test/w/demo/#foo=bar&session=s3",
    storedId: "s1",
    serverTabs: tabs,
  });
  await s.ui.pollSession();
  assert.equal(s.ui.activeId, "s3");
  assert.deepEqual(s.polls, ["s3"]);
  assert.deepEqual(s.replaced, [{state: {kept: true}, url: "/w/demo/#foo=bar"}]);
}

// 4. Missing ?session=nope falls back smoothly to sessionStorage (s2) without touching URL.
{
  const s = runScenario({
    href: "https://host.test/w/demo/?session=nope",
    storedId: "s2",
    serverTabs: tabs,
  });
  await s.ui.pollSession();
  assert.equal(s.ui.activeId, "s2");
  assert.deepEqual(s.polls, ["nope", "s2"]);
  assert.deepEqual(s.replaced, []);
}

// 5. Missing ?session=nope AND missing sessionStorage (gone) falls back to server default (s1).
{
  const s = runScenario({
    href: "https://host.test/w/demo/?session=nope",
    storedId: "gone",
    serverTabs: tabs,
  });
  await s.ui.pollSession();
  assert.equal(s.ui.activeId, "s1");
  assert.deepEqual(s.polls, ["nope", "gone", ""]);
  assert.deepEqual(s.replaced, []);
}

// 6. Race where ?session=s2 404s initially, then appears in fallback poll's sessions list:
// MUST NOT render s1's snapshot into s2; must re-poll s2 cleanly!
{
  let s2Exists = false;
  const rendered = [];
  let currentHref = "https://host.test/w/demo/?session=s2";
  const replaced = [];
  const log = {
    children: [], scrollHeight: 100, clientHeight: 100, scrollTop: 0,
    replaceChildren(...nodes) { this.children = nodes; },
    getBoundingClientRect: () => ({top: 0}),
  };
  const cwdName = {};
  const cwdLabel = {dataset: {defaultCwd: "/a"}, querySelector: () => cwdName};
  const sessionRefresh = {hidden: false, dataset: {}, textContent: ""};
  const contentTabs = {dataset: {boardTitle: "", boardPath: "/board.html"}, querySelector: () => ({})};
  globalThis.document = {
    title: "Workspace",
    getElementById: id => id === "sessionRefresh" ? sessionRefresh
      : id === "sessionCwd" ? cwdLabel : contentTabs,
  };
  globalThis.window = {
    location: {get href() { return currentHref; }},
    history: {
      state: null,
      replaceState(_s, _t, url) { replaced.push(url); currentHref = new URL(url, currentHref).toString(); },
    },
    sessionStorage: {getItem: () => "s1"},
  };
  globalThis.fetch = async url => {
    const req = new URL(url).searchParams.get("session_id") || "";
    if (req === "s2" && !s2Exists) {
      s2Exists = true; // appears before fallback poll completes!
      return {ok: false, status: 404, json: async () => ({detail: "not found"})};
    }
    const id = req || "s1";
    return {
      ok: true,
      status: 200,
      json: async () => ({
        session_id: id,
        sessions: [{id: "s1", cwd: "/a"}, {id: "s2", cwd: "/a"}],
        snapshot: {cwd: "/a", turns: [{turn_id: id, response: `snap-${id}`}], spinner: "", queued_inputs: []},
      }),
    };
  };
  const ui = createSessionsUI({
    log, composer: {read: () => ({parts: []}), set() {}}, activeSessionKey: "ws-key",
    renderTabs() {}, updatePromptPlaceholder() {}, updateContextMeter() {},
    updateSpinnerNotifyUi() {}, notifySessionDone() {}, setSpinner() {},
    renderQueueHint() {}, markVisibleFinalRead() {},
    renderConversation(sid, turns) { rendered.push([sid, turns[0]?.response]); },
    addEntry() {}, dismissSessionsDrawer() {}, closeContextBlock() {}, resizePrompt() {},
  });
  await ui.pollSession();
  assert.equal(ui.activeId, "s2");
  assert.deepEqual(rendered, [["s2", "snap-s2"]]);
  assert.deepEqual(replaced, ["/w/demo/"]);
}

// 7. Manual switchSession before first poll strips stale ?session= and respects readFinalId anti-flicker.
{
  const s = runScenario({
    href: "https://host.test/w/demo/?session=s2",
    storedId: "s1",
    serverTabs: tabs,
  });
  await s.ui.switchSession("s3");
  assert.equal(s.ui.activeId, "s3");
  assert.deepEqual(s.replaced, [{state: {kept: true}, url: "/w/demo/"}]);

  // Verify stale poll with unread=true for already-read final_id does not re-light unread dot.
  s.ui.stateForSession("s3").readFinalId = "final-1";
  s.ui.updateSessions([{id: "s3", cwd: "/a", last_final_id: "final-1", unread: true}]);
  assert.equal(s.ui.sessionById("s3").unread, false);
  // Newer final_id resets readFinalId and shows unread!
  s.ui.updateSessions([{id: "s3", cwd: "/a", last_final_id: "final-2", unread: true}]);
  assert.equal(s.ui.sessionById("s3").unread, true);

  // Verify renderedFinalId / renderedHasFinalDom tracks the actually rendered snapshot (never stale cache).
  s.ui.renderSnapshot({
    cwd: "/a",
    last_final_id: "t41",
    turns: [{turn_id: "t41", final_id: "t41", response: "old"}],
    spinner: "",
    queued_inputs: [],
  });
  assert.equal(s.ui.stateForSession("s3").renderedFinalId, "t41");
  assert.equal(s.ui.stateForSession("s3").renderedHasFinalDom, true);
  // Server reports newer t42 in sessions list before snapshot arrives -> renderedFinalId stays t41!
  s.ui.updateSessions([{id: "s3", cwd: "/a", last_final_id: "t42", unread: true}]);
  assert.equal(s.ui.stateForSession("s3").renderedFinalId, "t41");
  // Once truncated snapshot arrives with last_final_id="t42" absent from turns, renderedHasFinalDom=false.
  s.ui.renderSnapshot({
    cwd: "/a",
    last_final_id: "t42",
    turns: [{turn_id: "t123", final_id: "", response: "later"}],
    spinner: "",
    queued_inputs: [],
  });
  assert.equal(s.ui.stateForSession("s3").renderedFinalId, "t42");
  assert.equal(s.ui.stateForSession("s3").renderedHasFinalDom, false);
}

console.log("URL session navigation UI checks passed.");
