import {messageSignature} from "./conversation.mjs";
import {PromptHistory} from "./content_views.mjs";
import {
  isNearBottom,
  parseRequestedSessionId,
  readStorage,
  relativeUrl,
  scrollToBottom,
  stripSessionUrlParam,
} from "./workspace_dom.mjs";

const POLL_TIMEOUT_MS = 15000;

export function formatReplyAge(session, now = Date.now()) {
  if (!Number.isFinite(session?.last_message_at)) return "";
  if (session.last_message_at <= 0) return "No activity";
  const minutes = Math.max(0, Math.floor((now - session.last_message_at * 1000) / 60000));
  if (minutes < 1) return "<1m ago";
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) {
    const remMinutes = minutes % 60;
    return remMinutes ? `${hours}h ${remMinutes}m ago` : `${hours}h ago`;
  }
  const days = Math.floor(hours / 24);
  const remHours = hours % 24;
  return remHours ? `${days}d ${remHours}h ago` : `${days}d ago`;
}

function hasFrontendCustomizationTurn(turns) {
  return Array.isArray(turns) && turns.some(turn =>
    Array.isArray(turn.messages) && turn.messages.some(message =>
      typeof message.text === "string" &&
      message.text.startsWith("<frontend_customization>\n") &&
      message.text.endsWith("\n</frontend_customization>")
    )
  );
}

export function createSessionsUI({
  log, composer, activeSessionKey, renderTabs, updatePromptPlaceholder, updateContextMeter,
  syncSessionBanners = () => {}, clearSessionBanners = () => {},
  updateSpinnerNotifyUi, notifySessionDone, setSpinner,
  renderQueueHint, markVisibleFinalRead,
  renderConversation, addEntry, dismissSessionsDrawer, closeContextBlock, resizePrompt,
  beginWorkspacePoll = null,
}) {
  const workspaceTitle = document.title;
  const storedSessionId = readStorage("sessionStorage", activeSessionKey);
  let pendingUrlSessionId = parseRequestedSessionId(window.location?.href);
  let activeSessionId = pendingUrlSessionId || storedSessionId;
  let sessions = [];
  const sessionState = new Map();
  let sessionPoll = null;
  let sessionNeedsRefresh = true;
  let restoreScrollTop = null;
  let suppressScrollSave = false;

  function clearRequestedSessionUrl() {
    const nextUrl = stripSessionUrlParam(window.location?.href);
    if (!nextUrl || typeof window.history?.replaceState !== "function") return;
    try {
      window.history.replaceState(window.history.state, "", nextUrl);
    } catch (_error) {
      // Ignore history restrictions in sandboxed environments.
    }
  }

  function sessionById(sessionId) {
    return sessions.find((session) => (session.id || "") === sessionId) || null;
  }

  function restoreSessionScroll() {
    if (!activeSessionId || !log.clientHeight) return;
    const state = stateForSession(activeSessionId);
    if (!state.lastRenderedSignature) return;
    if (state.scrollTop === null) scrollToBottom(log);
    else log.scrollTop = state.scrollTop;
    restoreScrollTop = null;
    state.scrollTop = log.scrollTop;
  }

  function stateForSession(sessionId) {
    const key = String(sessionId || "");
    if (!sessionState.has(key)) {
      sessionState.set(key, {
        lastRenderedSignature: "",
        entries: [],
        scrollTop: null,
        draft: {parts: []},
        promptHistory: new PromptHistory(),
        notifyWhenDone: false,
        wasRunning: false,
        inputRequest: null,
        queuedInputs: [],
        hintStartedAt: null,
        hintStartIndex: 0,
        readingFinalId: "",
        readFinalId: "",
        renderedFinalId: "",
        renderedHasFinalDom: false,
        externalCall: null,
        extraContextualUserMessages: null,
        customizeAgent: false,
      });
    }
    return sessionState.get(key);
  }

  function saveActiveSessionUiState() {
    if (!activeSessionId) return;
    const state = stateForSession(activeSessionId);
    if (log.scrollHeight > log.clientHeight) {
      state.scrollTop = log.scrollTop;
    }
    state.draft = composer.read();
    state.entries = Array.from(log.children);
  }

  function updateSessions(nextSessions, {polledSessionId = ""} = {}) {
    const incomingSessions = Array.isArray(nextSessions) ? nextSessions : sessions;
    incomingSessions.forEach((session) => {
      const sessionId = session.id || "";
      if (!sessionId) return;
      const state = stateForSession(sessionId);
      if (session.last_final_id && session.last_final_id === state.readFinalId) {
        session.unread = false;
      } else if (state.readFinalId && session.last_final_id !== state.readFinalId) {
        state.readFinalId = "";
      }
      const wasRunning = Boolean(state.wasRunning);
      const isRunning = Boolean(session.running);
      if (!wasRunning && isRunning) {
        state.notifyWhenDone = false;
      } else if (wasRunning && !isRunning) {
        notifySessionDone(sessionId, session);
      }
      state.wasRunning = isRunning;
    });
    sessions = incomingSessions;
    let fullSessionIds = null;
    if (Array.isArray(nextSessions)) {
      fullSessionIds = new Set(sessions.map(session => session.id));
      for (const id of sessionState.keys()) {
        if (id !== activeSessionId && !fullSessionIds.has(id)) {
          sessionState.delete(id);
          clearSessionBanners(id);
        }
      }
    }
    if (pendingUrlSessionId && Array.isArray(nextSessions) && sessions.length) {
      const targetId = pendingUrlSessionId;
      pendingUrlSessionId = "";
      if (sessions.some(session => (session.id || "") === targetId)) {
        activeSessionId = targetId;
        clearRequestedSessionUrl();
      } else if (!sessions.some(session => (session.id || "") === activeSessionId)) {
        activeSessionId = storedSessionId && sessions.some(session => (session.id || "") === storedSessionId)
          ? storedSessionId
          : (sessions[0].id || "");
      }
    } else if (!activeSessionId && sessions.length) {
      activeSessionId = sessions[0].id || "";
    }
    const switchedAwayFromPoll = Boolean(polledSessionId && activeSessionId && activeSessionId !== polledSessionId);
    renderTabs();
    syncSessionBanners({fullSessionIds});
    updatePromptPlaceholder();
    updateSessionDirectory();
    updateContextMeter();
    updateSpinnerNotifyUi();
    return {switchedAwayFromPoll};
  }

  function updateSessionDirectory(snapshot = null) {
    const session = snapshot || sessionById(activeSessionId);
    const cwd = session ? session.cwd || "" : "";
    const label = document.getElementById("sessionCwd");
    label.hidden = !cwd || cwd === label.dataset.defaultCwd;
    label.querySelector(".session-cwd-name").textContent = cwd.split(/[\\/]/).filter(Boolean).pop() || cwd;
    label.title = `Current dir: ${cwd}\nUse /cd <directory> to change directory`;
    const tabs = document.getElementById("contentTabs");
    tabs.dataset.boardTitle = `Workspace: ${workspaceTitle}\nCurrent dir: ${cwd || label.dataset.defaultCwd}\nCanvas file: ${tabs.dataset.boardPath}`;
    const canvasTab = tabs.querySelector('[data-view-id="board"]');
    if (canvasTab) canvasTab.title = tabs.dataset.boardTitle;
  }

  function setSessionRefresh(status) {
    sessionNeedsRefresh = status !== "ready";
    const notice = document.getElementById("sessionRefresh");
    notice.hidden = !sessionNeedsRefresh;
    notice.dataset.state = status;
    notice.textContent = status === "loading" ? "Loading latest session…"
      : status === "error" ? "Unable to load latest session. Retrying…" : "";
  }

  async function pollSession() {
    const requestedSessionId = activeSessionId;
    if (sessionPoll) {
      if (sessionPoll.sessionId === requestedSessionId) return;
      sessionPoll.controller.abort();
    }
    const request = {sessionId: requestedSessionId, controller: new AbortController()};
    sessionPoll = request;
    let timedOut = false;
    const pollTimeout = setTimeout(() => {
      timedOut = true;
      request.controller.abort();
    }, POLL_TIMEOUT_MS);
    if (sessionNeedsRefresh) setSessionRefresh("loading");
    const finishWorkspacePoll = beginWorkspacePoll ? beginWorkspacePoll() : null;
    try {
      const sessionUrl = sessionId => {
        const params = new URLSearchParams();
        if (sessionId) params.set("session_id", sessionId);
        if (finishWorkspacePoll) params.set("workspace", "true");
        const query = params.toString();
        return relativeUrl(query ? `api/session?${query}` : "api/session");
      };
      let response = await fetch(sessionUrl(requestedSessionId), {signal: request.controller.signal});
      if (sessionPoll !== request || requestedSessionId !== activeSessionId) return;
      // A requested URL or saved session may have been closed since this page was last open.
      if (response.status === 404 && requestedSessionId && !sessions.length) {
        if (pendingUrlSessionId && requestedSessionId === pendingUrlSessionId) {
          const fallbackId = storedSessionId && storedSessionId !== requestedSessionId
            ? storedSessionId
            : "";
          if (fallbackId) {
            response = await fetch(sessionUrl(fallbackId), {signal: request.controller.signal});
            if (sessionPoll !== request || requestedSessionId !== activeSessionId) return;
          }
          if (!fallbackId || response.status === 404) {
            response = await fetch(sessionUrl(""), {signal: request.controller.signal});
          }
        } else {
          response = await fetch(sessionUrl(""), {signal: request.controller.signal});
        }
      }
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const payload = await response.json();
      if (finishWorkspacePoll) finishWorkspacePoll(payload);
      if (sessionPoll !== request || requestedSessionId !== activeSessionId) {
        return;
      }
      const polledSessionId = payload.session_id || activeSessionId;
      if (payload.session_id && payload.session_id !== activeSessionId) {
        activeSessionId = payload.session_id;
      }
      stateForSession(polledSessionId).externalCall = payload.external_call || null;
      const {switchedAwayFromPoll} = updateSessions(payload.sessions || [], {polledSessionId});
      if (switchedAwayFromPoll) {
        // Target session became available while a fallback poll was in flight; fetch its own snapshot.
        sessionPoll = null;
        await pollSession();
        return;
      }
      renderSnapshot(payload.snapshot);
    } catch (error) {
      if (sessionPoll === request && requestedSessionId === activeSessionId) {
        if (sessionNeedsRefresh) setSessionRefresh("error");
        setSpinner(`poll error: ${timedOut ? "request timed out" : error.message}`);
      }
    } finally {
      clearTimeout(pollTimeout);
      if (sessionPoll === request) sessionPoll = null;
    }
  }

  function renderSnapshot(snapshot) {
    if (!snapshot) return;
    setSessionRefresh("ready");
    updatePromptPlaceholder(snapshot);
    updateSessionDirectory(snapshot);
    const state = stateForSession(activeSessionId);
    state.inputRequest = snapshot.input_request || null;
    state.queuedInputs = snapshot.queued_inputs;
    if (Array.isArray(snapshot.extra_contextual_user_messages)) {
      state.extraContextualUserMessages = snapshot.extra_contextual_user_messages;
    }
    state.renderedFinalId = snapshot.last_final_id || "";
    state.renderedHasFinalDom = Boolean(
      state.renderedFinalId &&
      Array.isArray(snapshot.turns) &&
      snapshot.turns.some(turn => turn && turn.final_id === state.renderedFinalId)
    );
    state.promptHistory.update(snapshot.turns);
    if (!state.customizeAgent && hasFrontendCustomizationTurn(snapshot.turns)) {
      state.customizeAgent = true;
      syncSessionBanners();
    }
    renderQueueHint(snapshot.queued_inputs);
    markVisibleFinalRead();
    const signature = messageSignature(snapshot);
    if (signature === state.lastRenderedSignature) {
      setSpinner(snapshot.spinner || "");
      updateContextMeter(snapshot);
      return;
    }
    state.lastRenderedSignature = signature;
    const shouldStick = state.scrollTop === null || isNearBottom(log);
    const previousScrollTop = log.scrollTop;
    const viewportTop = log.getBoundingClientRect().top;
    const anchor = !shouldStick && restoreScrollTop === null
      ? Array.from(log.children).find(entry => entry.getBoundingClientRect().bottom > viewportTop)
      : null;
    const anchorTop = anchor ? anchor.getBoundingClientRect().top : 0;
    suppressScrollSave = true;
    try {
      const turns = Array.isArray(snapshot.turns) ? snapshot.turns : [];
      renderConversation(activeSessionId, turns, state.inputRequest);
      setSpinner(snapshot.spinner || "");
      updateContextMeter(snapshot);
      // Hidden mobile panes have no layout; restore their scroll when shown.
      if (!log.clientHeight) return;
      if (restoreScrollTop !== null) {
        log.scrollTop = Math.min(
          restoreScrollTop,
          Math.max(0, log.scrollHeight - log.clientHeight),
        );
        restoreScrollTop = null;
      } else if (shouldStick) {
        scrollToBottom(log);
      } else if (anchor && anchor.parentElement === log) {
        const shift = anchor.getBoundingClientRect().top - anchorTop;
        if (shift) log.scrollTop += shift;
      } else {
        log.scrollTop = Math.min(
          previousScrollTop,
          Math.max(0, log.scrollHeight - log.clientHeight),
        );
      }
    } finally {
      suppressScrollSave = false;
    }
    state.scrollTop = log.scrollTop;
  }

  async function switchSession(sessionId) {
    dismissSessionsDrawer();
    if (!sessionId || sessionId === activeSessionId) return;
    if (pendingUrlSessionId) {
      pendingUrlSessionId = "";
      clearRequestedSessionUrl();
    }
    saveActiveSessionUiState();
    activeSessionId = sessionId;
    setSessionRefresh("loading");
    renderTabs();
    updatePromptPlaceholder();
    updateSessionDirectory();
    updateContextMeter();
    const state = stateForSession(sessionId);
    syncSessionBanners({collapse: true});
    closeContextBlock();
    composer.set(state.draft);
    resizePrompt();
    suppressScrollSave = true;
    log.replaceChildren(...state.entries);
    renderQueueHint(state.queuedInputs);
    suppressScrollSave = false;
    setSpinner(sessionById(sessionId)?.spinner || "", {suppressDoneNotification: true});
    restoreScrollTop = state.scrollTop;
    restoreSessionScroll();
    await pollSession();
    renderTabs();
  }

  async function createSession(options = {}) {
    const response = await fetch(relativeUrl("api/sessions"), {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(options),
    });
    let payload = {};
    let fallbackText = "";
    if (typeof response.text === "function") {
      fallbackText = await response.text();
      try {
        payload = fallbackText ? JSON.parse(fallbackText) : {};
      } catch (_error) {
        payload = {};
      }
    } else {
      payload = await response.json();
    }
    if (!response.ok || !payload.ok) {
      throw new Error(
        payload.error || payload.detail || fallbackText.trim() || `HTTP ${response.status}`
      );
    }
    if (pendingUrlSessionId) {
      pendingUrlSessionId = "";
      clearRequestedSessionUrl();
    }
    saveActiveSessionUiState();
    activeSessionId = payload.session_id || "";
    const state = stateForSession(activeSessionId);
    state.draft = {parts: []};
    state.scrollTop = null;
    state.lastRenderedSignature = "";
    state.renderedFinalId = "";
    state.renderedHasFinalDom = false;
    state.externalCall = null;
    state.extraContextualUserMessages = null;
    syncSessionBanners({collapse: true});
    closeContextBlock();
    composer.set(state.draft);
    resizePrompt();
    restoreScrollTop = null;
    updateSessions(payload.sessions || []);
    renderSnapshot(payload.snapshot);
    dismissSessionsDrawer();
    return payload.session_id;
  }

  async function closeSession(sessionId) {
    if (!sessionById(sessionId) || sessions.length <= 1) return;
    const response = await fetch(relativeUrl(`api/sessions/${encodeURIComponent(sessionId)}`), {
      method: "DELETE",
    });
    const payload = await response.json();
    if (!response.ok || !payload.ok) {
      addEntry("error", payload.error || `HTTP ${response.status}`);
      return;
    }
    updateSessions(payload.sessions || []);
    if (activeSessionId === sessionId) {
      await switchSession(sessions[0].id);
    }
    if (sessionState.delete(sessionId)) {
      clearSessionBanners(sessionId);
    }
  }

  function saveScroll() {
    if (suppressScrollSave || !log.clientHeight || !activeSessionId) return;
    const state = stateForSession(activeSessionId);
    if (!state.lastRenderedSignature) return;
    state.scrollTop = log.scrollTop;
    markVisibleFinalRead();
  }

  return {
    get activeId() { return activeSessionId; },
    get sessions() { return sessions; },
    get workspaceTitle() { return workspaceTitle; },
    sessionState, sessionById, stateForSession,
    restoreSessionScroll, saveActiveSessionUiState, saveScroll, updateSessions, renderSnapshot, pollSession,
    createSession, closeSession, switchSession,
  };
}
