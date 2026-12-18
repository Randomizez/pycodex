import json
import mmap
import os
import re
import tempfile
import typing
from collections import deque
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from ..protocol import (
    AgentMessage,
    AssistantMessage,
    ContextMessage,
    ConversationItem,
    ReasoningItem,
    ToolCall,
    ToolResult,
    UserMessage,
    qualified_tool_name,
)
from .compactor import SUMMARY_PREFIX
from .event_helpers import shorten_title
from .history import (
    conversation_history_to_turns, restore_message_metadata, serialize_history_item,
)
from .get_env import get_package_version

SESSION_INDEX_FILENAME = "session_index.jsonl"
ROLLUP_SESSION_DIRNAMES = ("sessions", "archived_sessions")
UUID_PATTERN = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
ROLLOUT_READ_CHUNK_SIZE = 1024 * 1024
COMPACTED_RECORD_MARKER = b',"type":"compacted","payload":'
ROLLOUT_RECORD_PREFIX = b'\n{"timestamp":"'


def resolve_codex_home(
    config_path: "typing.Union[str, None]" = None,
) -> "Path":
    if config_path:
        return Path(config_path).expanduser().resolve().parent
    codex_home = os.environ.get("CODEX_HOME", "").strip()
    if codex_home:
        return Path(codex_home).expanduser().resolve()
    return Path.home() / ".codex"


class SessionRolloutRecorder:
    @property
    def recorded_path(self):
        return self.rollout_path if self._session_meta is None else None

    def __init__(self, rollout_path: "Path") -> "None":
        self.rollout_path = rollout_path
        self._session_meta: "typing.Union[typing.Dict[str, object], None]" = None
        self._environment_state_json = None

    def read_environment_state(self):
        path = Path(str(self.rollout_path) + ".state.json")
        try:
            with path.open("r", encoding="utf-8") as handle:
                state = json.load(handle)
        except FileNotFoundError:
            return None
        self._environment_state_json = json.dumps(
            state, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        )
        return state

    def save_environment_state(self, state):
        serialized = json.dumps(
            state, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        )
        if serialized == self._environment_state_json:
            return
        path = Path(str(self.rollout_path) + ".state.json")
        temporary = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=str(path.parent),
            prefix=path.name + ".", delete=False,
        )
        temporary_path = Path(temporary.name)
        try:
            with temporary as handle:
                handle.write(serialized + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(str(temporary_path), str(path))
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
        self._environment_state_json = serialized

    @classmethod
    def create(
        cls,
        codex_home: "Path",
        session_id: "str",
        cwd: "Path",
        originator: "str",
        model_provider: "typing.Union[str, None]",
        base_instructions: "str",
        session_file_path: "typing.Union[str, Path, None]" = None,
    ) -> "SessionRolloutRecorder":
        path = (
            Path(session_file_path)
            if session_file_path is not None
            else rollout_path_for_session(codex_home, session_id)
        )
        recorder = cls(path.expanduser().resolve())
        if recorder.rollout_path.exists():
            raise FileExistsError(
                "session file already exists: {0}".format(recorder.rollout_path)
            )
        recorder._session_meta = {
            "id": session_id,
            "timestamp": _timestamp_string(),
            "cwd": str(cwd),
            "originator": originator,
            "cli_version": get_package_version(),
            "source": "cli",
            "model_provider": model_provider,
            "base_instructions": {"text": base_instructions},
        }
        return recorder

    @classmethod
    def resume(
        cls,
        rollout_path: "typing.Union[str, Path]",
    ) -> "SessionRolloutRecorder":
        return cls(Path(rollout_path).expanduser().resolve())

    def append_history_items(
        self,
        items: "typing.Iterable[ConversationItem]",
        initial_history: "typing.Iterable[ConversationItem]" = (),
    ) -> "None":
        self._append_records(self._history_records(items), initial_history)

    @staticmethod
    def _history_records(
        items: "typing.Iterable[ConversationItem]",
    ) -> "typing.Iterable[typing.Tuple[str, typing.Dict[str, object]]]":
        history = []
        for item in items:
            history.append(item)
            if isinstance(item, ContextMessage) and item.role == "user":
                # Preserve compact summaries as context when replayed.
                yield "compacted", _compacted_payload(history)
                continue
            serialized = serialize_history_item(item)
            if isinstance(serialized, dict):
                yield "response_item", serialized
            if isinstance(item, UserMessage):
                yield "event_msg", {
                    "type": "user_message",
                    "message": item.text,
                    "name": item.name,
                    "visible": item.visible,
                    "message_id": item.message_id,
                    "created_at": item.created_at,
                    "turn_id": item.turn_id,
                    "images": [],
                    "local_images": [],
                    "text_elements": [],
                }

    def append_compacted_history(
        self,
        history: "typing.Iterable[ConversationItem]",
        initial_history: "typing.Iterable[ConversationItem]" = (),
    ) -> "None":
        self._append_records(
            [("compacted", _compacted_payload(history))],
            initial_history,
        )

    def _append_records(
        self,
        records: "typing.Iterable[typing.Tuple[str, typing.Dict[str, object]]]",
        initial_history: "typing.Iterable[ConversationItem]" = (),
    ) -> "None":
        records = list(records)
        if not records:
            return
        mode = "a"
        if self._session_meta is not None:
            mode = "x"
            records = (
                [("session_meta", self._session_meta)]
                + list(self._history_records(initial_history))
                + records
            )
        self.rollout_path.parent.mkdir(parents=True, exist_ok=True)
        with self.rollout_path.open(mode, encoding="utf-8") as handle:
            for item_type, payload in records:
                line = {
                    "timestamp": _timestamp_string(),
                    "type": item_type,
                    "payload": payload,
                }
                handle.write(
                    json.dumps(line, ensure_ascii=False, separators=(",", ":"))
                )
                handle.write("\n")
                handle.flush()
        self._session_meta = None


def list_resumable_sessions(
    codex_home: "Path",
    limit: "int" = 20,
    session_id: "typing.Union[str, None]" = None,
) -> "typing.Tuple[typing.Dict[str, str], ...]":
    latest_rollouts_by_id: "typing.Dict[str, Path]" = {}
    for dirname in ROLLUP_SESSION_DIRNAMES:
        root = codex_home / dirname
        if not root.exists():
            continue
        for path in root.rglob("rollout-*.jsonl"):
            thread_id = _thread_id_from_rollout_path(path)
            if thread_id is None:
                continue
            if session_id is not None and thread_id.lower() != session_id.lower():
                continue
            previous = latest_rollouts_by_id.get(thread_id)
            if previous is None or path.stat().st_mtime > previous.stat().st_mtime:
                latest_rollouts_by_id[thread_id] = path

    latest_names_by_id = _latest_thread_names_by_id(codex_home)
    ordered_paths = sorted(
        latest_rollouts_by_id.items(),
        key=lambda item: (item[1].stat().st_mtime, str(item[1])),
        reverse=True,
    )
    sessions: "typing.List[typing.Dict[str, str]]" = []
    for thread_id, path in ordered_paths[:limit]:
        thread_name = latest_names_by_id.get(thread_id, "")
        preview = _extract_first_user_message_preview(path)
        if preview is None:
            continue
        sessions.append(
            {
                "thread_id": thread_id,
                "title": thread_name or preview,
                "preview": preview,
                "rollout_path": str(path),
            }
        )
    return tuple(sessions)


def select_resumable_session(
    codex_home: "Path",
    resume_target: "str",
) -> "typing.Dict[str, str]":
    normalized_target = resume_target.strip()
    if UUID_PATTERN.fullmatch(normalized_target):
        sessions = list_resumable_sessions(codex_home, 1, normalized_target)
        if not sessions:
            raise ValueError(f"Session not found: {normalized_target}")
        return sessions[0]
    if not normalized_target.isdigit():
        raise ValueError("Usage: /resume <number|session_id>")

    sessions = list_resumable_sessions(codex_home)
    resume_index = int(normalized_target)
    if resume_index < 1 or resume_index > len(sessions):
        raise ValueError(f"Session not found: {normalized_target}")

    return sessions[resume_index - 1]


def load_resumed_session_path(
    rollout_path: "typing.Union[str, Path]",
    thread_name: "typing.Union[str, None]" = None,
) -> "typing.Dict[str, object]":
    rollout_path = Path(rollout_path).expanduser().resolve()
    thread_id = _thread_id_from_rollout_path(rollout_path) or ""
    session_id = thread_id
    history: "typing.List[ConversationItem]" = []
    saw_input = False
    structured_user = None
    tool_names_by_call_id: "typing.Dict[str, str]" = {}

    # A rollout is append-only, and a compacted entry replaces everything
    # before it for the next request.  Large tool outputs before the latest
    # checkpoint are retained for audit, but do not need to be decoded while
    # restoring the active conversation.
    compacted_offset = _find_last_compacted_offset(rollout_path)
    entry_start_offset = compacted_offset if compacted_offset is not None else 0
    if compacted_offset is not None:
        with closing(_iter_rollout_entries(rollout_path)) as entries:
            first_entry = next(entries)
        metadata = first_entry.get("payload")
        if first_entry.get("type") == "session_meta" and isinstance(metadata, dict):
            session_id = str(metadata.get("id", "")).strip() or session_id

    for entry in _iter_rollout_entries(rollout_path, entry_start_offset):
        item_type = str(entry.get("type", "")).strip()
        payload = entry.get("payload")

        if item_type == "session_meta" and isinstance(payload, dict):
            session_id = str(payload.get("id", "")).strip() or session_id
            continue

        if item_type == "compacted" and isinstance(payload, dict):
            structured_user = None
            replacement_history = payload.get("replacement_history")
            if isinstance(replacement_history, list):
                history = _deserialize_compacted_history(
                    replacement_history, payload.get("message"), entry["_record_offset"],
                )
                saw_input = any(
                    isinstance(item, (UserMessage, AgentMessage, ContextMessage))
                    for item in history
                )
                tool_names_by_call_id = {
                    item.call_id: item.name
                    for item in history
                    if isinstance(item, ToolCall)
                }
            continue

        if item_type == "event_msg" and isinstance(payload, dict):
            if payload.get("type") == "user_message":
                message = _user_message_from_event(payload, entry)
                if structured_user and structured_user.get("message_id") == message.message_id:
                    message = replace(message, content_items=tuple(structured_user["content"]))
                structured_user = None
                history.append(message)
                saw_input = True
            continue

        if item_type != "response_item" or not isinstance(payload, dict):
            continue
        if payload.get("role") == "user":
            structured_user = payload if _structured_user_content(payload) else None
        if payload.get("type") == "agent_message":
            saw_input = True
        if not saw_input:
            continue

        _append_deserialized_response_item(
            history,
            payload,
            tool_names_by_call_id,
            include_user_messages=False,
            record_id=entry["_record_offset"], timestamp=entry.get("timestamp"),
        )

    if not history:
        raise ValueError(f"No resumable history found in {rollout_path}")

    history = _drop_unmatched_tool_calls(history)
    if not history:
        raise ValueError(f"No resumable history found in {rollout_path}")

    turns = conversation_history_to_turns(history)
    first_prompt = next(("\n".join(message.text for message in turn["messages"])
                         for turn in turns if turn["messages"]), "")
    title = thread_name or shorten_title(first_prompt) or thread_id
    return {
        "session_id": session_id,
        "thread_id": thread_id,
        "title": title,
        "history": tuple(history),
        "turns": tuple(turns),
        "rollout_path": rollout_path,
    }


def read_rollout_history_page(rollout_path, before=None, limit=100):
    """Read a bounded page of conversation records in chronological order."""
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
        raise ValueError("limit must be between 1 and 200")
    if before is not None and (
        isinstance(before, bool) or not isinstance(before, int) or before < 0
    ):
        raise ValueError("before must be a non-negative record index")
    entries = deque(maxlen=limit + 1)
    index = 0
    for entry in _iter_rollout_entries(Path(rollout_path)):
        kind = entry.get("type")
        if kind not in {"response_item", "compacted"}:
            continue
        if before is not None and index >= before:
            break
        payload = entry["payload"]
        if kind == "compacted":
            payload = {"message": payload.get("message", "")}
        elif payload.get("type") == "message" and payload.get("role") == "user":
            payload.setdefault("name", "user")
        entries.append({"index": index, "type": kind, "payload": payload})
        index += 1
    if before is not None and before > index:
        raise ValueError("history cursor is beyond the current history")
    more = len(entries) > limit
    items = list(entries)[-limit:]
    return {
        "items": items,
        "next_before": items[0]["index"] if more else None,
    }


def load_display_history(
    rollout_path: "typing.Union[str, Path]",
    limit: "typing.Union[int, None]" = 80,
) -> "tuple":
    """Read recent complete display rows from the end of the rollout."""
    if limit is None:
        return conversation_history_to_turns(_iter_display_items(rollout_path))
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer or None")
    if limit == 0:
        return ()

    items = []
    oldest_turn_id = None
    remaining = limit + 1
    with closing(_iter_display_items(rollout_path, reverse=True)) as history:
        for item in history:
            items.append(item)
            if isinstance(item, dict):
                remaining -= 1
                oldest_turn_id = None
            elif not item.visible:
                continue
            else:
                if item.turn_id != oldest_turn_id or item.turn_id is None:
                    remaining -= 1
                oldest_turn_id = item.turn_id
            if remaining <= 0:
                turns = conversation_history_to_turns(reversed(items))
                if len(turns) > limit:
                    return turns[-limit:]
                remaining = limit - len(turns) + 1
    return conversation_history_to_turns(reversed(items))[-limit:]


def _user_message_from_event(payload, entry):
    item = UserMessage(
        text=str(payload.get("message", "")), name=payload.get("name", "user"),
    )
    inline = [{"audio_url": url} for url in payload.get("audio") or []]
    references = payload.get("audio_references") or []
    if inline or references:
        order = payload.get("audio_order") or []
        if (order and len(order) == len(inline) + len(references)
                and order.count("inline") == len(inline) and order.count("file") == len(references)
                and all("file_id" in ref for ref in references)):
            sources = {"inline": iter(inline), "file": iter(references)}
            references = [next(sources[kind]) for kind in order]
        elif not references:
            references = inline
        content = [{"type": "input_text", "text": item.text}] if item.text else []
        content.extend(dict(ref, type="input_audio") for ref in references)
        item = replace(item, text=item.text or "[Audio]", content_items=tuple(content))
    return restore_message_metadata(item, payload, entry["_record_offset"], entry.get("timestamp"))


def _iter_display_items(rollout_path, reverse=False):
    path = Path(rollout_path).expanduser().resolve()
    reader = _iter_rollout_entries_reverse if reverse else _iter_rollout_entries
    with closing(reader(path)) as entries:
        for entry in entries:
            item_type = entry.get("type")
            payload = entry.get("payload")
            if not isinstance(payload, dict):
                continue
            timestamp = entry.get("timestamp")
            if not isinstance(timestamp, str):
                timestamp = None
            if item_type == "compacted":
                yield {"type": "compacted", "id": "compaction-{0}".format(entry["_record_offset"])}
            elif item_type == "event_msg" and payload.get("type") == "user_message":
                yield _user_message_from_event(payload, entry)
            elif (
                item_type == "response_item"
                and (
                    payload.get("type") == "agent_message"
                    or (payload.get("type") == "message" and payload.get("role") == "assistant")
                )
            ):
                items = []
                _append_deserialized_response_item(
                    items, payload, {}, False, entry["_record_offset"], timestamp,
                )
                for item in items:
                    yield item


def _drop_unmatched_tool_calls(
    history: "typing.List[ConversationItem]",
) -> "typing.List[ConversationItem]":
    completed_call_ids = {
        item.call_id for item in history if isinstance(item, ToolResult)
    }
    # An interrupted call can precede later saved turns in an append-only rollout.
    # Omit only calls without results; subsequent history is still resumable.
    return [
        item
        for item in history
        if not isinstance(item, ToolCall) or item.call_id in completed_call_ids
    ]


def _latest_thread_names_by_id(codex_home: "Path") -> "typing.Dict[str, str]":
    index_path = codex_home / SESSION_INDEX_FILENAME
    if not index_path.exists():
        return {}

    names_by_id: "typing.Dict[str, str]" = {}
    with index_path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(entry, dict):
                continue
            thread_id = str(entry.get("id", "")).strip()
            thread_name = str(entry.get("thread_name", "")).strip()
            if thread_id and thread_name:
                names_by_id[thread_id] = thread_name
    return names_by_id


def _thread_id_from_rollout_path(path: "Path") -> "typing.Union[str, None]":
    stem = path.stem
    if len(stem) < 36:
        return None
    candidate = stem[-36:]
    return candidate if UUID_PATTERN.match(candidate) else None


def _extract_first_user_message_preview(
    rollout_path: "Path",
) -> "typing.Union[str, None]":
    for entry in _iter_rollout_entries(rollout_path):
        if entry.get("type") != "event_msg":
            continue
        payload = entry.get("payload")
        if not isinstance(payload, dict) or payload.get("type") != "user_message":
            continue
        message = str(payload.get("message", "")).strip()
        if message:
            return shorten_title(message, limit=72)
    return None


def _find_last_compacted_offset(
    rollout_path: "Path",
) -> "typing.Union[int, None]":
    """Find the latest recorder-format compact checkpoint."""

    file_size = rollout_path.stat().st_size
    if not file_size:
        return None

    with rollout_path.open("rb") as handle:
        mapped = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            marker_offset = mapped.rfind(COMPACTED_RECORD_MARKER)
            if marker_offset < 0:
                return None
            record_start = mapped.rfind(
                ROLLOUT_RECORD_PREFIX,
                0,
                marker_offset,
            )
            if record_start < 0:
                return None
            previous = record_start - 1
            while previous >= 0 and mapped[previous] in b" \t\r\n":
                previous -= 1
            if previous >= 0 and mapped[previous] != ord("}"):
                return None
            return record_start + 1
        finally:
            mapped.close()
    return None


def last_compaction_id(path):
    offset = _find_last_compacted_offset(Path(path))
    return "compaction-{0}".format(offset) if offset is not None else None


def _iter_rollout_entries(
    rollout_path: "Path",
    start_offset: "int" = 0,
) -> "typing.Iterable[typing.Dict[str, object]]":
    decoder = json.JSONDecoder()
    buffer = ""
    byte_offset = start_offset
    start = 0
    parsed_entries = 0

    with rollout_path.open("r", encoding="utf-8", errors="replace") as handle:
        if start_offset:
            handle.seek(start_offset)
        while True:
            chunk = handle.read(ROLLOUT_READ_CHUNK_SIZE)
            eof = not chunk
            if chunk:
                buffer += chunk

            while True:
                whitespace_start = start
                while start < len(buffer) and buffer[start].isspace():
                    start += 1
                byte_offset += len(buffer[whitespace_start:start].encode("utf-8"))
                if start >= len(buffer):
                    buffer = ""
                    start = 0
                    break
                try:
                    entry, end = decoder.raw_decode(buffer, start)
                except json.JSONDecodeError as exc:
                    if eof:
                        if parsed_entries > 0:
                            return
                        raise ValueError(
                            f"failed to parse rollout file {rollout_path}: {exc}"
                        ) from exc
                    if start:
                        buffer = buffer[start:]
                        start = 0
                    break
                record_offset = byte_offset
                byte_offset += len(buffer[start:end].encode("utf-8"))
                start = end
                if isinstance(entry, dict):
                    parsed_entries += 1
                    entry["_record_offset"] = record_offset
                    yield entry
                if start > ROLLOUT_READ_CHUNK_SIZE:
                    buffer = buffer[start:]
                    start = 0

            if eof:
                break

    if parsed_entries == 0:
        raise ValueError(f"no rollout entries found in {rollout_path}")


def _iter_rollout_entries_reverse(rollout_path):
    """Walk JSONL records backwards, including pretty-printed legacy records."""
    parsed_entries = 0
    with rollout_path.open("rb") as handle:
        if not rollout_path.stat().st_size:
            raise ValueError("no rollout entries found in {0}".format(rollout_path))
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            end = len(mapped)
            at_tail = True
            while end:
                start = mapped.rfind(b"\n{", 0, end)
                start = start + 1 if start >= 0 else 0
                text = mapped[start:end].decode("utf-8", errors="replace")
                try:
                    entry = json.loads(text)
                except json.JSONDecodeError as exc:
                    if not at_tail:
                        raise ValueError(
                            "failed to parse rollout file {0}: {1}".format(rollout_path, exc)
                        ) from exc
                else:
                    if isinstance(entry, dict):
                        leading = text[:len(text) - len(text.lstrip())]
                        entry["_record_offset"] = start + len(leading.encode("utf-8"))
                        parsed_entries += 1
                        yield entry
                end = start
                at_tail = False
    if not parsed_entries:
        raise ValueError("no rollout entries found in {0}".format(rollout_path))


def _structured_user_content(payload):
    content = payload.get("content")
    if isinstance(content, list) and content and all(isinstance(part, dict) for part in content):
        if any(part.get("type") in ("input_image", "input_audio") for part in content) or (
            len(content) > 1 and all(part.get("type") == "input_text" for part in content)
        ):
            return tuple(content)
    return None


def _compacted_payload(
    history: "typing.Iterable[ConversationItem]",
) -> "typing.Dict[str, object]":
    payload: "typing.Dict[str, object]" = {"replacement_history": []}
    for item in history:
        serialized = serialize_history_item(item)
        if isinstance(serialized, dict):
            payload["replacement_history"].append(serialized)
        if isinstance(item, ContextMessage) and item.role == "user":
            payload["message"] = item.text
    return payload


def _deserialize_compacted_history(
    replacement_history: "typing.Iterable[object]",
    summary_message: "typing.Union[str, None]" = None,
    record_id: "object" = "checkpoint",
) -> "typing.List[ConversationItem]":
    history: "typing.List[ConversationItem]" = []
    tool_names_by_call_id: "typing.Dict[str, str]" = {}
    for index, payload in enumerate(replacement_history):
        if not isinstance(payload, dict):
            continue
        _append_deserialized_response_item(
            history,
            payload,
            tool_names_by_call_id,
            include_user_messages=True,
            record_id="{0}:{1}".format(record_id, index),
        )
    for index in range(len(history) - 1, -1, -1):
        item = history[index]
        if isinstance(item, UserMessage) and (
            item.text == summary_message
            or (summary_message is None and item.text.startswith(SUMMARY_PREFIX + "\n"))
        ):
            history[index] = ContextMessage(text=item.text, id=item.id)
            break
    return history


def _append_deserialized_response_item(
    history: "typing.List[ConversationItem]",
    payload: "typing.Dict[str, object]",
    tool_names_by_call_id: "typing.Dict[str, str]",
    include_user_messages: "bool",
    record_id: "object" = "",
    timestamp: "typing.Union[str, None]" = None,
) -> "None":
    response_item_type = str(payload.get("type", "")).strip()
    if response_item_type == "agent_message":
        history.append(restore_message_metadata(
            AgentMessage.from_response_item(payload), payload, record_id, timestamp,
        ))
        return
    if response_item_type == "message":
        role = str(payload.get("role", "")).strip()
        if role == "assistant":
            history.append(restore_message_metadata(
                AssistantMessage.from_response_item(payload), payload, record_id, timestamp,
            ))
            return
        if include_user_messages and role == "user":
            preview = []
            for part in payload.get("content") or []:
                if isinstance(part, dict):
                    if part.get("type") in ("input_text", "output_text"):
                        preview.append(str(part.get("text", "")))
                    elif part.get("type") == "input_image":
                        preview.append("[Image]")
                    elif part.get("type") == "input_audio":
                        preview.append("[Audio]")
            item = UserMessage(
                text="".join(preview), id=payload.get("id"), name=payload.get("name", "user"),
                content_items=_structured_user_content(payload),
            )
            history.append(
                restore_message_metadata(item, payload, record_id, timestamp)
            )
        return

    if response_item_type == "reasoning":
        history.append(ReasoningItem(payload=dict(payload)))
        return

    if response_item_type == "function_call":
        raw_arguments = payload.get("arguments", "{}")
        if isinstance(raw_arguments, str):
            try:
                arguments = json.loads(raw_arguments or "{}")
            except json.JSONDecodeError:
                return
        elif isinstance(raw_arguments, dict):
            arguments = dict(raw_arguments)
        else:
            return
        if not isinstance(arguments, dict):
            return
        call_id = str(payload.get("call_id", "")).strip()
        name = str(payload.get("name", "")).strip()
        if not call_id or not name:
            return
        namespace = payload.get("namespace")
        name = qualified_tool_name(name, namespace)
        history.append(
            ToolCall(
                call_id=call_id,
                name=name,
                arguments=arguments,
                id=payload.get("id"),
                raw_arguments=raw_arguments if isinstance(raw_arguments, str) else None,
                namespace=namespace,
                encrypted_function_args=deepcopy(payload.get("encrypted_function_args")),
            )
        )
        tool_names_by_call_id[call_id] = name
        return

    if response_item_type == "custom_tool_call":
        call_id = str(payload.get("call_id", "")).strip()
        name = str(payload.get("name", "")).strip()
        if not call_id or not name:
            return
        namespace = payload.get("namespace")
        name = qualified_tool_name(name, namespace)
        history.append(
            ToolCall(
                call_id=call_id,
                name=name,
                arguments=str(payload.get("input", "")),
                tool_type="custom",
                id=payload.get("id"),
                namespace=namespace,
                status=payload.get("status"),
            )
        )
        tool_names_by_call_id[call_id] = name
        return

    if response_item_type not in {"function_call_output", "custom_tool_call_output"}:
        return

    call_id = str(payload.get("call_id", "")).strip()
    if not call_id:
        return
    raw_output = payload.get("output", "")
    content_items = None
    if isinstance(raw_output, list) and all(
        isinstance(item, dict) for item in raw_output
    ):
        content_items = tuple(dict(item) for item in raw_output)
        output = json.dumps(raw_output, ensure_ascii=False)
    elif (
        isinstance(raw_output, (dict, list, str, int, float, bool))
        or raw_output is None
    ):
        output = raw_output
    else:
        output = str(raw_output)
    history.append(
        ToolResult(
            call_id=call_id,
            name=tool_names_by_call_id.get(call_id, ""),
            output=output,
            content_items=content_items,
            id=payload.get("id"),
            success=(
                payload.get("success")
                if isinstance(payload.get("success"), bool)
                else None
            ),
            tool_type=(
                "custom"
                if response_item_type == "custom_tool_call_output"
                else "function"
            ),
        )
    )


def rollout_path_for_session(codex_home: "Path", session_id: "str") -> "Path":
    now = datetime.now().astimezone()
    return (
        codex_home
        / "sessions"
        / now.strftime("%Y")
        / now.strftime("%m")
        / now.strftime("%d")
        / f"rollout-{now.strftime('%Y-%m-%dT%H-%M-%S')}-{session_id}.jsonl"
    )


def _timestamp_string() -> "str":
    return datetime.now().astimezone().isoformat(timespec="milliseconds")
