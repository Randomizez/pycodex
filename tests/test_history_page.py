import json

from pycodex.protocol import AssistantMessage, ContextMessage, ToolCall, ToolResult, UserMessage
from pycodex.utils.session_persist import (
    SessionRolloutRecorder, load_resumed_session_path, read_rollout_history_page,
)
from tests.fakes import png_image_part, wav_audio_part


def test_legacy_user_message_defaults_name_without_rewriting_rollout(tmp_path):
    path = tmp_path / "legacy.jsonl"
    records = [
        {"type": "session_meta", "payload": {"id": "legacy"}},
        {"type": "response_item", "payload": UserMessage("legacy input").serialize()},
        {"type": "event_msg", "payload": {"type": "user_message", "message": "legacy input"}},
    ]
    original = "\n".join(json.dumps(record) for record in records)
    path.write_text(original, encoding="utf-8")
    assert read_rollout_history_page(path)["items"][0]["payload"]["name"] == "user"
    assert load_resumed_session_path(path)["history"][0].name == "user"
    assert path.read_text(encoding="utf-8") == original


def test_native_user_event_preserves_order_of_file_and_inline_audio(tmp_path):
    path = tmp_path / "audio.jsonl"
    url = "data:audio/mpeg;base64,YWJj"
    payload = {"type": "user_message", "message": "compare", "audio": [url],
               "audio_references": [{"file_id": "clip"}], "audio_order": ["file", "inline"]}
    path.write_text(json.dumps({"type": "event_msg", "payload": payload}), encoding="utf-8")
    message = load_resumed_session_path(path)["history"][0]
    assert message.serialize()["content"] == [
        {"type": "input_text", "text": "compare"}, {"type": "input_audio", "file_id": "clip"},
        {"type": "input_audio", "audio_url": url},
    ]


def test_audio_content_survives_resume_and_compaction(tmp_path):
    path = tmp_path / "audio.jsonl"
    recorder = SessionRolloutRecorder.create(tmp_path, "test-session", tmp_path, "test", None, "", path)
    content = [{"type": "input_text", "text": "listen"}, wav_audio_part()]
    recorder.append_history_items([UserMessage.from_content(content)])
    history = load_resumed_session_path(path)["history"]
    assert history[0].serialize()["content"] == content
    recorder.append_compacted_history(history)
    assert load_resumed_session_path(path)["history"][0].serialize()["content"] == content


def test_user_images_survive_resume_and_checkpoint_in_order(tmp_path):
    path = tmp_path / "image.jsonl"
    recorder = SessionRolloutRecorder.create(tmp_path, "session", tmp_path, "test", None, "", path)
    image = png_image_part()
    mixed = [dict(image, detail="original"), {"type": "input_text", "text": "compare"},
             wav_audio_part(0.05), image]
    messages = [UserMessage.from_content([image]), UserMessage.from_content(mixed, name="Alice")]
    recorder.append_history_items(messages)
    for compact in (False, True):
        if compact:
            recorder.append_compacted_history(messages)
        restored = load_resumed_session_path(path)["history"]
        assert [msg.text for msg in restored] == ["[Image]", "[Image]compare[Audio][Image]"]
        assert [msg.serialize()["content"] for msg in restored] == [[image], mixed]
        assert restored[1].name == "Alice"
        assert restored[1].message_id == messages[1].message_id


def test_rollout_pagination_keeps_tools_and_pre_compaction_history(tmp_path):
    path = tmp_path / "history.jsonl"
    recorder = SessionRolloutRecorder.create(
        tmp_path, "test-session", tmp_path, "test", None, "", path,
    )
    history = [
        UserMessage("first", name="reviewer"), ToolCall("call-1", "echo", {"text": "value"}),
        ToolResult("call-1", "echo", "result"), AssistantMessage("answer"),
    ]
    recorder.append_history_items(history)
    recorder.append_compacted_history([ContextMessage("summary")])
    recorder.append_history_items([UserMessage("second"), AssistantMessage("last")])
    original = path.read_bytes()
    pages = []
    before = None
    while True:
        page = read_rollout_history_page(path, before, 2)
        pages.insert(0, page["items"])
        before = page["next_before"]
        if before is None:
            break
    items = [item for page in pages for item in page]
    assert len(items) == 7
    assert [item["index"] for item in items] == list(range(7))
    assert items[1]["payload"]["type"] == "function_call"
    assert items[0]["payload"]["name"] == "reviewer"
    assert items[2]["payload"]["type"] == "function_call_output"
    assert items[4] == {"index": 4, "type": "compacted", "payload": {"message": "summary"}}
    assert path.read_bytes() == original
