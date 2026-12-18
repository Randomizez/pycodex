"""AGY file tools: read_file, write_file, edit_file."""

import base64
import difflib
import json
import os
from pathlib import Path
from types import MappingProxyType
import typing

from pycodex.protocol import JSONDict, JSONValue
from pycodex.tools.base_tool import StructuredToolOutput, ToolContext
from pycodex.utils.audio import MAX_AUDIO_BYTES, audio_mime

from . import AgyBaseTool, AgyToolError, AgyToolValidationError, json_type_name

MAX_READ_LINES = 800
MAX_READ_BYTES = 46080

_MISSING_TARGET_MSG = (
    "target content not found in the file; the Target must exactly match existing file text, including whitespace"
)

_IMAGE_MIME_BY_SUFFIX: "typing.Mapping[str, str]" = MappingProxyType(
    {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
)


def _require_absolute_path(raw_path: "object") -> "typing.Tuple[str, Path]":
    if not isinstance(raw_path, str) or not raw_path:
        raise AgyToolError("Path must be a non-empty string")
    if not os.path.isabs(raw_path):
        raise AgyToolError(
            f"declaring permissions: failed to parse path: {raw_path} must be an absolute path: path is not absolute"
        )
    return raw_path, Path(raw_path)


def _detect_image_mime(path: "Path", raw_bytes: "bytes") -> "typing.Optional[str]":
    suffix = path.suffix.lower()
    if suffix in _IMAGE_MIME_BY_SUFFIX:
        return _IMAGE_MIME_BY_SUFFIX[suffix]
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    return None


def _count_line_diff(original: "str", updated: "str") -> "typing.Tuple[int, int]":
    orig_lines = original.splitlines(keepends=True)
    new_lines = updated.splitlines(keepends=True)
    prefix = 0
    min_len = min(len(orig_lines), len(new_lines))
    while prefix < min_len and orig_lines[prefix] == new_lines[prefix]:
        prefix += 1
    orig_end = len(orig_lines)
    new_end = len(new_lines)
    while (
        orig_end > prefix
        and new_end > prefix
        and orig_lines[orig_end - 1] == new_lines[new_end - 1]
    ):
        orig_end -= 1
        new_end -= 1
    matcher = difflib.SequenceMatcher(
        None,
        orig_lines[prefix:orig_end],
        new_lines[prefix:new_end],
        autojunk=False,
    )
    added = 0
    removed = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace":
            removed += i2 - i1
            added += j2 - j1
        elif tag == "delete":
            removed += i2 - i1
        elif tag == "insert":
            added += j2 - j1
    return added, removed


class ReadFileTool(AgyBaseTool):
    """Implements AGY `read_file`."""

    async def run(
        self,
        context: "ToolContext",
        args: "JSONValue",
    ) -> "typing.Union[str, StructuredToolOutput]":
        params = self.require_dict_args(args)
        _raw_path, target = _require_absolute_path(params.get("Path"))
        if not target.exists():
            raise AgyToolError("file does not exist")
        if target.is_dir():
            raise AgyToolError("path is a directory, not a file")

        suffix = target.suffix.lower()
        is_audio = suffix in (".wav", ".mp3", ".m4a", ".ogg", ".webm")
        if is_audio and target.stat().st_size > MAX_AUDIO_BYTES:
            raise AgyToolError("audio file exceeds the 50 MiB limit")
        raw_bytes = target.read_bytes()
        if not raw_bytes:
            return "File is empty"

        mime_type = audio_mime("audio/" + suffix[1:]) if is_audio else _detect_image_mime(target, raw_bytes)
        if mime_type is not None:
            msg = f"Showing binary file of type {mime_type}"
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            kind = "audio" if is_audio else "image"
            return StructuredToolOutput(
                output=msg,
                content_items=(
                    {"type": "input_text", "text": msg},
                    {"type": f"input_{kind}", f"{kind}_url": f"data:{mime_type};base64,{b64}"},
                ),
                success=True,
            )

        text = raw_bytes.decode("utf-8", errors="replace")
        has_trailing_nl = text.endswith("\n")
        all_lines = (text[:-1] if has_trailing_nl else text).split("\n")
        total_lines = len(all_lines)
        if total_lines == 0:
            return "File is empty"

        raw_start = params.get("StartLine")
        raw_end = params.get("EndLine")
        raw_offset = params.get("ByteOffset")

        start_line = 1 if raw_start is None else int(raw_start)
        if start_line < 1:
            raise AgyToolError(f"invalid StartLine {start_line}: must be at least 1")

        if raw_end is not None:
            end_line = int(raw_end)
            if end_line < 1:
                raise AgyToolError(f"invalid EndLine {end_line}: must be at least 1")
            if start_line > end_line:
                raise AgyToolError(
                    f"invalid line range: StartLine {start_line} is greater than EndLine {end_line}"
                )
        else:
            end_line = total_lines

        byte_offset = 0 if raw_offset is None else int(raw_offset)
        if byte_offset < 0:
            raise AgyToolError(
                f"invalid ByteOffset {byte_offset}: must be non-negative"
            )

        clamped_start = min(start_line, total_lines)
        clamped_end = min(
            total_lines if raw_end is None else min(end_line, total_lines),
            clamped_start + MAX_READ_LINES - 1,
        )
        if clamped_end < clamped_start:
            clamped_end = clamped_start

        candidate_slice = all_lines[clamped_start - 1 : clamped_end]
        formatted_text = "\n".join(
            f"{clamped_start + idx}: {line}"
            for idx, line in enumerate(candidate_slice)
        )
        formatted_bytes = formatted_text.encode("utf-8")
        total_range_bytes = len(formatted_bytes)
        if byte_offset > total_range_bytes:
            raise AgyToolError(
                f"invalid ByteOffset: offset {byte_offset} is beyond the content length "
                f"({total_range_bytes} bytes) of lines {clamped_start}-{clamped_end}"
            )

        end_byte = min(total_range_bytes, byte_offset + MAX_READ_BYTES)
        if end_byte < total_range_bytes:
            while end_byte > byte_offset and (formatted_bytes[end_byte] & 0xC0) == 0x80:
                end_byte -= 1
        chunk_text = formatted_bytes[byte_offset:end_byte].decode("utf-8", errors="replace")
        no_nl_suffix = (
            "\n(no newline at end of file)"
            if (not has_trailing_nl and clamped_end == total_lines and end_byte == total_range_bytes)
            else ""
        )

        if end_byte < total_range_bytes:
            return (
                f"Partial read (lines {clamped_start}-{clamped_end} of {total_lines}). "
                f"Showing bytes {byte_offset}-{end_byte} of {total_range_bytes} in this line range, "
                f"truncated at the {MAX_READ_BYTES}-byte limit. "
                "To read the rest of this line range, call this tool again with the same StartLine "
                f"and EndLine and ByteOffset={end_byte}.\n{chunk_text}"
            )
        if byte_offset > 0:
            return (
                f"Partial read (lines {clamped_start}-{clamped_end} of {total_lines}). "
                f"Showing bytes {byte_offset}-{end_byte} of {total_range_bytes} in this line range.\n"
                f"{chunk_text}{no_nl_suffix}"
            )
        return f"Showing lines {clamped_start}-{clamped_end} of {total_lines}\n{chunk_text}{no_nl_suffix}"


class WriteFileTool(AgyBaseTool):
    """Implements AGY `write_file`."""

    async def run(
        self,
        context: "ToolContext",
        args: "JSONValue",
    ) -> "str":
        params = self.require_dict_args(args)
        extra_top = sorted(
            k for k in params if k not in ("Path", "Content", "Overwrite", "Append", "ArtifactMetadata")
        )
        if extra_top:
            joined = ", ".join(f"'{k}'" for k in extra_top)
            raise AgyToolValidationError(
                f"invalid arguments:\n- additional properties {joined} not allowed"
            )
        raw_path, target = _require_absolute_path(params.get("Path"))
        content = params.get("Content")
        if not isinstance(content, str):
            raise AgyToolError("Content must be a string")

        overwrite = bool(params.get("Overwrite", False))
        append = bool(params.get("Append", False))
        if overwrite and append:
            raise AgyToolError("Overwrite and Append cannot both be true")

        if target.exists():
            if target.is_dir():
                raise AgyToolError(f"{raw_path} is a directory, not a file")
            if not overwrite and not append:
                raise AgyToolError(
                    f"{raw_path} already exists. To overwrite it, retry with Overwrite=true. "
                    "To edit it, view its contents first and use a code edit tool. "
                    "Otherwise, choose a different file name"
                )

        target.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with target.open(mode, encoding="utf-8") as fh:
            fh.write(content)

        artifact_meta = params.get("ArtifactMetadata")
        if isinstance(artifact_meta, dict):
            sys_dir = target.parent / ".system_generated"
            if sys_dir.is_dir():
                meta_dir = sys_dir / "artifacts"
                meta_dir.mkdir(parents=True, exist_ok=True)
                (meta_dir / f"{target.name}.metadata.json").write_text(
                    json.dumps(artifact_meta, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

        return "Created file."


class EditFileTool(AgyBaseTool):
    """Implements AGY `edit_file` (single Target/Replacement and multi-edit Edits)."""

    async def run(
        self,
        context: "ToolContext",
        args: "JSONValue",
    ) -> "str":
        params = self.require_dict_args(args)
        extra_top = sorted(
            k for k in params if k not in ("Path", "Target", "Replacement", "Edits", "ArtifactMetadata")
        )
        if extra_top:
            joined = ", ".join(f"'{k}'" for k in extra_top)
            raise AgyToolValidationError(
                f"invalid arguments:\n- additional properties {joined} not allowed"
            )
        raw_path, target = _require_absolute_path(params.get("Path"))
        has_edits_key = "Edits" in params
        raw_edits = params.get("Edits")
        if has_edits_key and not isinstance(raw_edits, list):
            raise AgyToolValidationError(
                f"invalid arguments:\n- at '/Edits': got {json_type_name(raw_edits)}, want array"
            )

        has_target_key = "Target" in params
        target_str = params.get("Target")
        has_replacement_key = "Replacement" in params
        replacement_str = params.get("Replacement")
        if has_replacement_key and not isinstance(replacement_str, str):
            raise AgyToolValidationError(
                f"invalid arguments:\n- at '/Replacement': got {json_type_name(replacement_str)}, want string"
            )
        if has_target_key and not isinstance(target_str, str):
            raise AgyToolValidationError(
                f"invalid arguments:\n- at '/Target': got {json_type_name(target_str)}, want string"
            )
        has_edits = isinstance(raw_edits, list) and len(raw_edits) > 0
        has_single = (
            (isinstance(target_str, str) and target_str != "")
            or has_replacement_key
        )
        if has_edits and has_single:
            raise AgyToolError("set either Edits or Target and Replacement, not both")

        if not has_edits:
            if not isinstance(target_str, str) or target_str == "":
                raise AgyToolError("Target must not be empty")
            if not has_replacement_key:
                replacement_str = ""
            assert isinstance(replacement_str, str)

            if not target.exists():
                raise AgyToolError(
                    f"{raw_path} does not exist; the file may have been moved, renamed, or deleted"
                )
            if target.is_dir():
                raise AgyToolError(f"{raw_path} is a directory, not a file")

            original = target.read_text(encoding="utf-8")
            count = original.count(target_str)
            if count == 0:
                raise AgyToolError(_MISSING_TARGET_MSG)

            first_idx = original.index(target_str)
            start_line = original.count("\n", 0, first_idx) + 1
            updated = original.replace(target_str, replacement_str)
            added, removed = _count_line_diff(original, updated)
            target.write_text(updated, encoding="utf-8")

            plural = "" if count == 1 else "s"
            return (
                f"Made {count} replacement{plural} in {raw_path} starting at line {start_line} "
                f"(+{added}/-{removed} lines)."
            )

        assert isinstance(raw_edits, list)
        parsed_pairs: "typing.List[typing.Tuple[int, str, str]]" = []
        for idx0, entry in enumerate(raw_edits):
            edit_idx = idx0 + 1
            if not isinstance(entry, dict):
                raise AgyToolValidationError(
                    f"invalid arguments:\n- at '/Edits/{idx0}': got {json_type_name(entry)}, want object"
                )
            extra_edit_keys = sorted(k for k in entry if k not in ("Target", "Replacement"))
            if extra_edit_keys:
                joined = ", ".join(f"'{k}'" for k in extra_edit_keys)
                raise AgyToolValidationError(
                    f"invalid arguments:\n- at '/Edits/{idx0}': additional properties {joined} not allowed"
                )
            if "Target" not in entry:
                raise AgyToolValidationError(
                    f"invalid arguments:\n- at '/Edits/{idx0}': missing property 'Target'"
                )
            if "Replacement" not in entry:
                raise AgyToolValidationError(
                    f"invalid arguments:\n- at '/Edits/{idx0}': missing property 'Replacement'"
                )
            e_target = entry.get("Target")
            e_repl = entry.get("Replacement")
            if not isinstance(e_target, str):
                raise AgyToolValidationError(
                    f"invalid arguments:\n- at '/Edits/{idx0}/Target': got {json_type_name(e_target)}, want string"
                )
            if e_target == "":
                raise AgyToolValidationError(
                    f"invalid arguments:\n- at '/Edits/{idx0}/Target': minLength: got 0, want 1"
                )
            if not isinstance(e_repl, str):
                raise AgyToolValidationError(
                    f"invalid arguments:\n- at '/Edits/{idx0}/Replacement': got {json_type_name(e_repl)}, want string"
                )
            parsed_pairs.append((edit_idx, e_target, e_repl))

        if not target.exists():
            raise AgyToolError(
                f"{raw_path} does not exist; the file may have been moved, renamed, or deleted"
            )
        if target.is_dir():
            raise AgyToolError(f"{raw_path} is a directory, not a file")

        original = target.read_text(encoding="utf-8")
        errors: "typing.List[str]" = []
        seen_by_target: "typing.Dict[str, typing.Tuple[int, str]]" = {}
        unique_pairs: "typing.List[typing.Tuple[int, str, str]]" = []
        for edit_idx, e_target, e_repl in parsed_pairs:
            prev_pair = seen_by_target.get(e_target)
            if prev_pair is not None:
                first_idx, first_repl = prev_pair
                if e_repl == first_repl:
                    continue
                errors.append(
                    f"- edits {first_idx} and {edit_idx} have the same Target but different Replacements; keep one"
                )
                continue
            seen_by_target[e_target] = (edit_idx, e_repl)
            unique_pairs.append((edit_idx, e_target, e_repl))

        matches: "typing.List[typing.Tuple[int, int, int, str, str]]" = []
        for edit_idx, e_target, e_repl in unique_pairs:
            cursor = 0
            found_any = False
            while True:
                pos = original.find(e_target, cursor)
                if pos == -1:
                    break
                found_any = True
                end_pos = pos + len(e_target)
                matches.append((pos, end_pos, edit_idx, e_target, e_repl))
                cursor = end_pos
            if not found_any:
                errors.append(f"- edit {edit_idx}: {_MISSING_TARGET_MSG}")

        matches.sort(key=lambda item: (item[0], -item[1], item[2]))
        reported_overlaps: "typing.Set[typing.Tuple[int, int]]" = set()
        if matches:
            prev_start, prev_end, prev_idx, _, _ = matches[0]
            for cur_start, cur_end, cur_idx, _, _ in matches[1:]:
                if cur_start < prev_end:
                    pair_key = (min(prev_idx, cur_idx), max(prev_idx, cur_idx))
                    if pair_key not in reported_overlaps:
                        reported_overlaps.add(pair_key)
                        overlap_line = original.count("\n", 0, cur_start) + 1
                        if cur_end <= prev_end:
                            errors.append(
                                f"- edit {cur_idx}'s Target is inside edit {prev_idx}'s Target "
                                f"(line {overlap_line}); make edit {cur_idx}'s change in edit "
                                f"{prev_idx}'s Replacement and remove edit {cur_idx}"
                            )
                        else:
                            lo_idx, hi_idx = pair_key
                            errors.append(
                                f"- edits {lo_idx} and {hi_idx} overlap at line {overlap_line}; combine them into one edit"
                            )
                    if cur_end > prev_end:
                        prev_start, prev_end, prev_idx = cur_start, cur_end, cur_idx
                else:
                    prev_start, prev_end, prev_idx = cur_start, cur_end, cur_idx

        if errors:
            raise AgyToolError(
                "no edits were applied; fix these and send all the edits again:\n"
                + "\n".join(errors)
            )

        pieces: "typing.List[str]" = []
        cursor = 0
        for s_pos, e_pos, _e_idx, _e_target, e_repl in matches:
            pieces.append(original[cursor:s_pos])
            pieces.append(e_repl)
            cursor = e_pos
        pieces.append(original[cursor:])
        updated = "".join(pieces)
        added, removed = _count_line_diff(original, updated)
        target.write_text(updated, encoding="utf-8")

        n_edits = len(unique_pairs)
        n_repls = len(matches)
        e_plural = "" if n_edits == 1 else "s"
        r_plural = "" if n_repls == 1 else "s"
        return (
            f"Applied {n_edits} edit{e_plural} ({n_repls} replacement{r_plural}) in {raw_path} "
            f"(+{added}/-{removed} lines)."
        )
