"""Workspace link parsing and Git document sources."""

import os
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote


class WorkspaceViewOpener:
    """Resolve a clicked file path or workspace URI without executing commands."""

    def __init__(self, views, cwd):
        self._views = views
        self._cwd = Path(cwd).resolve()

    def open(self, href, src_path=None):
        action, options = self._parse_link(href)
        line = options.get("line")
        if line is not None:
            if not re.fullmatch(r"[1-9][0-9]*", line):
                raise ValueError("line must be a positive integer")
            line = int(line)
        side = options.get("side", "right")
        if action == "file":
            kind = "file"
            path = options["path"]
            if src_path is not None:
                if not isinstance(src_path, str):
                    raise ValueError("src_path must be a file path")
                path = Path(src_path).parent / path
            references = [self._file_reference(path)]
        elif action == "git-file":
            kind = "file"
            references = [self._git_object_reference(options["target"])]
        elif action == "diff":
            kind = "diff"
            references = [
                self._file_reference(options[name]) for name in ("left", "right")
            ]
        else:
            kind = "diff"
            left = self._git_object_reference(options["left"])
            if "right" in options:
                right = self._git_object_reference(options["right"])
            else:
                source = left["git_source"]
                right = self._file_reference(
                    Path(source["repository"]) / source["path"],
                    source["path"], working_tree=True,
                )
            references = [left, right]
        selection = None
        allow_missing = action == "git-diff"
        selected_document = None
        if line is not None:
            selection = {"document": 0 if kind == "file" or side == "left" else 1, "line": line}
            selected_document = self._read_reference(
                references[selection["document"]], kind == "file", allow_missing
            )
            if "text" not in selected_document or selected_document.get("missing"):
                raise ValueError("line selection requires an existing text file")
            text = selected_document["text"].replace("\r\n", "\n").replace("\r", "\n")
            if selection["line"] > text.count("\n") + 1:
                raise ValueError("line {0} is outside the file".format(selection["line"]))
        elif "anchor" in options:
            selection = {"anchor": options["anchor"]}
        existing = self._views.select(
            {"kind": kind, "documents": references}, selection
        )
        if existing is not None:
            return self._views.get(existing["id"])
        documents = [
            selected_document if selected_document is not None and selection["document"] == index
            else self._read_reference(reference, kind == "file", allow_missing)
            for index, reference in enumerate(references)
        ]
        if kind == "diff" and all(document.get("missing") for document in documents):
            raise ValueError("file is absent on both sides of the comparison")
        view = self._views.add({"kind": kind, "documents": documents}, selection)
        return self._views.get(view["id"])

    def _parse_link(self, href):
        if not isinstance(href, str) or not href or len(href) > 8192:
            raise ValueError("expected a file path or workspace URI (at most 8192 characters)")
        if href != href.strip() or any(
            ord(character) < 32 or ord(character) == 127 for character in href
        ):
            raise ValueError("surrounding whitespace and control characters are not allowed in workspace links")
        if re.search(r"%(?![0-9a-fA-F]{2})", href):
            raise ValueError("invalid percent encoding in workspace link")
        destination, separator, fragment = href.partition("#")
        if "?" in destination:
            raise ValueError("workspace links do not use query parameters; encode a literal ? as %3F")
        action, options = self._parse_destination(destination)
        if separator:
            pattern = r"[LR]-?[0-9]+" if action in ("diff", "git-diff") else r"L-?[0-9]+"
            if "line" in options:
                raise ValueError("specify the line only once")
            if re.fullmatch(pattern, fragment, re.IGNORECASE):
                options["line"] = fragment[1:]
                if action in ("diff", "git-diff"):
                    options["side"] = "left" if fragment[0].upper() == "L" else "right"
            elif action in ("file", "git-file") and destination.lower().endswith((".htm", ".html")):
                options["anchor"] = fragment
            else:
                raise ValueError("expected a line number fragment or an HTML section anchor")
        options = {
            key: unquote(value, encoding="utf-8", errors="strict")
            for key, value in options.items()
        }
        if any(ord(character) < 32 or ord(character) == 127
               for value in options.values() for character in value):
            raise ValueError("control characters are not allowed in workspace links")
        return action, options

    def _parse_destination(self, destination):
        if destination.lower().startswith("git:"):
            target = destination[4:]
            if not self._is_git_target(target):
                raise ValueError("expected git:REV:path")
            return "git-file", {"target": target}
        if destination.lower().startswith("diff:"):
            expression = destination[5:]
            # Parent-directory components are paths, not comparison separators.
            # Inspect the left boundary: the right endpoint may start with /.
            separator_pattern = r"(?<=[^/\\:.])\.\."
            separator = re.search(separator_pattern, expression)
            if separator is None:
                if not self._is_git_target(expression):
                    raise ValueError("expected diff:REV:path, diff:REV..REV:path or diff:left..right")
                return "git-diff", {"left": expression}
            left, right = expression[:separator.start()], expression[separator.end():]
            if not left or not right or re.search(separator_pattern, right):
                raise ValueError("expected two comparison endpoints; encode literal .. as %2E%2E")
            if self._is_git_target(right):
                if not self._is_git_target(left):
                    unused_revision, unused_separator, path = right.partition(":")
                    left += ":" + path
                return "git-diff", {"left": left, "right": right}
            if self._is_git_target(left) or left.startswith("//") or right.startswith("//"):
                raise ValueError("compare two local files or two Git objects")
            return "diff", {"left": left, "right": right}
        if re.match(
            r"^(?:https?|ftps?|mailto|tel|sms|javascript|vbscript|data|blob|about|file):",
            destination, re.IGNORECASE,
        ):
            raise ValueError("expected a local file path or workspace URI")
        path = destination
        options = {}
        name, separator, number = path.rpartition(":")
        if separator and re.fullmatch(r"-?[0-9]+", number):
            path, options["line"] = name, number
        if not path or path.startswith("//") or self._is_git_target(path):
            raise ValueError("expected a local file path or workspace URI")
        options["path"] = path
        return "file", options

    def _is_git_target(self, value):
        return ":" in value and not re.match(
            r"^[a-zA-Z]:(?:[/\\]|%2f|%5c)", value, re.IGNORECASE
        )

    def _file_reference(self, name, label=None, working_tree=False):
        return {
            "label": str(name if label is None else label).replace("\\", "/"),
            "source": {
                "path": os.path.abspath(str(self._cwd / name)),
                "working_tree": working_tree,
            },
        }

    def _git(self, arguments, stdout=subprocess.PIPE):
        result = subprocess.run(
            ["git", "--no-pager", "--literal-pathspecs"] + arguments,
            cwd=str(self._cwd),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=subprocess.PIPE,
            timeout=15,
        )
        if result.returncode:
            raise ValueError(
                result.stderr.decode("utf-8", errors="replace").strip()
                or "Git command failed"
            )
        return result.stdout

    def _read_reference(self, reference, allow_preview, allow_missing):
        if "source" in reference:
            source = reference["source"]
            return self._views.read_document(
                source["path"], reference["label"], allow_preview,
                source["working_tree"], allow_missing,
            )
        source = reference["git_source"]
        entry = self._git([
            "ls-tree", "--full-tree", "-z", source["revision"], "--", source["path"]
        ])
        if not entry:
            if not allow_missing:
                raise ValueError("Git file does not exist: " + reference["label"])
            return dict(reference, text="", missing=True)
        metadata, unused_path = entry.rstrip(b"\0").split(b"\t", 1)
        unused_mode, object_type, object_id = metadata.split()
        if object_type != b"blob":
            raise ValueError("Git path must identify a file: " + source["path"])
        object_id = object_id.decode("ascii")
        size = int(self._git(["cat-file", "-s", object_id]))
        if size > self._views.max_file_bytes:
            raise ValueError("file exceeds 10 MiB: " + reference["label"])
        document = self._views.decode_document(
            self._git(["cat-file", "blob", object_id]), reference["label"], allow_preview
        )
        document["git_source"] = source
        return document

    def _revision(self, revision):
        if not revision or revision.startswith("-") or ":" in revision or "\0" in revision:
            raise ValueError("expected a Git commit, branch, tag or tree")
        return (
            self._git([
                "rev-parse", "--verify", revision + "^{}"
            ])
            .decode("ascii")
            .strip()
        )

    def _git_reference(self, revision, resolved, root, path):
        label = revision if revision == resolved else "{0} ({1})".format(revision, resolved)
        return {
            "label": label + ":" + path,
            "git_source": {
                "repository": str(root),
                "revision": resolved,
                "path": path,
            },
        }

    def _git_object_reference(self, value):
        revision, separator, path = value.partition(":")
        if not separator or not revision or not path:
            raise ValueError("expected a Git revision:path")
        root = Path(
            self._git(["rev-parse", "--show-toplevel"])
            .decode("utf-8", errors="replace").strip()
        )
        resolved = self._revision(revision)
        directory = self._cwd if path.startswith(("./", "../")) else root
        absolute = Path(os.path.abspath(str(directory / path)))
        try:
            repo_path = absolute.relative_to(root).as_posix()
        except ValueError:
            raise ValueError("Git comparison path must be inside the repository")
        return self._git_reference(revision, resolved, root, repo_path)
