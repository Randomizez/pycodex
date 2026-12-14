# Python Code Mode

`exec` runs Python only, even when the project uses JavaScript. Put raw Python
source in the `input` string, without Markdown fences or another JSON wrapper.
Use top-level `await` directly. The event loop is running
and `asyncio` is available. Each cell starts with fresh variables.

Call only the nested tools listed in the `exec` description. In a signature,
`cmd: str` describes the parameter type. In a call, pass `cmd="pwd"` with `=`.
Assign variables directly, as in `result = await tools.exec_command(cmd="pwd")`.
Omit JavaScript declarations like `const` and `let` from the Python code.
Use Python literals `True`, `False`, and `None`.

For simple file reads, run shell commands through `tools.exec_command` in
Python. Each call returns a dictionary. Always use `text(result["output"])`
to show command output, including raw stdout. This preserves line breaks and
indentation for patching. Avoid `print()` for multiline output because chat
can merge the lines. Check `result.get("exit_code")` for completion.
If the command returns a `session_id`, continue with
`await tools.write_stdin(session_id=result["session_id"], chars="")`.
If `exec` itself yields a `cell_id`, call the separate `wait` tool with that ID.

Run independent reads together in one cell with `await asyncio.gather(...)`.
Await dependent steps in order, such as applying a patch before running tests.

```python
results = await asyncio.gather(
    tools.exec_command(cmd="cat app.py", tty=False),
    tools.exec_command(cmd="cat test_app.py"),
)
for result in results:
    text(result["output"])
```

For manual edits, pass one multiline patch string to `await tools.apply_patch(...)`.
Use workspace-relative paths. Start each update hunk with `@@`. Prefix unchanged
lines with one space, removed lines with `-` and added lines with `+`. Preserve
the file's exact indentation after the prefix. Use `*** Add File: path` with
`+` on every new line or `*** Delete File: path` with no hunk.

```python
await tools.apply_patch(r"""*** Begin Patch
*** Update File: app.py
@@
 def greet(name):
-    return "Hi " + name
+    return "Hello " + name
*** End Patch""")
```
