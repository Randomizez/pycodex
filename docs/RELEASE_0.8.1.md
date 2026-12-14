# 0.8.1 release notes

- **Step-5 uses Python Code Mode by default.** The built-in instructions show
  how to run independent tool calls in parallel, preserve multiline command
  output and apply patches. To keep direct tool calls, set `code_mode_only = false`
  in the `step-5` profile. For `step-5-preview` and other built-in Step models,
  set `code_mode_only = true` to enable Python Code Mode.
- **Chat Completions backends receive the selected reasoning effort.** The
  Responses adapter sends `reasoning.effort` as the top-level `reasoning_effort`
  field. It forwards the value as supplied and omits the field when no effort
  is set. Supported values depend on the backend.

Upgrading from PyPI version 0.7.13 also brings GPT-6.3-Astra support, audio
input and the `pyagy` updates for Antigravity CLI 1.5.30.
[0.8.0 release notes](https://github.com/Randomizez/pycodex/blob/v0.8.0/docs/RELEASE_0.8.0.md)

## Upgrade

To upgrade the browser workspace and its matching `python-codex` and `pyagy`
dependencies, run

```sh
python -m pip install --upgrade pycodex-ws==0.8.1
```

For a core-only installation, run

```sh
python -m pip install --upgrade python-codex==0.8.1
```
