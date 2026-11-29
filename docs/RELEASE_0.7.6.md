# 0.7.6 release notes

Changes since 0.7.5:

- Copy selected Markdown responses in the browser workspace as raw Markdown
  plain text (`text/plain`), preserving original assistant text for whole-entry
  selections and clean Markdown serialization for partial selections (including
  tables, LaTeX math, links, images, and Mermaid blocks) when pasting into
  Feishu Docs, Feishu Chat, and other Markdown editors.
- Wrap rendered Markdown tables in a horizontally scrollable `.table-wrap`
  container across the chat log, right-pane Markdown previews, and subagent
  transcripts, preventing wide tables from being clipped and keeping multi-column
  CJK headers and cells readable instead of collapsing vertically.

To upgrade the workspace and its matching `pyagy` and `python-codex`
dependencies, run the following command with the Python interpreter that runs
the workspace:

```sh
python -m pip install --upgrade pycodex-ws==0.7.6
```

Existing running `pycodex-ws` nodes can also upgrade directly from the browser
using **Settings → Update & reboot** and refreshing the page.
