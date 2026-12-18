# 0.8.5 release notes

## Images and audio in Workspace prompts

- Send a single image or recording, or combine `input_text`, `input_image` and
  `input_audio` in any order. The same `prompt` array works in `POST api/sessions`,
  `POST api/session/message` and WebSocket `send` with both pycodex and pyagy.
- Gemini 4 receives images and recordings as native `inlineData`. Use base64
  data URLs in `image_url` and `audio_url`. WAV, MP3, M4A, Ogg and WebM user
  recordings pass through without FFmpeg. Each recording can be up to 50 MiB.
- Saved Workspace rollouts and pyagy session state retain the media and its
  position in the prompt. On resume, pyagy also keeps the original local time
  and model selection notice. Compaction sends media to the summarizing model.
- The pyagy `read_file` tool can return recordings. Duration checks for
  compressed tool audio still require FFmpeg.

See the [Workspace API example](https://github.com/Randomizez/pycodex/blob/v0.8.5/packages/pycodex-ws/workspace_server/WORKSPACE_API.md)
and [Gemini profile guide](https://github.com/Randomizez/pycodex/blob/v0.8.5/packages/pyagy/README.md#native-image-and-audio-input).

## Upgrade

Use the Python interpreter that runs the workspace server.

```sh
python -m pip install --upgrade pycodex-ws==0.8.5
```

This installs the matching versions of `python-codex` and `pyagy`. Restart the
workspace server to load the updated prompt parser. For a core-only installation,
run `python -m pip install --upgrade python-codex==0.8.5`.

See the [0.8.4 release notes](https://github.com/Randomizez/pycodex/blob/v0.8.4/docs/RELEASE_0.8.4.md)
for previous changes.
