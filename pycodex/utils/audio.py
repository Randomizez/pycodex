"""Inline Responses audio validation, duration estimates and Chat encoding."""

import base64
import binascii
import io
import math
import subprocess
import tempfile
import wave
from pathlib import Path


MAX_AUDIO_BYTES = 50 * 1024 * 1024
MAX_AUDIO_SECONDS = 20 * 60


def audio_mime(value):
    for canonical, aliases in (
        ("audio/wav", ("audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave")),
        ("audio/mpeg", ("audio/mpeg", "audio/mp3")),
        ("audio/mp4", ("audio/mp4", "audio/m4a", "audio/x-m4a")),
        ("audio/webm", ("audio/webm",)),
        ("audio/ogg", ("audio/ogg",)),
    ):
        if value.lower() in aliases:
            return canonical
    raise ValueError(
        "audio content omitted because its format is not supported; use wav, mp3, m4a, webm, or ogg"
    )


def read_audio_url(url):
    if not isinstance(url, str):
        raise ValueError("audio_url must be a base64 data URL")
    header, separator, encoded = url.partition(",")
    fields = header.lower().split(";")
    if not separator or not fields[0].startswith("data:") or "base64" not in fields[1:] or not encoded:
        raise ValueError("audio_url must be a non-empty base64 data URL")
    mime = audio_mime(fields[0][5:])
    too_large = "audio content omitted because it exceeded the supported size limit; use a smaller audio file"
    if len(encoded) > ((MAX_AUDIO_BYTES + 2) // 3) * 4:
        raise ValueError(too_large)
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError("audio_url contains invalid base64")
    if len(data) > MAX_AUDIO_BYTES:
        raise ValueError(too_large)
    canonical = "data:{};base64".format(mime)
    return (url if header == canonical else canonical + "," + encoded), mime, data


def _run_ffmpeg(args, stdout):
    try:
        return subprocess.run(
            args, stdin=subprocess.DEVNULL, stdout=stdout, stderr=subprocess.DEVNULL,
            check=True, timeout=60,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def _mp4_duration(args):
    # MP4's final AAC packet can be shorter than a decoded frame. Read its
    # presentation timestamps and packet durations without counting codec padding.
    args += ["-c:a", "copy", "-f", "framecrc", "pipe:1"]
    numerator, denominator = 0, 1
    end = 0
    with tempfile.TemporaryFile() as packets:
        if _run_ffmpeg(args, packets) is None:
            return None
        packets.seek(0)
        for line in packets:
            if line.startswith(b"#tb 0:"):
                numerator, denominator = map(int, line.partition(b":")[2].split(b"/"))
            elif line.startswith(b"0,"):
                fields = line.split(b",", 4)
                if fields[2].strip().lstrip(b"-").isdigit() and fields[3].strip().isdigit():
                    end = max(end, int(fields[2]) + int(fields[3]))
        if not numerator or not end:
            return None
    return end * numerator / denominator


def _decode_audio(mime, data, encode_mp3=False):
    from imageio_ffmpeg import get_ffmpeg_exe

    demuxer = {
        "audio/wav": "wav", "audio/ogg": "ogg", "audio/webm": "matroska",
        "audio/mp4": "mov", "audio/mpeg": "mp3",
    }[mime]
    # M4A files may have their sample table at the end and require seekable input.
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / "input"
        source.write_bytes(data)
        target = Path(temp) / "output.mp3"
        args = [
            get_ffmpeg_exe(), "-nostdin", "-v", "error",
            "-threads", "1", "-protocol_whitelist", "file", "-f", demuxer, "-i", str(source),
            "-map", "0:a:0", "-t", str(MAX_AUDIO_SECONDS + 1),
        ]
        if mime == "audio/mp4" and not encode_mp3:
            return _mp4_duration(args), None
        args += ["-progress", "pipe:1", "-af", "asetpts=N/SR/TB"]
        if encode_mp3:
            args += ["-ac", "1", "-ar", "24000", "-b:a", "64k", str(target)]
        else:
            args += ["-f", "null", "-"]
        run = _run_ffmpeg(args, subprocess.PIPE)
        if run is None:
            return None, None
        # FFmpeg's progress field out_time_ms is in microseconds.
        seconds = None
        for line in run.stdout.splitlines():
            field, _, value = line.partition(b"=")
            if field == b"out_time_ms" and value.isdigit():
                seconds = int(value) / 1000000
        return seconds, target.read_bytes() if encode_mp3 else None


def tool_audio(part, remaining_tokens):
    if "file_id" in part:
        cost = 12000  # Unknown file duration reserves one full recording.
    else:
        url = part.get("audio_url")
        try:
            url, mime, data = read_audio_url(url)
        except ValueError as exc:
            return {"type": "input_text", "text": str(exc)}, 0
        seconds = None
        if mime == "audio/wav":
            try:
                with wave.open(io.BytesIO(data), "rb") as clip:
                    if clip.getframerate() > 0:
                        seconds = clip.getnframes() / clip.getframerate()
            except (wave.Error, EOFError):
                pass
        if seconds is None:
            seconds, _ = _decode_audio(mime, data)
        if seconds is not None and seconds < 0.025:
            reason = "Audio output omitted because the clip is shorter than 25 ms; use a longer clip."
            return {"type": "input_text", "text": reason}, 0
        if seconds is not None and seconds > MAX_AUDIO_SECONDS:
            return {"type": "input_text", "text": "Audio output omitted because it exceeds 20 minutes."}, 0
        cost = math.ceil(seconds * 10) if seconds is not None else (len(url) + 3) // 4
        part = {"type": "input_audio", "audio_url": url}
    if cost > remaining_tokens:
        return {"type": "input_text", "text": "[omitted 1 audio items ...]"}, 0
    return part, cost


def chat_audio(url, preserve_format=False):
    url, mime, data = read_audio_url(url)
    if preserve_format or mime in ("audio/wav", "audio/mpeg"):
        fmt = "mp3" if mime == "audio/mpeg" else mime.split("/", 1)[1]
        encoded = url.partition(",")[2]
    else:
        seconds, mp3 = _decode_audio(mime, data, encode_mp3=True)
        if not mp3 or seconds is None or seconds > MAX_AUDIO_SECONDS:
            raise ValueError("could not convert audio to a Chat Completions recording of at most 20 minutes")
        fmt, encoded = "mp3", base64.b64encode(mp3).decode("ascii")
    return {"type": "input_audio", "input_audio": {"format": fmt, "data": encoded}}
