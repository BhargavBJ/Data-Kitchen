import json
import shutil
import subprocess

import mutagen

from ingestion.media_files import describe_files

VIDEO_EXTENSIONS = (".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm")

def _describe(file):
    # ffprobe (part of FFmpeg) gives full details; without it only MP4-style durations are read.
    if shutil.which("ffprobe"):
        output = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(file.resolve())],
            capture_output=True, text=True, check=True, timeout=60,
        ).stdout
        info = json.loads(output)
        video = next((s for s in info["streams"] if s["codec_type"] == "video"), {})
        duration = info["format"].get("duration")
        return {
            "duration_seconds": round(float(duration), 2) if duration else None,
            "width": video.get("width"),
            "height": video.get("height"),
            "codec": video.get("codec_name"),
        }

    video = mutagen.File(file)
    return {
        "duration_seconds": round(video.info.length, 2) if video else None,
        "width": None,
        "height": None,
        "codec": None,
    }

def load_video(path):
    return describe_files(path, VIDEO_EXTENSIONS, _describe)
