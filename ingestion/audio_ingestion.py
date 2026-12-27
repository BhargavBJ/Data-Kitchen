import mutagen

from ingestion.media_files import describe_files

AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".aiff", ".aif", ".opus")

def _describe(file):
    audio = mutagen.File(file)
    if audio is None:
        raise ValueError("Unrecognised audio file")
    return {
        "duration_seconds": round(audio.info.length, 2),
        "sample_rate": getattr(audio.info, "sample_rate", None),
        "channels": getattr(audio.info, "channels", None),
        "bitrate": getattr(audio.info, "bitrate", None),
    }

def load_audio(path):
    return describe_files(path, AUDIO_EXTENSIONS, _describe)
