from pathlib import Path

from ingestion.audio_ingestion import AUDIO_EXTENSIONS, load_audio
from ingestion.csv_ingestion import CSV_EXTENSIONS, load_csv
from ingestion.image_ingestion import IMAGE_EXTENSIONS, load_images
from ingestion.kaggle_ingestion import load_kaggle
from ingestion.text_ingestion import TEXT_EXTENSIONS, load_text
from ingestion.video_ingestion import VIDEO_EXTENSIONS, load_video
from ingestion.xcel_ingestion import EXCEL_EXTENSIONS, load_excel

LOADERS = {
    extension: loader
    for extensions, loader in (
        (CSV_EXTENSIONS, load_csv),
        (EXCEL_EXTENSIONS, load_excel),
        (TEXT_EXTENSIONS, load_text),
        (IMAGE_EXTENSIONS, load_images),
        (AUDIO_EXTENSIONS, load_audio),
        (VIDEO_EXTENSIONS, load_video),
    )
    for extension in extensions
}


def get_dataset(source):
    """Load a file path, or `kaggle:owner/dataset`, into a DataFrame."""
    source = str(source)
    if source.startswith("kaggle:"):
        return load_kaggle(source[len("kaggle:"):])

    extension = Path(source).suffix.lower()
    if extension not in LOADERS:
        raise ValueError(f"Unsupported file type: {extension or '(no extension)'}")
    return LOADERS[extension](source)
