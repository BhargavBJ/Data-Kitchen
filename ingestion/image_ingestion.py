from PIL import Image

from ingestion.media_files import describe_files

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tif", ".tiff")

def _describe(file):
    with Image.open(file) as image:
        return {"width": image.width, "height": image.height, "color_mode": image.mode}

def load_images(path):
    return describe_files(path, IMAGE_EXTENSIONS, _describe)
