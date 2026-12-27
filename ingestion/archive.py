import zipfile

MAX_UNPACKED = 2 * 1024 * 1024 * 1024


def unzip(archive, folder):
    try:
        with zipfile.ZipFile(archive) as content:
            if sum(item.file_size for item in content.infolist()) > MAX_UNPACKED:
                raise ValueError("The archive is too large to unpack")
            content.extractall(folder)  # zipfile strips absolute paths and '..'
    except (zipfile.BadZipFile, RuntimeError):  # RuntimeError: password protected
        raise ValueError("The zip file is damaged or password protected") from None
