from pathlib import Path

import pandas as pd

def describe_files(path, extensions, describe):
    """Build a metadata table for one media file, or every matching file in a folder.

    A file that cannot be read still gets a row, with its details left empty.
    """
    path = Path(path)
    if path.is_dir():
        files = sorted(f for f in path.rglob("*") if f.is_file() and f.suffix.lower() in extensions)
    else:
        files = [path]

    rows = []
    for file in files:
        row = {"file_name": file.name, "format": file.suffix.lower().lstrip("."), "size_bytes": file.stat().st_size}
        try:
            row.update(describe(file))
        except Exception as error:  # decoders raise many unrelated exception types
            row["error"] = str(error) or type(error).__name__
        rows.append(row)
    return pd.DataFrame(rows)
