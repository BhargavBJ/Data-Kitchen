from pathlib import Path

import pandas as pd

TEXT_EXTENSIONS = (".txt", ".md", ".log")

def load_text(file_path):
    """One row per non-blank line."""
    content = Path(file_path).read_text(encoding="utf-8-sig", errors="replace")
    rows = [
        {"line_number": number, "text": line, "characters": len(line), "words": len(line.split())}
        for number, line in enumerate(content.splitlines(), start=1)
        if line.strip()
    ]
    return pd.DataFrame(rows, columns=["line_number", "text", "characters", "words"])
