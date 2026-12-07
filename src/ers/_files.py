from pathlib import Path
from tempfile import NamedTemporaryFile


def write_text_atomically(path: Path, text: str) -> None:
    staged = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name.lstrip('.')}.tmp-",
            delete=False,
        ) as file:
            staged = Path(file.name)
            file.write(text)
        staged.replace(path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
