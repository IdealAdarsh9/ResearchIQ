import asyncio
import hashlib
from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile

from researchiq.core.config import settings
from researchiq.services.exceptions import FileTooLargeError, InvalidUploadError

CHUNK_SIZE = 1024 * 1024
MAGIC_BYTES = {".pdf": b"%PDF-", ".docx": b"PK\x03\x04", ".txt": b""}


@dataclass(frozen=True)
class StoredFile:
    path: Path
    sha256: str


def path_for(filename: str) -> Path:
    return settings.storage_dir / filename


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


async def save_upload(upload: UploadFile, filename: str) -> StoredFile:
    """Stream an upload to disk, enforcing size and file signature."""
    extension = Path(filename).suffix
    path = path_for(filename)
    path.parent.mkdir(parents=True, exist_ok=True)

    digest = hashlib.sha256()
    size = 0
    try:
        with path.open("xb") as target:
            while chunk := await upload.read(CHUNK_SIZE):
                if size == 0 and not chunk.startswith(MAGIC_BYTES[extension]):
                    raise InvalidUploadError(
                        "File content does not match its extension."
                    )
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise FileTooLargeError("File exceeds the upload size limit.")
                digest.update(chunk)
                await asyncio.to_thread(target.write, chunk)
        if size == 0:
            raise InvalidUploadError("Uploaded file is empty.")
    except BaseException:
        path.unlink(missing_ok=True)
        raise

    return StoredFile(path=path, sha256=digest.hexdigest())
