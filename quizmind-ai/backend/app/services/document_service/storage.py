from __future__ import annotations

import os
from pathlib import Path
from pathlib import PureWindowsPath
import uuid

from fastapi import UploadFile


class PDFUploadTooLargeError(ValueError):
    """Raised when an uploaded PDF exceeds the configured size limit."""


def get_document_storage_root() -> Path:
    configured_root = os.getenv("DOCUMENT_STORAGE_DIR")
    if configured_root:
        return Path(configured_root).expanduser().resolve()
    return Path(__file__).resolve().parents[4] / "storage" / "documents"


def get_document_path(storage_key: str) -> Path:
    if (
        not storage_key
        or Path(storage_key).name != storage_key
        or PureWindowsPath(storage_key).name != storage_key
        or not storage_key.lower().endswith(".pdf")
    ):
        raise ValueError("Invalid document storage key.")
    return get_document_storage_root() / storage_key


def _max_upload_bytes() -> int:
    raw_value = os.getenv("MAX_PDF_UPLOAD_BYTES", str(25 * 1024 * 1024))
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise RuntimeError("MAX_PDF_UPLOAD_BYTES must be an integer.") from exc
    if value <= 0:
        raise RuntimeError("MAX_PDF_UPLOAD_BYTES must be positive.")
    return value


async def store_pdf_upload(upload: UploadFile) -> tuple[str, Path, int]:
    storage_root = get_document_storage_root()
    storage_root.mkdir(parents=True, exist_ok=True)

    storage_key = f"{uuid.uuid4().hex}.pdf"
    storage_path = storage_root / storage_key
    max_bytes = _max_upload_bytes()
    total_bytes = 0

    await upload.seek(0)
    try:
        with storage_path.open("xb") as destination:
            while True:
                data = await upload.read(1024 * 1024)
                if not data:
                    break
                total_bytes += len(data)
                if total_bytes > max_bytes:
                    raise PDFUploadTooLargeError(
                        f"PDF exceeds the configured {max_bytes}-byte upload limit."
                    )
                destination.write(data)
    except Exception:
        storage_path.unlink(missing_ok=True)
        raise

    return storage_key, storage_path, total_bytes
