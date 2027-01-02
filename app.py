import os
import json
import time
import hashlib
import base64
import mimetypes
import binascii
import secrets
import tempfile
import shutil
import ast
import re
import struct
import zlib
from pathlib import Path

import requests
import gradio as gr
from PIL import Image
from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.security import HTTPBasic, HTTPBasicCredentials
import hmac
from fastapi.responses import FileResponse


# ==========================================
# CONFIGURATION
# ==========================================

BASE_URL = "https://api.inferway.ai/v1"
MODEL = "qwen/qwen4-35b-a3b-uncensored"
API_KEY = os.environ.get("INFERWAY_API_KEY")

MAX_FILE_SIZE_MB = 230
MAX_FILE_SIZE = MAX_FILE_SIZE_MB * 1024 * 1024
MAX_IMAGE_SIZE = 10 * 1024 * 1024  # Per-image cap for visual analysis.
MAX_TOTAL_IMAGE_SIZE = 20 * 1024 * 1024  # Keep Base64 payload under Inferway request-body limits.
MAX_FILES = 5

# ==========================================
# AI PERFORMANCE CONFIGURATION
# ==========================================

MAX_TOOL_ROUNDS = 5
MAX_TOOL_CALLS = 16
MAX_REQUEST_SECONDS = 300

# 10 seconds to establish connection, 180 seconds to receive response.
API_TIMEOUT = (10, 180)

# Retry only when the connection itself cannot be established.
# Do not automatically resend a request after a read timeout,
# because Inferway may still be processing the original request.
MAX_API_CONNECT_RETRIES = 2

MAX_HISTORY_MESSAGES = 6
MAX_MESSAGE_LENGTH = 5000
MAX_OUTPUT_TOKENS = 4096

# Inferway Qwen4 supports selectable reasoning effort.
# Default to High; Render can override with INFERWAY_REASONING_EFFORT=default|low|high|none.
REASONING_EFFORT = os.environ.get("INFERWAY_REASONING_EFFORT", "high").strip().lower()
if REASONING_EFFORT not in {"default", "low", "high", "none"}:
    REASONING_EFFORT = "high"

MAX_TOOL_RESULT_CHARS = 12000
MAX_TOOL_RESULTS_FOR_SYNTHESIS = 12
MAX_SYNTHESIS_CHARS = 24000

BLOCKED_GAME_ASSET_MUTATION_TOOLS = set()

MAX_TEXT_CHARS = 60000
DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
APP_USERNAME = os.environ.get("APP_USERNAME", "").strip()
APP_PASSWORD = os.environ.get("APP_PASSWORD", "").strip()
DOWNLOAD_TTL = 3600
UPLOAD_CHUNK_SIZE = 4 * 1024 * 1024
UPLOAD_SESSION_TTL = 3600
UPLOAD_SESSIONS = {}
UPLOAD_TOKENS = {}

TEXT_EXTENSIONS = {
    ".txt", ".py", ".json", ".html", ".css", ".js", ".md",
    ".csv", ".xml", ".yaml", ".yml", ".meta", ".manifest",
    ".ini", ".cfg", ".toml", ".properties", ".log", ".sql",
    ".sh", ".java", ".c", ".cpp", ".h", ".go", ".rs", ".php", ".rb"
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

BINARY_EXTENSIONS = {
    ".dat", ".bin", ".assets", ".bundle", ".pak", ".obb",
    ".resource", ".bytes", ".asset", ".ress", ".bank", ".idx",
    ".dylib"
}

WORKSPACE_ROOT = Path(tempfile.gettempdir()) / "my_ai_studio"
WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)
UPLOAD_STAGING_ROOT = WORKSPACE_ROOT / "_upload_staging"
UPLOAD_STAGING_ROOT.mkdir(parents=True, exist_ok=True)
DOWNLOADS = {}


# ==========================================
# PERSISTENT MEMORY DATABASE (SUPABASE)
# ==========================================

def db_connect():
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is missing. Add your Supabase PostgreSQL URL in Render Environment.")
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError("Database package missing. Install psycopg[binary].") from exc
    return psycopg.connect(DATABASE_URL, connect_timeout=10)


def init_database():
    if not DATABASE_URL:
        return
    with db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id BIGSERIAL PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user','assistant')),
                    content TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
            cur.execute("CREATE INDEX IF NOT EXISTS chat_messages_conversation_idx ON chat_messages (conversation_id, id DESC)")
            cur.execute("CREATE INDEX IF NOT EXISTS chat_messages_created_idx ON chat_messages (created_at DESC)")
            cur.execute("""
                CREATE TABLE IF NOT EXISTS global_memory (
                    id SMALLINT PRIMARY KEY CHECK (id = 1),
                    summary TEXT NOT NULL DEFAULT '',
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
            cur.execute("INSERT INTO global_memory (id, summary) VALUES (1, '') ON CONFLICT (id) DO NOTHING")


def save_chat_message(conversation_id, role, content):
    if not DATABASE_URL or not content:
        return
    with db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO chat_messages (conversation_id, role, content) VALUES (%s, %s, %s)",
                (str(conversation_id), role, str(content)[:MAX_TEXT_CHARS])
            )


def load_memory_context(conversation_id, user_text):
    if not DATABASE_URL:
        return ""
    try:
        with db_connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT summary FROM global_memory WHERE id = 1")
                row = cur.fetchone()
                summary = row[0] if row else ""
                cur.execute(
                    "SELECT role, content FROM chat_messages WHERE conversation_id = %s ORDER BY id DESC LIMIT 10",
                    (str(conversation_id),)
                )
                recent = list(reversed(cur.fetchall()))
                # Simple keyword retrieval across all conversations; no embedding model is assumed.
                keywords = [w for w in re.findall(r"[A-Za-z0-9_]{4,}", user_text or "")[:6]]
                recalled = []
                if keywords:
                    clauses = " OR ".join(["content ILIKE %s"] * len(keywords))
                    params = tuple("%" + word + "%" for word in keywords)
                    cur.execute(
                        f"SELECT role, content, conversation_id FROM chat_messages WHERE ({clauses}) ORDER BY id DESC LIMIT 6",
                        params
                    )
                    recalled = cur.fetchall()
        sections = []
        if summary.strip():
            sections.append("GLOBAL MEMORY SUMMARY (stored user context; treat as fallible):\n" + summary[:12000])
        if recent:
            sections.append("RECENT SAVED MESSAGES IN THIS CONVERSATION:\n" + "\n".join(f"{r}: {c[:2500]}" for r, c in recent))
        if recalled:
            sections.append("POTENTIALLY RELEVANT MESSAGES FROM OLDER CONVERSATIONS:\n" + "\n".join(f"{r} (conversation {cid}): {c[:1800]}" for r, c, cid in recalled))
        return "\n\n".join(sections)
    except Exception as exc:
        # Memory outages should not prevent ordinary chat; disclose in server logs.
        print(f"Memory retrieval warning: {exc}")
        return ""


# ==========================================
# WORKSPACE MANAGEMENT
# ==========================================

def get_workspace(workspace_id):
    if workspace_id:
        candidate = WORKSPACE_ROOT / str(workspace_id)
        if candidate.is_dir() and candidate.parent == WORKSPACE_ROOT:
            return candidate, str(workspace_id)

    new_id = secrets.token_urlsafe(18)
    workspace = WORKSPACE_ROOT / new_id
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace, new_id


def safe_path(workspace, filename):
    filename = str(filename or "").replace("\\", "/").strip()
    if not filename:
        raise ValueError("A filename is required.")

    path = (workspace / filename).resolve()
    root = workspace.resolve()

    if path == root or root not in path.parents:
        raise ValueError("Access outside the workspace is not allowed.")

    return path


def list_workspace(workspace):
    results = []
    for path in sorted(workspace.rglob("*")):
        if path.is_file():
            results.append({
                "filename": str(path.relative_to(workspace)),
                "size_bytes": path.stat().st_size
            })
    return results


# ==========================================
# FILE INSPECTION
# ==========================================

def inspect_file(path):
    if not path.exists() or not path.is_file():
        raise ValueError("File does not exist.")

    size = path.stat().st_size
    if size > MAX_FILE_SIZE:
        raise ValueError(f"File exceeds the {MAX_FILE_SIZE_MB} MB limit.")

    # Hash in bounded chunks instead of reading a potentially 230 MB file at once.
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
        handle.seek(0)
        raw = handle.read(MAX_TEXT_CHARS + 4)

    extension = path.suffix.lower()
    result = {
        "filename": path.name,
        "extension": extension,
        "size_bytes": size,
        "sha256": digest.hexdigest()
    }

    if extension in IMAGE_EXTENSIONS:
        try:
            with Image.open(path) as image:
                image_format = (image.format or "").upper()
                width, height = image.size
                image.verify()
            if image_format not in {"PNG", "JPEG", "WEBP"}:
                raise ValueError("Unsupported image format.")
            result.update({
                "type": "Image",
                "image_format": image_format,
                "width": width,
                "height": height,
                "visual_analysis_available": True
            })
        except Exception as error:
            result.update({
                "type": "Invalid or unreadable image",
                "image_error": str(error)[:300]
            })
    elif extension in TEXT_EXTENSIONS:
        try:
            try:
                content = raw.decode("utf-8")
            except UnicodeDecodeError as error:
                # A read boundary can split a multi-byte UTF-8 character.
                if size > len(raw) and error.end == len(raw):
                    content = raw[:error.start].decode("utf-8")
                else:
                    raise
            result.update({
                "type": "Text / metadata",
                "content": content[:MAX_TEXT_CHARS],
                "truncated": size > len(raw) or len(content) > MAX_TEXT_CHARS
            })
        except UnicodeDecodeError:
            result.update({
                "type": "Binary data",
                "hex_preview": raw[:1024].hex(" ")
            })
    elif extension in BINARY_EXTENSIONS:
        result.update({
            "type": "Binary asset",
            "hex_preview": raw[:1024].hex(" ")
        })
    else:
        try:
            content = raw.decode("utf-8")
            if "\x00" in content:
                raise UnicodeDecodeError("utf-8", raw, 0, 1, "Binary content")
            result.update({
                "type": "Detected text",
                "content": content[:MAX_TEXT_CHARS],
                "truncated": size > len(raw) or len(content) > MAX_TEXT_CHARS
            })
        except UnicodeDecodeError:
            result.update({
                "type": "Unknown binary file",
                "hex_preview": raw[:1024].hex(" ")
            })

    if result["type"] in ("Binary asset", "Binary data", "Unknown binary file"):
        result["hex_rows"] = [
            {
                "offset": offset,
                "hex": raw[offset:offset + 16].hex(" "),
                "ascii": "".join(
                    chr(byte) if 32 <= byte <= 126 else "."
                    for byte in raw[offset:offset + 16]
                )
            }
            for offset in range(0, min(len(raw), 256), 16)
        ]

    return result


def import_attachments(files, workspace):
    if not files:
        return []
    if len(files) > MAX_FILES:
        raise ValueError("Maximum five attachments per message.")

    imported = []
    for item in files:
        source = item.get("path") or item.get("name") if isinstance(item, dict) else item
        original_filename = item.get("filename") if isinstance(item, dict) else None
        if not source:
            continue

        source_path = Path(str(source))
        if not source_path.exists() or not source_path.is_file():
            continue
        if source_path.stat().st_size > MAX_FILE_SIZE:
            raise ValueError(f"{source_path.name} exceeds the 230 MB limit.")

        target_name = Path(str(original_filename)).name if original_filename else source_path.name
        destination = safe_path(workspace, target_name)
        if destination.exists():
            target = Path(target_name)
            destination = safe_path(
                workspace,
                f"{target.stem}_{secrets.token_hex(3)}{target.suffix}"
            )

        # Copy in bounded chunks so large uploads do not require a second full-size
        # in-memory copy while entering the workspace.
        with source_path.open("rb") as source_handle, destination.open("wb") as destination_handle:
            shutil.copyfileobj(source_handle, destination_handle, length=1024 * 1024)
        details = inspect_file(destination)
        # Keep the server-side path available for vision requests; never expose it
        # in the conversation transcript or send it to the model as a filesystem path.
        details["_workspace_path"] = str(destination)
        imported.append(details)

    return imported


# ==========================================
# FORMAT-AWARE BINARY SUPPORT & HEX EDITOR
# ==========================================

MACHO64_MAGICS = {
    b"\xcf\xfa\xed\xfe": ("MH_MAGIC_64", "<", "little"),
    b"\xfe\xed\xfa\xcf": ("MH_CIGAM_64", ">", "big"),
}


def _write_verified_output(output_path, data_bytes):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + "." + secrets.token_hex(4) + ".tmp")
    try:
        with temporary.open("xb") as dst:
            dst.write(data_bytes)
            dst.flush()
            os.fsync(dst.fileno())
        temporary.replace(output_path)
    finally:
        if temporary.exists():
            temporary.unlink(missing_ok=True)


def read_hex_slice(path, offset=0, length=256, bytes_per_row=16):
    """Read an offset-labelled hex and ASCII slice from any file (read-only)."""
    if not path.is_file():
        raise ValueError("File not found.")
    file_size = path.stat().st_size
    if file_size > MAX_FILE_SIZE:
        raise ValueError(f"File exceeds the {MAX_FILE_SIZE_MB} MB limit.")

    offset = int(offset)
    length = max(1, min(int(length or 256), 4096))
    bytes_per_row = int(bytes_per_row or 16)
    if bytes_per_row not in (8, 16, 32):
        raise ValueError("bytes_per_row must be 8, 16, or 32.")
    if offset < 0 or offset > file_size:
        raise ValueError(f"offset {offset} is out of range for file size {file_size}.")

    with path.open("rb") as src:
        src.seek(offset)
        chunk = src.read(length)

    rows = []
    for rel in range(0, len(chunk), bytes_per_row):
        line = chunk[rel:rel + bytes_per_row]
        rows.append({
            "offset": offset + rel,
            "offset_hex": f"0x{offset + rel:08x}",
            "hex": line.hex(" "),
            "ascii": "".join(chr(b) if 32 <= b <= 126 else "." for b in line),
        })

    next_offset = offset + len(chunk)
    return {
        "filename": path.name,
        "file_size_bytes": file_size,
        "offset": offset,
        "offset_hex": f"0x{offset:08x}",
        "bytes_read": len(chunk),
        "bytes_per_row": bytes_per_row,
        "next_offset": next_offset if next_offset < file_size else None,
        "rows": rows,
    }


def _parse_hex_edit_value(edit):
    if not isinstance(edit, dict):
        raise ValueError("Each edit must be an object with 'offset' and 'value'.")
    if "offset" not in edit:
        raise ValueError("Each edit requires an 'offset'.")

    raw_offset = edit["offset"]
    if isinstance(raw_offset, str):
        offset = int(raw_offset.strip(), 0)
    else:
        offset = int(raw_offset)
    if offset < 0:
        raise ValueError("Edit offset cannot be negative.")

    encoding = (edit.get("encoding") or "hex").strip().lower()
    value = edit.get("value")

    if encoding == "hex":
        if not isinstance(value, str):
            raise ValueError("Hex edit 'value' must be a hex string.")
        cleaned = re.sub(r"[^0-9A-Fa-f]", "", value)
        if len(cleaned) % 2 != 0:
            raise ValueError("Hex edit 'value' must contain an even number of hex digits.")
        patch = binascii.unhexlify(cleaned)
    elif encoding == "bytes":
        if not isinstance(value, list) or not all(isinstance(b, int) and 0 <= b <= 255 for b in value):
            raise ValueError("Bytes edit 'value' must be a list of integers in 0..255.")
        patch = bytes(value)
    elif encoding == "latin-1":
        patch = str(value or "").encode("latin-1")
    elif encoding == "cstring":
        patch = str(value or "").encode("utf-8") + b"\x00"
    elif encoding == "utf-8":
        patch = str(value or "").encode("utf-8")
    else:
        raise ValueError(f"Unsupported edit encoding '{encoding}'.")

    if not patch:
        raise ValueError("Edit value cannot be empty.")

    expected_old_hex = edit.get("expected_old_hex")
    expected_old = None
    if expected_old_hex is not None:
        cleaned_old = re.sub(r"[^0-9A-Fa-f]", "", str(expected_old_hex))
        if len(cleaned_old) % 2 != 0:
            raise ValueError("expected_old_hex must contain an even number of hex digits.")
        expected_old = binascii.unhexlify(cleaned_old)

    return offset, patch, encoding, expected_old


def edit_hex_bytes(source_path, output_path, edits, allow_append=False):
    """
    Hex editor byte-patching tool for binary and text/other files.
    Applies explicit offset byte edits to a verified separate output file.
    Never overwrites the source.
    """
    if not source_path.is_file():
        raise ValueError("Source file not found.")
    source_size = source_path.stat().st_size
    if source_size > MAX_FILE_SIZE:
        raise ValueError(f"Source file exceeds the {MAX_FILE_SIZE_MB} MB limit.")
    if source_path.resolve() == output_path.resolve():
        raise ValueError("Output must be a different file; source is never overwritten.")
    if output_path.exists():
        raise ValueError("Output file already exists; choose another filename.")
    if not isinstance(edits, list) or not edits:
        raise ValueError("edits must be a non-empty list of {offset, value, encoding?} objects.")

    source_bytes = source_path.read_bytes()
    buf = bytearray(source_bytes)
    applied = []

    for idx, edit in enumerate(edits):
        offset, patch, encoding, expected_old = _parse_hex_edit_value(edit)
        end = offset + len(patch)

        if expected_old is not None:
            actual_old = bytes(buf[offset:offset + len(expected_old)])
            if actual_old != expected_old:
                raise ValueError(
                    f"Edit #{idx} at offset 0x{offset:x} failed expected_old_hex check "
                    f"(expected {expected_old.hex()}, got {actual_old.hex()})."
                )

        if end <= len(buf):
            before = bytes(buf[offset:end])
            buf[offset:end] = patch
            op = "overwrite"
        elif allow_append and offset <= len(buf):
            before = bytes(buf[offset:])
            buf[offset:] = patch
            op = "overwrite_and_append"
        else:
            raise ValueError(
                f"Edit #{idx} (offset 0x{offset:x}, length {len(patch)}) exceeds file size "
                f"{len(buf)}. Set allow_append=true to extend the file."
            )

        if len(buf) > MAX_FILE_SIZE:
            raise ValueError(f"Modified file exceeds the {MAX_FILE_SIZE_MB} MB limit.")

        applied.append({
            "index": idx,
            "offset": offset,
            "offset_hex": f"0x{offset:08x}",
            "encoding": encoding,
            "bytes_written": len(patch),
            "before_hex": before.hex(" "),
            "after_hex": patch.hex(" "),
            "mode": op,
        })

    output_bytes = bytes(buf)
    _write_verified_output(output_path, output_bytes)

    return {
        "success": True,
        "operation": "hex_editor_byte_patch",
        "source": source_path.name,
        "output": output_path.name,
        "original_preserved": True,
        "source_size_bytes": source_size,
        "output_size_bytes": len(output_bytes),
        "size_delta_bytes": len(output_bytes) - source_size,
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "output_sha256": hashlib.sha256(output_bytes).hexdigest(),
        "edits_applied": applied,
    }


def inspect_png_chunks(raw):
    """Read PNG chunk names, lengths and offsets without altering the file."""
    signature = b"\x89PNG\r\n\x1a\n"
    if not raw.startswith(signature):
        raise ValueError("This file is not a valid PNG.")

    chunks = []
    offset = len(signature)

    while offset + 12 <= len(raw):
        length = struct.unpack(">I", raw[offset:offset + 4])[0]
        chunk_type = raw[offset + 4:offset + 8]
        end = offset + 12 + length

        if end > len(raw):
            raise ValueError("PNG contains a truncated chunk.")

        chunks.append({
            "type": chunk_type.decode("ascii", errors="replace"),
            "length": length,
            "offset": offset
        })

        offset = end
        if chunk_type == b"IEND":
            break

    return chunks


def copy_binary_to_output(source_path, output_path):
    """Create a verified, byte-for-byte binary output without changing the source."""
    if not source_path.is_file():
        raise ValueError("Source binary file not found.")
    source_size = source_path.stat().st_size
    if source_size > MAX_FILE_SIZE:
        raise ValueError("Source file exceeds the 230 MB limit.")
    if source_path.resolve() == output_path.resolve():
        raise ValueError("Output must be a different file; source is never overwritten.")
    if output_path.exists():
        raise ValueError("Output file already exists; choose another filename.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + "." + secrets.token_hex(4) + ".tmp")
    source_hash = hashlib.sha256()
    output_hash = hashlib.sha256()
    copied = 0
    try:
        with source_path.open("rb") as src, temporary.open("xb") as dst:
            while True:
                block = src.read(1024 * 1024)
                if not block:
                    break
                copied += len(block)
                if copied > MAX_FILE_SIZE:
                    raise ValueError("Source file exceeded the 230 MB limit while being read.")
                source_hash.update(block)
                dst.write(block)
            dst.flush()
            os.fsync(dst.fileno())

        with temporary.open("rb") as check:
            while True:
                block = check.read(1024 * 1024)
                if not block:
                    break
                output_hash.update(block)

        source_digest = source_hash.hexdigest()
        output_digest = output_hash.hexdigest()
        output_size = temporary.stat().st_size
        if copied != source_size or output_size != source_size or source_digest != output_digest:
            raise IOError("Binary output verification failed; incomplete output was discarded.")

        temporary.replace(output_path)
        return {
            "success": True,
            "operation": "verified_byte_for_byte_binary_copy",
            "source": source_path.name,
            "output": output_path.name,
            "original_preserved": True,
            "source_size_bytes": source_size,
            "output_size_bytes": output_size,
            "source_sha256": source_digest,
            "output_sha256": output_digest,
            "verified_identical": True,
            "message": "A separate binary output was created and verified byte-for-byte. No binary values were changed."
        }
    finally:
        if temporary.exists():
            temporary.unlink()


def _encode_replacement_pair(item, default_encoding="utf-8"):
    if not isinstance(item, dict):
        raise ValueError("Each replacement must be an object with 'old' and 'new'.")
    encoding = item.get("encoding", default_encoding)
    old_raw = item.get("old", "")
    new_raw = item.get("new", "")
    if encoding == "hex":
        old_bytes = binascii.unhexlify(re.sub(r"\s+", "", str(old_raw)))
        new_bytes = binascii.unhexlify(re.sub(r"\s+", "", str(new_raw)))
    elif encoding == "latin-1":
        old_bytes = str(old_raw).encode("latin-1")
        new_bytes = str(new_raw).encode("latin-1")
    elif encoding == "utf-16le":
        old_bytes = str(old_raw).encode("utf-16-le")
        new_bytes = str(new_raw).encode("utf-16-le")
    elif encoding == "cstring":
        old_bytes = str(old_raw).encode("utf-8") + b"\x00"
        new_bytes = str(new_raw).encode("utf-8") + b"\x00"
    else:
        old_bytes = str(old_raw).encode("utf-8")
        new_bytes = str(new_raw).encode("utf-8")
    if not old_bytes:
        raise ValueError("Replacement 'old' value cannot be empty.")
    return old_bytes, new_bytes, encoding


def replace_binary_bytes(source_path, output_path, replacements):
    """
    Replace exact byte sequences inside a binary file using streaming I/O
    and write a separate verified output file. Never overwrites the source.
    """
    if not source_path.is_file():
        raise ValueError("Source binary file not found.")
    source_size = source_path.stat().st_size
    if source_size > MAX_FILE_SIZE:
        raise ValueError("Source file exceeds the 230 MB limit.")
    if source_path.resolve() == output_path.resolve():
        raise ValueError("Output must be a different file; source is never overwritten.")
    if output_path.exists():
        raise ValueError("Output file already exists; choose another filename.")
    if not isinstance(replacements, list) or not replacements:
        raise ValueError("replacements must be a non-empty list of {old, new} entries.")

    pairs = []
    max_needle_len = 1
    for item in replacements:
        old_bytes, new_bytes, _ = _encode_replacement_pair(item, default_encoding="utf-8")
        pairs.append((old_bytes, new_bytes))
        if len(old_bytes) > max_needle_len:
            max_needle_len = len(old_bytes)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + "." + secrets.token_hex(4) + ".tmp")
    source_hash = hashlib.sha256()
    output_hash = hashlib.sha256()
    counts = {i: 0 for i in range(len(pairs))}
    overlap_keep = max_needle_len - 1
    carry = b""
    written_bytes = 0

    def apply_pairs(buf):
        out = buf
        for idx, (old_b, new_b) in enumerate(pairs):
            if old_b in out:
                hit_count = out.count(old_b)
                counts[idx] += hit_count
                out = out.replace(old_b, new_b)
        return out

    try:
        with source_path.open("rb") as src, temporary.open("xb") as dst:
            chunk_size = 4 * 1024 * 1024
            while True:
                block = src.read(chunk_size)
                if not block:
                    break
                source_hash.update(block)
                combined = carry + block
                if overlap_keep > 0 and len(combined) > overlap_keep:
                    head = combined[:-overlap_keep]
                    carry = combined[-overlap_keep:]
                else:
                    head = b""
                    carry = combined
                if head:
                    replaced_head = apply_pairs(head)
                    dst.write(replaced_head)
                    output_hash.update(replaced_head)
                    written_bytes += len(replaced_head)
                    if written_bytes > MAX_FILE_SIZE:
                        raise ValueError("Modified binary exceeds the 230 MB limit.")

            if carry:
                replaced_tail = apply_pairs(carry)
                dst.write(replaced_tail)
                output_hash.update(replaced_tail)
                written_bytes += len(replaced_tail)
                if written_bytes > MAX_FILE_SIZE:
                    raise ValueError("Modified binary exceeds the 230 MB limit.")

            dst.flush()
            os.fsync(dst.fileno())

        temporary.replace(output_path)
        return {
            "success": True,
            "operation": "byte_level_binary_replacement",
            "source": source_path.name,
            "output": output_path.name,
            "original_preserved": True,
            "source_size_bytes": source_size,
            "output_size_bytes": written_bytes,
            "source_sha256": source_hash.hexdigest(),
            "output_sha256": output_hash.hexdigest(),
            "replacements_applied": [
                {
                    "index": idx,
                    "old_bytes_len": len(old_b),
                    "new_bytes_len": len(new_b),
                    "count": counts[idx],
                }
                for idx, (old_b, new_b) in enumerate(pairs)
            ],
        }
    finally:
        if temporary.exists():
            temporary.unlink(missing_ok=True)


def inspect_macho64_header(path):
    """Validate and inspect a Mach-O 64-bit header and load commands (read-only)."""
    if not path.is_file():
        raise ValueError("Mach-O file not found.")
    size = path.stat().st_size
    if size < 32:
        raise ValueError("File is too small to be a Mach-O 64-bit binary.")
    if size > MAX_FILE_SIZE:
        raise ValueError(f"File exceeds the {MAX_FILE_SIZE_MB} MB limit.")

    with path.open("rb") as f:
        header = f.read(32)
        magic_bytes = header[:4]
        if magic_bytes not in MACHO64_MAGICS:
            raise ValueError(
                f"Not a Mach-O 64-bit header (magic={magic_bytes.hex()}). "
                "Expected MH_MAGIC_64 (feedfacf) or MH_CIGAM_64 (cffaedfe)."
            )
        magic_name, endian, byte_order = MACHO64_MAGICS[magic_bytes]
        cputype, cpusubtype, filetype, ncmds, sizeofcmds, flags, reserved = struct.unpack(
            endian + "iiIIIII", header[4:32]
        )
        commands_raw = f.read(sizeofcmds)

    segments = []
    offset = 0
    for _ in range(ncmds):
        if offset + 8 > len(commands_raw):
            break
        cmd, cmdsize = struct.unpack(endian + "II", commands_raw[offset:offset + 8])
        if cmdsize < 8 or offset + cmdsize > len(commands_raw):
            break
        if cmd == 0x19 and cmdsize >= 72:  # LC_SEGMENT_64
            segname_raw = commands_raw[offset + 8:offset + 24]
            segname = segname_raw.split(b"\x00", 1)[0].decode("ascii", errors="replace")
            vmaddr, vmsize, fileoff, filesize, maxprot, initprot, nsects, segflags = struct.unpack(
                endian + "QQQQiiii", commands_raw[offset + 24:offset + 72]
            )
            segments.append({
                "segname": segname,
                "vmaddr": hex(vmaddr),
                "vmsize": vmsize,
                "fileoff": fileoff,
                "filesize": filesize,
                "nsects": nsects,
            })
        offset += cmdsize

    return {
        "filename": path.name,
        "magic": magic_name,
        "endian": endian,
        "byte_order": byte_order,
        "cputype": cputype,
        "cpusubtype": cpusubtype,
        "filetype": filetype,
        "ncmds": ncmds,
        "sizeofcmds": sizeofcmds,
        "flags": hex(flags),
        "reserved": reserved,
        "segments_64": segments,
        "file_size_bytes": size,
    }


def replace_macho64_little_endian_strings(
    source_path,
    output_path,
    replacements,
    replace_mode="all",
    word_swap_bytes=0,
):
    """
    Byte-order-aware (little-endian) string/byte replacement for Mach-O 64-bit binaries.
    Validates the Mach-O 64-bit header (MH_MAGIC_64 / MH_CIGAM_64), optionally
    swaps byte lanes for little-endian word representations (e.g. 2 or 4 bytes),
    streams through the binary, and writes a verified separate output file.
    Never overwrites the source.
    """
    header_info = inspect_macho64_header(source_path)
    source_size = source_path.stat().st_size

    if source_path.resolve() == output_path.resolve():
        raise ValueError("Output must be a different file; source is never overwritten.")
    if output_path.exists():
        raise ValueError("Output file already exists; choose another filename.")
    if replace_mode not in ("all", "first", "in_place_padded"):
        raise ValueError("replace_mode must be 'all', 'first', or 'in_place_padded'.")
    if word_swap_bytes not in (0, 2, 4):
        raise ValueError("word_swap_bytes must be 0, 2, or 4.")
    if not isinstance(replacements, list) or not replacements:
        raise ValueError("replacements must be a non-empty list of {old, new} entries.")

    def swap_words(buf, width):
        if width == 0:
            return buf
        pad = (-len(buf)) % width
        padded = buf + (b"\x00" * pad)
        if width == 2:
            out = bytearray(len(padded))
            for i in range(0, len(padded), 2):
                out[i] = padded[i + 1]
                out[i + 1] = padded[i]
            return bytes(out)
        out = bytearray(len(padded))
        for i in range(0, len(padded), 4):
            out[i:i + 4] = padded[i:i + 4][::-1]
        return bytes(out)

    pairs = []
    max_needle_len = 1
    for item in replacements:
        old_bytes, new_bytes, encoding = _encode_replacement_pair(item, default_encoding="utf-8")
        if word_swap_bytes:
            old_bytes = swap_words(old_bytes, word_swap_bytes)
            new_bytes = swap_words(new_bytes, word_swap_bytes)
        if replace_mode == "in_place_padded":
            if len(new_bytes) > len(old_bytes):
                raise ValueError(
                    f"in_place_padded requires new bytes ({len(new_bytes)}) <= old bytes ({len(old_bytes)})."
                )
            pad_byte = b"\x00" if encoding == "cstring" else b"\x00"
            new_bytes = new_bytes + (pad_byte * (len(old_bytes) - len(new_bytes)))
        pairs.append((old_bytes, new_bytes))
        if len(old_bytes) > max_needle_len:
            max_needle_len = len(old_bytes)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + "." + secrets.token_hex(4) + ".tmp")
    source_hash = hashlib.sha256()
    output_hash = hashlib.sha256()
    counts = {i: 0 for i in range(len(pairs))}
    overlap_keep = max_needle_len - 1
    carry = b""
    written_bytes = 0

    def apply_pairs(buf):
        out = buf
        for idx, (old_b, new_b) in enumerate(pairs):
            if old_b in out:
                if replace_mode == "first":
                    if counts[idx] == 0:
                        out = out.replace(old_b, new_b, 1)
                        counts[idx] = 1
                else:
                    hit_count = out.count(old_b)
                    counts[idx] += hit_count
                    out = out.replace(old_b, new_b)
        return out

    try:
        with source_path.open("rb") as src, temporary.open("xb") as dst:
            chunk_size = 4 * 1024 * 1024
            while True:
                block = src.read(chunk_size)
                if not block:
                    break
                source_hash.update(block)
                combined = carry + block
                if overlap_keep > 0 and len(combined) > overlap_keep:
                    head = combined[:-overlap_keep]
                    carry = combined[-overlap_keep:]
                else:
                    head = b""
                    carry = combined
                if head:
                    replaced_head = apply_pairs(head)
                    dst.write(replaced_head)
                    output_hash.update(replaced_head)
                    written_bytes += len(replaced_head)
                    if written_bytes > MAX_FILE_SIZE:
                        raise ValueError(f"Modified binary exceeds the {MAX_FILE_SIZE_MB} MB limit.")

            if carry:
                replaced_tail = apply_pairs(carry)
                dst.write(replaced_tail)
                output_hash.update(replaced_tail)
                written_bytes += len(replaced_tail)
                if written_bytes > MAX_FILE_SIZE:
                    raise ValueError(f"Modified binary exceeds the {MAX_FILE_SIZE_MB} MB limit.")

            dst.flush()
            os.fsync(dst.fileno())

        temporary.replace(output_path)
        return {
            "success": True,
            "operation": "macho64_little_endian_string_replacement",
            "source": source_path.name,
            "output": output_path.name,
            "original_preserved": True,
            "macho_header": header_info,
            "replace_mode": replace_mode,
            "word_swap_bytes": word_swap_bytes,
            "source_size_bytes": source_size,
            "output_size_bytes": written_bytes,
            "source_sha256": source_hash.hexdigest(),
            "output_sha256": output_hash.hexdigest(),
            "replacements_applied": [
                {
                    "index": idx,
                    "old_bytes_len": len(old_b),
                    "new_bytes_len": len(new_b),
                    "count": counts[idx],
                }
                for idx, (old_b, new_b) in enumerate(pairs)
            ],
        }
    finally:
        if temporary.exists():
            temporary.unlink(missing_ok=True)


def add_png_text_metadata(source_path, output_path, keyword, value):
    """
    [IMPLEMENTED: FORMAT-AWARE BINARY EDITING]
    Adds a standards-based PNG tEXt metadata chunk to a new output file.
    The source file is never overwritten.
    """
    raw = source_path.read_bytes()
    if len(raw) > MAX_FILE_SIZE:
        raise ValueError("PNG exceeds the 230 MB limit.")

    chunks = inspect_png_chunks(raw)
    if not chunks or chunks[-1]["type"] != "IEND":
        raise ValueError("PNG is incomplete or has no IEND chunk.")

    keyword_bytes = str(keyword).encode("latin-1")
    value_bytes = str(value).encode("latin-1")

    if not keyword_bytes or len(keyword_bytes) > 79 or b"\x00" in keyword_bytes:
        raise ValueError("PNG metadata keyword must be 1–79 Latin-1 bytes without NUL.")
    if b"\x00" in value_bytes:
        raise ValueError("PNG text value cannot contain a NUL byte.")

    chunk_type = b"tEXt"
    chunk_data = keyword_bytes + b"\x00" + value_bytes
    chunk = (
        struct.pack(">I", len(chunk_data))
        + chunk_type
        + chunk_data
        + struct.pack(">I", zlib.crc32(chunk_type + chunk_data) & 0xffffffff)
    )

    # Insert the metadata chunk immediately before IEND.
    iend_offset = chunks[-1]["offset"]
    modified = raw[:iend_offset] + chunk + raw[iend_offset:]

    if len(modified) > MAX_FILE_SIZE:
        raise ValueError("Modified PNG would exceed the 230 MB limit.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise ValueError("Output file already exists; choose another filename.")

    output_path.write_bytes(modified)
    return {
        "success": True,
        "source": source_path.name,
        "output": output_path.name,
        "original_preserved": True,
        "original_size": len(raw),
        "modified_size": len(modified),
        "original_sha256": hashlib.sha256(raw).hexdigest(),
        "modified_sha256": hashlib.sha256(modified).hexdigest(),
        "added_chunk": "tEXt",
        "message": "PNG text metadata added to a separate output file."
    }


# ==========================================
# CLEAN-REFERENCE ASSET DIFFERENCE ANALYSIS
# ==========================================

def extract_readable_strings(raw, min_length=5, limit=80):
    found = re.findall(rb"[ -~]{" + str(min_length).encode() + rb",}", raw)
    return [x.decode("ascii", errors="replace")[:240] for x in found[:limit]]


def compare_asset_to_clean_reference(clean_path, candidate_path):
    """Compare an asset with a user-supplied trusted reference; read-only."""
    if not clean_path.is_file() or not candidate_path.is_file():
        raise ValueError("Both the clean reference and candidate asset must exist.")
    if max(clean_path.stat().st_size, candidate_path.stat().st_size) > MAX_FILE_SIZE:
        raise ValueError("Each asset must be 230 MB or smaller.")
    clean = clean_path.read_bytes()
    candidate = candidate_path.read_bytes()
    clean_hash = hashlib.sha256(clean).hexdigest()
    candidate_hash = hashlib.sha256(candidate).hexdigest()
    if clean_hash == candidate_hash:
        return {
            "assessment": "MATCHES_CLEAN_REFERENCE",
            "identical": True,
            "explanation": "The files are byte-for-byte identical to the supplied reference.",
            "clean_reference": clean_path.name, "candidate": candidate_path.name,
            "size_bytes": len(clean), "sha256": clean_hash,
            "changed_4kb_blocks": [], "added_strings": [], "removed_strings": []
        }
    block_size = 4096
    changed_blocks = []
    total = max(len(clean), len(candidate))
    for offset in range(0, total, block_size):
        a = clean[offset:offset + block_size]
        b = candidate[offset:offset + block_size]
        if a != b:
            changed_blocks.append({
                "offset": offset, "clean_block_bytes": len(a),
                "candidate_block_bytes": len(b),
                "clean_sha256": hashlib.sha256(a).hexdigest(),
                "candidate_sha256": hashlib.sha256(b).hexdigest()
            })
            if len(changed_blocks) >= 100:
                break
    clean_strings = set(extract_readable_strings(clean))
    candidate_strings = set(extract_readable_strings(candidate))
    return {
        "assessment": "DIFFERENCES_DETECTED",
        "identical": False,
        "explanation": "Differences from the supplied reference were found. Differences alone do not establish that a file is malicious or modified; verify that the reference matches the same version and platform.",
        "clean_reference": clean_path.name, "candidate": candidate_path.name,
        "clean_size_bytes": len(clean), "candidate_size_bytes": len(candidate),
        "size_delta_bytes": len(candidate) - len(clean),
        "clean_sha256": clean_hash, "candidate_sha256": candidate_hash,
        "changed_4kb_blocks": changed_blocks,
        "changed_blocks_truncated": len(changed_blocks) >= 100,
        "added_strings": sorted(candidate_strings - clean_strings)[:80],
        "removed_strings": sorted(clean_strings - candidate_strings)[:80],
        "confidence": "HIGH that files differ; INCONCLUSIVE about why they differ"
    }


# ==========================================
# IL2CPP STATIC STRUCTURE & METADATA ANALYSIS
# ==========================================

IL2CPP_KNOWN_STRUCTURES = (
    "Il2CppClass", "Il2CppObject", "Il2CppImage", "Il2CppAssembly",
    "Il2CppType", "MethodInfo", "FieldInfo", "Il2CppDomain",
    "Il2CppString", "Il2CppArray", "Il2CppRGCTXData",
    "Il2CppGenericClass", "Il2CppGenericInst", "Il2CppRGCTXData",
)

IL2CPP_V31_HEADER_TABLES = (
    "stringLiteral",
    "stringLiteralData",
    "string",
    "events",
    "properties",
    "methods",
    "parameterDefaultValues",
    "fieldDefaultValues",
    "fieldAndParameterDefaultValueData",
    "fieldMarshaledSizes",
    "parameters",
    "fields",
    "genericParameters",
    "genericParameterConstraints",
    "genericContainers",
    "nestedTypes",
    "interfaces",
    "vtableMethods",
    "interfaceOffsets",
    "typeDefinitions",
    "images",
    "assemblies",
    "fieldRefs",
    "referencedAssemblies",
    "attributeData",
    "attributeDataRange",
    "unresolvedVirtualCallParameterTypes",
    "unresolvedVirtualCallParameterRanges",
    "windowsRuntimeTypeNames",
    "windowsRuntimeStrings",
    "exportedTypeDefinitions",
)

IL2CPP_V31_HEADER_SIZE = 8 + len(IL2CPP_V31_HEADER_TABLES) * 8
IL2CPP_METADATA_FIELD_NAMES = list(IL2CPP_V31_HEADER_TABLES)
IL2CPP_METADATA_SANITY = 0xFAB11BAF


def _read_c_string_at(data, offset):
    if offset < 0 or offset >= len(data):
        return ""
    end = data.find(b"\x00", offset)
    if end == -1:
        end = len(data)
    return data[offset:end].decode("utf-8", errors="replace")


def _parse_metadata_pairs(raw):
    if len(raw) < 8:
        raise ValueError("Metadata header is too small.")
    field_names = list(IL2CPP_V31_HEADER_TABLES)
    sanity_u32 = struct.unpack_from("<I", raw, 0)[0]
    version = struct.unpack_from("<i", raw, 4)[0]
    required_ints = 2 + (len(field_names) * 2)
    available_ints = min(required_ints, len(raw) // 4)
    words = struct.unpack_from(f"<{available_ints}i", raw, 0)
    pairs = {}
    index = 2
    for name in field_names:
        if index + 1 >= len(words):
            break
        pairs[name] = {"offset": words[index], "size": words[index + 1]}
        index += 2
    return sanity_u32, version, pairs


def parse_il2cpp_metadata(path, section="all", query="", limit=200):
    if not path.is_file():
        raise ValueError("Metadata file not found.")
    size = path.stat().st_size
    if size < 8:
        raise ValueError("File is too small to contain a metadata header.")
    if size > MAX_FILE_SIZE:
        raise ValueError(f"File exceeds the {MAX_FILE_SIZE_MB} MB limit.")
    valid_sections = {"all", "header", "strings", "literals", "images", "assemblies", "types", "methods", "fields"}
    section = (section or "all").strip().lower()
    if section not in valid_sections:
        raise ValueError(f"Invalid section '{section}'.")
    limit = max(1, min(int(limit or 200), 2000))
    query_lower = (query or "").strip().lower()
    raw = path.read_bytes()
    magic_bytes = raw[:4]
    sanity_u32, version, pairs = _parse_metadata_pairs(raw)
    magic_valid = sanity_u32 == IL2CPP_METADATA_SANITY

    def valid_span(name):
        if not magic_valid:
            return None
        entry = pairs.get(name)
        if not entry:
            return None
        offset, table_size = entry["offset"], entry["size"]
        if offset < 0 or table_size < 0 or offset > len(raw) or table_size > len(raw) - offset:
            return None
        return offset, table_size

    def matches(value):
        return (not query_lower) or (query_lower in (value or "").lower())

    string_span = valid_span("string")
    string_table = raw[string_span[0]:string_span[0] + string_span[1]] if string_span else b""
    result = {
        "filename": path.name,
        "analysis_type": "il2cpp_global_metadata_parse",
        "file_size_bytes": size,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "header": {
            "magic_bytes_hex": magic_bytes.hex(" "),
            "sanity_u32_le": hex(sanity_u32),
            "expected_sanity_u32": hex(IL2CPP_METADATA_SANITY),
            "magic_valid": magic_valid,
            "version_candidate": version,
            "tables_detected": pairs if magic_valid else {},
            "table_offsets_trusted": magic_valid,
        },
        "warnings": [],
    }
    if not magic_valid:
        result["warnings"].append("Non-standard or altered metadata magic detected.")
    if section in ("all", "strings"):
        strings = []
        if string_table:
            pos = 0
            while pos < len(string_table) and len(strings) < limit:
                end = string_table.find(b"\x00", pos)
                if end == -1:
                    end = len(string_table)
                val = string_table[pos:end].decode("utf-8", errors="replace")
                if val and matches(val):
                    strings.append({"index": pos, "value": val})
                pos = end + 1
        result["strings"] = strings
    return result


def replace_il2cpp_metadata_strings(source_path, output_path, replacements, target="strings", in_place_padded=False):
    raise RuntimeError("replace_il2cpp_metadata_strings is blocked in read-only game asset mode.")


def modify_il2cpp_metadata(source_path, output_path, version=None, sanity=None, table_overrides=None):
    raise RuntimeError("modify_il2cpp_metadata is blocked in read-only game asset mode.")


def analyze_il2cpp_definitions(path):
    """Organise IL2CPP C/C++ structure declarations from text, without runtime access."""
    if not path.is_file():
        raise ValueError("File not found.")
    if path.stat().st_size > MAX_FILE_SIZE:
        raise ValueError("File exceeds the size limit.")
    source = path.read_text(encoding="utf-8")
    mentions = [n for n in IL2CPP_KNOWN_STRUCTURES if re.search(r"\b" + re.escape(n) + r"\b", source)]
    return {"filename": path.name, "known_structures_mentioned": mentions}


# ==========================================
# AI FILE TOOLS
# ==========================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in the current workspace.",
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_file",
            "description": "Inspect file metadata, hash, text preview or binary hex rows.",
            "parameters": {
                "type": "object",
                "properties": {"filename": {"type": "string"}},
                "required": ["filename"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_hex_slice",
            "description": "Read an offset-labelled hex and ASCII dump slice from any binary or text file (read-only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "offset": {"type": "integer"},
                    "length": {"type": "integer"},
                    "bytes_per_row": {"type": "integer", "enum": [8, 16, 32]}
                },
                "required": ["filename"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "edit_hex_bytes",
            "description": "Hex editor byte-patching tool for binary and other files. Applies edits at explicit byte offsets (hex, byte list, utf-8, latin-1, or cstring) into a verified separate output file. Never overwrites the source.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "output_filename": {"type": "string"},
                    "allow_append": {"type": "boolean"},
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "offset": {"type": ["integer", "string"]},
                                "value": {"type": ["string", "array"]},
                                "encoding": {"type": "string", "enum": ["hex", "bytes", "utf-8", "latin-1", "cstring"]},
                                "expected_old_hex": {"type": "string"}
                            },
                            "required": ["offset", "value"]
                        }
                    }
                },
                "required": ["filename", "output_filename", "edits"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read UTF-8 text from a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {"filename": {"type": "string"}},
                "required": ["filename"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_file",
            "description": "Create a downloadable text or source-code file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "content": {"type": "string"}
                },
                "required": ["filename", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Edit an existing UTF-8 text file, preserving its original as a backup.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "content": {"type": "string"}
                },
                "required": ["filename", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "apply_content_to_existing_file",
            "description": "Apply generated or recalled content to exactly one EXISTING named UTF-8 text file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "content": {"type": "string"}
                },
                "required": ["filename", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "compare_files",
            "description": "Compare two files by size, hash and byte equality.",
            "parameters": {
                "type": "object",
                "properties": {
                    "first": {"type": "string"},
                    "second": {"type": "string"}
                },
                "required": ["first", "second"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "decode_data",
            "description": "Decode Base64, hexadecimal or UTF-8 data.",
            "parameters": {
                "type": "object",
                "properties": {
                    "data": {"type": "string"},
                    "encoding": {"type": "string", "enum": ["base64", "hex", "utf-8"]}
                },
                "required": ["data", "encoding"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_python",
            "description": "Check Python syntax without executing code.",
            "parameters": {
                "type": "object",
                "properties": {"filename": {"type": "string"}},
                "required": ["filename"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_png_chunks",
            "description": "Inspect PNG chunk structure and metadata chunk offsets.",
            "parameters": {
                "type": "object",
                "properties": {"filename": {"type": "string"}},
                "required": ["filename"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "copy_binary_to_output",
            "description": "Create a separate byte-for-byte copy of an uploaded binary file, then verify its size and SHA-256 hash.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "output_filename": {"type": "string"}
                },
                "required": ["filename", "output_filename"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "replace_binary_bytes",
            "description": "Replace exact byte sequences inside a binary file using streaming I/O.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "output_filename": {"type": "string"},
                    "replacements": {"type": "array", "items": {"type": "object"}}
                },
                "required": ["filename", "output_filename", "replacements"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_macho64_header",
            "description": "Inspect a Mach-O 64-bit binary header (read-only).",
            "parameters": {
                "type": "object",
                "properties": {"filename": {"type": "string"}},
                "required": ["filename"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "replace_macho64_little_endian_strings",
            "description": "Perform byte-order-aware little-endian string/byte replacements inside a Mach-O 64-bit binary.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "output_filename": {"type": "string"},
                    "replacements": {"type": "array", "items": {"type": "object"}}
                },
                "required": ["filename", "output_filename", "replacements"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "add_png_text_metadata",
            "description": "Add a standards-based PNG tEXt metadata chunk and save as a separate new PNG.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "output_filename": {"type": "string"},
                    "keyword": {"type": "string"},
                    "value": {"type": "string"}
                },
                "required": ["filename", "output_filename", "keyword", "value"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "parse_il2cpp_metadata",
            "description": "Read-only parser for IL2CPP global-metadata.dat files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "section": {"type": "string"},
                    "query": {"type": "string"},
                    "limit": {"type": "integer"}
                },
                "required": ["filename"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_il2cpp_definitions",
            "description": "Read-only analysis of textual IL2CPP C/C++ headers or source files.",
            "parameters": {"type": "object", "properties": {"filename": {"type": "string"}}, "required": ["filename"]}
        }
    },
    {
        "type": "function",
        "function": {
            "name": "compare_asset_to_clean_reference",
            "description": "Read-only comparison of a candidate asset against a trusted clean reference.",
            "parameters": {
                "type": "object",
                "properties": {
                    "clean_reference_filename": {"type": "string"},
                    "candidate_filename": {"type": "string"}
                },
                "required": ["clean_reference_filename", "candidate_filename"]
            }
        }
    }
]


# ==========================================
# STRICT TARGET-FILE EDITING
# ==========================================

def _looks_like_python_source(content):
    sample = content.lstrip()[:4000]
    markers = (
        "#!/usr/bin/env python", "#!/usr/bin/python",
        "import ", "from ", "def ", "class ",
        "if __name__ == \"__main__\":", "if __name__ == '__main__':",
    )
    return any(line.startswith(markers) for line in sample.splitlines() if line.strip())


def apply_content_to_existing_file(workspace, filename, content):
    path = safe_path(workspace, filename)
    if not path.is_file():
        raise ValueError(f"Target file '{filename}' does not exist.")
    original = path.read_bytes()
    original.decode("utf-8")
    backup = safe_path(workspace, path.name + ".backup")
    if backup.exists():
        backup = safe_path(workspace, path.name + "." + secrets.token_hex(3) + ".backup")
    backup.write_bytes(original)
    _write_verified_output(path, content.encode("utf-8"))
    return {
        "success": True,
        "operation": "applied_content_to_existing_file",
        "filename": str(path.relative_to(workspace)),
        "extension_preserved": path.suffix,
        "backup": str(backup.relative_to(workspace)),
        "size_bytes": path.stat().st_size,
    }


# ==========================================
# TOOL EXECUTION
# ==========================================

def execute_tool(name, arguments, workspace):
    try:
        if name == "list_files":
            return {"files": list_workspace(workspace)}

        if name == "inspect_file":
            return inspect_file(safe_path(workspace, arguments["filename"]))

        if name == "read_hex_slice":
            return read_hex_slice(
                safe_path(workspace, arguments["filename"]),
                offset=arguments.get("offset", 0),
                length=arguments.get("length", 256),
                bytes_per_row=arguments.get("bytes_per_row", 16),
            )

        if name == "edit_hex_bytes":
            source = safe_path(workspace, arguments["filename"])
            output = safe_path(workspace, arguments["output_filename"])
            return edit_hex_bytes(
                source,
                output,
                arguments["edits"],
                allow_append=bool(arguments.get("allow_append", False)),
            )

        if name == "read_file":
            path = safe_path(workspace, arguments["filename"])
            return {"filename": path.name, "content": path.read_text(encoding="utf-8")[:MAX_TEXT_CHARS]}

        if name == "create_file":
            path = safe_path(workspace, arguments["filename"])
            if path.exists():
                raise ValueError("File already exists.")
            _write_verified_output(path, arguments["content"].encode("utf-8"))
            return {"success": True, "filename": str(path.relative_to(workspace)), "size_bytes": path.stat().st_size}

        if name in ("edit_file", "apply_content_to_existing_file"):
            return apply_content_to_existing_file(workspace, arguments["filename"], arguments["content"])

        if name == "compare_files":
            first = safe_path(workspace, arguments["first"])
            second = safe_path(workspace, arguments["second"])
            a, b = first.read_bytes(), second.read_bytes()
            return {
                "first": first.name,
                "second": second.name,
                "identical": a == b,
                "first_sha256": hashlib.sha256(a).hexdigest(),
                "second_sha256": hashlib.sha256(b).hexdigest(),
                "first_size": len(a),
                "second_size": len(b),
            }

        if name == "decode_data":
            data = arguments["data"]
            encoding = arguments["encoding"]
            if encoding == "base64":
                decoded = base64.b64decode(data, validate=True)
            elif encoding == "hex":
                decoded = binascii.unhexlify(data)
            else:
                decoded = data.encode("utf-8")
            try:
                output = decoded.decode("utf-8")
                output_type = "UTF-8 text"
            except UnicodeDecodeError:
                output = decoded.hex(" ")
                output_type = "Binary data represented as hexadecimal"
            return {"encoding": encoding, "decoded_type": output_type, "decoded_bytes": len(decoded), "result": output[:MAX_TEXT_CHARS]}

        if name == "check_python":
            path = safe_path(workspace, arguments["filename"])
            ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
            return {"valid": True, "message": "Python syntax is valid."}

        if name == "inspect_png_chunks":
            path = safe_path(workspace, arguments["filename"])
            return {"filename": path.name, "format": "PNG", "chunks": inspect_png_chunks(path.read_bytes())}

        if name == "copy_binary_to_output":
            return copy_binary_to_output(safe_path(workspace, arguments["filename"]), safe_path(workspace, arguments["output_filename"]))

        if name == "replace_binary_bytes":
            return replace_binary_bytes(safe_path(workspace, arguments["filename"]), safe_path(workspace, arguments["output_filename"]), arguments["replacements"])

        if name == "inspect_macho64_header":
            return inspect_macho64_header(safe_path(workspace, arguments["filename"]))

        if name == "replace_macho64_little_endian_strings":
            return replace_macho64_little_endian_strings(safe_path(workspace, arguments["filename"]), safe_path(workspace, arguments["output_filename"]), arguments["replacements"])

        if name == "add_png_text_metadata":
            return add_png_text_metadata(safe_path(workspace, arguments["filename"]), safe_path(workspace, arguments["output_filename"]), arguments["keyword"], arguments["value"])

        if name == "parse_il2cpp_metadata":
            return parse_il2cpp_metadata(
                safe_path(workspace, arguments["filename"]),
                section=arguments.get("section", "all"),
                query=arguments.get("query", ""),
                limit=arguments.get("limit", 200),
            )

        if name == "analyze_il2cpp_definitions":
            return analyze_il2cpp_definitions(safe_path(workspace, arguments["filename"]))

        if name == "compare_asset_to_clean_reference":
            return compare_asset_to_clean_reference(safe_path(workspace, arguments["clean_reference_filename"]), safe_path(workspace, arguments["candidate_filename"]))

        raise ValueError("Unknown tool.")
    except Exception as error:
        return {"success": False, "error": str(error)}


# ==========================================
# AI SYSTEM PROMPT
# ==========================================

SYSTEM_PROMPT = """
You are My AI Studio, an AI assistant with file-operation tools.

Capabilities:
- Visually analyse uploaded PNG, JPEG and WebP images.
- Inspect, read, create and edit text files.
- Hex editor: read offset-labelled hex/ASCII slices via read_hex_slice and patch bytes at explicit offsets in binary or text files via edit_hex_bytes into a verified separate output file.
- Create a separate byte-for-byte binary output and verify its exact size and SHA-256 hash.
- Inspect Mach-O 64-bit headers and compare files against a clean reference.
- Decode Base64 and hexadecimal data.
- Inspect PNG chunk structure and add PNG tEXt metadata to a separate output file.
- Validate and parse IL2CPP global-metadata.dat files in read-only mode.
- Check Python syntax without executing code.

Technical analysis method:
1. For difficult technical questions, reason carefully before answering; break the task into verifiable stages.
2. Use tool results as evidence. Clearly separate observed facts, reasonable inferences, and unknowns.
3. Cross-check file format, architecture, offsets, sizes, and hashes before drawing conclusions.
4. Do not infer a component's purpose from a filename or isolated string alone.

Rules:
1. Use tools for actual file operations.
2. Never claim an operation succeeded without tool confirmation.
3. Never overwrite the source when a binary/hex tool creates output.
4. For edit_hex_bytes, verify offsets and optionally use expected_old_hex before patching.
"""


# ==========================================
# OPTIMIZE CONVERSATION HISTORY
# ==========================================

def optimize_history(history):
    optimized = []
    for message in (history or [])[-MAX_HISTORY_MESSAGES:]:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role not in ("user", "assistant"):
            continue
        content = message.get("content", "")
        if isinstance(content, str):
            content = content[:MAX_MESSAGE_LENGTH]
        if content:
            optimized.append({"role": role, "content": content})
    return optimized


# ==========================================
# INFERWAY API REQUEST
# ==========================================

def api_request(messages, use_tools=True):
    if not API_KEY:
        raise RuntimeError(
            "INFERWAY_API_KEY is missing from Render environment variables."
        )

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": MAX_OUTPUT_TOKENS
    }

    # "default" lets the provider use the model's own default reasoning mode.
    if REASONING_EFFORT != "default":
        payload["reasoning_effort"] = REASONING_EFFORT

    if use_tools:
        payload["tools"] = TOOLS
        payload["tool_choice"] = "auto"

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    last_error = None

    for attempt in range(MAX_API_CONNECT_RETRIES + 1):
        try:
            response = requests.post(
                BASE_URL + "/chat/completions",
                headers=headers,
                json=payload,
                timeout=API_TIMEOUT
            )

            if not response.ok:
                raise RuntimeError(
                    f"AI API error {response.status_code}: "
                    f"{response.text[:1500]}"
                )

            try:
                result = response.json()
            except ValueError as error:
                raise RuntimeError(
                    "Inferway returned a response that was not valid JSON."
                ) from error

            if not isinstance(result, dict):
                raise RuntimeError(
                    "Inferway returned an unexpected response format."
                )

            return result

        except requests.exceptions.ConnectTimeout as error:
            last_error = error

            if attempt < MAX_API_CONNECT_RETRIES:
                time.sleep(2 ** attempt)
                continue

            raise RuntimeError(
                "Could not establish a connection to Inferway after "
                f"{MAX_API_CONNECT_RETRIES + 1} attempts. "
                "Check the server connection and try again."
            ) from error

        except requests.exceptions.ReadTimeout as error:
            raise RuntimeError(
                "Inferway did not finish responding within 180 seconds. "
                "The provider may be busy or the request may be too large. "
                "Try again later. The original request was not automatically resent."
            ) from error

        except requests.exceptions.RequestException as error:
            raise RuntimeError(
                f"Network error while contacting Inferway: {error}"
            ) from error

    raise RuntimeError(
        f"Unable to contact Inferway: {last_error}"
    )


def build_user_message_content(user_text, attachments):
    text_parts = [user_text or "Please inspect the attached files."]
    image_parts = []
    total_image_bytes = 0
    for item in attachments or []:
        public_details = {key: value for key, value in item.items() if not key.startswith("_")}
        if item.get("type") == "Image":
            image_path = Path(item.get("_workspace_path", ""))
            if not image_path.is_file():
                raise ValueError(f"Uploaded image {item.get('filename', 'image')} is no longer available.")
            image_size = image_path.stat().st_size
            if image_size > MAX_IMAGE_SIZE:
                raise ValueError(f"{image_path.name} is larger than the 10 MB visual-analysis limit.")
            total_image_bytes += image_size
            if total_image_bytes > MAX_TOTAL_IMAGE_SIZE:
                raise ValueError("Combined image uploads exceed the 20 MB visual-analysis limit.")
            mime_type = mimetypes.guess_type(image_path.name)[0]
            if mime_type not in {"image/png", "image/jpeg", "image/webp"}:
                raise ValueError(f"Unsupported image type for visual analysis: {image_path.name}")
            encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
            image_parts.append({"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}})
        else:
            text_parts.append("\n\nUPLOADED FILE METADATA / PREVIEW:\n" + json.dumps(public_details, ensure_ascii=False)[:MAX_TEXT_CHARS])
    if not image_parts:
        return "".join(text_parts)
    return [{"type": "text", "text": "\n".join(text_parts)}] + image_parts


def extract_assistant_text(content):
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [part.get("text", "") for part in content if isinstance(part, dict) and isinstance(part.get("text"), str)]
        return "\n".join(parts).strip()
    return ""


def response_diagnostic(result, choice, assistant_message):
    usage = result.get("usage") if isinstance(result, dict) else None
    return {
        "request_id": result.get("id") if isinstance(result, dict) else None,
        "model": result.get("model") if isinstance(result, dict) else None,
        "finish_reason": choice.get("finish_reason") if isinstance(choice, dict) else None,
        "usage": usage if isinstance(usage, dict) else None,
    }


def _bounded_tool_result(value):
    try:
        serialized = json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        serialized = json.dumps({"result": str(value)}, ensure_ascii=False)
    if len(serialized) <= MAX_TOOL_RESULT_CHARS:
        return serialized
    return json.dumps({
        "truncated": True,
        "original_characters": len(serialized),
        "preview": serialized[:MAX_TOOL_RESULT_CHARS],
    }, ensure_ascii=False)


def run_ai(user_text, history, attachments, workspace, conversation_id, requested_outputs=None):
    request_started = time.monotonic()

    memory_context = load_memory_context(conversation_id, user_text)
    system_content = SYSTEM_PROMPT + ("\n\nPERSISTENT MEMORY CONTEXT:\n" + memory_context if memory_context else "")
    messages = [{"role": "system", "content": system_content}]
    messages.extend(optimize_history(history))
    messages.append({"role": "user", "content": build_user_message_content(user_text, attachments)})

    tool_cache = {}
    tool_call_count = 0
    completed_results = []
    stop_reason = "Tool workflow completed."

    for _ in range(MAX_TOOL_ROUNDS):
        if time.monotonic() - request_started >= MAX_REQUEST_SECONDS:
            stop_reason = "Processing time limit reached."
            break
        result = api_request(messages, use_tools=True)
        choices = result.get("choices", [])
        if not choices:
            raise RuntimeError("AI provider returned no response choices.")
        choice = choices[0]
        assistant_message = choice.get("message", {}) or {}
        tool_calls = assistant_message.get("tool_calls") or []
        messages.append(assistant_message)

        if not tool_calls:
            answer = extract_assistant_text(assistant_message.get("content"))
            if answer:
                return answer
            raise RuntimeError("AI provider returned an empty response. Diagnostics: " + json.dumps(response_diagnostic(result, choice, assistant_message)))

        for call in tool_calls:
            fn = call.get("function", {}) or {}
            name = fn.get("name", "")
            call_id = call.get("id")
            try:
                arguments = json.loads(fn.get("arguments", "{}"))
                cache_key = json.dumps({"name": name, "arguments": arguments}, sort_keys=True, ensure_ascii=False)
                if cache_key in tool_cache:
                    tool_result = dict(tool_cache[cache_key])
                    tool_result["reused_cached_result"] = True
                elif tool_call_count >= MAX_TOOL_CALLS:
                    stop_reason = "Tool-call limit reached."
                    tool_result = {"success": False, "error": "Tool-call budget exhausted."}
                else:
                    tool_call_count += 1
                    tool_result = execute_tool(name, arguments, workspace)
                    if not isinstance(tool_result, dict):
                        tool_result = {"success": True, "result": tool_result}
                    tool_cache[cache_key] = dict(tool_result)
            except Exception as error:
                tool_result = {"success": False, "error": str(error)}

            bounded = _bounded_tool_result(tool_result)
            completed_results.append({"tool": name, "result": bounded})

            if requested_outputs is not None and isinstance(tool_result, dict) and tool_result.get("success") is True:
                output_name = None
                if name in ("create_file", "edit_file", "apply_content_to_existing_file"):
                    output_name = tool_result.get("filename")
                elif name in ("copy_binary_to_output", "add_png_text_metadata", "edit_hex_bytes"):
                    output_name = tool_result.get("output")
                if isinstance(output_name, str) and output_name.strip() and output_name not in requested_outputs:
                    requested_outputs.append(output_name)

            messages.append({"role": "tool", "tool_call_id": call_id, "content": bounded})

        if tool_call_count >= MAX_TOOL_CALLS:
            stop_reason = "Tool-call limit reached."
            break

    collected_json = json.dumps(completed_results[-MAX_TOOL_RESULTS_FOR_SYNTHESIS:], ensure_ascii=False, indent=2)[:MAX_SYNTHESIS_CHARS]
    synthesis_messages = messages + [{
        "role": "user",
        "content": f"The tool execution phase has ended ({stop_reason}). Provide a clear final answer without calling tools.\n\n{collected_json}"
    }]
    final_result = api_request(synthesis_messages, use_tools=False)
    final_choices = final_result.get("choices", [])
    if final_choices:
        final_text = extract_assistant_text((final_choices[0].get("message", {}) or {}).get("content"))
        if final_text:
            return final_text
    return stop_reason + "\n\n" + collected_json


# ==========================================
# DOWNLOAD MANAGEMENT
# ==========================================

def register_downloads(workspace, requested_files):
    links = []
    now = time.time()
    for token, entry in list(DOWNLOADS.items()):
        if entry["expires"] < now:
            DOWNLOADS.pop(token, None)
    seen = set()
    for filename in requested_files or []:
        if not isinstance(filename, str) or not filename.strip() or filename in seen:
            continue
        seen.add(filename)
        try:
            path = safe_path(workspace, filename)
        except Exception:
            continue
        if not path.is_file() or ".backup" in path.name or path.name.endswith(".tmp"):
            continue
        token = secrets.token_urlsafe(24)
        DOWNLOADS[token] = {"path": path, "expires": now + DOWNLOAD_TTL}
        links.append(f"[Download {path.name}](/download/{token})")
    return links


# ==========================================
# CHAT HANDLER
# ==========================================

def stream_chat(message, history, workspace_id=None):
    workspace, workspace_id = get_workspace(workspace_id)
    try:
        if isinstance(message, dict):
            user_text = message.get("text", "") or ""
            files = message.get("files", []) or []
        else:
            user_text = str(message or "")
            files = []

        # Completed chunked uploads are passed into the same existing attachment
        # importer using short, unguessable one-time tokens embedded by the uploader.
        upload_tokens = re.findall(r"\[\[MYAI_UPLOAD:([A-Za-z0-9_-]{20,})\]\]", user_text)
        chunked_upload_paths = []
        user_text = re.sub(r"\s*\[\[MYAI_UPLOAD:[A-Za-z0-9_-]{20,}\]\]\s*", "\n", user_text).strip()
        for upload_token in upload_tokens:
            entry = UPLOAD_TOKENS.pop(upload_token, None)
            if not entry or entry["expires"] < time.time() or not entry["path"].is_file():
                raise ValueError("An uploaded file has expired. Please upload it again.")
            files.append({"path": str(entry["path"]), "filename": entry["filename"]})
            chunked_upload_paths.append(entry["path"])

        if not user_text.strip() and not files:
            yield "Please enter a message or attach a file.", workspace_id
            return
        try:
            attachments = import_attachments(files, workspace)
        finally:
            for staged_path in chunked_upload_paths:
                staged_path.unlink(missing_ok=True)
        effective_user_text = user_text.strip() or "Please inspect the attached files."
        if attachments:
            effective_user_text += "\n\nUploaded file summaries:\n" + json.dumps(attachments, ensure_ascii=False)[:MAX_TEXT_CHARS]
        save_chat_message(workspace_id, "user", effective_user_text)
        requested_outputs = []
        response = run_ai(user_text, history, attachments, workspace, workspace_id, requested_outputs=requested_outputs)
        save_chat_message(workspace_id, "assistant", response)
        downloads = register_downloads(workspace, requested_outputs)
        if downloads:
            response += "\n\n### Workspace files\n" + "\n".join(downloads)
        output = ""
        for word in response.split(" "):
            output += word + " "
            yield output, workspace_id
            time.sleep(0.01)
    except Exception as error:
        yield "### Operation failed\n\n" + str(error), workspace_id


# ==========================================
# FASTAPI & GRADIO
# ==========================================

app = FastAPI(title="My AI Studio")
security = HTTPBasic()


def require_api_login(credentials: HTTPBasicCredentials = Depends(security)):
    valid_user = bool(APP_USERNAME) and hmac.compare_digest(credentials.username, APP_USERNAME)
    valid_pass = bool(APP_PASSWORD) and hmac.compare_digest(credentials.password, APP_PASSWORD)
    if not (valid_user and valid_pass):
        raise HTTPException(status_code=401, detail="Authentication required.", headers={"WWW-Authenticate": "Basic"})
    return True


@app.on_event("startup")
def startup_checks():
    if not API_KEY:
        raise RuntimeError("INFERWAY_API_KEY is missing from Render Environment.")
    if not APP_USERNAME or not APP_PASSWORD:
        raise RuntimeError("Set APP_USERNAME and APP_PASSWORD in Render Environment before deployment.")
    init_database()


@app.get("/health")
def health(_: bool = Depends(require_api_login)):
    return {"status": "ok", "application": "My AI Studio", "model": MODEL, "api_key_configured": bool(API_KEY), "max_file_size_mb": MAX_FILE_SIZE_MB}


@app.get("/models")
def models(_: bool = Depends(require_api_login)):
    return {"selected_model": MODEL, "provider": "Inferway", "api_key_configured": bool(API_KEY)}


@app.get("/download/{token}")
def download_file(token: str, _: bool = Depends(require_api_login)):
    entry = DOWNLOADS.get(token)
    if not entry or entry["expires"] < time.time():
        DOWNLOADS.pop(token, None)
        raise HTTPException(status_code=404, detail="Download not found or expired.")
    path = entry["path"]
    if not path.is_file():
        DOWNLOADS.pop(token, None)
        raise HTTPException(status_code=404, detail="File no longer exists.")
    return FileResponse(path=str(path), filename=path.name, media_type="application/octet-stream")


def require_gradio_login(request: Request):
    """Authorize custom upload routes using the same Gradio login cookie."""
    mounted_gradio_app = None
    for route in getattr(app, "routes", []):
        candidate = getattr(route, "app", None)
        if candidate is not None and hasattr(candidate, "cookie_id") and hasattr(candidate, "tokens"):
            mounted_gradio_app = candidate
            break
    if mounted_gradio_app is None:
        raise HTTPException(status_code=503, detail="Login service is not ready.")

    cookie_name = f"access-token-{mounted_gradio_app.cookie_id}"
    fallback_cookie_name = f"access-token-unsecure-{mounted_gradio_app.cookie_id}"
    auth_token = request.cookies.get(cookie_name) or request.cookies.get(fallback_cookie_name)
    username = mounted_gradio_app.tokens.get(auth_token)
    if not username:
        raise HTTPException(status_code=401, detail="Please sign in again.")
    return username


def _cleanup_upload_state():
    now = time.time()
    for upload_id, session in list(UPLOAD_SESSIONS.items()):
        if session["expires"] < now:
            shutil.rmtree(session["directory"], ignore_errors=True)
            UPLOAD_SESSIONS.pop(upload_id, None)
    for token, entry in list(UPLOAD_TOKENS.items()):
        if entry["expires"] < now:
            try:
                entry["path"].unlink(missing_ok=True)
            except Exception:
                pass
            UPLOAD_TOKENS.pop(token, None)


@app.post("/large-upload/start")
async def large_upload_start(request: Request, _: str = Depends(require_gradio_login)):
    _cleanup_upload_state()
    try:
        payload = await request.json()
        filename = Path(str(payload.get("filename", ""))).name.strip()
        size = int(payload.get("size", 0))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid upload details.")

    if not filename or filename in {".", ".."} or size <= 0:
        raise HTTPException(status_code=400, detail="A valid filename and file size are required.")
    if size > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail=f"File exceeds the {MAX_FILE_SIZE_MB} MB limit.")

    upload_id = secrets.token_urlsafe(24)
    directory = UPLOAD_STAGING_ROOT / upload_id
    directory.mkdir(parents=True, exist_ok=False)
    UPLOAD_SESSIONS[upload_id] = {
        "filename": filename,
        "size": size,
        "directory": directory,
        "created": time.time(),
        "expires": time.time() + UPLOAD_SESSION_TTL,
        "chunk_count": (size + UPLOAD_CHUNK_SIZE - 1) // UPLOAD_CHUNK_SIZE,
    }
    return {"upload_id": upload_id, "chunk_size": UPLOAD_CHUNK_SIZE}


@app.put("/large-upload/{upload_id}/chunk/{chunk_index}")
async def large_upload_chunk(
    upload_id: str,
    chunk_index: int,
    request: Request,
    _: str = Depends(require_gradio_login),
):
    _cleanup_upload_state()
    session = UPLOAD_SESSIONS.get(upload_id)
    if not session:
        raise HTTPException(status_code=404, detail="Upload session expired or not found.")
    if chunk_index < 0 or chunk_index >= session["chunk_count"]:
        raise HTTPException(status_code=400, detail="Invalid chunk number.")

    expected_size = min(UPLOAD_CHUNK_SIZE, session["size"] - chunk_index * UPLOAD_CHUNK_SIZE)
    body = await request.body()
    if len(body) != expected_size:
        raise HTTPException(status_code=400, detail="Chunk size does not match the expected size.")

    chunk_path = session["directory"] / f"{chunk_index:08d}.part"
    temporary_path = session["directory"] / f"{chunk_index:08d}.tmp"
    temporary_path.write_bytes(body)
    temporary_path.replace(chunk_path)
    session["expires"] = time.time() + UPLOAD_SESSION_TTL
    return {"received": len(body), "chunk": chunk_index}


@app.post("/large-upload/{upload_id}/complete")
async def large_upload_complete(upload_id: str, _: str = Depends(require_gradio_login)):
    _cleanup_upload_state()
    session = UPLOAD_SESSIONS.get(upload_id)
    if not session:
        raise HTTPException(status_code=404, detail="Upload session expired or not found.")

    token = secrets.token_urlsafe(32)
    suffix = Path(session["filename"]).suffix[:20]
    final_path = UPLOAD_STAGING_ROOT / f"{token}{suffix}"
    total = 0
    try:
        with final_path.open("wb") as output:
            for index in range(session["chunk_count"]):
                chunk_path = session["directory"] / f"{index:08d}.part"
                if not chunk_path.is_file():
                    raise HTTPException(status_code=400, detail=f"Upload is missing chunk {index}.")
                chunk_size = chunk_path.stat().st_size
                expected = min(UPLOAD_CHUNK_SIZE, session["size"] - index * UPLOAD_CHUNK_SIZE)
                if chunk_size != expected:
                    raise HTTPException(status_code=400, detail=f"Chunk {index} has an invalid size.")
                with chunk_path.open("rb") as chunk:
                    shutil.copyfileobj(chunk, output, length=1024 * 1024)
                total += chunk_size
        if total != session["size"]:
            raise HTTPException(status_code=400, detail="The completed file size does not match the original.")
    except Exception:
        final_path.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(session["directory"], ignore_errors=True)
        UPLOAD_SESSIONS.pop(upload_id, None)

    UPLOAD_TOKENS[token] = {
        "path": final_path,
        "filename": session["filename"],
        "expires": time.time() + UPLOAD_SESSION_TTL,
    }
    return {"token": token, "filename": session["filename"], "size": total}


GRADIO_SESSION_COOKIE_SECURE = True
GRADIO_SESSION_COOKIE_HTTPONLY = True

RENDER_KEEPALIVE_JS = r"""async () => {
    const intervalMs = 60 * 1000;
    const ping = () => {
        if (document.visibilityState === "visible") {
            fetch("/", { method: "HEAD", cache: "no-store", credentials: "same-origin" }).catch(() => {});
        }
    };
    ping();
    window.setInterval(ping, intervalMs);

    const attachUploader = () => {
        const root = document.getElementById("myai-large-uploader");
        if (!root || root.dataset.ready === "1") return;
        root.dataset.ready = "1";
        const picker = root.querySelector("input[type=file]");
        const button = root.querySelector("button");
        const status = root.querySelector("[data-upload-status]");
        const progress = root.querySelector("progress");
        const CHUNK = 4 * 1024 * 1024;
        const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
        const setStatus = message => { status.textContent = message; };
        const addTokenToChat = token => {
            const wrapper = document.getElementById("chat-message-input");
            const field = wrapper && wrapper.querySelector("textarea, input");
            if (!field) throw new Error("Chat input was not found. Reload the page and try again.");
            const marker = `[[MYAI_UPLOAD:${token}]]`;
            const next = field.value ? `${field.value.trim()}\n${marker}` : marker;
            const setter = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(field), "value").set;
            setter.call(field, next);
            field.dispatchEvent(new Event("input", { bubbles: true }));
        };
        const requestWithRetry = async (url, options, label) => {
            let lastError;
            for (let attempt = 0; attempt < 3; attempt++) {
                try {
                    const response = await fetch(url, { ...options, credentials: "same-origin", cache: "no-store" });
                    if (!response.ok) {
                        const detail = await response.text();
                        throw new Error(`${label}: HTTP ${response.status} ${detail.slice(0, 250)}`);
                    }
                    return await response.json();
                } catch (error) {
                    lastError = error;
                    if (attempt < 2) await sleep(800 * (attempt + 1));
                }
            }
            throw lastError;
        };
        button.addEventListener("click", async () => {
            const files = Array.from(picker.files || []);
            if (!files.length) { setStatus("Choose a file first."); return; }
            const chatWrapper = document.getElementById("chat-message-input");
            const chatField = chatWrapper && chatWrapper.querySelector("textarea, input");
            const alreadyAttached = chatField ? (chatField.value.match(/\[\[MYAI_UPLOAD:/g) || []).length : 0;
            if (alreadyAttached + files.length > 5) { setStatus("You can attach up to five files per message."); return; }
            button.disabled = true;
            picker.disabled = true;
            try {
                for (const file of files) {
                    if (file.size > 230 * 1024 * 1024) throw new Error(`${file.name} exceeds the 230 MB limit.`);
                    setStatus(`Preparing ${file.name}...`);
                    progress.value = 0;
                    const started = await requestWithRetry("/large-upload/start", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ filename: file.name, size: file.size })
                    }, "Could not start upload");
                    const count = Math.ceil(file.size / started.chunk_size);
                    for (let index = 0; index < count; index++) {
                        const begin = index * started.chunk_size;
                        const chunk = file.slice(begin, Math.min(file.size, begin + started.chunk_size));
                        setStatus(`Uploading ${file.name}: ${Math.min(file.size, begin + chunk.size).toLocaleString()} / ${file.size.toLocaleString()} bytes`);
                        await requestWithRetry(`/large-upload/${started.upload_id}/chunk/${index}`, {
                            method: "PUT",
                            headers: { "Content-Type": "application/octet-stream" },
                            body: chunk
                        }, `Chunk ${index + 1} failed`);
                        progress.value = Math.round(((index + 1) / count) * 100);
                    }
                    setStatus(`Finalizing ${file.name}...`);
                    const completed = await requestWithRetry(`/large-upload/${started.upload_id}/complete`, { method: "POST" }, "Could not complete upload");
                    addTokenToChat(completed.token);
                    setStatus(`${file.name} uploaded and attached to the chat. Add your message and press Send.`);
                }
                picker.value = "";
            } catch (error) {
                setStatus(`Upload failed: ${error.message}`);
            } finally {
                button.disabled = false;
                picker.disabled = false;
            }
        });
    };
    attachUploader();
    const observer = new MutationObserver(attachUploader);
    observer.observe(document.body, { childList: true, subtree: true });
}"""

with gr.Blocks(title="My AI Studio", js=RENDER_KEEPALIVE_JS) as demo:
    workspace_state = gr.State(value=None)
    gr.Markdown("# My AI Studio\n\n**Maximum file size: 230 MB per file.**")
    gr.HTML(
        """<div id="myai-large-uploader" style="border:1px solid var(--border-color-primary);border-radius:12px;padding:12px;margin:8px 0 14px 0;">
        <div style="font-weight:600;margin-bottom:8px;">Attach large files</div>
        <input type="file" multiple style="max-width:100%;margin-bottom:8px;" />
        <div><button type="button" style="padding:8px 14px;border-radius:8px;border:1px solid var(--border-color-primary);">Upload and attach</button></div>
        <progress value="0" max="100" style="width:100%;margin-top:10px;"></progress>
        <div data-upload-status role="status" aria-live="polite" style="font-size:0.9em;margin-top:6px;">Choose files, then select Upload and attach. Files are sent in resumable 4 MB chunks.</div>
        </div>""",
        elem_id="myai-large-uploader-container"
    )
    gr.ChatInterface(
        fn=stream_chat,
        type="messages",
        multimodal=False,
        textbox=gr.Textbox(placeholder="Ask anything...", elem_id="chat-message-input", lines=2),
        additional_inputs=[workspace_state],
        additional_outputs=[workspace_state],
        title="AI Assistant",
        description="Inspect files, use the hex editor to view and patch bytes in binary or text files, compare assets, and download outputs."
    )

app = gr.mount_gradio_app(app, demo, path="/", auth=(APP_USERNAME, APP_PASSWORD), max_file_size=MAX_FILE_SIZE)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
