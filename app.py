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
MAX_IMAGE_SIZE = 10 * 1024 * 1024
MAX_TOTAL_IMAGE_SIZE = 20 * 1024 * 1024
MAX_FILES = 5

# ==========================================
# AI PERFORMANCE CONFIGURATION
# ==========================================

MAX_TOOL_ROUNDS = 5
MAX_TOOL_CALLS = 16
MAX_REQUEST_SECONDS = 300
API_TIMEOUT = (10, 180)
MAX_API_CONNECT_RETRIES = 2

MAX_HISTORY_MESSAGES = 6
MAX_MESSAGE_LENGTH = 5000
MAX_OUTPUT_TOKENS = 4096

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

MACHO64_MAGICS = {
    b"\xcf\xfa\xed\xfe": ("MH_MAGIC_64", "<", "little"),
    b"\xfe\xed\xfa\xcf": ("MH_CIGAM_64", ">", "big"),
}

FAT_MAGICS = {
    b"\xca\xfe\xba\xbe": ("FAT_MAGIC", ">", 32),
    b"\xbe\xba\xfe\xca": ("FAT_CIGAM", "<", 32),
    b"\xca\xfe\xba\xbf": ("FAT_MAGIC_64", ">", 64),
    b"\xbf\xba\xfe\xca": ("FAT_CIGAM_64", "<", 64),
}

MACHO_CPU_TYPES = {
    -1: "CPU_TYPE_ANY",
    7: "CPU_TYPE_X86",
    0x01000007: "CPU_TYPE_X86_64",
    12: "CPU_TYPE_ARM",
    0x0100000C: "CPU_TYPE_ARM64",
    0x0200000C: "CPU_TYPE_ARM64_32",
    18: "CPU_TYPE_POWERPC",
    0x01000012: "CPU_TYPE_POWERPC64",
}

MACHO_FILE_TYPES = {
    1: "MH_OBJECT",
    2: "MH_EXECUTE",
    3: "MH_FVMLIB",
    4: "MH_CORE",
    5: "MH_PRELOAD",
    6: "MH_DYLIB",
    7: "MH_DYLINKER",
    8: "MH_BUNDLE",
    9: "MH_DYLIB_STUB",
    10: "MH_DSYM",
    11: "MH_KEXT_BUNDLE",
    12: "MH_FILESET",
}

MACHO_LOAD_COMMANDS = {
    0x1: "LC_SEGMENT",
    0x2: "LC_SYMTAB",
    0x5: "LC_UNIXTHREAD",
    0xB: "LC_DYSYMTAB",
    0xC: "LC_LOAD_DYLIB",
    0xD: "LC_ID_DYLIB",
    0xE: "LC_LOAD_DYLINKER",
    0xF: "LC_ID_DYLINKER",
    0x14: "LC_LOAD_WEAK_DYLIB",
    0x18: "LC_RPATH",
    0x19: "LC_SEGMENT_64",
    0x1B: "LC_CODE_SIGNATURE",
    0x1D: "LC_ENCRYPTION_INFO",
    0x22: "LC_DYLD_INFO",
    0x24: "LC_VERSION_MIN_MACOSX",
    0x25: "LC_VERSION_MIN_IPHONEOS",
    0x26: "LC_FUNCTION_STARTS",
    0x27: "LC_DYLD_ENVIRONMENT",
    0x29: "LC_DATA_IN_CODE",
    0x2A: "LC_SOURCE_VERSION",
    0x2B: "LC_DYLIB_CODE_SIGN_DRS",
    0x2C: "LC_ENCRYPTION_INFO_64",
    0x2E: "LC_LINKER_OPTIMIZATION_HINT",
    0x2F: "LC_VERSION_MIN_TVOS",
    0x30: "LC_VERSION_MIN_WATCHOS",
    0x32: "LC_BUILD_VERSION",
    0x33: "LC_DYLD_EXPORTS_TRIE",
    0x34: "LC_DYLD_CHAINED_FIXUPS",
    0x80000022: "LC_DYLD_INFO_ONLY",
    0x80000028: "LC_MAIN",
    0x80000018: "LC_LOAD_UPWARD_DYLIB",
    0x8000001C: "LC_UUID",
    0x80000023: "LC_LOAD_DYLIB (REEXPORT)",
    0x80000026: "LC_CODE_SIGNATURE_DR",
    0x80000031: "LC_NOTE",
}

MACHO_HEADER_FLAGS = {
    0x1: "MH_NOUNDEFS",
    0x2: "MH_INCRLINK",
    0x4: "MH_DYLDLINK",
    0x8: "MH_BINDATLOAD",
    0x10: "MH_PREBOUND",
    0x20: "MH_SPLIT_SEGS",
    0x40: "MH_LAZY_INIT",
    0x80: "MH_TWOLEVEL",
    0x100: "MH_FORCE_FLAT",
    0x200: "MH_NOMULTIDEFS",
    0x400: "MH_NOFIXPREBINDING",
    0x800: "MH_PREBINDABLE",
    0x1000: "MH_ALLMODSBOUND",
    0x2000: "MH_SUBSECTIONS_VIA_SYMBOLS",
    0x4000: "MH_CANONICAL",
    0x8000: "MH_WEAK_DEFINES",
    0x10000: "MH_BINDS_TO_WEAK",
    0x20000: "MH_ALLOW_STACK_EXECUTION",
    0x40000: "MH_ROOT",
    0x80000: "MH_NO_REEXPORTED_DYLIBS",
    0x200000: "MH_PIE",
    0x400000: "MH_DEAD_STRIPPABLE_DYLIB",
    0x800000: "MH_HAS_TLV_DESCRIPTORS",
    0x1000000: "MH_NO_HEAP_EXECUTION",
    0x2000000: "MH_APP_EXTENSION_SAFE",
    0x4000000: "MH_NLIST_OUTOFSYNC_WITH_DYLDINFO",
    0x8000000: "MH_SIM_SUPPORT",
    0x40000000: "MH_DYLIB_IN_CACHE",
}


# ==========================================
# OUTPUT & HEX HELPERS
# ==========================================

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


def _parse_hex_edit_value(edit):
    if not isinstance(edit, dict):
        raise ValueError("Each edit must be an object with offset and value.")
    raw_offset = edit.get("offset")
    offset = int(raw_offset.strip(), 0) if isinstance(raw_offset, str) else int(raw_offset)
    if offset < 0:
        raise ValueError("Edit offset cannot be negative.")
    encoding = (edit.get("encoding") or "hex").strip().lower()
    value = edit.get("value")
    if encoding == "hex":
        cleaned = re.sub(r"[^0-9A-Fa-f]", "", str(value or ""))
        if len(cleaned) % 2 != 0:
            raise ValueError("Hex value must have an even number of digits.")
        patch = binascii.unhexlify(cleaned)
    elif encoding == "bytes":
        if not isinstance(value, list) or not all(isinstance(b, int) and 0 <= b <= 255 for b in value):
            raise ValueError("Bytes value must be a list of ints in 0..255.")
        patch = bytes(value)
    elif encoding == "latin-1":
        patch = str(value or "").encode("latin-1")
    elif encoding == "cstring":
        patch = str(value or "").encode("utf-8") + b"\x00"
    elif encoding == "utf-8":
        patch = str(value or "").encode("utf-8")
    else:
        raise ValueError(f"Unsupported encoding {encoding}.")
    expected_old_hex = edit.get("expected_old_hex")
    expected_old = None
    if expected_old_hex is not None:
        cleaned_old = re.sub(r"[^0-9A-Fa-f]", "", str(expected_old_hex))
        if len(cleaned_old) % 2 != 0:
            raise ValueError("expected_old_hex must have an even number of digits.")
        expected_old = binascii.unhexlify(cleaned_old)
    return offset, patch, encoding, expected_old


def edit_hex_bytes(source_path, output_path, edits, allow_append=False):
    if not source_path.is_file():
        raise ValueError("Source file not found.")
    if source_path.resolve() == output_path.resolve():
        raise ValueError("Output must be a different file; source is never overwritten.")
    if output_path.exists():
        raise ValueError("Output file already exists.")
    buf = bytearray(source_path.read_bytes())
    applied = []
    for idx, edit in enumerate(edits or []):
        offset, patch, encoding, expected_old = _parse_hex_edit_value(edit)
        end = offset + len(patch)
        if expected_old is not None and bytes(buf[offset:offset + len(expected_old)]) != expected_old:
            raise ValueError(f"Edit #{idx} failed expected_old_hex check at offset {offset}.")
        if end <= len(buf):
            before = bytes(buf[offset:end])
            buf[offset:end] = patch
            mode = "overwrite"
        elif allow_append and offset <= len(buf):
            before = bytes(buf[offset:])
            buf[offset:] = patch
            mode = "overwrite_and_append"
        else:
            raise ValueError(f"Edit #{idx} exceeds file size.")
        applied.append({"index": idx, "offset": offset, "encoding": encoding, "bytes_written": len(patch), "before_hex": before.hex(" "), "after_hex": patch.hex(" "), "mode": mode})
    output_bytes = bytes(buf)
    _write_verified_output(output_path, output_bytes)
    return {"success": True, "operation": "hex_editor_byte_patch", "source": source_path.name, "output": output_path.name, "output_size_bytes": len(output_bytes), "sha256": hashlib.sha256(output_bytes).hexdigest(), "edits_applied": applied}


# ==========================================
# COMPREHENSIVE MACHO ANALYSIS & MODIFICATION
# ==========================================

def _decode_flags(flags_val, flag_map):
    return [name for bit, name in flag_map.items() if (flags_val & bit) == bit]


def _read_lc_str(cmd_bytes, lc_str_offset):
    if lc_str_offset < 0 or lc_str_offset >= len(cmd_bytes):
        return ""
    end = cmd_bytes.find(b"\x00", lc_str_offset)
    if end == -1:
        end = len(cmd_bytes)
    return cmd_bytes[lc_str_offset:end].decode("utf-8", errors="replace")


def inspect_macho64_header(path):
    if not path.is_file():
        raise ValueError("Mach-O file not found.")
    size = path.stat().st_size
    if size < 32:
        raise ValueError("File is too small to be a Mach-O 64-bit binary.")
    with path.open("rb") as f:
        header = f.read(32)
        magic_bytes = header[:4]
        if magic_bytes not in MACHO64_MAGICS:
            raise ValueError(f"Not a Mach-O 64-bit header (magic={magic_bytes.hex()}).")
        magic_name, endian, byte_order = MACHO64_MAGICS[magic_bytes]
        cputype, cpusubtype, filetype, ncmds, sizeofcmds, flags, reserved = struct.unpack(endian + "iiIIIII", header[4:32])
    return {
        "filename": path.name, "magic": magic_name, "endian": endian, "byte_order": byte_order,
        "cputype": cputype, "cpusubtype": cpusubtype, "filetype": filetype, "ncmds": ncmds,
        "sizeofcmds": sizeofcmds, "flags": hex(flags), "reserved": reserved, "file_size_bytes": size,
    }


def inspect_macho_fat_slices(path):
    if not path.is_file():
        raise ValueError("File not found.")
    size = path.stat().st_size
    with path.open("rb") as f:
        magic_bytes = f.read(4)
        if magic_bytes not in FAT_MAGICS:
            raise ValueError("Not a Fat/Universal Mach-O binary.")
        magic_name, endian, bits = FAT_MAGICS[magic_bytes]
        nfat_arch = struct.unpack(endian + "I", f.read(4))[0]
        slices = []
        arch_size = 24 if bits == 32 else 32
        for idx in range(min(nfat_arch, 64)):
            raw_arch = f.read(arch_size)
            if len(raw_arch) < arch_size:
                break
            if bits == 32:
                cputype, cpusubtype, offset, arch_len, align = struct.unpack(endian + "iiIII", raw_arch)
                reserved = 0
            else:
                cputype, cpusubtype, offset, arch_len, align, reserved = struct.unpack(endian + "iiQQII", raw_arch)
            slices.append({
                "index": idx, "cputype": cputype,
                "cpu_name": MACHO_CPU_TYPES.get(cputype, f"UNKNOWN({cputype})"),
                "cpusubtype": cpusubtype, "offset": offset, "offset_hex": hex(offset),
                "size": arch_len, "align": align, "reserved": reserved,
            })
    return {"filename": path.name, "format": "fat_universal_macho", "magic": magic_name, "bits": bits, "slice_count": len(slices), "slices": slices}


def extract_macho_slice(source_path, output_path, slice_index=0):
    info = inspect_macho_fat_slices(source_path)
    slices = info["slices"]
    slice_index = int(slice_index)
    if slice_index < 0 or slice_index >= len(slices):
        raise ValueError("slice_index out of range.")
    if source_path.resolve() == output_path.resolve():
        raise ValueError("Output must be a different file; source is never overwritten.")
    if output_path.exists():
        raise ValueError("Output file already exists.")
    target = slices[slice_index]
    offset, length = target["offset"], target["size"]
    if offset + length > source_path.stat().st_size:
        raise ValueError("Slice extends beyond end of file.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(output_path.name + "." + secrets.token_hex(4) + ".tmp")
    digest = hashlib.sha256()
    remaining = length
    try:
        with source_path.open("rb") as src, tmp.open("xb") as dst:
            src.seek(offset)
            while remaining > 0:
                block = src.read(min(1024 * 1024, remaining))
                if not block:
                    break
                remaining -= len(block)
                digest.update(block)
                dst.write(block)
            dst.flush()
            os.fsync(dst.fileno())
        tmp.replace(output_path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return {"success": True, "operation": "extract_macho_slice", "source": source_path.name, "output": output_path.name, "slice_index": slice_index, "cpu_name": target["cpu_name"], "extracted_bytes": length, "sha256": digest.hexdigest()}


def analyze_macho64_binary(path, include_symbols=False, symbol_limit=200):
    header = inspect_macho64_header(path)
    endian = header["endian"]
    ncmds = header["ncmds"]
    sizeofcmds = header["sizeofcmds"]
    with path.open("rb") as f:
        raw_header = f.read(32)
        commands_raw = f.read(sizeofcmds)
        flags_val = struct.unpack(endian + "I", raw_header[24:28])[0]
        segments, sections, dylibs, rpaths, load_commands = [], [], [], [], []
        offset = 0
        for idx in range(ncmds):
            if offset + 8 > len(commands_raw):
                break
            cmd, cmdsize = struct.unpack(endian + "II", commands_raw[offset:offset + 8])
            if cmdsize < 8 or offset + cmdsize > len(commands_raw):
                break
            cmd_slice = commands_raw[offset:offset + cmdsize]
            lc_entry = {"index": idx, "cmd": cmd, "cmd_hex": hex(cmd), "cmd_name": MACHO_LOAD_COMMANDS.get(cmd, f"LC_UNKNOWN(0x{cmd:x})"), "cmdsize": cmdsize, "cmd_file_offset": 32 + offset}
            if cmd == 0x19 and cmdsize >= 72:
                segname = cmd_slice[8:24].split(b"\x00", 1)[0].decode("ascii", errors="replace")
                vmaddr, vmsize, fileoff, filesize, maxprot, initprot, nsects, segflags = struct.unpack(endian + "QQQQiiii", cmd_slice[24:72])
                segments.append({"segname": segname, "cmd_file_offset": 32 + offset, "vmaddr": hex(vmaddr), "vmsize": vmsize, "fileoff": fileoff, "filesize": filesize, "maxprot": maxprot, "initprot": initprot, "nsects": nsects, "flags": segflags})
                sec_off = 72
                for _ in range(nsects):
                    if sec_off + 80 > len(cmd_slice):
                        break
                    sec_raw = cmd_slice[sec_off:sec_off + 80]
                    sectname = sec_raw[0:16].split(b"\x00", 1)[0].decode("ascii", errors="replace")
                    s_segname = sec_raw[16:32].split(b"\x00", 1)[0].decode("ascii", errors="replace")
                    s_addr, s_size, s_offset, s_align = struct.unpack(endian + "QQII", sec_raw[32:56])
                    sections.append({"segment": s_segname, "section": sectname, "addr": hex(s_addr), "size": s_size, "offset": s_offset, "align": s_align})
                    sec_off += 80
            elif cmd in (0xC, 0xD, 0x14, 0x80000018, 0x80000023) and cmdsize >= 24:
                str_off = struct.unpack(endian + "I", cmd_slice[8:12])[0]
                dylibs.append({"cmd_file_offset": 32 + offset, "path": _read_lc_str(cmd_slice, str_off)})
            elif cmd == 0x18 and cmdsize >= 12:
                str_off = struct.unpack(endian + "I", cmd_slice[8:12])[0]
                rpaths.append({"cmd_file_offset": 32 + offset, "path": _read_lc_str(cmd_slice, str_off)})
            load_commands.append(lc_entry)
            offset += cmdsize
    header_enriched = dict(header)
    header_enriched["cpu_name"] = MACHO_CPU_TYPES.get(header["cputype"], f"UNKNOWN({header['cputype']})")
    header_enriched["filetype_name"] = MACHO_FILE_TYPES.get(header["filetype"], f"UNKNOWN({header['filetype']})")
    header_enriched["flags_decoded"] = _decode_flags(flags_val, MACHO_HEADER_FLAGS)
    return {
        "filename": path.name, "format": "macho64", "header": header_enriched,
        "segments_64": segments, "sections_64": sections[:200], "dylibs": dylibs,
        "rpaths": rpaths, "load_commands_summary": load_commands[:120],
        "signature_warning": "Modifying a Mach-O binary invalidates cryptographic code signatures; re-signing may be required.",
    }


def patch_macho64_header_flags(source_path, output_path, flags_value, mode="set"):
    info = inspect_macho64_header(source_path)
    endian = info["endian"]
    if source_path.resolve() == output_path.resolve():
        raise ValueError("Output must be a different file; source is never overwritten.")
    if output_path.exists():
        raise ValueError("Output file already exists.")
    target_flags = int(flags_value.strip(), 0) if isinstance(flags_value, str) else int(flags_value)
    mode = (mode or "set").strip().lower()
    raw = bytearray(source_path.read_bytes())
    old_flags = struct.unpack_from(endian + "I", raw, 24)[0]
    if mode == "set":
        new_flags = target_flags & 0xFFFFFFFF
    elif mode == "add_bits":
        new_flags = (old_flags | target_flags) & 0xFFFFFFFF
    elif mode == "clear_bits":
        new_flags = (old_flags & ~target_flags) & 0xFFFFFFFF
    else:
        raise ValueError("mode must be set, add_bits, or clear_bits.")
    struct.pack_into(endian + "I", raw, 24, new_flags)
    _write_verified_output(output_path, bytes(raw))
    return {"success": True, "operation": "patch_macho64_header_flags", "source": source_path.name, "output": output_path.name, "old_flags_hex": hex(old_flags), "new_flags_hex": hex(new_flags), "sha256": hashlib.sha256(raw).hexdigest()}


def patch_macho64_load_command_strings(source_path, output_path, edits):
    analysis = analyze_macho64_binary(source_path)
    endian = analysis["header"]["endian"]
    if source_path.resolve() == output_path.resolve():
        raise ValueError("Output must be a different file; source is never overwritten.")
    if output_path.exists():
        raise ValueError("Output file already exists.")
    raw = bytearray(source_path.read_bytes())
    applied = []
    for idx, edit in enumerate(edits or []):
        raw_off = edit.get("cmd_file_offset")
        cmd_off = int(raw_off.strip(), 0) if isinstance(raw_off, str) else int(raw_off)
        new_path = str(edit.get("new_path", ""))
        if not new_path:
            raise ValueError(f"Edit #{idx} requires new_path.")
        cmd, cmdsize = struct.unpack_from(endian + "II", raw, cmd_off)
        str_off_rel = struct.unpack_from(endian + "I", raw, cmd_off + 8)[0]
        abs_str_off = cmd_off + str_off_rel
        avail = (cmd_off + cmdsize) - abs_str_off
        new_bytes = new_path.encode("utf-8") + b"\x00"
        if len(new_bytes) > avail:
            raise ValueError(f"Edit #{idx} exceeds available load command space ({avail} bytes).")
        old_path = bytes(raw[abs_str_off:abs_str_off + avail]).split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        raw[abs_str_off:abs_str_off + avail] = new_bytes + (b"\x00" * (avail - len(new_bytes)))
        applied.append({"index": idx, "cmd_file_offset": cmd_off, "cmd_hex": hex(cmd), "old_path": old_path, "new_path": new_path})
    _write_verified_output(output_path, bytes(raw))
    return {"success": True, "operation": "patch_macho64_load_command_strings", "source": source_path.name, "output": output_path.name, "edits_applied": applied, "sha256": hashlib.sha256(raw).hexdigest()}


def patch_macho64_segment_protections(source_path, output_path, segname, maxprot=None, initprot=None, flags=None):
    analysis = analyze_macho64_binary(source_path)
    endian = analysis["header"]["endian"]
    if source_path.resolve() == output_path.resolve():
        raise ValueError("Output must be a different file; source is never overwritten.")
    if output_path.exists():
        raise ValueError("Output file already exists.")
    target_seg = next((s for s in analysis["segments_64"] if s["segname"] == segname), None)
    if not target_seg:
        raise ValueError(f"Segment {segname} not found.")
    cmd_off = target_seg["cmd_file_offset"]
    raw = bytearray(source_path.read_bytes())
    cur_max, cur_init, cur_nsects, cur_flags = struct.unpack_from(endian + "iiii", raw, cmd_off + 56)
    new_max = int(maxprot) if maxprot is not None else cur_max
    new_init = int(initprot) if initprot is not None else cur_init
    new_flags = int(flags.strip(), 0) if isinstance(flags, str) else (int(flags) if flags is not None else cur_flags)
    struct.pack_into(endian + "iiii", raw, cmd_off + 56, new_max, new_init, cur_nsects, new_flags)
    _write_verified_output(output_path, bytes(raw))
    return {"success": True, "operation": "patch_macho64_segment_protections", "source": source_path.name, "output": output_path.name, "segname": segname, "before": {"maxprot": cur_max, "initprot": cur_init, "flags": cur_flags}, "after": {"maxprot": new_max, "initprot": new_init, "flags": new_flags}, "sha256": hashlib.sha256(raw).hexdigest()}


def edit_macho64_section_bytes(source_path, output_path, segment_name, section_name, edits):
    analysis = analyze_macho64_binary(source_path)
    target_sec = next((s for s in analysis["sections_64"] if s["segment"] == segment_name and s["section"] == section_name), None)
    if not target_sec:
        raise ValueError(f"Section {segment_name},{section_name} not found.")
    sec_offset, sec_size = target_sec["offset"], target_sec["size"]
    if sec_offset == 0 or sec_size == 0:
        raise ValueError(f"Section {segment_name},{section_name} has no file-backed bytes.")
    translated_edits = []
    for idx, edit in enumerate(edits or []):
        raw_rel = edit.get("section_offset", edit.get("offset"))
        rel_off = int(raw_rel.strip(), 0) if isinstance(raw_rel, str) else int(raw_rel)
        if rel_off < 0:
            raise ValueError(f"Edit #{idx} section_offset cannot be negative.")
        translated = dict(edit)
        translated["offset"] = sec_offset + rel_off
        translated_edits.append(translated)
    result = edit_hex_bytes(source_path, output_path, translated_edits, allow_append=False)
    result["operation"] = "edit_macho64_section_bytes"
    result["segment"] = segment_name
    result["section"] = section_name
    return result


# ==========================================
# TOOL DEFINITIONS & EXECUTION
# ==========================================

MACHO_TOOLS = [
    {"type": "function", "function": {"name": "inspect_macho_fat_slices", "description": "Inspect Universal/Fat Mach-O architecture slices.", "parameters": {"type": "object", "properties": {"filename": {"type": "string"}}, "required": ["filename"]}}},
    {"type": "function", "function": {"name": "extract_macho_slice", "description": "Extract a single slice from a Fat/Universal Mach-O binary into a new output file.", "parameters": {"type": "object", "properties": {"filename": {"type": "string"}, "output_filename": {"type": "string"}, "slice_index": {"type": "integer"}}, "required": ["filename", "output_filename"]}}},
    {"type": "function", "function": {"name": "analyze_macho64_binary", "description": "Deep static analysis of a Mach-O 64-bit binary (segments, sections, dylibs, rpaths, flags).", "parameters": {"type": "object", "properties": {"filename": {"type": "string"}, "include_symbols": {"type": "boolean"}, "symbol_limit": {"type": "integer"}}, "required": ["filename"]}}},
    {"type": "function", "function": {"name": "patch_macho64_header_flags", "description": "Modify Mach-O 64-bit header flags (set, add_bits, clear_bits) into a new output file.", "parameters": {"type": "object", "properties": {"filename": {"type": "string"}, "output_filename": {"type": "string"}, "flags_value": {"type": ["integer", "string"]}, "mode": {"type": "string", "enum": ["set", "add_bits", "clear_bits"]}}, "required": ["filename", "output_filename", "flags_value"]}}},
    {"type": "function", "function": {"name": "patch_macho64_load_command_strings", "description": "Edit Mach-O 64-bit load command paths (LC_ID_DYLIB, LC_LOAD_DYLIB, LC_RPATH) in-place into a new output file.", "parameters": {"type": "object", "properties": {"filename": {"type": "string"}, "output_filename": {"type": "string"}, "edits": {"type": "array", "items": {"type": "object"}}}, "required": ["filename", "output_filename", "edits"]}}},
    {"type": "function", "function": {"name": "patch_macho64_segment_protections", "description": "Modify LC_SEGMENT_64 maxprot, initprot, or flags into a new output file.", "parameters": {"type": "object", "properties": {"filename": {"type": "string"}, "output_filename": {"type": "string"}, "segname": {"type": "string"}, "maxprot": {"type": "integer"}, "initprot": {"type": "integer"}, "flags": {"type": ["integer", "string"]}}, "required": ["filename", "output_filename", "segname"]}}},
    {"type": "function", "function": {"name": "edit_macho64_section_bytes", "description": "Patch bytes at section-relative offsets inside a named Mach-O 64-bit section into a new output file.", "parameters": {"type": "object", "properties": {"filename": {"type": "string"}, "output_filename": {"type": "string"}, "segment_name": {"type": "string"}, "section_name": {"type": "string"}, "edits": {"type": "array", "items": {"type": "object"}}}, "required": ["filename", "output_filename", "segment_name", "section_name", "edits"]}}},
]

MACHO_OUTPUT_TOOLS = {
    "extract_macho_slice",
    "patch_macho64_header_flags",
    "patch_macho64_load_command_strings",
    "patch_macho64_segment_protections",
    "edit_macho64_section_bytes",
}


def execute_macho_tool(name, arguments, safe_path_fn, workspace):
    if name == "inspect_macho_fat_slices":
        return inspect_macho_fat_slices(safe_path_fn(workspace, arguments["filename"]))
    if name == "extract_macho_slice":
        return extract_macho_slice(safe_path_fn(workspace, arguments["filename"]), safe_path_fn(workspace, arguments["output_filename"]), int(arguments.get("slice_index", 0)))
    if name == "analyze_macho64_binary":
        return analyze_macho64_binary(safe_path_fn(workspace, arguments["filename"]), bool(arguments.get("include_symbols", False)), int(arguments.get("symbol_limit", 200)))
    if name == "patch_macho64_header_flags":
        return patch_macho64_header_flags(safe_path_fn(workspace, arguments["filename"]), safe_path_fn(workspace, arguments["output_filename"]), arguments["flags_value"], arguments.get("mode", "set"))
    if name == "patch_macho64_load_command_strings":
        return patch_macho64_load_command_strings(safe_path_fn(workspace, arguments["filename"]), safe_path_fn(workspace, arguments["output_filename"]), arguments["edits"])
    if name == "patch_macho64_segment_protections":
        return patch_macho64_segment_protections(safe_path_fn(workspace, arguments["filename"]), safe_path_fn(workspace, arguments["output_filename"]), arguments["segname"], arguments.get("maxprot"), arguments.get("initprot"), arguments.get("flags"))
    if name == "edit_macho64_section_bytes":
        return edit_macho64_section_bytes(safe_path_fn(workspace, arguments["filename"]), safe_path_fn(workspace, arguments["output_filename"]), arguments["segment_name"], arguments["section_name"], arguments["edits"])
    raise ValueError(f"Unknown Mach-O tool: {name}")
