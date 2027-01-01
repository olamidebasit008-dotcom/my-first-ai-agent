import os
import json
import time
import hashlib
import base64
import binascii
import secrets
import tempfile
import ast
import struct
import zlib
from pathlib import Path

import requests
import gradio as gr
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse


# ==========================================
# CONFIGURATION
# ==========================================

BASE_URL = "https://api.inferway.ai/v1"
MODEL = "qwen/qwen4-35b-a3b-uncensored"
API_KEY = os.environ.get("INFERWAY_API_KEY")

MAX_FILE_SIZE = 70 * 1024 * 1024
MAX_FILES = 5
MAX_TOOL_ROUNDS = 6
MAX_TEXT_CHARS = 60000
API_TIMEOUT = 180
DOWNLOAD_TTL = 3600

TEXT_EXTENSIONS = {
    ".txt", ".py", ".json", ".html", ".css", ".js", ".md",
    ".csv", ".xml", ".yaml", ".yml", ".meta", ".manifest",
    ".ini", ".cfg", ".toml", ".properties", ".log", ".sql",
    ".sh", ".java", ".c", ".cpp", ".h", ".go", ".rs", ".php", ".rb"
}

BINARY_EXTENSIONS = {
    ".dat", ".bin", ".assets", ".bundle", ".pak", ".obb",
    ".resource", ".bytes", ".asset", ".ress", ".bank", ".idx"
}

WORKSPACE_ROOT = Path(tempfile.gettempdir()) / "my_ai_studio"
WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)
DOWNLOADS = {}


# ==========================================
# WORKSPACE MANAGEMENT
# ==========================================

def get_workspace(workspace_id):
    if workspace_id:
        candidate = WORKSPACE_ROOT / str(workspace_id)
        if candidate.is_dir() and candidate.parent == WORKSPACE_ROOT:
            
