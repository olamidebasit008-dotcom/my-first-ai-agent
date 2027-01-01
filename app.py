
import os
import json
import time
import hashlib
import difflib
import mimetypes
from pathlib import Path

import gradio as gr
from fastapi import FastAPI
from fastapi.responses import JSONResponse


# =====================================
# CONFIGURATION
# =====================================

BASE_URL = "https://api.inferway.ai/v1"
MODEL = "qwen/qwen4-35b-a3b-uncensored"

TEST_MODE = True
MAX_FILE_SIZE = 20 * 1024 * 1024

TEXT_EXTENSIONS = {
    ".txt", ".py", ".json", ".html", ".css",
    ".js", ".md", ".csv", ".xml", ".yaml",
    ".yml", ".meta", ".manifest", ".ini",
    ".cfg", ".toml", ".properties"
}

BINARY_EXTENSIONS = {
    ".dat", ".bin", ".assets", ".bundle",
    ".pak", ".obb", ".resource", ".bytes",
    ".asset", ".resS", ".bank", ".idx"
}


# =====================================
# API CONFIGURATION
# =====================================

def get_api_key():
    key = os.environ.get("INFERWAY_API_KEY")

    if not key:
        raise RuntimeError("INFERWAY_API_KEY is missing.")

    return key


# =====================================
# FILE IDENTIFICATION
# =====================================

def identify_file(path):

    path = Path(path)
    extension = path.suffix.lower()

    try:
        size = path.stat().st_size

        with open(path, "rb") as file:
            sample = file.read(4096)

        if b"\x00" in sample:
            kind = "Binary file"

        else:
            try:
                sample.decode("utf-8")
                kind = "Text file"
            except UnicodeDecodeError:
                kind = "Binary file"

        if extension in TEXT_EXTENSIONS:
            category = "Metadata / Text"

        elif extension in BINARY_EXTENSIONS:
            category = "Binary asset"

        else:
            category = "Unknown / General"

        return {
            "name": path.name,
            "extension": extension or "No extension",
            "category": category,
            "detected_type": kind,
            "size_bytes": size,
            "sha256": hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        }

    except Exception as error:
        return {"error": str(error)}


# =====================================
# FILE INSPECTION
# =====================================

def inspect_file(file_path):

    if not file_path:
        return "Select a file first."

    path = Path(file_path)

    if not path.exists():
        return "File does not exist."

    if path.stat().st_size > MAX_FILE_SIZE:
        return "File exceeds the 20 MB inspection limit."

    details = identify_file(path)

    output = [
        "FILE INFORMATION",
        "================",
        json.dumps(details, indent=2)
    ]

    try:
        raw = path.read_bytes()

        if details["detected_type"] == "Text file":

            content = raw.decode(
                "utf-8",
                errors="replace"
            )

            output.extend([
                "",
                "TEXT CONTENT",
                "============",
                content[:100000]
            ])

        else:

            hexadecimal = raw[:2048].hex(" ")

            output.extend([
                "",
                "BINARY INSPECTION",
                "=================",
                f"First {min(len(raw), 2048)} bytes:",
                hexadecimal,
                "",
                "Note: Hexadecimal inspection does not decode "
                "the proprietary asset format."
            ])

    except Exception as error:
        output.append(f"Inspection error: {error}")

    return "\n".join(output)


# =====================================
# TEXT FILE EDITING
# =====================================

def edit_text_file(file_path, new_content):

    if not file_path:
        return "Select a file first."

    if new_content is None:
        return "No replacement content supplied."

    path = Path(file_path)

    if not path.exists():
        return "File does not exist."

    extension = path.suffix.lower()

    if extension not in TEXT_EXTENSIONS:
        return (
            "This file type is not enabled for direct text editing. "
            "Use binary inspection instead."
        )

    if path.stat().st_size > MAX_FILE_SIZE:
        return "File exceeds the 20 MB editing limit."

    backup = path.with_name(path.name + ".backup")

    try:
        original = path.read_bytes()

        original.decode("utf-8")

        if not backup.exists():
            backup.write_bytes(original)

        temporary = path.with_name(
            path.name + ".temporary"
        )

        temporary.write_text(
            new_content,
            encoding="utf-8"
        )

        temporary.replace(path)

        return (
            f"Successfully updated {path.name}.\n"
            f"Backup: {backup.name}"
        )

    except Exception as error:
        return f"Editing error: {error}"


# =====================================
# FILE COMPARISON
# =====================================

def compare_files(first, second):

    if not first or not second:
        return "Select both files."

    first_path = Path(first)
    second_path = Path(second)

    if not first_path.exists() or not second_path.exists():
        return "One or both files do not exist."

    if (
        first_path.stat().st_size > MAX_FILE_SIZE
        or second_path.stat().st_size > MAX_FILE_SIZE
    ):
        return "A file exceeds the 20 MB comparison limit."

    first_data = first_path.read_bytes()
    second_data = second_path.read_bytes()

    if first_data == second_data:
        return "The files are identical."

    try:
        first_text = first_data.decode("utf-8")
        second_text = second_data.decode("utf-8")

        difference = difflib.unified_diff(
            first_text.splitlines(),
            second_text.splitlines(),
            fromfile=first_path.name,
            tofile=second_path.name,
            lineterm=""
        )

        return "\n".join(difference)

    except UnicodeDecodeError:

        return (
            "Binary files differ.\n\n"
            f"First SHA256: "
            f"{hashlib.sha256(first_data).hexdigest()}\n"
            f"Second SHA256: "
            f"{hashlib.sha256(second_data).hexdigest()}\n\n"
            "A format-aware parser is required for "
            "meaningful binary comparisons."
        )


# =====================================
# SIMULATED CHAT
# =====================================

def simulated_response(message):

    answer = (
        "My AI Studio is running.\n\n"
        "I can help explain metadata structures, "
        "inspect files, and write code for supported "
        "file transformations.\n\n"
        "This is simulated streaming."
    )

    output = ""

    for word in answer.split():
        output += word + " "
        yield output
        time.sleep(0.05)


def stream_chat(message, history):

    if not message or not message.strip():
        yield "Please enter a message."
        return

    if TEST_MODE:
        yield from simulated_response(message)

    else:
        yield "Real API integration is not enabled in this version."


# =====================================
# FASTAPI
# =====================================

app = FastAPI()


@app.get("/health")
def health():

    return {
        "status": "ok",
        "application": "My AI Studio"
    }


@app.get("/models")
def models():

    return {
        "status": "test mode",
        "selected_model": MODEL
    }


# =====================================
# INTERFACE
# =====================================

with gr.Blocks(title="My AI Studio") as demo:

    gr.Markdown("# My AI Studio")
    gr.Markdown(
        "AI workspace for coding, metadata inspection "
        "and file management."
    )

    with gr.Tab("AI Chat"):

        gr.ChatInterface(
            fn=stream_chat,
            type="messages"
        )

    with gr.Tab("File Inspection"):

        inspection_file = gr.File(
            label="Select metadata or asset",
            type="filepath"
        )

        inspect_button = gr.Button(
            "Inspect File",
            variant="primary"
        )

        inspection_output = gr.Textbox(
            label="Inspection Results",
            lines=20,
            max_lines=40
        )

        inspect_button.click(
            fn=inspect_file,
            inputs=inspection_file,
            outputs=inspection_output
        )

    with gr.Tab("Text Editing"):

        editing_file = gr.File(
            label="Select a supported text file",
            type="filepath"
        )

        content_editor = gr.Code(
            label="File Content",
            language="python",
            lines=20
        )

        load_button = gr.Button("Load File")

        save_button = gr.Button(
            "Save Changes",
            variant="primary"
        )

        edit_status = gr.Textbox(
            label="Editing Status"
        )

        def load_text(path):

            if not path:
                return ""

            file = Path(path)

            if file.suffix.lower() not in TEXT_EXTENSIONS:
                return "Unsupported text format."

            return file.read_text(
                encoding="utf-8",
                errors="replace"
            )

        load_button.click(
            fn=load_text,
            inputs=editing_file,
            outputs=content_editor
        )

        save_button.click(
            fn=edit_text_file,
            inputs=[editing_file, content_editor],
            outputs=edit_status
        )

    with gr.Tab("File Comparison"):

        original_file = gr.File(
            label="Original file",
            type="filepath"
        )

        modified_file = gr.File(
            label="Modified file",
            type="filepath"
        )

        compare_button = gr.Button(
            "Compare Files",
            variant="primary"
        )

        comparison_output = gr.Textbox(
            label="Differences",
            lines=20
        )

        compare_button.click(
            fn=compare_files,
            inputs=[original_file, modified_file],
            outputs=comparison_output
        )


app = gr.mount_gradio_app(
    app,
    demo,
    path="/"
)


if __name__ == "__main__":

    import uvicorn

    port = int(os.environ.get("PORT", 10000))

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port
    )
