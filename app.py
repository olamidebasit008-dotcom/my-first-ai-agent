
import os
import json
import time
import hashlib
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
MAX_FILES = 5

TEXT_EXTENSIONS = {
    ".txt", ".py", ".json", ".html", ".css",
    ".js", ".md", ".csv", ".xml", ".yaml",
    ".yml", ".meta", ".manifest", ".ini",
    ".cfg", ".toml", ".properties"
}

BINARY_EXTENSIONS = {
    ".dat", ".bin", ".assets", ".bundle",
    ".pak", ".obb", ".resource", ".bytes",
    ".asset", ".ress", ".bank", ".idx"
}


# =====================================
# FILE PROCESSING
# =====================================

def inspect_uploaded_file(file_path):

    path = Path(file_path)

    if not path.exists():
        return "File could not be found."

    size = path.stat().st_size

    if size > MAX_FILE_SIZE:
        return f"{path.name}: exceeds the 20 MB limit."

    raw = path.read_bytes()

    extension = path.suffix.lower()

    result = {
        "filename": path.name,
        "extension": extension,
        "size_bytes": size,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }

    if extension in TEXT_EXTENSIONS:
        try:
            content = raw.decode("utf-8")

            result["type"] = "Text / metadata"
            result["content"] = content[:50000]

        except UnicodeDecodeError:
            result["type"] = "Binary data"
            result["hex_preview"] = raw[:512].hex(" ")

    elif extension in BINARY_EXTENSIONS:
        result["type"] = "Binary asset"
        result["hex_preview"] = raw[:512].hex(" ")

    else:
        try:
            content = raw.decode("utf-8")

            result["type"] = "Detected text"
            result["content"] = content[:50000]

        except UnicodeDecodeError:
            result["type"] = "Unknown binary file"
            result["hex_preview"] = raw[:512].hex(" ")

    return result


def process_attachments(files):

    if not files:
        return [], ""

    if len(files) > MAX_FILES:
        return [], "Maximum of five attachments per message."

    results = []
    context = []

    for item in files:

        if isinstance(item, dict):
            file_path = item.get("path") or item.get("name")
        else:
            file_path = item

        if not file_path:
            continue

        try:
            result = inspect_uploaded_file(file_path)

            if isinstance(result, str):
                context.append(result)
                continue

            results.append(result)

            context.append(
                json.dumps(result, indent=2)
            )

        except Exception as error:
            context.append(
                f"Could not process attachment: {error}"
            )

    return results, "\n\n".join(context)


# =====================================
# SIMULATED STREAMING
# =====================================

def simulated_response(message, file_results):

    answer = "My AI Studio received your message.\n\n"

    if file_results:

        answer += "ATTACHMENTS RECEIVED:\n\n"

        for item in file_results:
            answer += (
                f"- {item['filename']}\n"
                f"  Type: {item['type']}\n"
                f"  Size: {item['size_bytes']} bytes\n\n"
            )

        answer += (
            "File inspection is connected to the chat input. "
            "This test version can inspect uploaded content, "
            "but AI-powered modifications and file exports "
            "are not implemented yet.\n\n"
        )

    else:
        answer += "No attachments were included.\n\n"

    answer += (
        "SIMULATED STREAMING: The external AI API "
        "was not called."
    )

    output = ""

    for word in answer.split(" "):
        output += word + " "
        yield output
        time.sleep(0.04)


# =====================================
# CHAT HANDLER
# =====================================

def stream_chat(message, history):

    if isinstance(message, dict):
        user_text = message.get("text", "")
        files = message.get("files", [])
    else:
        user_text = str(message or "")
        files = []

    if not user_text.strip() and not files:
        yield "Please enter a message or attach a file."
        return

    file_results, file_context = process_attachments(files)

    if TEST_MODE:
        yield from simulated_response(
            user_text,
            file_results
        )
        return

    yield (
        "Real API integration is not enabled "
        "in this test version."
    )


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
        "selected_model": MODEL,
        "api_called": False
    }


# =====================================
# UNIFIED CHAT INTERFACE
# =====================================

with gr.Blocks(title="My AI Studio") as demo:

    gr.Markdown(
        """
        # My AI Studio

        Your AI workspace for conversations, code,
        metadata and file inspection.
        """
    )

    gr.ChatInterface(
        fn=stream_chat,
        type="messages",
        multimodal=True,
        textbox=gr.MultimodalTextbox(
            placeholder=(
                "Ask anything or upload a file..."
            ),
            file_count="multiple",
            file_types=None,
            sources=["upload"]
        ),
        title="AI Assistant",
        description=(
            "Attach files and discuss them directly in chat. "
            "Test mode: simulated responses."
        )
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
