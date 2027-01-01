
import os
import json
import time
import urllib.request
import urllib.error

import gradio as gr
from fastapi import FastAPI
from fastapi.responses import JSONResponse

BASE_URL = "https://api.inferway.ai/v1"


def get_api_key():
    key = os.environ.get("INFERWAY_API_KEY")
    if not key:
        raise RuntimeError(
            "INFERWAY_API_KEY is missing. Add it to Render Environment."
        )
    return key


def api_request(path, payload=None, stream=False):
    key = get_api_key()
    url = BASE_URL + path

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json"
    }

    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        url, data=data, headers=headers,
        method="POST" if payload is not None else "GET"
    )

    for attempt in range(3):
        try:
            response = urllib.request.urlopen(request, timeout=120)
            return response

        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            try:
                details = json.loads(body)
                error_code = details.get("error", {}).get("code", "unknown")
            except Exception:
                error_code = "unknown"

            message = (
                f"HTTP {error.code} | Error code: {error_code} | "
                f"{body[:1000]}"
            )

            if attempt == 2 or error.code < 500:
                raise RuntimeError(message)

            time.sleep(2 ** attempt)

        except Exception as error:
            if attempt == 2:
                raise RuntimeError(str(error))
            time.sleep(2 ** attempt)


def load_models():
    response = api_request("/models")
    try:
        result = json.loads(response.read().decode("utf-8"))
    finally:
        response.close()

    models = []
    for item in result.get("data", []):
        model_id = item.get("id")
        context_length = item.get("context_length")

        if model_id and context_length is not None:
            models.append({
                "id": model_id,
                "context_length": int(context_length)
            })

    return models


try:
    MODELS = load_models()
    MODEL_CHOICES = [
        f"{item['id']} (context: {item['context_length']})"
        for item in MODELS
    ]
    MODEL_STATUS = f"{len(MODELS)} models retrieved from Inferway."
except Exception as error:
    MODELS = []
    MODEL_CHOICES = []
    MODEL_STATUS = f"Model retrieval failed: {error}"


def stream_chat(message, history, selected_model):
    if not selected_model:
        yield "Please select a model first."
        return

    model_id = selected_model.split(" (context:")[0]
    model_info = next(
        (m for m in MODELS if m["id"] == model_id), None
    )

    if not model_info:
        yield "Model information is unavailable. Refresh the app."
        return

    context_length = model_info["context_length"]

    messages = [
        {
            "role": "system",
            "content": "You are My AI Studio, a helpful assistant for coding, writing and safe file editing."
        }
    ]

    for item in history or []:
        if isinstance(item, dict):
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str):
                messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": message})

    payload = {
        "model": model_id,
        "messages": messages,
        "stream": True,
        "max_tokens": context_length
    }

    output = ""

    try:
        response = api_request(
            "/chat/completions",
            payload=payload,
            stream=True
        )

        try:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()

                if not line.startswith("data:"):
                    continue

                data = line[5:].strip()
                if data == "[DONE]":
                    break

                event = json.loads(data)
                choices = event.get("choices", [])

                if not choices:
                    continue

                token = choices[0].get("delta", {}).get("content", "")
                if token:
                    print(token, end="", flush=True)
                    output += token
                    yield output

            print("", flush=True)

        finally:
            response.close()

    except Exception as error:
        yield f"API request failed: {error}"


demo = gr.Blocks(title="My AI Studio")

with demo:
    gr.Markdown("# My AI Studio")
    gr.Markdown("Inferway-powered AI workspace")

    gr.Markdown(f"**Model discovery:** {MODEL_STATUS}")

    model_selector = gr.Dropdown(
        choices=MODEL_CHOICES,
        label="Choose your AI model",
        interactive=True,
        value=None
    )

    chatbot = gr.ChatInterface(
        fn=stream_chat,
        additional_inputs=[model_selector],
        type="messages"
    )


app = FastAPI()


@app.get("/health")
def health():
    return JSONResponse({"status": "ok"})


@app.get("/models")
def models_endpoint():
    return JSONResponse({
        "status": MODEL_STATUS,
        "models": MODELS
    })


app = gr.mount_gradio_app(app, demo, path="/")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 10000))
    print(f"My AI Studio starting on port {port}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=port)
