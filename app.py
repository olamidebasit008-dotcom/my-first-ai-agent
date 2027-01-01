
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
        raise RuntimeError("INFERWAY_API_KEY is missing from Render Environment.")
    return key


def api_request(path, payload=None):
    headers = {
        "Authorization": f"Bearer {get_api_key()}",
        "Content-Type": "application/json"
    }

    data = json.dumps(payload).encode("utf-8") if payload else None

    request = urllib.request.Request(
        BASE_URL + path,
        data=data,
        headers=headers,
        method="POST" if payload else "GET"
    )

    for attempt in range(3):
        try:
            return urllib.request.urlopen(request, timeout=120)

        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(body)
                error_code = parsed.get("error", {}).get("code", "unknown")
            except Exception:
                error_code = "unknown"

            raise RuntimeError(
                f"HTTP {error.code} | Error code: {error_code} | {body[:1000]}"
            )

        except Exception:
            if attempt == 2:
                raise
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
        context = item.get("context_length")

        if model_id and isinstance(context, int):
            models.append({
                "id": model_id,
                "context_length": context
            })

    return models


try:
    MODELS = load_models()
    MODEL_CHOICES = [m["id"] for m in MODELS]
    MODEL_STATUS = f"{len(MODELS)} models retrieved."
except Exception as error:
    MODELS = []
    MODEL_CHOICES = []
    MODEL_STATUS = f"Model discovery failed: {error}"


def stream_chat(message, history, selected_model):
    if not selected_model:
        yield "Please select a model first."
        return

    model = next(
        (m for m in MODELS if m["id"] == selected_model),
        None
    )

    if not model:
        yield "Selected model is unavailable."
        return

    messages = [{
        "role": "system",
        "content": "You are My AI Studio, a helpful assistant for coding, writing and safe file editing."
    }]

    for item in history or []:
        if isinstance(item, dict):
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str):
                messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": message})

    payload = {
        "model": selected_model,
        "messages": messages,
        "stream": True,
        "max_tokens": model["context_length"]
    }

    output = ""

    try:
        response = api_request("/chat/completions", payload)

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

                if choices:
                    token = choices[0].get("delta", {}).get("content", "")
                    if token:
                        output += token
                        print(token, end="", flush=True)
                        yield output

        finally:
            response.close()

    except Exception as error:
        yield f"API error: {error}"


with gr.Blocks(title="My AI Studio") as demo:
    gr.Markdown("# My AI Studio")
    gr.Markdown("Inferway-powered AI workspace")

    gr.Markdown(f"**Model discovery:** {MODEL_STATUS}")

    model_selector = gr.Dropdown(
        choices=MODEL_CHOICES,
        label="Choose your AI model",
        interactive=True,
        value=None
    )

    chatbot = gr.Chatbot(type="messages", height=500)
    message_box = gr.Textbox(
        placeholder="Ask My AI Studio anything...",
        label="Your message"
    )

    def submit_message(message, history, selected_model):
        if not message.strip():
            yield history, ""
            return

        history = history or []
        history.append({"role": "user", "content": message})

        answer = ""

        for partial in stream_chat(message, history[:-1], selected_model):
            answer = partial
            updated = history + [{"role": "assistant", "content": answer}]
            yield updated, ""

    message_box.submit(
        submit_message,
        inputs=[message_box, chatbot, model_selector],
        outputs=[chatbot, message_box]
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
