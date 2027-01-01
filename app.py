
import os
import json
import time
import urllib.request
import urllib.error

import gradio as gr
from fastapi import FastAPI
from fastapi.responses import JSONResponse

BASE_URL = "https://api.inferway.ai/v1"
MODEL = "deepseek/deepseek-v4.1-flash-1214"


def get_api_key():
    key = os.environ.get("INFERWAY_API_KEY")
    if not key:
        raise RuntimeError("INFERWAY_API_KEY is missing from Render Environment.")
    return key


def api_request(path, payload=None, stream=False):
    url = BASE_URL + path
    headers = {
        "Authorization": f"Bearer {get_api_key()}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
    }

    data = json.dumps(payload).encode("utf-8") if payload is not None else None

    for attempt in range(3):
        request = urllib.request.Request(
            url, data=data, headers=headers, method="POST" if data else "GET"
        )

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
                f"API error: HTTP {error.code}; "
                f"error code: {error_code}; response: {body[:1000]}"
            )

            if error.code >= 500 and attempt < 2:
                time.sleep(attempt + 1)
                continue

            raise RuntimeError(message)

        except Exception as error:
            if attempt < 2:
                time.sleep(attempt + 1)
                continue
            raise RuntimeError(f"Connection error: {error}")


def get_models():
    response = api_request("/models")
    try:
        result = json.loads(response.read().decode("utf-8"))
        return result.get("data", [])
    finally:
        response.close()


def stream_chat(message, history):
    if not message.strip():
        yield "Please enter a message."
        return

    messages = []

    for item in history or []:
        if isinstance(item, dict):
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str):
                messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": message})

    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": True
    }

    full_response = ""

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

                try:
                    chunk = json.loads(data)
                    choices = chunk.get("choices", [])

                    if not choices:
                        continue

                    delta = choices[0].get("delta", {})
                    token = delta.get("content", "")

                    if token:
                        full_response += token
                        yield full_response

                except json.JSONDecodeError:
                    continue

        finally:
            response.close()

        if not full_response:
            yield "The API returned no response text."

    except Exception as error:
        yield str(error)


app = FastAPI()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/models")
def models():
    try:
        available = get_models()
        selected = next(
            (item for item in available if item.get("id") == MODEL),
            None
        )

        return {
            "status": "model found" if selected else "model not found",
            "selected_model": MODEL,
            "model_details": selected
        }

    except Exception as error:
        return JSONResponse(
            status_code=500,
            content={"error": str(error)}
        )


demo = gr.ChatInterface(
    fn=stream_chat,
    title="My AI Studio",
    description=f"Connected model: {MODEL}",
    type="messages"
)

app = gr.mount_gradio_app(app, demo, path="/")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(app, host="0.0.0.0", port=port)
