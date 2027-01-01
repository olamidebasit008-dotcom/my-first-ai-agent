
import os
import json
import urllib.request
import urllib.error

import gradio as gr
from fastapi import FastAPI
from fastapi.responses import JSONResponse

API_URL = "https://api.aimlapi.com/v1/chat/completions"
MODEL = "alibaba/qwen3.7-max"

def respond(message, history):
    api_key = os.environ.get("AI_API_KEY")

    if not api_key:
        return "Error: AI_API_KEY is missing from Render Environment."

    messages = [
        {"role": "system", "content": "You are My AI Studio, a helpful AI assistant for coding, writing, and file editing."}
    ]

    for item in history or []:
        if isinstance(item, dict) and item.get("role") in ("user", "assistant"):
            messages.append({
                "role": item["role"],
                "content": item.get("content", "")
            })

    messages.append({"role": "user", "content": message})

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.7
    }

    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            result = json.loads(response.read().decode("utf-8"))

        return result["choices"][0]["message"]["content"]

    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        return f"AI API error ({error.code}): {details[:1000]}"

    except Exception as error:
        return f"Connection error: {str(error)}"


demo = gr.ChatInterface(
    fn=respond,
    title="My AI Studio",
    description="AI chat and file editing workspace",
    type="messages"
)

app = FastAPI()

@app.get("/health")
def health():
    return JSONResponse({"status": "ok"})

app = gr.mount_gradio_app(app, demo, path="/")

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 10000))
    print(f"Starting My AI Studio on port {port}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=port)
