
import os
import gradio as gr
from fastapi import FastAPI
from fastapi.responses import JSONResponse

def respond(message, history):
    if not message.strip():
        return "Please enter a message."
    return f"You said: {message}"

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
    print(f"Starting server on port {port}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=port)
