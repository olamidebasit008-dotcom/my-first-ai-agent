import os
import gradio as gr

def respond(message, history):
    if not message.strip():
        return "Please enter a message."

    return f"Your message: {message}\n\nAI backend connection is next."

demo = gr.ChatInterface(
    fn=respond,
    title="My AI Studio",
    description="AI chat and file editing workspace"
)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860))
    )
