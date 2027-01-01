
import gradio as gr

def respond(message, history):
    if not message.strip():
        return "Please enter a message."

    return (
        "Your AI backend is being prepared.\n\n"
        f"Your message: {message}\n\n"
        "The local language model has not been connected yet."
    )

demo = gr.ChatInterface(
    fn=respond,
    title="My AI Studio",
    description="AI chat and file editing workspace"
)

if __name__ == "__main__":
    demo.launch()
