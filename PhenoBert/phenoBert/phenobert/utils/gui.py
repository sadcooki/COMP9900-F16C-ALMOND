import gradio as gr
import os
import sys
import csv
from datetime import datetime
import nltk
nltk.data.path.append('/app/nltk_data')


os.environ["NLTK_DATA"] = "/app/nltk_data"
# Dynamically add utils paths to ensure that you can import api.py
current_dir = os.path.dirname(os.path.abspath(__file__))
utils_dir = os.path.join(current_dir, "bert", "phenoBert-zy", "phenobert", "utils")
if utils_dir not in sys.path:
    sys.path.append(utils_dir)

from api import annotate_text

# History cache
history_list = []
flagged_dir = os.path.join(current_dir, "flagged")
os.makedirs(flagged_dir, exist_ok=True)

# Core functions used to call Gradio interface
def annotate_interface(text):
    text = text.strip().replace("\n", " ")
    if not text:
        return "", "Please enter valid text"

    try:
        result = annotate_text(text)
        log = "Success (bert)"

# Save to memory history
        history_list.append((text, result))
        if len(history_list) > 10:
            history_list.pop(0)

        return result, log
    except Exception as e:
        return "", f"Annotate fail: {e}"

# Show the last 10 history
def show_history():
    if not history_list:
        return "No history available."
    return "\n\n".join([
        f"【INPUT】{inp}\n【OUTPUT】\n{out}" for inp, out in reversed(history_list)
    ])

# Mark the record as a CSV file
def flag_callback(text, result, log):
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    filename = os.path.join(flagged_dir, f"flag-{timestamp}.csv")
    with open(filename, "w", newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["input", "output", "log"])
        writer.writerow([text, result, log])
    print(f"Flagged saved: {filename}")
    return "Flagged and saved."

# Create Gradio interface
def launch_gui():
    with gr.Blocks(title="Annotate Text System") as demo:
        gr.Markdown("""
# Annotate Text System
        **Author: Almond**
        """)

        with gr.Row():
            annotate_btn = gr.Button("Annotate")
            clear_btn = gr.Button("Clear")
            history_btn = gr.Button("Show Last 10")
            flag_btn = gr.Button("Flag")

        log_text = gr.Textbox(label="Log", lines=1, interactive=False)

        input_text = gr.Textbox(label="Enter your free text here", lines=6, placeholder="Type text here...")
        output_text = gr.Textbox(label="Annotation results", lines=10, interactive=False)
        history_text = gr.Textbox(label="Last 10 Records", lines=15, interactive=False)

# Control logic
        annotate_btn.click(
            fn=annotate_interface,
            inputs=[input_text],
            outputs=[output_text, log_text]
        )

        def do_clear():
            return "", ""

        clear_btn.click(
            fn=do_clear,
            inputs=[],
            outputs=[input_text, log_text]
        )

        history_btn.click(
            fn=show_history,
            inputs=[],
            outputs=[history_text]
        )

        def do_flag(text, result, log):
            return flag_callback(text, result, log)

        flag_btn.click(
            fn=do_flag,
            inputs=[input_text, output_text, log_text],
            outputs=[log_text]
        )

    demo.launch(server_name="0.0.0.0", server_port=7890)

if __name__ == "__main__":
    launch_gui()
