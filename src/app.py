"""Local web app: speak Swiss German into the microphone, read written Swiss German.

    uv run python src/app.py            # opens http://127.0.0.1:7860 in the browser

Runs entirely on this machine (MPS on Apple silicon). Nothing is uploaded:
the server listens on localhost only and no public share link is created.

What it does:
  * microphone (or a dropped audio file) -> fine-tuned Whisper (base + LoRA
    from runs/v2_folded_final) -> text in the model's Dieth-style spelling.
  * transcribes automatically when you stop recording.
  * optional: the same audio through zero-shot Whisper, to see the Standard
    German it would have produced. That model is loaded only the first time
    the box is ticked (another ~3 GB of memory).
  * keeps a history of this session's transcriptions (lost on restart).
"""

from __future__ import annotations

import argparse
import time

import gradio as gr
import transformers

from transcribe import DEFAULT_ADAPTER, SR, Transcriber

# transformers warns on every decode that max_new_tokens overrides the
# checkpoint's max_length (448). True, harmless, and it floods the console.
transformers.logging.set_verbosity_error()

MODELS: dict[str, Transcriber] = {}


def get_model(kind: str) -> Transcriber:
    if kind not in MODELS:
        print(f"loading {kind} model ...", flush=True)
        MODELS[kind] = Transcriber(DEFAULT_ADAPTER if kind == "finetuned" else None)
    return MODELS[kind]


def run(audio, compare: bool, history: list[dict]):
    if audio is None:
        return "", "", "No audio yet: record something or drop a file.", render(history), history
    sr, data = audio
    ft = get_model("finetuned")
    wav = ft.prepare(data, sr)
    seconds = len(wav) / SR
    if seconds < 0.3:
        return "", "", "Recording too short.", render(history), history

    t0 = time.time()
    text = ft.transcribe(wav)
    took = time.time() - t0
    info = f"{seconds:.1f} s audio, transcribed in {took:.1f} s on {ft.device}"
    if seconds > 30:
        info += " (longer than 30 s: cut into pieces, check the joins)"

    zs_text = ""
    if compare:
        t0 = time.time()
        zs_text = get_model("zeroshot").transcribe(wav)
        info += f"; zero-shot {time.time() - t0:.1f} s"

    history = [{"time": time.strftime("%H:%M:%S"), "seconds": seconds, "text": text,
                "zeroshot": zs_text}] + history
    return text, zs_text, info, render(history), history


def render(history: list[dict]) -> str:
    if not history:
        return "_Nothing transcribed yet._"
    lines = []
    for h in history:
        lines.append(f"**{h['time']}** · {h['seconds']:.1f} s  \n{h['text'] or '_(empty)_'}")
        if h["zeroshot"]:
            lines.append(f"<small>zero-shot: {h['zeroshot']}</small>")
    return "\n\n".join(lines)


def build() -> gr.Blocks:
    with gr.Blocks(title="Schwiizerdütsch STT") as demo:
        gr.Markdown(
            "# Schwiizerdütsch → written Swiss German\n"
            "Record a sentence (up to ~30 s works best), stop, and the text appears. "
            "Spelling follows the ArchiMob transcribers (Dieth, lowercase, no punctuation), "
            "so expect *geschter* rather than *gester*. Runs locally; nothing leaves this machine.")
        history = gr.State([])
        audio = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Speak or drop a file")
        with gr.Row():
            go = gr.Button("Transcribe", variant="primary")
            compare = gr.Checkbox(label="Also show zero-shot Whisper (Standard German, loads ~3 GB on first use)",
                                  value=False)
        text = gr.Textbox(label="Written Swiss German", lines=3, buttons=["copy"])
        zs = gr.Textbox(label="Zero-shot Whisper", lines=2, visible=False)
        info = gr.Markdown()
        gr.Markdown("### This session")
        hist_md = gr.Markdown(render([]))

        compare.change(lambda c: gr.update(visible=c), compare, zs)
        outputs = [text, zs, info, hist_md, history]
        for event in (audio.stop_recording, audio.upload, go.click):
            event(run, [audio, compare, history], outputs)
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    get_model("finetuned").warm_up()    # load and warm up before the page opens, not on first click
    demo = build()
    demo.queue(default_concurrency_limit=1)   # one model, one request at a time
    demo.launch(server_name="127.0.0.1", server_port=args.port,
                inbrowser=not args.no_browser, share=False)


if __name__ == "__main__":
    main()
