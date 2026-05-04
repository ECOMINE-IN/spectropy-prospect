"""
Gradio entry point for the Hugging Face Space.

The frontend (spectropy-web) POSTs an AOI key and gets back a summary string
plus a public COG URL it can render as a heat-map overlay.
"""

from __future__ import annotations

import gradio as gr


SUPPORTED_AOIS = ["marlagalla"]


def predict(aoi: str) -> tuple[str, str]:
    """Run prospectivity inference for an AOI.

    Returns:
        (summary_text, cog_url)
    """
    if aoi not in SUPPORTED_AOIS:
        return f"Unsupported AOI: {aoi}", ""

    # TODO Week 8: load model, fetch fused stack from GCS, score, write COG to GCS
    summary = (
        f"Prospectivity scoring stub for {aoi}. "
        "Replace with real LightGBM inference + SHAP explanations in Week 8."
    )
    cog_url = ""
    return summary, cog_url


with gr.Blocks(title="Spectropy Prospectivity") as demo:
    gr.Markdown("# Spectropy · Prospectivity Demo")
    gr.Markdown(
        "Open research demo over the Marlagalla–Mandya Li pegmatite belt. "
        "Returns a prospectivity score map, **not** assay values."
    )
    aoi_in = gr.Dropdown(choices=SUPPORTED_AOIS, value="marlagalla", label="AOI")
    summary_out = gr.Textbox(label="Summary")
    cog_out = gr.Textbox(label="COG URL")
    btn = gr.Button("Run", variant="primary")
    btn.click(fn=predict, inputs=aoi_in, outputs=[summary_out, cog_out])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
