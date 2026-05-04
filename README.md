# spectropy-prospect

> Mineral prospectivity ML + Hugging Face Space. Trains LightGBM on the fused 5-layer feature stack and serves a Gradio inference endpoint for the Spectropy frontend.

[![Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![HF Space](https://img.shields.io/badge/HF-Space-yellow)](https://huggingface.co/spaces/spectropy/spectropy-prospect)

## Why HF Spaces?

Per Implementation Plan §6: free tier gives us 16 GB RAM, 2 vCPU, CPU-only — sufficient to score one PRISMA tile at a time. The frontend calls this Space via REST: `https://spectropy-prospect.hf.space/api/predict`.

This repo doubles as the Space's source — pushing to the `main` branch on Hugging Face redeploys the Space.

## What this repo produces

1. **Trained baseline model:** LightGBM on stacked features; GSI documented Li occurrences as positives
2. **U-Net experiment:** raster-stack semantic segmentation (Week 8)
3. **SHAP explanations** for the "why this pixel" demo moment
4. **Gradio app (`app.py`)** for the public Space

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spectropy_prospect.train --config configs/baseline.yaml
python app.py   # launches Gradio locally on :7860
```

## Project layout

```
src/spectropy_prospect/
├── __init__.py
├── data.py              # load fused feature stack from GCS
├── model.py             # LightGBM baseline + U-Net
├── train.py
├── infer.py
└── explain.py           # SHAP wrapper
configs/
└── baseline.yaml
app.py                   # Gradio entry — picked up by HF Spaces
requirements.txt
notebooks/
└── 01_baseline.ipynb
tests/
```

## HF Space deployment

Hugging Face automatically deploys whatever's in `app.py` + `requirements.txt`. To keep it in sync with this GitHub repo, add this remote:

```bash
git remote add hf https://huggingface.co/spaces/spectropy/spectropy-prospect
git push hf main
```

## Honesty note

Per Implementation Plan §1.1 and §7: this model produces **prospectivity scores**, not assay values. La/Ce/Y and most HREE are spectrally invisible in VNIR–SWIR. The demo and any investor materials must say so.

## Contact

Spectropy · enquiry@spectropy.space
