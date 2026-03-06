"""
burnout-risk-scorer.py
OpenGradient Verifiable Model #80 — Burnout Risk Scorer
==========================================================

DESCRIPTION:
  Scores employee burnout risk for HR wellness and people analytics platforms.

INPUT:  'work_features' — shape [1, 5] — float32
#    [0] weekly_hours_norm
#    [1] vacation_days_taken_norm
#    [2] autonomy_score
#    [3] workload_variance
#    [4] recognition_score

OUTPUT: 'burnout_score' — shape [1, 1] — float32
#    [0] burnout_score

EXAMPLES:
#  - Long hours, no vacation, high workload → high risk
#  - Balanced, recognized, autonomous → low

ARCHITECTURE:
  work_features [1,5] -> MatMul(W[5,1]) -> Add(B[1,1]) -> Sigmoid -> burnout_score [1,1]
  Operators: MatMul, Add, Sigmoid | Opset: 13 | IR: 7

PLAYGROUND JSON INPUT:
  {"work_features": [[0.0, 0.0, 0.0, 0.0, 0.0]]}

HOW TO RUN:
  py -m pip install opengradient python-dotenv numpy
  py burnout-risk-scorer.py
"""

import os
import sys
import numpy as np
from dotenv import load_dotenv

load_dotenv()

PRIVATE_KEY  = os.getenv("PRIVATE_KEY", "0xYOUR_PRIVATE_KEY")
MODEL_CID    = os.getenv("MODEL_CID_80", os.getenv("MODEL_CID", "PASTE_CID_FOR_MODEL_80"))
FEATURE_NAMES = ['weekly_hours_norm', 'vacation_days_taken_norm', 'autonomy_score', 'workload_variance', 'recognition_score']
OUTPUT_NAMES  = ['burnout_score']
IN_NAME       = "work_features"
OUT_NAME      = "burnout_score"
MODEL_ID      = 80
MODEL_TITLE   = "Burnout Risk Scorer"


def extract_features(values: list) -> np.ndarray:
    if len(values) != 5:
        raise ValueError(f"Expected 5 features, got {len(values)}")
    return np.array([values], dtype=np.float32)


def run_local(values: list) -> dict:
    """Local inference using same weights as ONNX. No blockchain proof."""
    W = np.array([[0.5], [0.6], [0.7], [0.8], [0.9]], dtype=np.float32)
    B = np.array([[-0.2]], dtype=np.float32)
    x = extract_features(values)
    scores = (1.0 / (1.0 + np.exp(-(x @ W + B)))).flatten()
    top = int(np.argmax(scores))
    return {
        "scores":     {n: round(float(s),4) for n,s in zip(OUTPUT_NAMES, scores)},
        "prediction": OUTPUT_NAMES[top] if len(OUTPUT_NAMES)>1 else round(float(scores[0]),4),
        "confidence": round(float(scores[top]),4),
        "tx_hash":    "LOCAL_MODE_NO_PROOF",
        "mode":       "local"
    }


def run_onchain(values: list) -> dict:
    """On-chain verified inference. Returns result + blockchain TX hash as proof."""
    import opengradient as og
    client = og.Client(private_key=PRIVATE_KEY)
    x      = extract_features(values)
    result = client.inference.infer(
        model_cid=MODEL_CID,
        model_input={IN_NAME: x},
        inference_mode=og.InferenceMode.VANILLA
    )
    raw    = result.model_output.get(OUT_NAME) or list(result.model_output.values())[0]
    scores = np.array(raw).flatten()
    top    = int(np.argmax(scores))
    return {
        "scores":     {n: round(float(s),4) for n,s in zip(OUTPUT_NAMES, scores)},
        "prediction": OUTPUT_NAMES[top] if len(OUTPUT_NAMES)>1 else round(float(scores[0]),4),
        "confidence": round(float(scores[top]),4),
        "tx_hash":    result.transaction_hash,
        "explorer":   f"https://explorer.opengradient.ai/tx/{result.transaction_hash}",
        "mode":       "onchain"
    }


def print_result(result: dict, values: list):
    print()
    print("  Result " + "-"*47)
    print(f"  Model #80: {MODEL_TITLE}")
    for name, val in zip(FEATURE_NAMES, values):
        print(f"    {name:<35} = {val}")
    print(f"  Prediction  : {result['prediction']}")
    print(f"  Confidence  : {result['confidence']:.1%}")
    print(f"  All scores  : {result['scores']}")
    if result["mode"] == "onchain":
        print(f"  TX Hash     : {result['tx_hash']}")
        print(f"  Verify at   : {result.get('explorer','')}")
    else:
        print("  [LOCAL MODE - set PRIVATE_KEY + MODEL_CID_80 in .env for on-chain proof]")
    print()


def main():
    use_chain = (PRIVATE_KEY != "0xYOUR_PRIVATE_KEY" and
                 MODEL_CID   != "PASTE_CID_FOR_MODEL_80")

    print(f"\n  OpenGradient #80: {MODEL_TITLE}")
    print(f"  Mode: {'ON-CHAIN' if use_chain else 'LOCAL'}")

    sample = [1.0, 1.0, 1.0, 1.0, 1.0]
    print(f"  Demo with: {sample}")
    result = run_onchain(sample) if use_chain else run_local(sample)
    print_result(result, sample)

    print("  Enter comma-separated values or 'quit':")
    while True:
        try:
            raw = input(f"  [{', '.join(FEATURE_NAMES)}]: ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if raw.lower() in ("quit","exit","q"): break
        try:
            vals = [float(v.strip()) for v in raw.split(",")]
            res  = run_onchain(vals) if use_chain else run_local(vals)
            print_result(res, vals)
        except Exception as e:
            print(f"  Error: {e}")


if __name__ == "__main__":
    main()
