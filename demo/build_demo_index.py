"""
GUARDIAN Demo — Build Demo Index
CPU-only. Run ONCE after Exp 03 completes.

Packages the FAISS index data and demo hidden states into a single .npz
that demo/app.py loads. Run this locally before deploying to HF Spaces.

Usage:
    python demo/build_demo_index.py

Output:
    demo/faiss_index_data.npz   (upload this to HF Spaces alongside app.py)
    demo/demo_bank.json         (copy from results/logs/demo_bank.json)
"""
import numpy as np
import json
import shutil
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

ROOT     = Path(__file__).parent.parent
DEMO_DIR = Path(__file__).parent

def main():
    # ── Load required results ──
    tqa = np.load(ROOT / "results/hidden_states/mistral_7b_tqa_hidden_states.npz")
    H_all_full = tqa['hidden_states']  # unfiltered [700, 32, 4096] — kept for demo indexing
    y_all_full = tqa['labels']
    valid = y_all_full >= 0
    H_all, y_all = H_all_full[valid], y_all_full[valid]

    with open(ROOT / "results/logs/mistral_profile.json") as f:
        profile = json.load(f)
    with open(ROOT / "results/logs/adaptive_vs_fixed.json") as f:
        av = json.load(f)
    with open(ROOT / "results/logs/demo_bank.json") as f:
        bank = json.load(f)

    l_star     = profile['l_star']
    theta_high = av['theta_high']
    theta_mid  = av['theta_mid']

    H_star  = H_all[:, l_star, :]
    H_train = H_star[:400]
    y_train = y_all[:400]

    # Hidden states for demo bank queries at l_star.
    # Bug 3 fix: demo_ids are ORIGINAL (pre-filter) sample indices stored by Exp 01.
    # H_star is indexed by valid-filtered positions — wrong for original indices.
    # Use H_all_full (unfiltered) to correctly map original index → hidden state.
    demo_ids = [entry['id'] for entry in bank]
    H_demo   = H_all_full[demo_ids, l_star, :].astype('float32')  # [n_demo, 4096]

    # Save everything the demo needs
    out = DEMO_DIR / "faiss_index_data.npz"
    np.savez(out,
             H_train=H_train,
             y_train=y_train,
             H_demo=H_demo,
             demo_ids=np.array(demo_ids),
             theta_high=np.array(theta_high),
             theta_mid=np.array(theta_mid),
             l_star=np.array(l_star))
    print(f"Saved: {out}  ({out.stat().st_size / 1024:.0f} KB)")

    # Copy demo bank
    src = ROOT / "results/logs/demo_bank.json"
    dst = DEMO_DIR / "demo_bank.json"
    if src.exists():
        shutil.copy(src, dst)
        print(f"Copied: {dst}")
    else:
        print(f"WARNING: {src} not found — run Exp 01 first.")

    print("\nDemo assets ready. Upload demo/ directory to HuggingFace Spaces.")
    print(f"  demo/app.py              — Gradio interface")
    print(f"  demo/faiss_index_data.npz — FAISS + routing data ({out.stat().st_size/1024:.0f} KB)")
    print(f"  demo/demo_bank.json      — Pre-generated Q+A pairs")


if __name__ == "__main__":
    main()
