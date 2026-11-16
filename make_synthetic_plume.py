"""Generate a synthetic plume video with known motion (see plumeflow/synthetic.py).

    python make_synthetic_plume.py --out sample_data/synthetic_plume.mp4
    python make_synthetic_plume.py --shake 2 --out sample_data/synthetic_plume_shaky.mp4
    python make_synthetic_plume.py --onset 3 --white-cloud --out sample_data/synthetic_onset.mp4
"""
import argparse

from plumeflow.synthetic import generate

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic_plume.mp4")
    ap.add_argument("--seconds", type=float, default=16)
    ap.add_argument("--shake", type=float, default=0.0, help="camera shake amplitude (px)")
    ap.add_argument("--onset", type=float, default=0.0, help="eruption onset (s)")
    ap.add_argument("--white-cloud", action="store_true", help="add a cumulus cloud beside the plume")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    generate(a.out, a.seconds, a.shake, a.seed, a.onset, a.white_cloud)
    print("wrote", a.out)
