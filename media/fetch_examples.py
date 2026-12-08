"""Fetch one example study and save what the model diagram needs.

For one training study this script:
  1. downloads its DICOM files (one byte-range request to the competition archive, about 60 MB,
     into a temporary folder that is deleted afterwards);
  2. preprocesses every series exactly as the pipeline does (30 slices, 384 x 384, cropped);
  3. runs the submitted model on it (fine-tuned ConvNeXt-Tiny + Stage A, five folds) and reads
     out the attention weight each slice received;
  4. writes a few slices per series as PNG and the weights as JSON into media/examples/.

It needs the project code (src/kneelib, tools/remote_zip.py), which lives on the `stage-b`
branch; point --code at a checkout of it. draw_model_diagram.py then needs only matplotlib.

  python media/fetch_examples.py --code ../RSNA-knee-classification-work
  python media/fetch_examples.py --code ... --study <StudyInstanceUID>     # another example
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(HERE, "examples")
N_SHOWN = 5          # slices saved per series, evenly spread over the series


def pick_study(series, sides):
    """First right knee (by DICOM tag, so nothing is mirrored) that has each of the six series
    types exactly once. Any study would do; this one makes the picture complete and simple."""
    tagged_right = set(sides[(sides.side == "R") & (sides.source == "tag")].StudyInstanceUID)
    for study, g in series.groupby("StudyInstanceUID"):
        if study in tagged_right and len(g) == 6 and g.type.nunique() == 6:
            return study
    raise SystemExit("no study with all six series types found")


def to_png(slice_2d, lo, hi):
    """z-scored float image -> 8-bit grey, using the series' own display range."""
    img = np.clip((slice_2d - lo) / (hi - lo), 0, 1)
    return Image.fromarray((img * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, help="checkout that contains src/kneelib and tools/remote_zip.py")
    ap.add_argument("--study", default=None)
    args = ap.parse_args()
    code = os.path.abspath(args.code)
    sys.path[:0] = [os.path.join(code, "src"), os.path.join(code, "tools")]
    import remote_zip
    from kneelib import encoder, paths, preprocess, stage_a

    series = pd.read_csv(os.path.join(REPO, "data/comp/train_series.csv"))
    series["type"] = [paths.series_type(p, f) for p, f in zip(series.Anatomical_Plane, series.Fluid_Sensitive)]
    sides = pd.read_csv(os.path.join(REPO, "outputs/s04_laterality/study_side.csv"))
    study = args.study or pick_study(series, sides)
    side = sides.set_index("StudyInstanceUID").side[study]
    rows = series[series.StudyInstanceUID == study].sort_values("type")
    print(f"study ...{study[-8:]}: {len(rows)} series, side {side}")

    # --- 1. download the study's files into a temporary folder
    tmp = tempfile.mkdtemp(prefix="knee_example_")
    try:
        archive = remote_zip.Archive()
        table = remote_zip.study_table(pd.read_parquet(os.path.join(REPO, "data/comp/archive_index.parquet")))
        n_files, n_bytes = remote_zip.fetch_study(archive, table[table.study == study], tmp)
        print(f"downloaded {n_files} files, {n_bytes / 1e6:.0f} MB")

        # --- 2. preprocess each series the way the pipeline does
        enc_json = os.path.join(REPO, "outputs/s09_stage_b/encoder.json")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        enc, info = encoder.load_encoder(enc_json, device)
        cfg = preprocess.PrepConfig(**info["prep"])
        vols = []
        for r in rows.itertuples():
            d = preprocess.preprocess_series(paths.series_dir(tmp, "train", study, r.SeriesInstanceUID), cfg)
            plane = d["plane"] if d["plane"] >= 0 else r.type // 2
            d["x"] = preprocess.mirror_to_right(d["x"], d["n_valid"], plane, side)   # no-op for a right knee
            vols.append(d)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # --- 3. slice embeddings, then the attention weights of the five fold models
    emb = torch.from_numpy(encoder.embed_many(enc, [(d["x"], d["n_valid"]) for d in vols], device)).float().to(device)
    n_valid = torch.tensor([d["n_valid"] for d in vols], device=device)
    sa_dir = os.path.join(REPO, "outputs/s06_stage_a_b")
    with open(os.path.join(sa_dir, "stage_a.json")) as f:
        sa = json.load(f)
    weights, probs = [], []
    for fold in range(sa["n_folds"]):
        model = stage_a.build_model(sa["cfg"], sa["emb_dim"], len(sa["labels"])).to(device).eval()
        model.load_state_dict(torch.load(os.path.join(sa_dir, f"stage_a_fold{fold}.pt"), map_location=device))
        with torch.no_grad():
            pool = model.pool
            # the same three lines as SeriesPooler.forward, stopped at the weights
            packed = torch.nn.utils.rnn.pack_padded_sequence(emb, n_valid.cpu(), batch_first=True, enforce_sorted=False)
            h, _ = torch.nn.utils.rnn.pad_packed_sequence(pool.lstm(packed)[0], batch_first=True, total_length=emb.shape[1])
            mask = torch.arange(emb.shape[1], device=device)[None] < n_valid[:, None]
            w = torch.softmax(pool.attn(h).squeeze(-1).masked_fill(~mask, float("-inf")), dim=1)
            weights.append(w.cpu().numpy())
            types = torch.tensor(rows.type.values, device=device)
            logits = model(emb, n_valid, torch.zeros_like(types), types, 1)
            probs.append(torch.sigmoid(logits)[0].cpu().numpy())
    weights, probs = np.mean(weights, axis=0), np.mean(probs, axis=0)

    # --- 4. save a few slices per series and the numbers
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
    meta = {"study_suffix": study[-8:], "side": side, "labels": sa["labels"],
            "probabilities": [round(float(p), 3) for p in probs], "series": []}
    for d, r, w in zip(vols, rows.itertuples(), weights):
        n = d["n_valid"]
        x = d["x"][:n].float().numpy()
        lo, hi = np.percentile(x, [0.5, 99.5])
        shown = [int(round(i)) for i in np.linspace(0.12, 0.88, N_SHOWN) * (n - 1)]
        name = paths.TYPE_NAMES[r.type]
        for i in shown:
            to_png(x[i], lo, hi).save(os.path.join(OUT, f"{name}_{i:02d}.png"))
        meta["series"].append({"type": name, "plane": r.Anatomical_Plane, "fluid_sensitive": int(r.Fluid_Sensitive),
                               "n_slices_in_file": d["n_slices"], "n_valid": n, "shown": shown,
                               "attention": [round(float(v), 4) for v in w[:n]]})
        print(f"{name:13s} {d['n_slices']:3d} slices in the file, {n} kept; highest attention on slice {int(w[:n].argmax())}"
              f" ({w[:n].max():.2f})")
    with open(os.path.join(OUT, "examples.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("model output:", ", ".join(f"{l} {p:.2f}" for l, p in zip(sa["labels"], probs)))
    print("written to", OUT)


if __name__ == "__main__":
    main()
