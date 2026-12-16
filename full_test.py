"""Compare every photo with every reference face.

The original tests used one random photo per person, so each group had only
6 to 15 same-person comparisons and the results changed on every run.
Run from the project folder: python3 full_test.py
"""
import os, hashlib
import numpy as np, pandas as pd
from analyze_face_features import analyze_face, compare_geometry

TH = np.linspace(0, 1, 1001)
LIGHT = [("small (0-15)", 0, 15), ("medium (15-40)", 15, 40), ("large (40+)", 40, 999)]


def file_hash(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def eer(genuine, impostor):
    g, i = np.sort(genuine), np.sort(impostor)
    fnr = np.searchsorted(g, TH, side="left") / len(g)
    fpr = 1 - np.searchsorted(i, TH, side="left") / len(i)
    k = np.argmin(abs(fpr - fnr))
    return (fpr[k] + fnr[k]) / 2


def report(name, df, rng, n=500):
    g, i = df[df.label == "genuine"], df[df.label == "impostor"]
    point = eer(g.score.values, i.score.values)
    # resample people, not photos: photos of one person are not independent
    people = df.probe_id.unique()
    gs = {p: g[g.probe_id == p].score.values for p in people}
    im = {p: i[i.probe_id == p].score.values for p in people}
    boot = []
    for _ in range(n):
        pick = rng.choice(people, len(people))
        a, b = np.concatenate([gs[p] for p in pick]), np.concatenate([im[p] for p in pick])
        if len(a) and len(b):
            boot.append(eer(a, b))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"{name:28} people={len(people):2} same-person={len(g):4} different={len(i):6} "
          f"EER={point:.3f} (95% range {lo:.3f}-{hi:.3f})")


def main():
    meta = pd.read_csv("faces_metadata.csv", dtype={"id": str})
    meta["id"] = meta.id.str.zfill(2)
    refs, ref_hash = {}, {}
    for uid in sorted(meta.id.unique()):
        path = f"reference/{uid}.jpg"
        refs[uid], ref_hash[uid] = analyze_face(path), file_hash(path)
    rows, skipped = [], 0
    for r in meta.itertuples():
        if file_hash(r.image_path) == ref_hash[r.id]:
            continue  # never compare a photo with itself
        probe = analyze_face(r.image_path)
        if not probe:
            skipped += 1
            continue
        for rid, ref in refs.items():
            if ref:
                rows.append((r.id, rid, r.gender, compare_geometry(probe, ref),
                             "genuine" if rid == r.id else "impostor",
                             abs(probe["lighting_score"] - ref["lighting_score"])))
    df = pd.DataFrame(rows, columns=["probe_id", "ref_id", "gender", "score", "label", "lighting_diff"])
    os.makedirs("results/full", exist_ok=True)
    df.to_csv("results/full/scores.csv", index=False)
    print(f"photos with no face found: {skipped}")
    rng = np.random.default_rng(0)
    report("all", df, rng)
    for g in ("male", "female"):
        report(g, df[df.gender == g], rng)
    for name, lo, hi in LIGHT:
        sel = (df.lighting_diff >= lo) & (df.lighting_diff < hi)
        report("lighting gap " + name, df[sel], rng)


if __name__ == "__main__":
    main()
