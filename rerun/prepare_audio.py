"""Build leak-free splits of the FSC22 spectrogram set and cache the images as one array.

The original dataset (spectro_dataset_resized/{train,test}/<class>/<file>.jpg) was
split per spectrogram, so augmented variants of one recording sit on both sides.
This script ignores that split and pools every file.

Two levels of leakage exist in FSC22:
  1. Each clip has 9 spectrograms (original + 8 speed/pitch variants).
  2. Some clips were cut from the same longer Freesound recording
     (e.g. 17548__A.wav, 17548_B.wav, ... are consecutive Fire clips).

So the split unit can be the clip or the source recording:
  --group clip    keeps a clip's 9 variants together (fixes level 1 only)
  --group source  keeps every clip of a source recording together (fixes both)
Both use the same procedure (StratifiedGroupKFold: test = 1 of 5 folds, validation =
1 of 7 folds of the rest, clients = 3 folds of what remains), so they differ only in
the grouping. Running the same model on both measures how much level-2 leakage
inflates accuracy.

Filenames look like  11_11175_faster_higher.jpg  ->  class 11, clip 11175,
variant "faster_higher". The un-augmented original is  11_11175.jpg.jpg.

Outputs (in --out):
  images.npy          uint8 [N, 224, 224, 3], every spectrogram
  index.json          per-image class / clip / source / variant / path
  split_<group>.json  test / validation / per-client clip IDs and image indices
and a compact copy of each split (clip IDs only) in splits/, which is committed.
"""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

NAME = re.compile(r"^(\d+)_(\d+)(.*)\.jpg$")


def variant_of(rest: str) -> str:
    # "" + ".jpg" (the double-.jpg original) -> "original"; "_faster_higher" -> "faster_higher"
    rest = rest.removesuffix(".jpg")
    return rest.lstrip("_") or "original"


def source_key(name: str) -> str:
    """Map FSC22's "Source File Name" to an ID for the underlying recording.

    - Most names start with the Freesound sound ID: "17548__A.wav", "17548_B.wav",
      "164274_(3)_Carpentry ... .aif.wav", "507487__elanhickler__...". Use that ID.
    - A few embed an 8-digit library ID: "tree-felli_07054077-2.wav" -> 07054077.
    - The rest are free-text names; normalise case and strip repeated extensions so
      "ice drill ... chainsaw.flac.wav" and "ice drill ... chainsaw.wav.wav" match.
    """
    name = name.strip()
    if m := re.match(r"^(\d+)", name):
        return f"freesound:{int(m[1])}"
    if m := re.search(r"_(\d{8})(?:-\d+)?\.wav$", name):
        return f"library:{m[1]}"
    base = name.lower()
    while (stem := re.sub(r"\.(wav|mp3|flac|aif|aiff)$", "", base)) != base:
        base = stem
    return f"name:{base.strip()}"


def read_metadata(path: Path) -> dict[int, dict]:
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    meta = {}
    for r in rows:
        clip = int(re.match(r"^\d+_(\d+)\.wav$", r["Dataset File Name"].strip())[1])
        meta[clip] = {
            "source_name": r["Source File Name"],
            "source": source_key(r["Source File Name"]),
            "class_id": int(r["Class ID"]),
            "class_name": r["Class Name"].strip(),
        }
    return meta


def scan(root: Path):
    rows = []
    for split in ("train", "test"):
        for path in sorted((root / split).glob("*/*.jpg")):
            m = NAME.match(path.name)
            if not m:
                raise ValueError(f"unexpected filename: {path}")
            rows.append(
                {
                    "fsc22_class": int(m[1]),
                    "clip": int(m[2]),
                    "variant": variant_of(m[3]),
                    "path": str(path.relative_to(root)),
                }
            )
    return rows


def pick_fold(clips, labels, groups, n_splits, seed):
    """Return (rest, held_out) clip arrays using one fold of StratifiedGroupKFold."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest, held = next(sgkf.split(clips, labels, groups))
    return clips[rest], clips[held]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to spectro_dataset_resized")
    ap.add_argument("--metadata", default=None, help="FSC22 metadata CSV (default: <data>/Metadata/Metadata V1.0 FSC22.csv)")
    ap.add_argument("--out", default="cache/audio")
    ap.add_argument("--clients", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0, help="seed for the split (kept fixed across runs)")
    args = ap.parse_args()

    root, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = read_metadata(Path(args.metadata) if args.metadata else root / "Metadata" / "Metadata V1.0 FSC22.csv")
    rows = scan(root)

    classes = sorted({r["fsc22_class"] for r in rows})
    label_of = {c: i for i, c in enumerate(classes)}
    for r in rows:
        r["label"] = label_of[r["fsc22_class"]]
        r["source"] = meta[r["clip"]]["source"]
        assert meta[r["clip"]]["class_id"] == r["fsc22_class"], f"class mismatch for clip {r['clip']}"

    by_clip = defaultdict(list)
    for i, r in enumerate(rows):
        by_clip[r["clip"]].append(i)
    assert set(by_clip) == set(meta), "spectrogram clips and metadata disagree"
    assert {len(v) for v in by_clip.values()} == {9}

    clips = np.array(sorted(by_clip))
    clip_label = np.array([rows[by_clip[c][0]]["label"] for c in clips])
    clip_source = np.array([meta[c]["source"] for c in clips])

    src_sizes = Counter(clip_source)
    src_classes = defaultdict(set)
    for c, s in zip(clips, clip_source):
        src_classes[s].add(meta[c]["class_name"])
    multi_class = {s: sorted(v) for s, v in src_classes.items() if len(v) > 1}
    print(
        f"{len(rows)} images, {len(clips)} clips, {len(classes)} classes, {len(src_sizes)} source recordings; "
        f"{sum(n for n in src_sizes.values() if n > 1)} clips share a source with another clip; "
        f"{len(multi_class)} sources are labelled with more than one class"
    )

    def images(cs):
        return sorted(i for c in cs for i in by_clip[int(c)])

    for group in ("source", "clip"):
        groups = clip_source if group == "source" else clips.astype(str)
        # Test: 1 of 5 folds (~20%). Validation: 1 of 7 folds of the rest (~11% overall).
        rest, test = pick_fold(clips, clip_label, groups, 5, args.seed)
        lab_of = dict(zip(clips, clip_label))
        grp_of = dict(zip(clips, groups))
        train, val = pick_fold(rest, np.array([lab_of[c] for c in rest]), np.array([grp_of[c] for c in rest]), 7, args.seed)
        # Clients: whole groups, stratified by class (an IID partition at group level).
        sgkf = StratifiedGroupKFold(n_splits=args.clients, shuffle=True, random_state=args.seed)
        client_clips = [
            train[held]
            for _, held in sgkf.split(train, np.array([lab_of[c] for c in train]), np.array([grp_of[c] for c in train]))
        ]

        # Leak checks: no group in more than one of test / validation / train, no clip lost.
        g = lambda cs: {grp_of[c] for c in cs}  # noqa: E731
        assert not (g(test) & g(val) or g(test) & g(train) or g(val) & g(train)), "group crosses a split"
        for a in range(args.clients):
            for b in range(a + 1, args.clients):
                assert not g(client_clips[a]) & g(client_clips[b]), "group shared by two clients"
        assert sorted(np.concatenate([test, val, *client_clips])) == sorted(clips)
        # Strict source check (also for the clip split, to report how leaky it is).
        src = lambda cs: {meta[int(c)]["source"] for c in cs}  # noqa: E731
        shared_src = src(test) & src(train)
        test_clips_with_train_sibling = sum(meta[int(c)]["source"] in src(train) for c in test)

        test_idx, val_idx = images(test), images(val)
        orig = lambda idx: [i for i in idx if rows[i]["variant"] == "original"]  # noqa: E731
        client_idx = [images(cc) for cc in client_clips]
        split = {
            "group": group,
            "seed": args.seed,
            "num_clients": args.clients,
            "num_classes": len(classes),
            "fsc22_classes": classes,
            "test_clips": sorted(int(c) for c in test),
            "val_clips": sorted(int(c) for c in val),
            "client_clips": [sorted(int(c) for c in cc) for cc in client_clips],
            "train_idx": sorted(i for c in client_idx for i in c),
            "test_idx": test_idx,
            "test_orig_idx": orig(test_idx),
            "val_idx": val_idx,
            "val_orig_idx": orig(val_idx),
            "client_idx": client_idx,
            "audit": {
                "test_sources_also_in_train": len(shared_src),
                "test_clips_with_a_train_sibling": test_clips_with_train_sibling,
                "test_class_counts_min_max": [
                    int(min(Counter(lab_of[c] for c in test).values())),
                    int(max(Counter(lab_of[c] for c in test).values())),
                ],
            },
        }
        (out / f"split_{group}.json").write_text(json.dumps(split))
        # Compact, committed copy: which clips went where (enough to rebuild the split).
        tracked = Path(__file__).parent / "splits"
        tracked.mkdir(exist_ok=True)
        keep = ("group", "seed", "num_clients", "test_clips", "val_clips", "client_clips", "audit")
        (tracked / f"{group}.json").write_text(json.dumps({k: split[k] for k in keep}, indent=1))
        print(
            f"[{group}] test {len(test)} clips, val {len(val)}, train {len(train)} "
            f"(clients {[len(c) for c in client_clips]} clips); "
            f"test clips per class {split['audit']['test_class_counts_min_max']}; "
            f"test clips with a same-source clip in train: {test_clips_with_train_sibling}"
        )

    index_path = out / "index.json"
    old_paths = [r["path"] for r in json.loads(index_path.read_text())] if index_path.exists() else None
    index_path.write_text(json.dumps(rows))
    (out / "multi_class_sources.json").write_text(json.dumps(multi_class, indent=1))
    (Path(__file__).parent / "splits" / "multi_class_sources.json").write_text(json.dumps(multi_class, indent=1))
    old = out / "split.json"
    if old.exists():
        old.unlink()  # superseded by split_<group>.json

    npy = out / "images.npy"
    # The cache is ordered by `rows`; reuse it only if that order is unchanged.
    if npy.exists() and old_paths == [r["path"] for r in rows]:
        print(f"{npy} already built, skipping image decode")
        return
    arr = np.lib.format.open_memmap(npy, mode="w+", dtype=np.uint8, shape=(len(rows), 224, 224, 3))
    for i, r in enumerate(rows):
        img = Image.open(root / r["path"]).convert("RGB")
        if img.size != (224, 224):
            img = img.resize((224, 224))
        arr[i] = np.asarray(img)
    arr.flush()
    print(f"wrote {npy} ({arr.nbytes / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
