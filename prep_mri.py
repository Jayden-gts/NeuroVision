
import csv
import random
import sys
from pathlib import Path

from PIL import Image

SRC = Path(sys.argv[1])
OUT = Path(sys.argv[2])

TRAIN_PER_CLASS = 300
TEST_PER_CLASS = 100
SEED = 42

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# Rename the original dataset classes
CLASS_NAMES = {
    "NonDemented": "Non",
    "VeryMildDemented": "VeryMild",
    "MildDemented": "Mild",
    "ModerateDemented": "Moderate"
}

random.seed(SEED)
rows = []

for class_dir in sorted(p for p in SRC.iterdir() if p.is_dir()):

    original_name = class_dir.name

    if original_name not in CLASS_NAMES:
        raise SystemExit(f"Unexpected class folder: {original_name}")

    class_name = CLASS_NAMES[original_name]

    files = sorted(
        f for f in class_dir.rglob("*")
        if f.suffix.lower() in EXTS
    )

    need = TRAIN_PER_CLASS + TEST_PER_CLASS

    if len(files) < need:
        raise SystemExit(
            f"{original_name}: only {len(files)} images, need {need}"
        )

    random.shuffle(files)

    splits = {
        "train": files[:TRAIN_PER_CLASS],
        "test": files[TRAIN_PER_CLASS:need]
    }

    for split, items in splits.items():

        dest = OUT / split / class_name
        dest.mkdir(parents=True, exist_ok=True)

        for i, f in enumerate(items):

            name = f"{class_name}_{i:04d}.jpg"

            with Image.open(f) as img:
                img.convert("RGB").save(
                    dest / name,
                    quality=95
                )

            rows.append([
                split,
                class_name,
                name,
                str(f)
            ])

with open(OUT / "manifest.csv", "w", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(["split", "class", "file", "source"])
    writer.writerows(rows)

print(f"Done: {len(rows)} images in {OUT}")
print("Classes:", ", ".join(CLASS_NAMES.values()))
