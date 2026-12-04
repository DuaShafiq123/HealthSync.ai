import os, shutil, zipfile, sys
sys.path.insert(0, "ecg_module")
from organize_print_photos import contact_sheet

SRC = "C:/data/photos_raw/iphone14"
OUT = "C:/data/print_photos"

files = sorted(f for f in os.listdir(SRC) if f.lower().endswith(".jpg"))
assert files[0] == "IMG_E4464.JPG" and files[39] == "IMG_E4503.JPG", "Unexpected file order, stop."

items = []
for i, f in enumerate(files[:40], start=1):
    dst = os.path.join(OUT, "train_photos", f"P{i:02d}_iphone14_1.jpg")
    shutil.copy2(os.path.join(SRC, f), dst)
    items.append((f"P{i:02d}", dst))
contact_sheet(items, "iphone14 P01-P40 (training only)",
              os.path.join(OUT, "check_sheets", "check_iphone14_train.jpg"))

train = sorted(f for f in os.listdir(os.path.join(OUT, "train_photos"))
               if f.lower().endswith((".jpg", ".jpeg", ".png")))
with zipfile.ZipFile(os.path.join(OUT, "train_photos.zip"), "w", zipfile.ZIP_STORED) as zf:
    for f in train:
        zf.write(os.path.join(OUT, "train_photos", f), f)
print(len(train), "training photos in train_photos.zip")