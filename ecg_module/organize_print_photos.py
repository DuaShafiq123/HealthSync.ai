"""
Rename and sort the phone photos of the 60 printed pages (P01-P60) for Part H2.

How the photos must be taken (one folder per phone):
    - every phone photographs ALL 60 pages IN ORDER: P01, P02, ..., P60 (no page skipped, none twice)
    - phone held sideways (landscape), page upright

What this script does:
    1. reads each phone folder; order = time the photo was taken (EXIF), else file time
    2. checks there are exactly 60 photos in each folder (stops if not)
    3. names them  P07_<phone>_1.jpg  (phone name from EXIF, else the folder name)
    4. copies P01-P40 to  train_photos/  and P41-P60 to  test_photos/
    5. makes a contact sheet per phone (all 60 photos with their new code) so you can check by eye
       that photo P07 really shows page P07 (the code is printed in the corner of each page)
    6. makes train_photos.zip for Kaggle (ONLY P01-P40)

Run from the project folder, e.g.:
    python ecg_module/organize_print_photos.py --in_dir "D:/photos_raw" --out_dir ecg_module/test_photos/print_photos

The original photos are never changed or deleted.
Needs: pip install pillow
"""
import argparse
import os
import re
import shutil
import zipfile
from datetime import datetime

from PIL import Image, ImageDraw, ImageOps

N_PAGES = 60
N_TRAIN_PAGES = 40
EXTS = (".jpg", ".jpeg", ".png")
EXIF_DATETIME_ORIGINAL = 36867
EXIF_MAKE, EXIF_MODEL = 271, 272


def exif_info(path):
    """Return (time taken or None, phone name or None)."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            sub = exif.get_ifd(0x8769)  # Exif sub-IFD holds DateTimeOriginal
            when = sub.get(EXIF_DATETIME_ORIGINAL) or exif.get(306)
            when = datetime.strptime(when.strip(), "%Y:%m:%d %H:%M:%S") if when else None
            make = (exif.get(EXIF_MAKE) or "").strip()
            model = (exif.get(EXIF_MODEL) or "").strip()
            phone = model if model else make
            return when, phone or None
    except Exception:
        return None, None


def clean_name(text):
    return re.sub(r"[^A-Za-z0-9]+", "", text).lower()[:20] or "phone"


def contact_sheet(items, title, out_path):
    thumbs = []
    for code, path in items:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((300, 300))
            tile = Image.new("RGB", (310, 330), "white")
            tile.paste(im, (5, 25))
            ImageDraw.Draw(tile).text((5, 5), code + ("  (portrait!)" if im.height > im.width else ""), fill="red")
            thumbs.append(tile)
    cols = 10
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (310 * cols, 330 * rows + 30), "white")
    ImageDraw.Draw(sheet).text((10, 8), title, fill="black")
    for i, t in enumerate(thumbs):
        sheet.paste(t, ((i % cols) * 310, 30 + (i // cols) * 330))
    sheet.save(out_path, quality=80)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True, help="Folder with one sub-folder per phone")
    ap.add_argument("--out_dir", default="ecg_module/test_photos/print_photos")
    args = ap.parse_args()

    phone_dirs = sorted(d for d in os.listdir(args.in_dir) if os.path.isdir(os.path.join(args.in_dir, d)))
    if not phone_dirs:
        raise SystemExit("No phone sub-folders found. Put each phone's photos in its own folder.")

    train_dir = os.path.join(args.out_dir, "train_photos")
    test_dir = os.path.join(args.out_dir, "test_photos")
    sheet_dir = os.path.join(args.out_dir, "check_sheets")
    for d in (train_dir, test_dir, sheet_dir):
        os.makedirs(d, exist_ok=True)

    used_names = set()
    problems = []
    for folder in phone_dirs:
        files = [os.path.join(args.in_dir, folder, f) for f in os.listdir(os.path.join(args.in_dir, folder))
                 if f.lower().endswith(EXTS)]
        if len(files) != N_PAGES:
            problems.append(f"{folder}: {len(files)} photos (must be exactly {N_PAGES})")
            continue
        info = [(f, *exif_info(f)) for f in files]
        have_time = all(w is not None for _, w, _ in info)
        if have_time:
            info.sort(key=lambda x: (x[1], os.path.basename(x[0])))
            order_by = "EXIF time"
        else:
            info.sort(key=lambda x: (os.path.getmtime(x[0]), os.path.basename(x[0])))
            order_by = "FILE time (no EXIF: was it sent by WhatsApp? check the sheet carefully)"
        phones = {p for _, _, p in info if p}
        phone = clean_name(phones.pop() if len(phones) == 1 else folder)
        base, k = phone, 2
        while phone in used_names:           # two phones of the same model
            phone, k = f"{base}{k}", k + 1
        used_names.add(phone)

        items = []
        for i, (src, _, _) in enumerate(info, start=1):
            code = f"P{i:02d}"
            ext = os.path.splitext(src)[1].lower().replace(".jpeg", ".jpg")
            name = f"{code}_{phone}_1{ext}"
            dst = os.path.join(train_dir if i <= N_TRAIN_PAGES else test_dir, name)
            shutil.copy2(src, dst)
            items.append((code, dst))
        contact_sheet(items, f"{folder} -> {phone} | order by {order_by} | check: each photo shows its own page code",
                      os.path.join(sheet_dir, f"check_{phone}.jpg"))
        print(f"{folder}: 60 photos -> phone '{phone}', order by {order_by}")

    if problems:
        print("\nNOT DONE for these folders:")
        for p in problems:
            print("  ", p)

    train_files = sorted(f for f in os.listdir(train_dir) if f.lower().endswith(EXTS))
    test_files = sorted(f for f in os.listdir(test_dir) if f.lower().endswith(EXTS))
    assert all(int(f[1:3]) <= N_TRAIN_PAGES for f in train_files), "A test page is in train_photos!"
    zip_path = os.path.join(args.out_dir, "train_photos.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
        for f in train_files:
            zf.write(os.path.join(train_dir, f), f)
    print(f"\ntrain_photos: {len(train_files)} photos (P01-P40) -> {zip_path}  <- upload ONLY this zip to Kaggle")
    print(f"test_photos:  {len(test_files)} photos (P41-P60) -> keep on the laptop, never upload")
    print(f"Check the sheets in {sheet_dir} before uploading.")


if __name__ == "__main__":
    main()
