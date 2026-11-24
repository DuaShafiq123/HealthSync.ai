"""
Make the train / validation / test file lists for PhysNet training (D-24).

Why:
    The toolbox normally splits subjects by their position in a list
    (BEGIN / END, for example the first 80%). That cannot give our own split.
    But when DO_PREPROCESS is False and FILE_LIST_PATH is a .csv file, the
    toolbox reads exactly the files listed in that .csv (column "input_files").
    So this script writes one .csv per split, and the config points to them.

The split (by subject, so all pieces of one subject are in the same list):
    VALID = the 5 POS debug subjects (D-10). They choose the best epoch.
    TEST  = 10 unseen subjects, drawn once at random (seed 2026) from the 37
            unseen subjects, BEFORE any PhysNet result existed (D-24).
            POS is scored on the same 10 subjects for a fair comparison.
    TRAIN = the other 27 unseen subjects.

The Kaggle notebook kaggle_train_physnet.ipynb runs this for you (D-26). By hand:
    python make_split_lists.py --cached <folder with the .npy files> --out <folder for the lists>

It writes train.csv, valid.csv, test.csv and split_summary.txt in --out.
It stops with an error if a subject is missing, listed twice, or a label file is missing.
"""

import argparse
import csv
import glob
import os
import re
import sys

# Do not change these lists after training has started (see D-24).
VALID_SUBJECTS = [1, 3, 8, 13, 22]
TEST_SUBJECTS = [14, 15, 25, 30, 32, 33, 41, 42, 45, 47]
TRAIN_SUBJECTS = [4, 5, 9, 10, 11, 12, 16, 17, 18, 20, 23, 24, 26, 27, 31,
                  34, 35, 36, 37, 38, 39, 40, 43, 44, 46, 48, 49]

SPLITS = [("train", TRAIN_SUBJECTS), ("valid", VALID_SUBJECTS), ("test", TEST_SUBJECTS)]


def main():
    parser = argparse.ArgumentParser(description="Make train / valid / test file lists for the toolbox.")
    parser.add_argument("--cached", required=True,
                        help="folder that holds subjectX_inputY.npy and subjectX_labelY.npy")
    parser.add_argument("--out", required=True, help="folder for train.csv, valid.csv, test.csv")
    args = parser.parse_args()

    cached = os.path.abspath(args.cached)
    if not os.path.isdir(cached):
        sys.exit("Folder not found: " + cached)

    # 1. Check that every subject is in exactly one split.
    listed = TRAIN_SUBJECTS + VALID_SUBJECTS + TEST_SUBJECTS
    repeated = sorted(set(s for s in listed if listed.count(s) > 1))
    if repeated:
        sys.exit("These subjects are in more than one split: " + str(repeated))

    # 2. Find all input files and group them by subject.
    files_by_subject = {}
    for path in glob.glob(os.path.join(cached, "subject*_input*.npy")):
        m = re.match(r"subject(\d+)_input(\d+)\.npy$", os.path.basename(path))
        if m is None:
            continue
        files_by_subject.setdefault(int(m.group(1)), []).append(path)

    in_data = set(files_by_subject)
    not_listed = sorted(in_data - set(listed))
    no_files = sorted(set(listed) - in_data)
    if not_listed:
        sys.exit("These subjects have files but are in no split: " + str(not_listed))
    if no_files:
        sys.exit("These subjects are in a split but have no files: " + str(no_files))

    # 3. Every input file needs its label file. The toolbox finds it by replacing the word
    #    "input" with "label" in the WHOLE path (BaseLoader.py line 594, commit b7500b8),
    #    so we check it the exact same way. A folder with "input" in its name (like
    #    /kaggle/input) would break this, so stop with a clear message (D-27).
    if "input" in cached:
        sys.exit("The folder path contains the word 'input': " + cached + "\n"
                 "The toolbox would look for the label files in a wrong folder. "
                 "Use a link (shortcut) to this folder at a path without 'input' (see D-27).")
    for paths in files_by_subject.values():
        for p in paths:
            label = p.replace("input", "label")
            if not os.path.exists(label):
                sys.exit("Label file missing: " + label)

    # 4. Write one .csv per split, in the same format the toolbox writes (index column + input_files).
    os.makedirs(args.out, exist_ok=True)
    lines = []
    for name, subjects in SPLITS:
        paths = []
        for s in sorted(subjects):
            paths += sorted(files_by_subject[s],
                            key=lambda p: int(re.search(r"_input(\d+)\.npy$", p).group(1)))
        out_path = os.path.join(args.out, name + ".csv")
        with open(out_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["", "input_files"])
            for i, p in enumerate(paths):
                writer.writerow([i, p])
        line = "{0}: {1} subjects, {2} pieces, subjects {3}".format(
            name, len(subjects), len(paths), sorted(subjects))
        lines.append(line)
        print(line)
        print("    saved to " + out_path)

    total = sum(len(v) for v in files_by_subject.values())
    lines.append("total: {0} subjects, {1} pieces".format(len(in_data), total))
    print(lines[-1])
    with open(os.path.join(args.out, "split_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
