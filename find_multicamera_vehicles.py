import os
import csv
from collections import defaultdict

# ============================================================
# CITYFLOW MULTI-CAMERA VEHICLE ANALYSIS
# ============================================================

DATASET_DIR = "Dataset License AI C2022"

# Change this if your dataset folder has a different name
TRAIN_DIR = os.path.join(DATASET_DIR, "train")

print("=" * 60)
print("CITYFLOW MULTI-CAMERA VEHICLE ANALYSIS")
print("=" * 60)

print("Dataset:", DATASET_DIR)
print()

# ------------------------------------------------------------
# Find annotation files
# ------------------------------------------------------------

annotation_files = []

for root, dirs, files in os.walk(DATASET_DIR):
    for file in files:
        if file.lower().endswith((".txt", ".csv", ".json")):
            annotation_files.append(os.path.join(root, file))

print("Annotation/data files found:", len(annotation_files))
print()

for f in annotation_files[:30]:
    print(f)

print()
print("=" * 60)
print("NEXT")
print("=" * 60)