import json
import os

# ============================================================
# INPUT FILES
# ============================================================

file1 = r"C:\Users\TITAN\Desktop\jwellery\dataset\datas\valid\_annotations_1.coco.json"
file2 = r"C:\Users\TITAN\Desktop\jwellery\dataset\datas\valid\_annotations_2.coco.json"

output_file = r"C:\Users\TITAN\Desktop\jwellery\dataset\datas\valid\_annotations.coco.json"


# ============================================================
# LOAD COCO FILES
# ============================================================

with open(file1, "r", encoding="utf-8") as f:
    coco1 = json.load(f)

with open(file2, "r", encoding="utf-8") as f:
    coco2 = json.load(f)


# ============================================================
# CREATE COMBINED COCO STRUCTURE
# ============================================================

combined = {
    "info": coco1.get("info", {}),
    "licenses": coco1.get("licenses", []),
    "categories": coco1.get("categories", []),
    "images": [],
    "annotations": []
}


# ============================================================
# CATEGORY CHECK
# ============================================================

if coco1["categories"] != coco2["categories"]:
    raise ValueError(
        "The category definitions in the two files are different."
    )


# ============================================================
# ADD FIRST DATASET
# ============================================================

combined["images"].extend(coco1["images"])
combined["annotations"].extend(coco1["annotations"])


# ============================================================
# OFFSET IDS FOR SECOND DATASET
# ============================================================

# First dataset has image IDs 0-69
max_image_id = max(img["id"] for img in coco1["images"])

# First dataset has annotation IDs 1-116
max_annotation_id = max(
    ann["id"] for ann in coco1["annotations"]
)

image_id_offset = max_image_id + 1
annotation_id_offset = max_annotation_id + 1


# ============================================================
# IMAGE ID MAPPING
# ============================================================

image_id_mapping = {}

for image in coco2["images"]:

    old_id = image["id"]
    new_id = old_id + image_id_offset

    image_id_mapping[old_id] = new_id

    new_image = image.copy()
    new_image["id"] = new_id

    combined["images"].append(new_image)


# ============================================================
# ADD SECOND DATASET ANNOTATIONS
# ============================================================

for ann in coco2["annotations"]:

    new_ann = ann.copy()

    # Change annotation ID
    new_ann["id"] = ann["id"] + annotation_id_offset

    # Change image ID
    new_ann["image_id"] = image_id_mapping[ann["image_id"]]

    combined["annotations"].append(new_ann)


# ============================================================
# SAVE
# ============================================================

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(combined, f, indent=2)


# ============================================================
# SUMMARY
# ============================================================

print("========================================")
print("COCO DATASETS COMBINED SUCCESSFULLY")
print("========================================")

print(f"Dataset 1 images       : {len(coco1['images'])}")
print(f"Dataset 2 images       : {len(coco2['images'])}")
print(f"Combined images        : {len(combined['images'])}")

print(f"Dataset 1 annotations  : {len(coco1['annotations'])}")
print(f"Dataset 2 annotations  : {len(coco2['annotations'])}")
print(f"Combined annotations   : {len(combined['annotations'])}")

print(f"\nOutput file:")
print(output_file)