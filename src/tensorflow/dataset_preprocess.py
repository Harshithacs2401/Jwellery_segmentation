import os
import json
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T


class COCODataset(Dataset):
    def __init__(self, image_dir, annotation_file, transforms=None):
        self.image_dir = image_dir
        self.transforms = transforms

        # Load COCO JSON
        with open(annotation_file, "r") as f:
            self.coco = json.load(f)

        self.images = self.coco["images"]
        self.annotations = self.coco["annotations"]

        # Map image_id -> annotations
        self.image_to_annotations = {}

        for ann in self.annotations:
            image_id = ann["image_id"]

            if image_id not in self.image_to_annotations:
                self.image_to_annotations[image_id] = []

            self.image_to_annotations[image_id].append(ann)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_info = self.images[idx]

        image_id = image_info["id"]
        file_name = image_info["file_name"]

        image_path = os.path.join(self.image_dir, file_name)

        # Load image
        image = Image.open(image_path).convert("RGB")

        # Get annotations
        annotations = self.image_to_annotations.get(image_id, [])

        boxes = []
        labels = []

        for ann in annotations:
            x, y, w, h = ann["bbox"]

            # COCO:
            # [x, y, width, height]
            #
            # PyTorch:
            # [x_min, y_min, x_max, y_max]

            boxes.append([
                x,
                y,
                x + w,
                y + h
            ])

            labels.append(ann["category_id"])

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([image_id])
        }

        if self.transforms:
            image = self.transforms(image)

        return image, target


# --------------------------------------------------
# Transforms
# --------------------------------------------------

transform = T.Compose([
    T.ToTensor()
])


# --------------------------------------------------
# Dataset paths
# --------------------------------------------------

DATASET_DIR = r"C:\Users\TITAN\Desktop\jwellery\dataset\datas"

# --------------------------------------------------
# DataLoader
# --------------------------------------------------

def collate_fn(batch):
    return tuple(zip(*batch))

################################################ important ######################################
def load_dataset(DATASET_DIR:str = None, split:str = "train",batch_size:int = 4,shuffle:bool = True, transform = transform):
    dataset = COCODataset(
        image_dir=os.path.join(DATASET_DIR, split),
        annotation_file=os.path.join(
            DATASET_DIR,
            split,
            "_annotations.coco.json"
        ),
        transforms=transform
    )

    train_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate_fn
    )
    return train_loader

######################################################################################

# --------------------------------------------------
# Test
# --------------------------------------------------

# if __name__ == "__main__":

#     images, targets = next(iter(train_loader))

#     print("Number of images:", len(images))

#     print("First image shape:", images[0].shape)

#     print("First image boxes:")
#     print(targets[0]["boxes"])

#     print("First image labels:")
#     print(targets[0]["labels"])
