import tensorflow as tf
import os
import json
from typing import Any
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,roc_curve,precision_recall_curve,auc)
import numpy as np
import matplotlib.pyplot as plt
from pycocotools.coco import COCO
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# def APR_calculation(model:Any , dataset:Any):
#     y_true = []
#     y_pred = []

#     for X_batch, Y_batch in dataset:

#         predictions = model(X_batch, training=False)

#         # Binary classification
#         # predictions = tf.sigmoid(predictions)
#         predictions = tf.cast(predictions >= 0.5, tf.int32)

#         y_true.extend(Y_batch.numpy().flatten())
#         y_pred.extend(predictions.numpy().flatten())

#     y_true = np.array(y_true)
#     y_prob = np.array(y_prob)

#     y_pred = (y_prob >= 0.5).astype(int)
#     return y_true,y_pred,y_prob

# def graphs(x,y,label:str = "label", X: str = "X label",Y: str = "Y label", title: str = "title", curve_type:str = None):
#     plt.figure(figsize=(7, 6))

#     plt.plot(x,y,label = label,linewidth=2)
#     if curve_type == "ROC-AUC":
#         plt.plot([0, 1],[0, 1],"--",color="gray")

#     plt.xlabel(X)
#     plt.ylabel(Y)
#     plt.title(title)
#     plt.legend()
#     plt.grid(alpha=0.3)
#     plt.show()


# y_true,y_pred,y_prob = APR_calculation()
# accuracy = accuracy_score(y_true, y_pred)
# precision = precision_score(y_true,y_pred,zero_division=0)
# recall = recall_score(y_true,y_pred,zero_division=0)
# f1 = f1_score(y_true,y_pred,zero_division=0)
# # roc_auc = roc_auc_score(y_true,y_prob)
# # fpr, tpr, _ = roc_curve(y_true,y_prob)
# graphs(label= f"ROC-AUC = {roc_auc:.4f}", X = "False Positive Rate",Y = "True Positive Rate", title ="ROC Curve", curve_type = "ROC-AUC")
# # precision_curve, recall_curve, _ = precision_recall_curve(y_true,y_prob)
# # pr_auc = auc(recall_curve,precision_curve)
# graphs(label= f"PR-AUC = {pr_auc:.4f}", X = "Recall",Y = "Precision", title ="Precision-Recall Curve", curve_type = None)
# cm = confusion_matrix(y_true, y_pred)
# disp = ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=["Negative", "Positive"])
# disp.plot(cmap="Blues", values_format="d")
# plt.title("Confusion Matrix")
# plt.show()


def load_coco_dataset_old(dataset_path, split, image_size, batch_size):
    split_path = os.path.join(dataset_path, split)
    annotation_file = os.path.join(split_path,"_annotations.coco.json")
    with open(annotation_file, "r") as f:
        coco = json.load(f)

    # COCO image_id -> image information
    images = {img["id"]: img for img in coco["images"]}

    # image_id -> labels
    image_labels = {}
    for annotation in coco["annotations"]:
        image_id = annotation["image_id"]
        category_id = annotation["category_id"]

        if image_id not in image_labels:
            image_labels[image_id] = []

        image_labels[image_id].append(category_id)

    image_paths = []
    labels = []
    for image_id, img_info in images.items():

        filename = img_info["file_name"]
        image_path = os.path.join(split_path, filename)

        if not os.path.exists(image_path):
            continue

        # For binary classification:
        # category 1 (necklace) -> 1
        # category 0 (AR-project) -> 0

        categories = image_labels.get(image_id, [])

        label = 1 if 1 in categories else 0

        image_paths.append(image_path)
        labels.append(label)

    print(f"{split}: {len(image_paths)} images")

    print("Labels:",np.unique(labels, return_counts=True))

    def load_image(path, label):
        image = tf.io.read_file(path)
        image = tf.image.decode_jpeg(image, channels=3)
        image = tf.image.resize(image,image_size)
        image = tf.cast(image, tf.float32) / 255.0
        label = tf.cast(label, tf.float32)
        return image, label

    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
    dataset = dataset.map(load_image,num_parallel_calls=tf.data.AUTOTUNE)

    if split == "train":
        dataset = dataset.shuffle(len(image_paths))
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    class_names = [category["name"] for category in coco["categories"]]

    return dataset,class_names




def create_mask(coco, image_id, height, width):

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    annotation_ids = coco.getAnnIds(
        imgIds=[image_id]
    )

    annotations = coco.loadAnns(annotation_ids)

    for annotation in annotations:

        # Only foreground objects
        category_id = annotation["category_id"]

        if category_id != 1:
            continue

        binary_mask = coco.annToMask(annotation)

        mask = np.maximum(
            mask,
            binary_mask
        )

    return mask



def plot_all_curves(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true,y_prob)
    roc_auc = roc_auc_score(y_true,y_prob)
    precision, recall, thresholds = precision_recall_curve(y_true,y_prob)
    pr_auc = auc(recall,precision)
    plt.figure(figsize=(16, 12))
    plt.subplot(2, 2, 1)
    plt.plot(fpr,tpr,color="blue",linewidth=2,label=f"ROC-AUC = {roc_auc:.4f}")
    plt.plot([0, 1],[0, 1],color="gray",linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.subplot(2, 2, 2)
    plt.plot(thresholds,precision[:-1],color="green",linewidth=2)
    plt.xlabel("Threshold")
    plt.ylabel("Precision")
    plt.title("Precision Curve")
    plt.grid(alpha=0.3)
    plt.subplot(2, 2, 3)
    plt.plot(thresholds,recall[:-1],color="orange",linewidth=2)
    plt.xlabel("Threshold")
    plt.ylabel("Recall")
    plt.title("Recall Curve")
    plt.grid(alpha=0.3)
    plt.subplot(2, 2, 4)
    plt.plot(recall,precision,color="red",linewidth=2,label=f"PR-AUC = {pr_auc:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(y_true, y_prob, threshold=0.5):

    # Convert probability to binary prediction
    y_pred = (
        y_prob >= threshold
    ).astype(np.uint8)

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    # Extract values
    TN, FP, FN, TP = cm.ravel()

    print("\nConfusion Matrix")
    print("----------------")
    print(f"True Negative  (TN): {TN}")
    print(f"False Positive (FP): {FP}")
    print(f"False Negative (FN): {FN}")
    print(f"True Positive  (TP): {TP}")

    # Plot
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "Background",
            "Foreground"
        ]
    )
    disp.plot(cmap="Blues",values_format="d")
    plt.title(f"Confusion Matrix (Threshold = {threshold})")
    plt.tight_layout()
    plt.show()

    return cm