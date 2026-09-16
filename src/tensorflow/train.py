import tensorflow as tf
import numpy as np
from typing import Any
import numpy.typing as npt
from tqdm import tqdm
from model_architecture import UNetModel
import os
from FullArchiecture import architecture_flow
from dependency import update_yaml
from optimizer import optimiserse
from train_dependency import plot_all_curves
default_data = update_yaml()
from dataset_preprocess import load_dataset
import torchvision.transforms as T


def debug_predictions(y_true, y_pred):
    y_prob = tf.sigmoid(y_pred)

    tf.print("y_true min:", tf.reduce_min(y_true))
    tf.print("y_true max:", tf.reduce_max(y_true))
    tf.print("y_true mean:", tf.reduce_mean(y_true))

    tf.print("logits min:", tf.reduce_min(y_pred))
    tf.print("logits max:", tf.reduce_max(y_pred))
    tf.print("logits mean:", tf.reduce_mean(y_pred))

    tf.print("prob min:", tf.reduce_min(y_prob))
    tf.print("prob max:", tf.reduce_max(y_prob))
    tf.print("prob mean:", tf.reduce_mean(y_prob))


def mean_iou(y_true, y_pred):
    y_pred = tf.sigmoid(y_pred)
    y_pred = tf.cast(y_pred > 0.5, tf.float32)
    y_true = tf.cast(y_true > 0.5, tf.float32)

    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - intersection

    return (intersection + 1e-6) / (union + 1e-6)


def train_model(dataset_path: tf.data.Dataset = None):

    # dataset, class_names = load_coco_dataset(
    #     dataset_path,
    #     "train",
    #     (
    #         default_data["input_shape_width"],
    #         default_data["input_shape_height"]
    #     ),
    #     default_data["Batch"]
    # )

    # print("Class names:", class_names)
    
    dataset = load_dataset(DATASET_DIR=dataset_path,split="train",batch_size=default_data["Batch"],shuffle=True)
    epochs = default_data["epochs"]

    model = optimiserse(UNetModel(), opt="Adam")


    for epoch in range(epochs):

        total_loss = 0.0
        total_iou = 0.0
        num_batches = 0

        
        for batch_X, batch_y in tqdm(dataset,total=len(dataset),desc="Processing batches"):
        # for batch_X, batch_y in dataset:

            # Forward + loss + backprop + weight update
            loss,y_pred = architecture_flow(model,batch_X,batch_y)

            y_pred = model(batch_X, training=False)

            iou = mean_iou(batch_y, y_pred)

            total_loss += float(loss)
            total_iou += float(iou)
            num_batches += 1

        debug_predictions(batch_y, y_pred)

        avg_loss = total_loss / num_batches
        avg_iou = total_iou / num_batches

        print(f"Epoch [{epoch + 1}/{epochs}], "f"Loss: {avg_loss:.4f}, "f"mIoU: {avg_iou:.4f}"
        )

    return model


