import tensorflow as tf
from dataset_preprocess import load_dataset
from FullArchiecture import architecture_flow
from dependency import default_data
from sklearn.metrics import average_precision_score
import numpy as np
from optimizer import optimiserse
from model_architecture import UNetModel
from tqdm import tqdm
from typing import Any
from loss_function import loss_fn1,loss_fn2
from train_dependency1 import calculate_segmentation_metrics

def train_model(Dataset_path:str = None, Save_Model : str = None ):
    
    train_dataset, class_len, total_train_batches = load_dataset(DATASET_DIR=Dataset_path, SPLIT="train")
    val_dataset, _, total_val_batches = load_dataset(DATASET_DIR=Dataset_path, SPLIT="valid")


    print("NUM_CLASSES:", class_len)
    print("TRAIN BATCHES:", total_train_batches)
    print("VAL BATCHES:", total_val_batches)

    model = optimiserse(UNetModel(),opt=default_data["optimizer"])

    train_loss_history = []
    val_loss_history = []

    for epoch in range(default_data["epochs"]):
    
        # =========================================================
        # TRAINING
        # =========================================================

        epoch_train_loss = 0.0
        processed_train_batches = 0

        all_train_y_true = []
        all_train_y_pred = []

        train_progress = tqdm(
            train_dataset,
            total=total_train_batches,
            desc=f"Epoch {epoch + 1}/{default_data['epochs']} [Train]",
            unit="batch",
            dynamic_ncols=True
        )

        for X_batch, Y_batch in train_progress:

            Y_batch = Y_batch["mask"]
            Y_batch = tf.cast(Y_batch, tf.float32)

            if len(Y_batch.shape) == 3:
                Y_batch = tf.expand_dims(Y_batch, axis=-1)

            with tf.GradientTape() as tape:
                    
                y_pred = model(X_batch,training=True)
                loss = loss_fn2(Y_batch , y_pred)

            gradients = tape.gradient(loss,model.trainable_variables)

            model.optimizer.apply_gradients(zip(gradients, model.trainable_variables))

            epoch_train_loss += float(loss.numpy())
            processed_train_batches += 1

            all_train_y_true.append(Y_batch.numpy())
            all_train_y_pred.append(y_pred.numpy())

            train_progress.set_postfix(
                loss=f"{float(loss.numpy()):.4f}")

        if processed_train_batches == 0:
            print("No training batches were processed.")
            continue

        epoch_train_loss /= processed_train_batches
        train_loss_history.append(epoch_train_loss)

        epoch_val_loss = 0.0
        processed_val_batches = 0

        all_val_y_true = []
        all_val_y_pred = []

        val_progress = tqdm(val_dataset,total=total_val_batches,desc=f"Epoch {epoch + 1}/{default_data['epochs']} [Val]",unit="batch",dynamic_ncols=True)
        
        for X_batch, Y_batch in val_progress:

            Y_batch = Y_batch["mask"]
            Y_batch = tf.cast(Y_batch, tf.float32)

            if len(Y_batch.shape) == 3:
                Y_batch = tf.expand_dims(Y_batch, axis=-1)
                    
            images, masks = next(iter(val_dataset))
            y_pred = model(X_batch,training=False)
            # print("Prediction shape:", y_pred.shape)
            # print("Prediction min:", tf.reduce_min(y_pred).numpy())
            # print("Prediction max:", tf.reduce_max(y_pred).numpy())
            # print("Prediction mean:", tf.reduce_mean(y_pred).numpy())
            # print("Images type:", type(images))
            # print("Masks type:", type(masks))
            # print("Masks keys:", masks.keys())
            # for key, value in masks.items():
            #     print(
            #         "Key:", key,
            #         "| Shape:", value.shape,
            #         "| Dtype:", value.dtype
            #     )

            loss = loss_fn2(Y_batch , y_pred)

            epoch_val_loss += float(loss.numpy())
            processed_val_batches += 1

            all_val_y_true.append(Y_batch.numpy())
            all_val_y_pred.append(y_pred.numpy())

            val_progress.set_postfix(
                loss=f"{float(loss.numpy()):.4f}")

            if processed_val_batches == 0:
                print("No val batches were processed.")
                continue

            epoch_val_loss /= processed_val_batches
            val_loss_history.append(epoch_val_loss)
        

        print(
                f"Epoch {epoch + 1}/{default_data['epochs']} "
                f"- Train Loss: {epoch_train_loss:.3f} "
                f"- Val Loss: {epoch_val_loss:.3f}"
            )

        dice,iou,precision,recall,f1 = calculate_segmentation_metrics(Y_batch, y_pred, threshold=0.5)

        print(f"Dice: {float(dice):.3f}",
              f"IoU: {float(iou):.3f}",
              f"Precision: {float(precision):.3f}",
              f"Recall: {float(recall):.3f}",
              f"F1: {float(f1):.3f}")
        print("\n")


import matplotlib.pyplot as plt

def test_dataset(Dataset_path:str = None ):
    
    train_dataset, class_len, total_train_batches = load_dataset(DATASET_DIR=Dataset_path, SPLIT="train")
    val_dataset, _, total_val_batches = load_dataset(DATASET_DIR=Dataset_path, SPLIT="valid")

    images, targets = next(iter(train_dataset))

    print("====================================")
    print("INPUT TO MODEL")
    print("====================================")

    print("Images:")
    print("  shape :", images.shape)
    print("  dtype :", images.dtype)
    print("  min   :", tf.reduce_min(images).numpy())
    print("  max   :", tf.reduce_max(images).numpy())

    print("\nTargets:")
    print("  type  :", type(targets))
    print("  keys  :", targets.keys())

    print("\nMask:")
    print("  shape :", targets["mask"].shape)
    print("  dtype :", targets["mask"].dtype)
    print("  min   :", tf.reduce_min(targets["mask"]).numpy())
    print("  max   :", tf.reduce_max(targets["mask"]).numpy())

    print("\nUnique classes in masks:")

    for i in range(images.shape[0]):

        unique_classes = tf.unique(
            tf.reshape(
                targets["mask"][i],
                [-1]
            )
        ).y.numpy()

        print(
            f"Image {i}:",
            unique_classes
        )
    # print("images : ",images)
    # print("targets : ",targets)

    masks = targets["mask"]

    plt.figure(figsize=(12, 8))

    for i in range(images.shape[0]):

        # -------------------------
        # Image
        # -------------------------
        plt.subplot(2, images.shape[0], i + 1)

        plt.imshow(images[i].numpy())

        plt.title(f"Image {i}")

        plt.axis("off")

        # -------------------------
        # Target / segmentation mask
        # -------------------------
        plt.subplot(
            2,
            images.shape[0],
            images.shape[0] + i + 1
        )

        plt.imshow(
            masks[i].numpy(),
            cmap="tab10",
            vmin=0,
            vmax=class_len - 1
        )

        plt.title(f"Target {i}")

        plt.axis("off")

    plt.tight_layout()
    plt.show()
        
    print("NUM_CLASSES:", class_len)
    print("TRAIN BATCHES:", total_train_batches)
    print("VAL BATCHES:", total_val_batches)

