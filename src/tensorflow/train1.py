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

            with tf.GradientTape() as tape:
                    
                y_pred = model(X_batch,training=True)
                # print("y_pred type:", type(y_pred))
                # print("y_pred shape:", y_pred.shape)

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
                    
            y_pred = model(X_batch,training=False)
            # print("y_pred type:", type(y_pred))
            # print("y_pred shape:", y_pred.shape)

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
                f"\nEpoch {epoch + 1}/{default_data['epochs']} "
                f"- Train Loss: {epoch_train_loss:.6f} "
                f"- Val Loss: {epoch_val_loss:.6f}"
            )
