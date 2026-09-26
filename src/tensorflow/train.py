import tensorflow as tf
from dataset_preprocess import load_dataset
from FullArchiecture import architecture_flow
from dependency import default_data
from sklearn.metrics import average_precision_score
import numpy as np
from optimizer import optimiserse
from model_architecture import UNetModel
from tqdm import tqdm

def fast_segmentation_map(y_true, y_pred, threshold=0.5):
    """
    Fast pixel-level AP for binary segmentation.
    """

    y_true = (y_true > 0.5).astype(np.uint8)

    # Keep prediction probabilities
    y_pred = y_pred.astype(np.float32)

    # Flatten
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)

    # Sort by prediction confidence
    order = np.argsort(-y_pred)

    y_true = y_true[order]

    # TP / FP
    tp = np.cumsum(y_true)
    fp = np.cumsum(1 - y_true)

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp[-1] + 1e-8)

    # AP
    recall = np.concatenate(([0], recall, [1]))
    precision = np.concatenate(([1], precision, [0]))

    # Precision envelope
    precision = np.maximum.accumulate(
        precision[::-1]
    )[::-1]

    indices = np.where(recall[1:] != recall[:-1])[0]

    ap = np.sum((recall[indices + 1] - recall[indices])* precision[indices + 1])

    return ap



def train_model(path):
    dataset, class_len, total_batches = load_dataset(DATASET_DIR=path, SPLIT="train")
    print("NUM_CLASSES:", class_len)
    print("num_batches:", total_batches)
    model = optimiserse(UNetModel(),opt=default_data["optimizer"])

    for epoch in range(default_data["epochs"]):
        epoch_loss = 0.0
        processed_batches = 0
        all_y_true = []
        all_y_pred = []
        progress_bar = tqdm(dataset,total=total_batches,desc=f"Epoch {epoch + 1}/{default_data['epochs']}",unit="batch",dynamic_ncols=True)
        for X_batch, Y_batch in progress_bar:
            Y_batch = Y_batch["mask"]
            Y_batch = tf.cast(Y_batch,tf.float32)

            loss, y_pred = architecture_flow(model,X_batch,Y_batch)

            epoch_loss += float(loss.numpy())
            processed_batches += 1

            all_y_true.append(Y_batch.numpy())

            all_y_pred.append(y_pred.numpy())

            progress_bar.set_postfix(loss=f"{float(loss.numpy()):.4f}")

        if processed_batches == 0:
            print("No batches were processed.")
            continue

        # Average epoch loss
        epoch_loss /= processed_batches

        # Combine batches
        all_y_true = np.concatenate(all_y_true,axis=0)

        all_y_pred = np.concatenate(all_y_pred,axis=0)

        # Remove single-channel dimension
        if all_y_true.ndim == 4 and all_y_true.shape[-1] == 1:
            all_y_true = np.squeeze(all_y_true,axis=-1)

        if all_y_pred.ndim == 4 and all_y_pred.shape[-1] == 1:
            all_y_pred = np.squeeze(all_y_pred,axis=-1)

        print("Y_TRUE shape:",all_y_true.shape)

        print("Y_PRED shape:",all_y_pred.shape)

        # Check shape
        if all_y_true.shape != all_y_pred.shape:
            raise ValueError(
                f"Shape mismatch: "
                f"Y_TRUE={all_y_true.shape}, "
                f"Y_PRED={all_y_pred.shape}")
        
        all_y_true = all_y_true.reshape(-1)
        all_y_pred = all_y_pred.reshape(-1)
        all_y_true = (all_y_true > 0.5).astype(np.uint8)
        all_y_pred_binary = (all_y_pred > 0.5).astype(np.uint8)

        map_score = fast_segmentation_map(all_y_true,all_y_pred_binary)

        print(
            f"Epoch {epoch + 1}/{default_data['epochs']} "
            f"- Loss: {epoch_loss:.4f} "
            f"- mAP: {map_score:.4f}"
        )

    return model



def train_model_2(Dataset_path:str = None, Save_Model : str = None ):
    
    train_dataset, class_len, total_train_batches = load_dataset(DATASET_DIR=Dataset_path, SPLIT="train")
    val_dataset, _, total_val_batches = load_dataset(DATASET_DIR=Dataset_path, SPLIT="valid")


    print("NUM_CLASSES:", class_len)
    print("TRAIN BATCHES:", total_train_batches)
    print("VAL BATCHES:", total_val_batches)

    model = optimiserse(
        UNetModel(),
        opt=default_data["optimizer"]
    )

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

            # Training step
            loss, y_pred = architecture_flow(
                model,
                X_batch,
                Y_batch
            )

            epoch_train_loss += float(loss.numpy())
            processed_train_batches += 1

            all_train_y_true.append(Y_batch.numpy())
            all_train_y_pred.append(y_pred.numpy())

            train_progress.set_postfix(
                loss=f"{float(loss.numpy()):.4f}"
            )

        if processed_train_batches == 0:
            print("No training batches were processed.")
            continue

        epoch_train_loss /= processed_train_batches

        # =========================================================
        # TRAINING METRIC
        # =========================================================

        all_train_y_true = np.concatenate(
            all_train_y_true,
            axis=0
        )

        all_train_y_pred = np.concatenate(
            all_train_y_pred,
            axis=0
        )

        if (
            all_train_y_true.ndim == 4
            and all_train_y_true.shape[-1] == 1
        ):
            all_train_y_true = np.squeeze(
                all_train_y_true,
                axis=-1
            )

        if (
            all_train_y_pred.ndim == 4
            and all_train_y_pred.shape[-1] == 1
        ):
            all_train_y_pred = np.squeeze(
                all_train_y_pred,
                axis=-1
            )

        if all_train_y_true.shape != all_train_y_pred.shape:
            raise ValueError(
                f"Train shape mismatch: "
                f"Y_TRUE={all_train_y_true.shape}, "
                f"Y_PRED={all_train_y_pred.shape}"
            )

        train_y_true = (
            all_train_y_true.reshape(-1) > 0.5
        ).astype(np.uint8)

        train_y_pred = (
            all_train_y_pred.reshape(-1) > 0.5
        ).astype(np.uint8)

        train_map = fast_segmentation_map(
            train_y_true,
            train_y_pred
        )

        # =========================================================
        # VALIDATION
        # =========================================================

        epoch_val_loss = 0.0
        processed_val_batches = 0

        all_val_y_true = []
        all_val_y_pred = []

        val_progress = tqdm(
            val_dataset,
            total=total_val_batches,
            desc=f"Epoch {epoch + 1}/{default_data['epochs']} [Val]",
            unit="batch",
            dynamic_ncols=True
        )

        for X_batch, Y_batch in val_progress:

            Y_batch = Y_batch["mask"]
            Y_batch = tf.cast(Y_batch, tf.float32)

            # IMPORTANT:
            # This should perform forward pass + loss calculation
            # WITHOUT optimizer/model weight updates.
            val_loss, y_pred = architecture_flow(model,X_batch,Y_batch)

            epoch_val_loss += float(val_loss.numpy())
            processed_val_batches += 1

            all_val_y_true.append(Y_batch.numpy())
            all_val_y_pred.append(y_pred.numpy())

            val_progress.set_postfix(
                loss=f"{float(val_loss.numpy()):.4f}"
            )

        if processed_val_batches == 0:
            print("No validation batches were processed.")
            continue

        epoch_val_loss /= processed_val_batches

        # =========================================================
        # VALIDATION METRIC
        # =========================================================

        all_val_y_true = np.concatenate(
            all_val_y_true,
            axis=0
        )

        all_val_y_pred = np.concatenate(
            all_val_y_pred,
            axis=0
        )

        if (
            all_val_y_true.ndim == 4
            and all_val_y_true.shape[-1] == 1
        ):
            all_val_y_true = np.squeeze(
                all_val_y_true,
                axis=-1
            )

        if (
            all_val_y_pred.ndim == 4
            and all_val_y_pred.shape[-1] == 1
        ):
            all_val_y_pred = np.squeeze(
                all_val_y_pred,
                axis=-1
            )

        if all_val_y_true.shape != all_val_y_pred.shape:
            raise ValueError(
                f"Validation shape mismatch: "
                f"Y_TRUE={all_val_y_true.shape}, "
                f"Y_PRED={all_val_y_pred.shape}"
            )

        val_y_true = (
            all_val_y_true.reshape(-1) > 0.5
        ).astype(np.uint8)

        val_y_pred = (
            all_val_y_pred.reshape(-1) > 0.5
        ).astype(np.uint8)

        val_map = fast_segmentation_map(
            val_y_true,
            val_y_pred
        )

        # =========================================================
        # EPOCH RESULTS
        # =========================================================

        print(
            f"\nEpoch {epoch + 1}/{default_data['epochs']} "
            f"| Train Loss: {epoch_train_loss:.4f} "
            f"| Train mAP: {train_map:.4f} "
            f"| Val Loss: {epoch_val_loss:.4f} "
            f"| Val mAP: {val_map:.4f}"
        )
    model.save(Save_Model, save_format="tf")
    return model
