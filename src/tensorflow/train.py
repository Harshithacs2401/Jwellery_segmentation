import tensorflow as tf
from dataset_preprocess import load_dataset
from FullArchiecture import architecture_flow
from dependency import update_yaml
default_data = update_yaml()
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
    dataset, class_len, total_batches = load_dataset(DATASET_DIR=path)
    print("NUM_CLASSES:", class_len)
    print("num_batches:", total_batches)
    model = optimiserse(UNetModel(),opt="Adam")
    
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