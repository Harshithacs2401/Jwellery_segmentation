import tensorflow as tf
from data_preprosessing_new import load_dataset
from FullArchiecture import architecture_flow
from dependency import update_yaml
default_data = update_yaml()
from sklearn.metrics import average_precision_score
import numpy as np
from optimizer import optimiserse
from model_architecture import UNetModel
from tqdm import tqdm

def train_model_1(path):

    dataset,class_len,num_batches = load_dataset(DATASET_DIR = path)
    print("NUM_CLASSES:", class_len)
    print("num_batches:", num_batches)
    model = optimiserse(UNetModel(), opt= "Adam")

    for epoch in range(default_data["epochs"]):

        epoch_loss = 0.0
        num_batches = 0

        progress_bar = tqdm(dataset,total=num_batches,desc=f"Epoch {epoch + 1}/{epoch}",unit="batch",dynamic_ncols=True)

        # for X_batch, Y_batch in tqdm(dataset,total=num_batches,desc="Processing batches"):
        for X_batch, Y_batch in progress_bar:
            Y_batch = Y_batch["mask"]
            Y_batch = tf.cast(Y_batch, tf.float32)
            loss,y_pred = architecture_flow(model, X_batch, Y_batch)

            epoch_loss += loss
            num_batches += 1

        epoch_loss /= num_batches

        print(
            f"Epoch {epoch + 1}/{default_data['epochs']} "
            f"- Loss: {epoch_loss.numpy():.4f}"
        )

    return model


def train_model_2(path):

    dataset, class_len, total_batches = load_dataset(DATASET_DIR=path)

    print("NUM_CLASSES:", class_len)
    print("num_batches:", total_batches)

    model = optimiserse(UNetModel(),opt="Adam")

    for epoch in range(default_data["epochs"]):

        epoch_loss = 0.0
        processed_batches = 0

        # Store predictions and ground truth
        all_y_true = []
        all_y_pred = []

        progress_bar = tqdm(dataset,total=total_batches,desc=f"Epoch {epoch + 1}/{default_data['epochs']}",unit="batch",dynamic_ncols=True)

        for X_batch, Y_batch in progress_bar:
            Y_batch = Y_batch["mask"]
            Y_batch = tf.cast(Y_batch, tf.float32)

            loss, y_pred = architecture_flow(model,X_batch,Y_batch)
            epoch_loss += float(loss.numpy())
            processed_batches += 1

            all_y_true.append(Y_batch.numpy())
            all_y_pred.append(y_pred.numpy())

          
            progress_bar.set_postfix(loss=f"{float(loss.numpy()):.4f}")

        if processed_batches == 0:
            print("No batches were processed.")
            continue

        epoch_loss /= processed_batches
        all_y_true = np.concatenate(all_y_true,axis=0)
        all_y_pred = np.concatenate(all_y_pred,axis=0)

        print("Y_TRUE shape:", all_y_true.shape)
        print("Y_PRED shape:", all_y_pred.shape)

        if all_y_pred.shape[-1] == 1:
            all_y_pred = np.squeeze(all_y_pred,axis=-1)

        if all_y_true.shape != all_y_pred.shape:
            raise ValueError(f"Shape mismatch: "f"Y_TRUE={all_y_true.shape}, "f"Y_PRED={all_y_pred.shape}")

        all_y_true = all_y_true.reshape(-1)
        all_y_pred = all_y_pred.reshape(-1)

        all_y_true = (all_y_true > 0.5).astype(np.uint8)
        map_score = average_precision_score(all_y_true,all_y_pred)
        
        print(
            f"Epoch {epoch + 1}/{default_data['epochs']} "
            f"- Loss: {epoch_loss:.4f} "
            f"- mAP: {map_score:.4f}"
        )

    return model
