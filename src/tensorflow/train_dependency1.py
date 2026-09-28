import tensorflow as tf
import numpy as np


def calculate_segmentation_metrics(y_true, y_pred, threshold=0.5):

    y_true = tf.cast(y_true, tf.float32)

    # If model outputs logits
    y_pred = tf.nn.sigmoid(y_pred)

    # Flatten everything to pixels
    y_true = tf.reshape(y_true, [-1])
    y_pred = tf.reshape(y_pred, [-1])

    # Convert probability to binary mask
    y_pred_binary = tf.cast(y_pred >= threshold, tf.float32)

    tp = tf.reduce_sum(y_true * y_pred_binary)
    fp = tf.reduce_sum((1 - y_true) * y_pred_binary)
    fn = tf.reduce_sum(y_true * (1 - y_pred_binary))

    smooth = 1e-7

    precision = (tp + smooth) / (tp + fp + smooth)
    recall = (tp + smooth) / (tp + fn + smooth)

    f1 = (2 * precision * recall / (precision + recall + smooth))

    dice = (2 * tp + smooth) / (2 * tp + fp + fn + smooth)

    iou = (tp + smooth) / (tp + fp + fn + smooth)

    return dice,iou,precision,recall,f1

    # return {
    #     "Dice": float(dice),
    #     "IoU": float(iou),
    #     "Precision": float(precision),
    #     "Recall": float(recall),
    #     "F1": float(f1)
    # }
