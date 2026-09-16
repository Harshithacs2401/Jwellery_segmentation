import tensorflow as tf
from model_architecture import UNetModel 
from loss_function import loss_fn1,loss_fn2
from optimizer import optimiserse
from typing import Any
import numpy as np


def architecture_flow(model:Any, X : np.ndarray = None ,Y : np.ndarray = None):
    with tf.GradientTape() as tape:

        y_pred = model(X,training=True)
        # print("y_pred type:", type(y_pred))
        # print("y_pred shape:", y_pred.shape)

        loss = loss_fn2(Y , y_pred)

    gradients = tape.gradient(loss,model.trainable_variables)

    model.optimizer.apply_gradients(zip(gradients, model.trainable_variables))

    return loss,y_pred




