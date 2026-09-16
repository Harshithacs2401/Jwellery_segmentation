from typing import Any
import tensorflow as tf
from tensorflow.keras import optimizers
from dependency import update_yaml
import json


def optimiserse(model:Any , opt:str = "Adam") -> Any:
    default_data = update_yaml()

    if opt == "Adam":
        model.compile(
            optimizer=optimizers.Adam(learning_rate = float(default_data["learning_rate"]) ),
            loss = default_data["opt_loss"],
            metrics= default_data["metrics"]
        )

    if opt == "SGD":
        model.compile(
            optimizer=optimizers.SGD(
                learning_rate = float(default_data["learning_rate"]),
                momentum = default_data["momentum"]
            ),
            loss = default_data["opt_loss"],
            metrics = default_data["metrics"]
        )


    if opt == "AdamW":
        model.compile(
            optimizer=optimizers.AdamW(
                learning_rate = float(default_data["learning_rate"]),
                weight_decay = default_data["weight_decay"]
            ),
            loss = default_data["opt_loss"],
            metrics = default_data["metrics"]
        )
    return model


