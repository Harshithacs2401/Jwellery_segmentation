import tensorflow as tf
from tensorflow.keras.losses import BinaryCrossentropy,BinaryFocalCrossentropy,SparseCategoricalCrossentropy
from dependency import default_data

def update_y_values(y_true,y_pred):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    if y_true.shape.rank == 3:
        y_true = tf.expand_dims(y_true, axis=-1)
    if y_pred.shape[1:3] != y_true.shape[1:3]:
        y_pred = tf.image.resize(
            y_pred,
            tf.shape(y_true)[1:3],
            method="bilinear"
        )
    # if y_pred.shape.rank == 4:
    #     y_pred = tf.image.resize( y_pred,tf.shape(y_true)[1:3],method="bilinear")
    return y_true,y_pred

BCE_loss = BinaryCrossentropy( from_logits=default_data["from_logits"] )
# BCE_loss = SparseCategoricalCrossentropy( from_logits=True )

BFC_loss = BinaryFocalCrossentropy(apply_class_balancing = True ,
                                    alpha = default_data["alpha"], 
                                    gamma=default_data["gamma"], 
                                    from_logits=default_data["from_logits"])

def dice_loss(y_true, y_pred):
    smooth = 1e-6

    y_true = tf.cast(y_true, tf.float32)
    # y_pred = tf.sigmoid(y_pred)
    y_pred = tf.cast(y_pred, tf.float32)

    intersection = tf.reduce_sum(y_true * y_pred)

    dice = (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true) +
        tf.reduce_sum(y_pred) +
        smooth
    )

    return 1.0 - dice

def loss_fn1(y_true :tf.Tensor ,y_pred : tf.Tensor ):
    BCE_value = BCE_loss(y_true, y_pred)
    BFC_value = BFC_loss(y_true, y_pred)
    Dice_value = dice_loss(y_true, y_pred)
    toltal_loss = ((BCE_value * default_data["BCE_fac"]) + 
    (BFC_value * default_data["BFC_fac"]) +
    (Dice_value * default_data["Dice_fac"]) + 
    ((BFC_value + Dice_value) * default_data["BFC_Dice_fac"]))
    return toltal_loss


def loss_fn2(y_true :tf.Tensor ,y_pred : tf.Tensor ):
    y_true,y_pred = update_y_values(y_true,y_pred)
    BCE_value = BCE_loss(y_true, y_pred)
    BFC_value = BFC_loss(y_true, y_pred)
    Dice_value = dice_loss(y_true, y_pred)
    toltal_loss = ((BCE_value * default_data["BCE_fac"]) + 
    (BFC_value * default_data["BFC_fac"]) +
    (Dice_value * default_data["Dice_fac"]) + 
    ((BFC_value + Dice_value) * default_data["BFC_Dice_fac"]))
    return toltal_loss
    



