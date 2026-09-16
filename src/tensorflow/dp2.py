import os
import json
import numpy as np
import tensorflow as tf
from dependency import update_yaml
default_data = update_yaml()

def load_dataset(DATASET_DIR:str = None, IMG_SIZE:int = (default_data["input_shape_width"],default_data["input_shape_height"]),BATCH_SIZE:int = default_data["Batch"]):
    TRAIN_DIR = os.path.join(DATASET_DIR,"train")
    ANNOTATION_FILE = os.path.join(TRAIN_DIR,"_annotations.coco.json")

    with open(ANNOTATION_FILE, "r") as f:
        coco = json.load(f)

    categories = coco["categories"]
    category_id_to_name = {c["id"]: c["name"] for c in categories}
    print("Classes:")
    print(category_id_to_name)
    NUM_CLASSES = len(categories)

    images = {image["id"]: image for image in coco["images"]}

    annotations = {}
    for ann in coco["annotations"]:

        image_id = ann["image_id"]

        if image_id not in annotations:
            annotations[image_id] = []

        annotations[image_id].append(ann)

    def data_generator():

        for image_id, image_info in images.items():

            image_path = os.path.join(TRAIN_DIR,image_info["file_name"])
            image = tf.io.read_file(image_path)
            image = tf.image.decode_jpeg(image,channels=3)
            original_height = tf.shape(image)[0]
            original_width = tf.shape(image)[1]

            original_height = tf.cast(original_height,tf.float32)
            original_width = tf.cast(original_width,tf.float32)
            image = tf.image.resize(image,IMG_SIZE)

            # Normalize [0,255] -> [0,1]
            image = tf.cast(image,tf.float32) / 255.0
            boxes = []
            labels = []
            # for ann in annotations.get(image_id,[]):
            #     x, y, w, h = ann["bbox"]
            #     xmin = x
            #     ymin = y
            #     xmax = x + w
            #     ymax = y + h

            #     xmin /= original_width.numpy()
            #     xmax /= original_width.numpy()

            #     ymin /= original_height.numpy()
            #     ymax /= original_height.numpy()

            #     boxes.append([xmin,ymin,xmax,ymax])

            #     labels.append(ann["category_id"])

            # # boxes = np.array(boxes,dtype=np.float32)

            # labels = np.array(labels,dtype=np.int32)

            # yield (image,{"boxes": boxes,"labels": labels})

            for ann in annotations.get(image_id, []):
                x, y, w, h = ann["bbox"]

                xmin = x
                ymin = y
                xmax = x + w
                ymax = y + h

                xmin /= original_width.numpy()
                xmax /= original_width.numpy()

                ymin /= original_height.numpy()
                ymax /= original_height.numpy()

                boxes.append([xmin, ymin, xmax, ymax])
                labels.append(ann["category_id"])

            boxes = np.array(boxes, dtype=np.float32).reshape(-1, 4)
            labels = np.array(labels, dtype=np.int32)
            yield (image, {"boxes": boxes, "labels": labels})


    output_signature = (tf.TensorSpec(shape=(default_data["input_shape_width"], default_data["input_shape_height"], default_data["Channal"]),dtype=tf.float32),{"boxes": tf.TensorSpec(shape=(None, 4),dtype=tf.float32),"labels": tf.TensorSpec(shape=(None,),dtype=tf.int32)})


    train_dataset = tf.data.Dataset.from_generator(data_generator,output_signature=output_signature)


    train_dataset = train_dataset.shuffle(buffer_size=len(images))

    train_dataset = train_dataset.padded_batch(default_data["Batch"],padded_shapes=([default_data["input_shape_width"], default_data["input_shape_height"], default_data["Channal"]],{"boxes": [None, 4],"labels": [None]}),padding_values=(tf.constant(0.0,dtype=tf.float32),{"boxes": tf.constant(0.0,dtype=tf.float32),"labels": tf.constant(-1,dtype=tf.int32)}))

    train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)

    

    return train_dataset ,NUM_CLASSES


# # ============================================================
# # 12. CHECK DATA
# # ============================================================

# for X_batch, Y_batch in train_dataset.take(1):

#     print("X shape:")
#     print(X_batch.shape)

#     print("\nBoxes shape:")
#     print(Y_batch["boxes"].shape)

#     print("\nLabels shape:")
#     print(Y_batch["labels"].shape)