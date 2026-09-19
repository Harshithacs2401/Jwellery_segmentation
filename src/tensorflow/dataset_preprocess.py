import os
import json
import numpy as np
import tensorflow as tf
import cv2
import math

from dependency import update_yaml


default_data = update_yaml()


def load_dataset(
    DATASET_DIR: str = None,
    IMG_SIZE: tuple = None,
    BATCH_SIZE: int = None,
    SPLIT : str = None
):
    """
    Load COCO polygon segmentation dataset.

    Expected directory structure:

        DATASET_DIR/
        └── train/
            ├── image1.jpg
            ├── image2.jpg
            ├── ...
            └── _annotations.coco.json

    Returns:
        train_dataset
        NUM_CLASSES

    Class IDs:
        0 -> first category
        1 -> second category
        2 -> third category
        ...
    """

    # ============================================================
    # CONFIG
    # ============================================================

    if DATASET_DIR is None:
        raise ValueError("DATASET_DIR cannot be None")

    IMG_HEIGHT = int(
        default_data["input_shape_height"]
    )

    IMG_WIDTH = int(
        default_data["input_shape_width"]
    )

    CHANNELS = int(
        default_data["Channal"]
    )

    if IMG_SIZE is None:
        IMG_SIZE = (
            IMG_HEIGHT,
            IMG_WIDTH
        )

    if BATCH_SIZE is None:
        BATCH_SIZE = int(
            default_data["Batch"]
        )

    print("=" * 60)
    print("DATASET CONFIGURATION")
    print("=" * 60)

    print("Dataset:", DATASET_DIR)
    print("Image size:", IMG_SIZE)
    print("Channels:", CHANNELS)
    print("Batch size:", BATCH_SIZE)

    # ============================================================
    # DIRECTORIES
    # ============================================================

    TRAIN_DIR = os.path.join(
        DATASET_DIR,
        SPLIT
    )

    ANNOTATION_FILE = os.path.join(
        TRAIN_DIR,
        "_annotations.coco.json"
    )

    if not os.path.exists(TRAIN_DIR):
        raise FileNotFoundError(
            f"Training directory not found:\n{TRAIN_DIR}"
        )

    if not os.path.exists(ANNOTATION_FILE):
        raise FileNotFoundError(
            f"COCO annotation file not found:\n"
            f"{ANNOTATION_FILE}"
        )

    # ============================================================
    # LOAD COCO JSON
    # ============================================================

    print("\nLoading COCO annotations...")

    with open(
        ANNOTATION_FILE,
        "r",
        encoding="utf-8"
    ) as f:
        coco = json.load(f)

    # ============================================================
    # CATEGORIES
    # ============================================================

    categories = coco.get(
        "categories",
        []
    )

    if not categories:
        raise ValueError(
            "No categories found in COCO JSON."
        )

    # ------------------------------------------------------------
    # Map COCO category IDs to contiguous class IDs
    #
    # Example:
    #
    # COCO:
    #     category_id = 5
    #     category_id = 10
    #
    # Becomes:
    #     5  -> 0
    #     10 -> 1
    #
    # No background class is added.
    # ------------------------------------------------------------

    category_id_to_class = {}
    category_id_to_name = {}

    for class_id, category in enumerate(categories):

        category_id = int(
            category["id"]
        )

        category_name = category.get(
            "name",
            f"class_{class_id}"
        )

        category_id_to_class[
            category_id
        ] = class_id

        category_id_to_name[
            class_id
        ] = category_name

    NUM_CLASSES = len(categories)

    print("\nClasses:")

    for class_id, name in category_id_to_name.items():

        print(
            f"{class_id} -> {name}"
        )

    print(
        "\nNumber of classes:",
        NUM_CLASSES
    )

    # ============================================================
    # IMAGES
    # ============================================================

    coco_images = coco.get(
        "images",
        []
    )

    if not coco_images:
        raise ValueError(
            "No images found in COCO JSON."
        )

    images = {
        int(image["id"]): image
        for image in coco_images
    }

    print(
        "Number of images:",
        len(images)
    )

    # ============================================================
    # ANNOTATIONS
    # ============================================================

    annotations = {}

    for ann in coco.get(
        "annotations",
        []
    ):

        image_id = int(
            ann["image_id"]
        )

        if image_id not in annotations:
            annotations[image_id] = []

        annotations[
            image_id
        ].append(ann)

    print(
        "Number of annotated images:",
        len(annotations)
    )

    # ============================================================
    # DATA GENERATOR
    # ============================================================

    def data_generator():

        for image_id, image_info in images.items():

            # ====================================================
            # IMAGE PATH
            # ====================================================

            image_filename = image_info[
                "file_name"
            ]

            image_path = os.path.join(
                TRAIN_DIR,
                image_filename
            )

            if not os.path.exists(image_path):

                print(
                    f"WARNING: Image not found: {image_path}"
                )

                continue

            # ====================================================
            # LOAD IMAGE
            # ====================================================

            image_bytes = tf.io.read_file(
                image_path
            )

            image = tf.io.decode_image(
                image_bytes,
                channels=CHANNELS,
                expand_animations=False
            )

            image.set_shape(
                [
                    None,
                    None,
                    CHANNELS
                ]
            )

            # ====================================================
            # ORIGINAL IMAGE SIZE
            # ====================================================

            original_height = int(
                tf.shape(image)[0].numpy()
            )

            original_width = int(
                tf.shape(image)[1].numpy()
            )

            # ====================================================
            # CREATE SEGMENTATION MASK
            # ====================================================

            mask = np.zeros(
                (
                    original_height,
                    original_width
                ),
                dtype=np.uint8
            )

            # ====================================================
            # PROCESS ANNOTATIONS
            # ====================================================

            for ann in annotations.get(
                image_id,
                []
            ):

                category_id = int(
                    ann["category_id"]
                )

                if category_id not in category_id_to_class:

                    print(
                        "WARNING: Unknown category ID:",
                        category_id
                    )

                    continue

                class_id = category_id_to_class[
                    category_id
                ]

                segmentation = ann.get(
                    "segmentation",
                    []
                )

                if not segmentation:
                    continue

                # =================================================
                # POLYGON SEGMENTATION
                # =================================================

                if isinstance(
                    segmentation,
                    list
                ):

                    for polygon_data in segmentation:

                        if len(
                            polygon_data
                        ) < 6:

                            continue

                        polygon = np.asarray(
                            polygon_data,
                            dtype=np.float32
                        ).reshape(
                            -1,
                            2
                        )

                        polygon = np.round(
                            polygon
                        ).astype(
                            np.int32
                        )

                        polygon[:, 0] = np.clip(
                            polygon[:, 0],
                            0,
                            original_width - 1
                        )

                        polygon[:, 1] = np.clip(
                            polygon[:, 1],
                            0,
                            original_height - 1
                        )

                        cv2.fillPoly(
                            mask,
                            [polygon],
                            int(class_id)
                        )

                # =================================================
                # RLE SEGMENTATION
                # =================================================

                elif isinstance(
                    segmentation,
                    dict
                ):

                    print(
                        "WARNING: RLE segmentation found. "
                        "Only polygon segmentation is handled."
                    )

            # ====================================================
            # RESIZE IMAGE
            # ====================================================

            image = tf.image.resize(
                image,
                IMG_SIZE,
                method="bilinear"
            )

            # ====================================================
            # RESIZE MASK
            # ====================================================

            mask = tf.convert_to_tensor(
                mask,
                dtype=tf.uint8
            )

            mask = tf.image.resize(
                mask[..., tf.newaxis],
                IMG_SIZE,
                method="nearest"
            )

            mask = tf.squeeze(
                mask,
                axis=-1
            )

            mask = tf.cast(
                mask,
                tf.int32
            )

            # ====================================================
            # NORMALIZE IMAGE
            # ====================================================

            image = tf.cast(
                image,
                tf.float32
            )

            image = image / 255.0

            # ====================================================
            # ENSURE STATIC SHAPES
            # ====================================================

            image = tf.ensure_shape(
                image,
                (
                    IMG_HEIGHT,
                    IMG_WIDTH,
                    CHANNELS
                )
            )

            mask = tf.ensure_shape(
                mask,
                (
                    IMG_HEIGHT,
                    IMG_WIDTH
                )
            )

            # ====================================================
            # YIELD
            # ====================================================

            yield (
                image,
                {
                    "mask": mask
                }
            )

    # ============================================================
    # OUTPUT SIGNATURE
    # ============================================================

    output_signature = (

        tf.TensorSpec(
            shape=(
                IMG_HEIGHT,
                IMG_WIDTH,
                CHANNELS
            ),
            dtype=tf.float32
        ),

        {
            "mask": tf.TensorSpec(
                shape=(
                    IMG_HEIGHT,
                    IMG_WIDTH
                ),
                dtype=tf.int32
            )
        }
    )

    # ============================================================
    # CREATE DATASET
    # ============================================================

    train_dataset = tf.data.Dataset.from_generator(
        data_generator,
        output_signature=output_signature
    )

    # ============================================================
    # SHUFFLE
    # ============================================================

    train_dataset = train_dataset.shuffle(
        buffer_size=len(images),
        reshuffle_each_iteration=True
    )

    # ============================================================
    # BATCH
    # ============================================================

    train_dataset = train_dataset.batch(
        BATCH_SIZE,
        drop_remainder=False
    )

    # ============================================================
    # PREFETCH
    # ============================================================

    train_dataset = train_dataset.prefetch(
        tf.data.AUTOTUNE
    )



    num_batches = math.ceil(len(images) / BATCH_SIZE)

    # ============================================================
    # RETURN
    # ============================================================

    return (
        train_dataset,
        NUM_CLASSES,
        num_batches
    )
