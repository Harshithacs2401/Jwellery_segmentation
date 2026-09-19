import tensorflow as tf
from tensorflow.keras.layers import Conv2D,InputLayer,UpSampling2D,MaxPooling2D
from dependency import update_yaml
default_data = update_yaml()

class UNetModel(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.input_layer = InputLayer(
            input_shape=(default_data["input_shape_height"],default_data["input_shape_width"],default_data["Channal"]))

        self.blocks = default_data["blocks"]

        self.encoder_blocks = []
        self.pools = []

        for block in self.blocks:
            layers = []

            for filters in block:
                layers.append(
                    Conv2D(filters=filters,kernel_size=3,padding="same",activation="relu"))

            self.encoder_blocks.append(layers)
            self.pools.append(MaxPooling2D(pool_size=2))

        # Bottleneck
        bottleneck_config = default_data["bottleneck"]

        self.bottleneck = []

        for filters in bottleneck_config:
            self.bottleneck.append(
                Conv2D(filters=filters,kernel_size=3,padding="same",activation="relu"))

        # Decoder
        self.upsamples = []
        self.decoder_blocks = []

        for block in reversed(self.blocks):

            self.upsamples.append(UpSampling2D(size=2))

            layers = []

            for filters in block:
                layers.append(
                    Conv2D(filters=filters,kernel_size=3,padding="same",activation="relu"))

            self.decoder_blocks.append(layers)

        self.output_layer = Conv2D(filters=1,kernel_size=1,activation="sigmoid")

    def call(self, x, training=False):

        x = self.input_layer(x)

        skip_connections = []

        # Encoder
        for block, pool in zip(self.encoder_blocks,self.pools):

            for conv in block:
                x = conv(x)
            skip_connections.append(x)
            x = pool(x)

        # Bottleneck
        for conv in self.bottleneck:
            x = conv(x)

        # Decoder
        for upsample, decoder_block in zip(self.upsamples,self.decoder_blocks):

            x = upsample(x)
            skip = skip_connections.pop()
            x = tf.concat([x, skip],axis=-1)

            for conv in decoder_block:
                x = conv(x)
        x = self.output_layer(x)
        return x