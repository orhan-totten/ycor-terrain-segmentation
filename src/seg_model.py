"""Keras-on-torch U-Nets with explicit encoder preprocessing and logits."""

import os

os.environ["KERAS_BACKEND"] = "torch"  # Set before importing Keras.

import argparse
import math

import keras
import numpy as np
from keras import layers

from .config import SEED, set_seed


# Named application activations at /2, /4, /8 and /16 resolution, respectively.
SKIP_LAYERS = {
    "mobilenetv2": ("block_1_expand_relu", "block_3_expand_relu",
                    "block_6_expand_relu", "block_13_expand_relu"),
    "resnet50": ("conv1_relu", "conv2_block3_out", "conv3_block4_out",
                 "conv4_block6_out"),
}


@keras.saving.register_keras_serializable(package="terrain")
class EncoderPreprocessing(layers.Layer):
    """Keep the application-specific input transform in the saved model."""

    def __init__(self, encoder, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder

    def call(self, inputs):
        if self.encoder == "mobilenetv2":
            return keras.applications.mobilenet_v2.preprocess_input(inputs)
        return keras.applications.resnet50.preprocess_input(inputs)

    def get_config(self):
        return {**super().get_config(), "encoder": self.encoder}


def _conv_block(x, filters, name):
    for index in range(2):
        # 'same' padding preserves spatial size; batch normalisation.
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                          name=f"{name}_conv{index + 1}")(x)
        x = layers.BatchNormalization(name=f"{name}_bn{index + 1}")(x)
        x = layers.ReLU(name=f"{name}_relu{index + 1}")(x)
    return x


def build_unet(encoder="mobilenetv2", pretrained=True,
               input_shape=(288, 512, 3), num_classes=9):
    """Build full-resolution logits; pretrained=False selects weights=None."""
    if encoder not in (*SKIP_LAYERS, "scratch_small"):
        raise ValueError(f"Unknown encoder: {encoder}")
    divisor = 16 if encoder == "scratch_small" else 32
    if (len(input_shape) != 3 or input_shape[-1] != 3
            or any(size is None or size < divisor or size % divisor
                   for size in input_shape[:2])):
        raise ValueError(f"Expected RGB input with height/width divisible by {divisor}")
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")
    inputs = keras.Input(shape=input_shape, name="rgb")
    encoder_input = keras.Input(shape=input_shape, name="encoder_rgb")
    if encoder == "scratch_small":
        # Min-max normalisation of raw [0,255] camera pixels.
        x = layers.Rescaling(1 / 255.0, name="min_max_normalisation")(encoder_input)
        skip_outputs = []
        for level, filters in enumerate((16, 32, 64, 128), start=1):
            x = _conv_block(x, filters, f"encoder_level{level}")
            skip_outputs.append(x)
            x = layers.MaxPooling2D(2, name=f"encoder_pool{level}")(x)
        x = _conv_block(x, 256, "encoder_bottleneck")
        encoder_model = keras.Model(encoder_input, [*skip_outputs, x], name="encoder")
        decoder_filters = (128, 64, 32, 16)
    else:
        x = EncoderPreprocessing(encoder, name="encoder_preprocessing")(encoder_input)
        constructor = {"mobilenetv2": keras.applications.MobileNetV2,
                       "resnet50": keras.applications.ResNet50}[encoder]
        application = constructor(include_top=False, weights="imagenet" if pretrained else None,
                                  input_tensor=x, input_shape=input_shape)
        skip_outputs = [application.get_layer(name).output for name in SKIP_LAYERS[encoder]]
        encoder_model = keras.Model(encoder_input, [*skip_outputs, application.output],
                                    name="encoder")
        decoder_filters = (256, 128, 64, 32)
    *skips, x = encoder_model(inputs)
    for level, (skip, filters) in enumerate(zip(reversed(skips), decoder_filters), start=1):
        x = layers.UpSampling2D(2, interpolation="bilinear", name=f"decoder_up{level}")(x)
        x = layers.Concatenate(name=f"decoder_skip{level}")([x, skip])
        x = _conv_block(x, filters, f"decoder_level{level}")
    if encoder != "scratch_small":
        # Application skips end at /2: one final upsampling restores raw input size.
        x = layers.UpSampling2D(2, interpolation="bilinear", name="decoder_up5")(x)
        x = _conv_block(x, 16, "decoder_level5")
    logits = layers.Conv2D(num_classes, 1, padding="same", name="logits")(x)
    return keras.Model(inputs, logits, name=f"unet_{encoder}")


def set_encoder_trainable(model, trainable):
    """Transfer learning: freeze encoder, then unfreeze for small-LR tuning.

    Recompile after changing trainability. Keras BatchNormalization uses inference
    statistics when trainable=False, so a frozen encoder cannot drift while its
    decoder is trained. Unfreezing restores normal BN training behaviour.
    """
    model.get_layer("encoder").trainable = bool(trainable)


def count_params(model):
    """Return total and trainable scalar parameter counts (including BN state)."""
    return {"total": model.count_params(),
            "trainable": sum(math.prod(weight.shape) for weight in model.trainable_weights)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build each U-Net encoder and print its parameter count")
    parser.add_argument("--pretrained", action="store_true",
                        help="Use ImageNet weights; default is offline weights=None")
    args = parser.parse_args()
    set_seed(SEED)
    for encoder_name in (*SKIP_LAYERS, "scratch_small"):
        keras.backend.clear_session()
        model = build_unet(encoder_name, pretrained=args.pretrained)
        output = model(np.zeros((1, 288, 512, 3), dtype=np.float32), training=False)
        print(encoder_name, count_params(model), "output:", tuple(output.shape))
        assert tuple(output.shape) == (1, 288, 512, 9)
        set_encoder_trainable(model, False)
        print("  frozen encoder:", count_params(model))
        set_encoder_trainable(model, True)
