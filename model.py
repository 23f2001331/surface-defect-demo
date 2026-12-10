"""U-Net with an EfficientNet-B0 encoder: grayscale (B, 1, 128, 800) -> logits (B, 4, 128, 800)."""
import segmentation_models_pytorch as smp


def build_model():
    # encoder_weights=None: weights.pt already holds every weight, so nothing is downloaded.
    return smp.Unet(
        encoder_name="efficientnet-b0",
        encoder_weights=None,
        in_channels=1,
        classes=4,
        encoder_depth=5,
        decoder_channels=(256, 128, 64, 32, 16),
        decoder_use_norm="batchnorm",
        decoder_interpolation="nearest",
        activation=None,
    )
