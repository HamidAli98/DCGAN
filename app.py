"""Streamlit app: generate an image from a photo, then predict real or fake for both.

Needs trained_model.pt in the same folder. Run with: streamlit run app.py
"""
import io
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF

MODEL_PATH = Path(__file__).parent / "trained_model (1).pt"


# ---------------------------------------------------- model (same as in dcgan.ipynb)

def layer_channels(width, image_size):
    """Output channels of each halving layer, from the full image down to 4x4."""
    return [width * m for m in {64: (1, 2, 4, 8), 128: (1, 2, 4, 8, 8)}[image_size]]


class Generator(nn.Module):
    """Encoder-decoder generator.

    Differs from the original DCGAN in two ways that improve image quality:
    - upsample + convolution instead of transposed convolution, which leaves a grid pattern;
    - `skips` direct links from encoder to decoder, coarsest first, that carry detail
      past the latent code. 0 = most freely invented, the maximum = close to a copy of the input.
    """

    def __init__(self, latent_dim=128, noise_dim=32, width=64, skips=2, image_size=64):
        super().__init__()
        self.noise_dim = noise_dim
        self.skips = skips
        ch = layer_channels(width, image_size)

        def down(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.2, True))

        def up(i, o):
            return nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                 nn.Conv2d(i, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))

        # image -> ... -> 4x4 -> latent code
        self.encoder = nn.ModuleList(
            [nn.Sequential(nn.Conv2d(3, ch[0], 4, 2, 1), nn.LeakyReLU(0.2, True))]
            + [down(i, o) for i, o in zip(ch, ch[1:])])
        self.to_latent = nn.Conv2d(ch[-1], latent_dim, 4)

        # latent code + noise -> 4x4 -> ... -> image
        self.from_latent = nn.Sequential(
            nn.ConvTranspose2d(latent_dim + noise_dim, ch[-1], 4, bias=False),
            nn.BatchNorm2d(ch[-1]), nn.ReLU(True))
        rev = ch[::-1]
        # inputs[i]: channels entering decoder layer i, doubled where an encoder layer is linked in.
        inputs = [rev[0]] + [c * (2 if i < skips else 1) for i, c in enumerate(rev[1:])]
        self.decoder = nn.ModuleList([up(i, o) for i, o in zip(inputs, rev[1:])])
        self.to_image = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(inputs[-1], ch[0], 3, 1, 1), nn.ReLU(True),
            nn.Conv2d(ch[0], 3, 3, 1, 1), nn.Tanh())

    def forward(self, x):
        features = []
        for layer in self.encoder:
            x = layer(x)
            features.append(x)
        noise = torch.randn(x.size(0), self.noise_dim, 1, 1, device=x.device)
        x = self.from_latent(torch.cat([self.to_latent(x), noise], dim=1))
        for i, layer in enumerate(self.decoder):
            x = layer(x)
            if i < self.skips:
                x = torch.cat([x, features[-2 - i]], dim=1)
        return self.to_image(x)


class Predictor(nn.Module):
    """Real/fake predictor: the original DCGAN discriminator, with batch norm.

    Returns one logit per image; sigmoid(logit) = probability of being real.
    """

    def __init__(self, width=32, image_size=128):
        super().__init__()
        ch = layer_channels(width, image_size)
        layers = [nn.Conv2d(3, ch[0], 4, 2, 1), nn.LeakyReLU(0.2, True)]
        for i, o in zip(ch, ch[1:]):
            layers += [nn.Conv2d(i, o, 4, 2, 1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.2, True)]
        self.net = nn.Sequential(*layers, nn.Conv2d(ch[-1], 1, 4))

    def forward(self, x):
        return self.net(x).flatten()


def expand(small):
    """Undo compress()."""
    return {name: t["int8"].float() * t["scale"] if isinstance(t, dict) else t for name, t in small.items()}


@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    saved = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    config = saved["config"]
    generator = Generator(**config)
    generator.load_state_dict(expand(saved["G"]))
    predictor = Predictor(image_size=config["image_size"])
    predictor.load_state_dict(saved["predictor"])
    return generator.eval(), predictor.eval(), config["image_size"]


# ------------------------------------------------------------------------------ page

def to_model(img, size):
    img = TF.center_crop(TF.resize(img, size), size)
    return TF.to_tensor(img)[None] * 2 - 1


def to_picture(x):
    return TF.to_pil_image(((x[0] + 1) / 2).clamp(0, 1))


def show_result(column, title, picture, p_real):
    with column:
        st.subheader(title)
        st.image(picture.resize((512, 512), Image.BICUBIC))
        if p_real > 0.5:
            st.success(f"**REAL** ({p_real:.0%} probability of being real)")
        else:
            st.error(f"**FAKE** ({p_real:.0%} probability of being real)")


st.set_page_config(page_title="DCGAN: real or fake?")
st.title("DCGAN: real or fake?")
st.write("Upload a flower photo. The model generates a new image from it, "
         "then predicts whether each image is real or generated.")

if not MODEL_PATH.exists():
    st.error("trained_model.pt is missing. Put it in the same folder as app.py.")
    st.stop()

upload = st.file_uploader("Photo", type=["jpg", "jpeg", "png", "webp", "bmp"])
if upload:
    try:
        photo = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
    except Exception:
        st.error("This file could not be opened as an image. Try another one.")
        st.stop()

    generator, predictor, size = load_model()
    with torch.no_grad():
        x = to_model(photo, size)
        generated = to_picture(generator(x))
        p_input = torch.sigmoid(predictor(x)).item()
        p_generated = torch.sigmoid(predictor(to_model(generated, size))).item()

    left, right = st.columns(2)
    show_result(left, "Your photo", to_picture(x), p_input)
    show_result(right, "Generated image", generated, p_generated)

    file = io.BytesIO()
    generated.save(file, "PNG")
    st.download_button("Download generated image", file.getvalue(), "generated.png", "image/png")

st.caption("Trained on flower photos, so results for other pictures are not meaningful. "
           "\"Fake\" means made by this model; it does not detect deepfakes or other AI images.")
