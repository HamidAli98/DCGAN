"""Streamlit app with two sections: generate an image from an image, and detect real or fake.

Needs general_model.pt and ai_detector_v2.pt in the same folder. Run with: streamlit run app.py
"""
import io
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF

MODEL_PATH = Path(__file__).parent / "general_model.pt"
DETECTOR_PATH = Path(__file__).parent / "ai_detector_v2.pt"


# ---------------------------------------------------- model (DCGAN with encoder and links)

def layer_channels(width, image_size):
    """Output channels of each halving layer, from the full image down to 4x4."""
    return [width * m for m in {64: (1, 2, 4, 8), 128: (1, 2, 4, 8, 8), 256: (1, 2, 4, 8, 8, 8)}[image_size]]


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


class Block(nn.Module):
    """One transformer layer: attention, then a small network, each added to its input."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.ModuleDict({"qkv": nn.Linear(dim, dim * 3), "proj": nn.Linear(dim, dim)})
        self.mlp = nn.ModuleDict({"fc1": nn.Linear(dim, dim * 4), "fc2": nn.Linear(dim * 4, dim)})

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.attn["qkv"](self.norm1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.attn["proj"](F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))
        return x + self.mlp["fc2"](F.gelu(self.mlp["fc1"](self.norm2(x))))


class AIDetector(nn.Module):
    """Vision transformer (ViT-S/16, 384x384) that recognises images made by AI tools.

    Fine-tuned for this project on about 11,000 real and AI-made images (Gemini, Midjourney, Flux,
    Stable Diffusion, Reddit posts, this site's generator and more), starting from the MIT-licensed
    huggingface.co/Thermostatic/community-forensics-frontier-detector-2026-08, which is based on
    Community Forensics by Jeongsoo Park and Andrew Owens. Stored as 8-bit numbers.
    Returns one logit per image; above 0 = more likely made by AI.
    """

    def __init__(self, dim=384, depth=12, heads=6):
        super().__init__()
        self.patch_embed = nn.ModuleDict({"proj": nn.Conv2d(3, dim, 16, 16)})
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 24 * 24 + 1, dim))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, 1)

    def forward(self, x):
        x = self.patch_embed["proj"](x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x)[:, 0]).flatten()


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


@st.cache_resource(show_spinner="Loading the AI detector...")
def load_detector():
    detector = AIDetector()
    detector.load_state_dict(expand(torch.load(DETECTOR_PATH, map_location="cpu", weights_only=True)))
    return detector.eval()


# ------------------------------------------------------------------------------ page

def to_model(img, size):
    """The model sees a square, so the whole picture is squeezed into it (nothing is cut off)."""
    return TF.to_tensor(TF.resize(img, [size, size]))[None] * 2 - 1


def upload_image(label, key):
    upload = st.file_uploader(label, type=["jpg", "jpeg", "png", "webp", "bmp"], key=key)
    if not upload:
        return None
    try:
        return ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
    except Exception:
        st.error("This file could not be opened as an image. Try another one.")
        return None


@torch.no_grad()
def generate(photo):
    generator, _, size = load_model()
    out = TF.to_pil_image(((generator(to_model(photo, size))[0] + 1) / 2).clamp(0, 1))
    # Back to the original shape, 512 pixels on the longer side.
    scale = 512 / max(photo.size)
    return out.resize([max(1, round(side * scale)) for side in photo.size], Image.BICUBIC)


@torch.no_grad()
def probability_own(photo):
    """Probability that this site's generator made the image."""
    _, predictor, size = load_model()
    return 1 - torch.sigmoid(predictor(to_model(photo, size))).item()


@torch.no_grad()
def probability_ai(photo):
    """Probability that the image was made by AI. Looks at the middle of the picture."""
    scale = 440 / min(photo.size)
    img = photo.resize([max(440, round(side * scale)) for side in photo.size], Image.BICUBIC)
    x = TF.normalize(TF.to_tensor(TF.center_crop(img, [384, 384])), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    return torch.sigmoid(load_detector()(x[None])).item()


st.set_page_config(page_title="DCGAN image generator and detector")
st.title("DCGAN image generator and detector")

for path in (MODEL_PATH, DETECTOR_PATH):
    if not path.exists():
        st.error(f"{path.name} is missing. Put it in the same folder as app.py.")
        st.stop()

generate_tab, detect_tab = st.tabs(["Generate an image", "Detect real or fake"])

with generate_tab:
    st.write("Upload any image. The model draws its own version of it.")
    photo = upload_image("Image to generate from", "generate")
    if photo:
        with st.spinner("Generating..."):
            generated = generate(photo)
        left, right = st.columns(2)
        left.subheader("Your image")
        left.image(photo)
        right.subheader("Generated image")
        right.image(generated)
        file = io.BytesIO()
        generated.save(file, "PNG")
        st.download_button("Download generated image", file.getvalue(), "generated.png", "image/png")

with detect_tab:
    st.write("Upload any image to check whether it looks real or made by AI.")
    photo = upload_image("Image to check", "detect")
    if photo:
        with st.spinner("Checking..."):
            fake, own = probability_ai(photo), probability_own(photo)
        # The AI detector decides. The DCGAN predictor, which knows only this site's generator,
        # overrules it only when very sure, because it mistakes more real photos for fakes.
        if own > 0.95:
            fake = max(fake, own)
        left, right = st.columns(2)
        left.image(photo)
        with right:
            if fake > 0.5:
                st.error("**FAKE**")
                st.write("Looks like it was made by this site's generator." if own > 0.5
                         else "Looks like it was made by an AI image tool.")
            else:
                st.success("**REAL**")
                st.write("No signs of AI were found.")
            # Never show 100%: the detector can be wrong even when it is sure.
            st.metric("Detector score", f"{min(max(fake, 1 - fake), 0.99):.0%}")
    st.caption("This is a good guess, not proof. Some AI images are reported as real, and some real "
               "pictures as fake, most often edited or low-quality ones.")
