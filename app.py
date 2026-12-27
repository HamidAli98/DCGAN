"""Streamlit app with two sections: generate an image from an image, and detect real or fake.

Needs general_model.pt and ai_detector_v2.pt in the same folder. Run with: streamlit run app.py
"""
import base64
import io
import zlib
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
    upload = st.file_uploader(label, type=["jpg", "jpeg", "png", "webp", "bmp"], key=key,
                              label_visibility="collapsed")
    if not upload:
        return None
    try:
        return ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
    except Exception:
        st.error("This file could not be opened as an image. Try another one.")
        return None


# Cached, so that clicking Download does not draw a different picture.
@st.cache_data(max_entries=20, show_spinner=False)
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


# The page brings its own colours, so it looks the same whether Streamlit is set to light or dark.
STYLE = """
<style>
@import url("https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600&display=swap");
:root { --bg: #14151a; --panel: #1d1f26; --line: #343741; --text: #f1eeea; --muted: #a5a7b1; --glow: #f2a65e;
        --real: #5fd3a0; --fake: #ff7a66; --font: "Instrument Sans", "Source Sans", sans-serif;
        --ease: cubic-bezier(.2, .8, .2, 1); }
.stApp { background: var(--bg); color: var(--text); color-scheme: dark; }
.stApp p, .stApp button, .stApp h1, .stApp h2, .stApp h3, .result, .facts, .foot { font-family: var(--font); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stHeader"] button, [data-testid="stHeader"] svg { color: #fff; }
[data-testid="stAppDeployButton"], [data-testid="stDecoration"], footer { display: none; }
[data-testid="stMain"] { overflow-x: hidden; }
[data-testid="stMainBlockContainer"] { max-width: 100%; padding: 0 0 3rem; }
/* the invisible style element would otherwise leave a gap above the picture */
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] { gap: 0; }
[data-testid="stTabs"], .foot, [data-testid="stMainBlockContainer"] [data-testid="stAlert"] {
  width: min(1080px, 100% - 2.5rem); margin-left: auto; margin-right: auto; }

/* section switch */
[data-testid="stTabs"] { padding-top: 1.4rem; }
[data-testid="stTabs"] [role="tablist"] { gap: 2.2rem; }
[data-testid="stTabs"] [role="tab"] { padding: .9rem 0; height: auto; cursor: pointer; }
[data-testid="stTabs"] [role="tab"] p { font-size: 1.12rem; font-weight: 500; color: var(--muted); transition: color .2s; }
[data-testid="stTabs"] [role="tab"]:hover p, [data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color: var(--text); }
[data-testid="stTabs"] [data-baseweb="tab-highlight"], [data-testid="stTabs"] .react-aria-SelectionIndicator
  { background-color: var(--glow) !important; }
[data-testid="stTabs"] [data-baseweb="tab-border"] { background: var(--line); }

.intro { padding-top: 1.2rem; }
.intro h2 { font-weight: 600; font-size: 1.9rem; letter-spacing: -.025em; color: var(--text); margin: 0; padding: 0; }
.intro p { color: var(--muted); font-size: 1.08rem; margin: .4rem 0 1.3rem; }

/* buttons */
.stButton button, [data-testid="stDownloadButton"] button { background: transparent; border: 1px solid #555967;
  border-radius: 10px; padding: .7rem 1.1rem; transition: background .2s, border-color .2s, transform .2s var(--ease); }
.stButton button p, [data-testid="stDownloadButton"] button p { color: var(--text); font-weight: 500; font-size: 1rem; }
.stButton button:hover, [data-testid="stDownloadButton"] button:hover { background: #272a33; border-color: #8b8f9d; }
.stButton button:active, [data-testid="stDownloadButton"] button:active { transform: scale(.98); }
.stButton button:disabled { opacity: .4; background: transparent; border-color: #555967; }
.st-key-redraw button, .st-key-redraw button:hover { background: var(--text); border-color: var(--text); }
.st-key-redraw button p { color: #14151a; }
.st-key-redraw button:hover { background: #fff; }
.st-key-guess_real button, .st-key-guess_fake button { padding: 1.5rem 1rem; }
.st-key-guess_real button p, .st-key-guess_fake button p { font-size: 1.35rem; font-weight: 600; }
.st-key-guess_real button:hover { border-color: var(--real); background: rgba(95, 211, 160, .12); }
.st-key-guess_fake button:hover { border-color: var(--fake); background: rgba(255, 122, 102, .12); }
.st-key-skip button { border-color: transparent; }
.st-key-skip button p { color: var(--muted); }
.stApp button:focus-visible, .stApp [role="tab"]:focus-visible { outline: 2px solid var(--glow); outline-offset: 3px; }

/* upload box */
[data-testid="stFileUploaderDropzone"] { background: var(--panel); border: 1px dashed #555967; border-radius: 14px;
  padding: 2rem; justify-content: center; transition: border-color .25s, background .25s; }
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--glow); background: #22242c; }
[data-testid="stFileUploaderDropzone"] * { color: var(--muted); }
[data-testid="stFileUploaderDropzone"] > button, [data-testid="stFileUploaderDropzone"] > span > button {
  background: var(--text); border: 0; border-radius: 10px; padding: .7rem 1.4rem; }
[data-testid="stFileUploaderDropzone"] > button *, [data-testid="stFileUploaderDropzone"] > span > button *
  { color: #14151a; font-weight: 600; }
@media (min-width: 761px) { [data-testid="stFileUploaderDropzoneInstructions"] { flex: 0 1 17rem; } }
[data-testid="stFileChip"] { background: #2a2d36; border-radius: 10px; }
[data-testid="stFileChip"] > div:first-child { background: #3a3e4a; }
[data-testid="stFileChipName"] { color: var(--text); }
[data-testid="stFileChipDeleteBtn"] button { color: var(--muted) !important; }

/* pictures: tall ones are kept inside the screen */
[data-testid="stImage"] img { max-height: 480px; object-fit: contain; border-radius: 12px; }
/* a line of light passes over the picture when the detector has looked at it */
.st-key-scanned [data-testid="stImage"] { position: relative; overflow: hidden; border-radius: 12px; width: fit-content; }
.st-key-scanned [data-testid="stImage"]::after { content: ""; position: absolute; inset: 0; opacity: 0; pointer-events: none;
  background: linear-gradient(90deg, transparent, rgba(242, 166, 94, .4) 88%, #fff1e0 99%, transparent); background-size: 45% 100%;
  background-repeat: no-repeat; animation: scan 1.7s ease-in-out; }
@keyframes scan { 0% { opacity: 1; background-position: -90% 0; } 85% { opacity: 1; } 100% { opacity: 0; background-position: 190% 0; } }

/* your guess, and the detector's answer */
.ask h3 { font-weight: 600; font-size: 1.6rem; letter-spacing: -.02em; color: var(--text); margin: 0; padding: 0; }
.ask p { color: var(--muted); margin: .4rem 0 1rem; }
.result { background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 1.7rem; margin-bottom: 1rem;
  animation: rise .7s var(--ease) backwards; }
@keyframes rise { from { opacity: 0; transform: translateY(14px); } }
.verdict { font-weight: 600; font-size: 3.6rem; line-height: 1; letter-spacing: -.04em; }
.why { margin: .7rem 0 1.8rem; font-size: 1.05rem; }
.row { display: flex; justify-content: space-between; align-items: baseline; }
.row b { font-size: 1.35rem; font-weight: 600; font-variant-numeric: tabular-nums; }
.scale { position: relative; height: 4px; border-radius: 2px; margin: 1rem 0 .9rem;
  background: linear-gradient(90deg, var(--real), #6b6e7a 50%, var(--fake)); }
.scale i { position: absolute; top: -7px; width: 18px; height: 18px; margin-left: -9px; border-radius: 50%; background: #fff;
  box-shadow: 0 0 0 5px rgba(255, 255, 255, .16); animation: slide 1.4s .3s var(--ease) backwards; }
@keyframes slide { from { left: 50%; } }
.ends, .note { color: var(--muted); font-size: .97rem; }
.agree { border-top: 1px solid var(--line); margin-top: 1.3rem; padding-top: 1.1rem; font-weight: 500; }
.agree small { display: block; font-weight: 400; font-size: .97rem; color: var(--muted); margin-top: .15rem; }

/* measured numbers */
.facts { display: grid; grid-template-columns: repeat(3, 1fr); gap: 2rem; border-top: 1px solid var(--line);
  padding-top: 1.6rem; margin: 2rem 0 1.4rem; }
.facts b { display: block; font-weight: 600; font-size: 2.1rem; line-height: 1.1; letter-spacing: -.03em; }
.facts span { color: var(--muted); line-height: 1.35; display: block; margin-top: .3rem; }
.foot { color: var(--muted); font-size: .92rem; margin-top: 2.5rem; padding-top: 1.2rem; border-top: 1px solid var(--line); }
.foot a { color: var(--text); }

@media (max-width: 760px) {
  .facts { grid-template-columns: 1fr; gap: 1.1rem; }
  [data-testid="stTabs"] [role="tablist"] { gap: 1.5rem; }
  .verdict { font-size: 3rem; }
}
@media (prefers-reduced-motion: reduce) { .stApp *, .stApp *::after { animation: none !important; transition: none !important; } }
</style>
"""

# Top of the page: a landscape built from blocks. The lens follows the mouse and shows it sharp.
HERO = st.components.v2.component(
    "hero",
    html="""<div class="hero"><canvas aria-hidden="true"></canvas><div class="text">
<div class="brand">DCGAN image generator and detector</div>
<h1>Create an image.<br>Catch a fake.</h1>
<p>Let the model redraw your picture, or find out whether a picture is real or made by AI.</p></div></div>""",
    css="""
.hero { position: relative; height: 540px; overflow: hidden; background: #14151a; color: #fff; touch-action: pan-y;
  font-family: "Instrument Sans", "Source Sans", sans-serif; }
canvas { position: absolute; inset: 0; width: 100%; height: 100%; }
.text { position: relative; width: min(1080px, 100% - 2.5rem); height: 100%; margin: 0 auto; display: flex; flex-direction: column;
  justify-content: center; pointer-events: none; }
.brand { position: absolute; top: 26px; font-size: 16px; font-weight: 500; }
h1 { font-size: clamp(42px, 6.4vw, 78px); font-weight: 600; line-height: 1; letter-spacing: -.035em; margin: 0;
  text-shadow: 0 2px 30px rgba(20, 18, 34, .45); }
p { font-size: 19px; line-height: 1.5; max-width: 27em; margin: 22px 0 0; text-shadow: 0 1px 14px rgba(20, 18, 34, .8); }
@media (max-width: 760px) { .hero { height: 520px; } .text { justify-content: flex-start; padding-top: 92px; } p { font-size: 17px; } }
""",
    js="""
export default function({ parentElement }) {
  const box = parentElement.querySelector(".hero"), canvas = box.querySelector("canvas"), ctx = canvas.getContext("2d");
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let w, h, dpr, sharp, blocks, frame, seen = true, mouse = null, idleSince = -1e9;
  const lens = { x: 0, y: 0, r: 0 };

  // Height of the sun and of the resting lens. On phones they sit below the text.
  const level = () => w < 760 ? .74 : .5;

  // The landscape: evening sky, low sun and rows of hills that get darker towards the viewer.
  const paint = () => {
    const c = document.createElement("canvas"); c.width = w; c.height = h;
    const g = c.getContext("2d"), sky = g.createLinearGradient(0, 0, 0, h * .8);
    [[0, "#23264a"], [.38, "#5b4a78"], [.66, "#c96f6b"], [.86, "#f2a65e"], [1, "#ffd9a0"]].forEach(([p, k]) => sky.addColorStop(p, k));
    g.fillStyle = sky; g.fillRect(0, 0, w, h);
    const sx = w * .73, sy = h * level(), sun = g.createRadialGradient(sx, sy, 0, sx, sy, h * .55);
    [[0, "rgba(255,226,170,.95)"], [.16, "rgba(255,206,140,.55)"], [1, "rgba(255,180,120,0)"]].forEach(([p, k]) => sun.addColorStop(p, k));
    g.fillStyle = sun; g.fillRect(0, 0, w, h);
    g.fillStyle = "#fff0cf"; g.beginPath(); g.arc(sx, sy, h * .075, 0, 7); g.fill();
    ["#a65f73", "#6e4a6e", "#44375a", "#292843", "#17182a"].forEach((k, i) => {
      g.fillStyle = k; g.beginPath(); g.moveTo(0, h);
      for (let x = 0; x <= w + 2; x += 2) {
        const u = x / h + i * 3.7, rough = 1 - i * .13;
        g.lineTo(x, h * (level() + .1 + i * (.85 - level()) * .24) - h * .075 * rough * (Math.sin(u * 2.1) + .5 * Math.sin(u * 4.7 + 1)
          + .16 * Math.sin(u * 13) + .07 * Math.sin(u * 31)));
      }
      g.lineTo(w, h); g.fill();
    });
    return c;
  };

  const build = () => {
    const rect = box.getBoundingClientRect();
    if (!rect.width) return;
    dpr = Math.min(devicePixelRatio || 1, 2);
    w = Math.round(rect.width); h = Math.round(rect.height);
    canvas.width = w * dpr; canvas.height = h * dpr;
    sharp = paint();
    const step = w < 760 ? 20 : 26, cols = Math.ceil(w / step), rows = Math.ceil(h / step);
    const tiny = document.createElement("canvas"); tiny.width = cols; tiny.height = rows;
    const t = tiny.getContext("2d", { willReadFrequently: true });
    t.imageSmoothingQuality = "high"; t.drawImage(sharp, 0, 0, w, h, 0, 0, cols, rows);
    const px = t.getImageData(0, 0, cols, rows).data;
    blocks = [];
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
      const i = (y * cols + x) * 4;
      blocks.push({ x: (x + .5) * step, y: (y + .5) * step, s: step, k: `rgb(${px[i]},${px[i + 1]},${px[i + 2]})` });
    }
    lens.r = w < 760 ? 74 : 118;
    if (!lens.x) { lens.x = w * .73; lens.y = h * level(); }
  };

  const draw = (now) => {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#14151a"; ctx.fillRect(0, 0, w, h);
    for (const b of blocks) {
      // Blocks shrink in a soft ring around the lens, and breathe slowly everywhere else.
      const d = Math.hypot(b.x - lens.x, b.y - lens.y) - lens.r;
      if (d < -b.s) continue;
      const near = Math.exp(-Math.max(d, 0) / 46), wave = still ? 0 : .04 * Math.sin(now / 900 + b.x / 90 + b.y / 60);
      const s = (b.s - 1.5) * (1 - .62 * near - .04 + wave);
      ctx.fillStyle = b.k; ctx.fillRect(b.x - s / 2, b.y - s / 2, s, s);
    }
    ctx.save(); ctx.beginPath(); ctx.arc(lens.x, lens.y, lens.r, 0, 7); ctx.clip();
    ctx.drawImage(sharp, 0, 0); ctx.restore();
    ctx.strokeStyle = "rgba(255,255,255,.9)"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(lens.x, lens.y, lens.r, 0, 7); ctx.stroke();
  };

  const loop = (now) => {
    frame = 0;
    if (blocks) {
      // Without a mouse the lens wanders by itself.
      const free = !mouse && now - idleSince > 900;
      const tx = mouse ? mouse.x : free ? w * (w < 760 ? .56 + .2 * Math.sin(now / 3900) : .72 + .17 * Math.sin(now / 3900)) : lens.x;
      const ty = mouse ? mouse.y : free ? h * (level() + .02 + (w < 760 ? .05 : .2) * Math.sin(now / 2700)) : lens.y;
      const pull = mouse ? .16 : .025;
      lens.x += (tx - lens.x) * pull; lens.y += (ty - lens.y) * pull;
      draw(now);
    }
    if (seen && !still) frame = requestAnimationFrame(loop);
  };
  const move = (e) => { const r = box.getBoundingClientRect(); mouse = { x: e.clientX - r.left, y: e.clientY - r.top };
    if (still) { lens.x = mouse.x; lens.y = mouse.y; draw(0); } };
  const leave = () => { mouse = null; idleSince = performance.now(); };
  box.addEventListener("pointermove", move); box.addEventListener("pointerdown", move);
  box.addEventListener("pointerleave", leave); box.addEventListener("pointercancel", leave);
  const size = new ResizeObserver(() => { build(); if (blocks) draw(performance.now()); }); size.observe(box);
  // Rest while scrolled out of view.
  const view = new IntersectionObserver(([e]) => { seen = e.isIntersecting; if (seen && !frame && !still) frame = requestAnimationFrame(loop); });
  view.observe(box);
  return () => { cancelAnimationFrame(frame); seen = false; size.disconnect(); view.disconnect();
    box.removeEventListener("pointermove", move); box.removeEventListener("pointerdown", move);
    box.removeEventListener("pointerleave", leave); box.removeEventListener("pointercancel", leave); };
}
""")


def html(text):
    st.markdown(text, unsafe_allow_html=True)


# Picture with a handle to drag: the original on the left of it, the drawing on the right.
SLIDER = st.components.v2.component(
    "before_after",
    html="""<div class="box"><img class="after" alt="The model's drawing"><img class="before" alt="Your picture">
<span class="tag l">Original</span><span class="tag r">Generated</span><div class="line"><b>&#8596;</b></div>
<input type="range" min="0" max="100" value="50" step="0.5" aria-label="Compare your picture with the drawing"></div>""",
    css="""
.box { position: relative; width: fit-content; max-width: 100%; margin: 4px auto 0; border-radius: 12px; overflow: hidden;
  line-height: 0; --at: 50%; }
img { display: block; max-width: 100%; max-height: 520px; -webkit-user-select: none; user-select: none; }
.before { position: absolute; inset: 0; width: 100%; height: 100%; clip-path: inset(0 calc(100% - var(--at)) 0 0); }
.line { position: absolute; top: 0; bottom: 0; left: var(--at); width: 2px; margin-left: -1px; background: #fff; }
.line b { position: absolute; top: 50%; left: 50%; width: 44px; height: 44px; margin: -22px; border-radius: 50%;
  background: #fff; color: #14151a; font: 500 20px/42px sans-serif; text-align: center; box-shadow: 0 4px 18px rgba(0, 0, 0, .4);
  transition: transform .25s; }
.box:hover .line b { transform: scale(1.1); }
.tag { position: absolute; bottom: 12px; padding: 6px 11px; border-radius: 7px; color: #fff; background: rgba(20, 21, 26, .75);
  font: 500 14px/1.2 "Instrument Sans", "Source Sans", sans-serif; }
.l { left: 12px; } .r { right: 12px; }
input { position: absolute; inset: 0; width: 100%; height: 100%; margin: 0; opacity: 0; cursor: ew-resize; touch-action: pan-y; }
.box:has(input:focus-visible) { outline: 2px solid #f2a65e; outline-offset: 2px; }
""",
    js="""
export default function({ parentElement, data }) {
  const box = parentElement.querySelector(".box"), input = box.querySelector("input");
  const set = (v) => box.style.setProperty("--at", v + "%");
  const after = box.querySelector(".after");
  box.querySelector(".before").src = data.before;
  if (after.src === data.after) return;
  after.src = data.after;
  let frame;
  const stop = () => cancelAnimationFrame(frame);
  input.oninput = () => { stop(); set(input.value); };
  input.onpointerdown = stop;
  // Swing once by itself, to show that the handle moves.
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { set(50); return stop; }
  const start = performance.now();
  const swing = (now) => {
    const t = Math.min((now - start) / 2200, 1), v = 50 + 38 * Math.sin(t * 2 * Math.PI) * (1 - t * .3);
    input.value = v; set(v);
    if (t < 1) frame = requestAnimationFrame(swing);
  };
  frame = requestAnimationFrame(swing);
  return stop;
}
""")


def data_url(img):
    file = io.BytesIO()
    img.save(file, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(file.getvalue()).decode()


def picture_id(img):
    return zlib.crc32(img.tobytes())


def detect(photo):
    """(probability that it is fake, probability that this site's generator made it)"""
    fake, own = probability_ai(photo), probability_own(photo)
    # The AI detector decides. The DCGAN predictor, which knows only this site's generator,
    # overrules it only when very sure, because it mistakes more real photos for fakes.
    return (max(fake, own) if own > 0.95 else fake), own


def result_card(fake, own, extra=""):
    """HTML for the detector's answer. `extra` goes at the bottom."""
    if fake > 0.5:
        word, colour = "Fake", "var(--fake)"
        reason = ("It looks like it was made by this site's generator." if own > 0.5
                  else "It looks like it was made by an AI image tool.")
    else:
        word, colour, reason = "Real", "var(--real)", "No signs of AI were found."
    # Never show 100%: the detector can be wrong even when it is sure.
    score = min(max(fake, 1 - fake), 0.99)
    return f"""<div class="result" role="status"><div class="verdict" style="color:{colour}">{word}</div>
<div class="why">{reason}</div>
<div class="row"><span>Detector score</span><b>{score:.0%}</b></div>
<div class="scale"><i style="left:{min(max(fake, 0.02), 0.98):.0%}"></i></div>
<div class="row ends"><span>Real</span><span>Fake</span></div>{extra}</div>"""


def redraw():
    st.session_state.rounds += 1
    st.session_state.caught = False


def start_over():
    st.session_state.rounds, st.session_state.caught = 1, False


def ask_detector():
    st.session_state.caught = True


def save_guess(photo_id, guess):
    st.session_state.guesses[photo_id] = guess


st.set_page_config(page_title="DCGAN image generator and detector", page_icon=":material/image_search:", layout="wide")
state = st.session_state
state.setdefault("guesses", {})  # picture id -> "Real", "Fake" or None when the visitor skipped guessing
state.setdefault("answers", {})  # picture id -> what the detector said, for pictures with a guess

html(STYLE)
HERO(key="hero")

for path in (MODEL_PATH, DETECTOR_PATH):
    if not path.exists():
        st.error(f"{path.name} is missing. Put it in the same folder as app.py.")
        st.stop()

generate_tab, detect_tab = st.tabs(["Generate an image", "Detect real or fake"])

with generate_tab:
    html('<div class="intro"><h2>Generate from your picture</h2>'
         '<p>Any image works. The model studies it, then draws its own version.</p></div>')
    photo = upload_image("Image to generate from", "generate")
    if photo:
        if state.get("drawing_of") != picture_id(photo):
            state.drawing_of = picture_id(photo)
            start_over()
        with st.spinner("Drawing..."):
            # Every extra round draws the previous drawing again.
            generated = photo
            for _ in range(state.rounds):
                generated = generate(generated)
        SLIDER(data={"before": data_url(photo.resize(generated.size, Image.BICUBIC)), "after": data_url(generated)},
               key="slider")
        html(f'<p class="note" style="text-align:center">Drag across the picture to compare. Redraw it to move further from the original.'
             f'{f" Redrawn {state.rounds} times." if state.rounds > 1 else ""}</p>')
        more, again, ask, save = st.columns(4)
        more.button("Redraw it", key="redraw", on_click=redraw, disabled=state.rounds >= 12, width="stretch")
        again.button("Start over", key="again", on_click=start_over, disabled=state.rounds == 1, width="stretch")
        ask.button("Test the detector", key="ask", on_click=ask_detector, width="stretch")
        file = io.BytesIO()
        generated.save(file, "PNG")
        save.download_button("Download", file.getvalue(), "generated.png", "image/png", width="stretch")
        if state.caught:
            with st.spinner("The detector is looking..."):
                fake, own = detect(generated)
            html(result_card(fake, own, '<div class="agree">' + (
                "The detector caught this drawing." if fake > 0.5
                else "This drawing got past the detector.") + "</div>"))

with detect_tab:
    html('<div class="intro"><h2>Is this picture real?</h2>'
         '<p>Make your own call first, then see whether the detector agrees.</p></div>')
    photo = upload_image("Image to check", "detect")
    if photo:
        photo_id = picture_id(photo)
        left, right = st.columns(2, gap="large")
        with left, st.container(key="scanned" if photo_id in state.guesses else "waiting"):
            st.image(photo)
        with right:
            if photo_id not in state.guesses:
                html('<div class="ask"><h3>What do you think?</h3><p>Look closely at hands, text and backgrounds.</p></div>')
                one, two = st.columns(2)
                one.button("Real", key="guess_real", on_click=save_guess, args=(photo_id, "Real"), width="stretch")
                two.button("Fake", key="guess_fake", on_click=save_guess, args=(photo_id, "Fake"), width="stretch")
                st.button("Skip and show the answer", key="skip", on_click=save_guess, args=(photo_id, None), width="stretch")
            else:
                with st.spinner("The detector is looking..."):
                    fake, own = detect(photo)
                guess, answer, extra = state.guesses[photo_id], "Fake" if fake > 0.5 else "Real", ""
                if guess:
                    state.answers[photo_id] = answer
                    same = sum(state.guesses[key] == value for key, value in state.answers.items())
                    extra = (f'<div class="agree">You said {guess.lower()}, and the detector agrees.' if guess == answer
                             else f'<div class="agree">You said {guess.lower()}. The detector disagrees.')
                    extra += f"<small>You have agreed on {same} of {len(state.answers)} so far.</small></div>"
                html(result_card(fake, own, extra))
    # Measured on pictures that were not used in training.
    html("""<div class="facts"><div><b>98%</b><span>of Gemini images caught</span></div>
<div><b>86%</b><span>of images from other AI tools caught</span></div>
<div><b>92%</b><span>of real photos recognised as real</span></div></div>
<p class="note">Measured on pictures the detector had never seen. It can be wrong, so treat each result as a good guess, not proof.</p>""")

html("""<div class="foot">Detector fine-tuned from the
<a href="https://huggingface.co/Thermostatic/community-forensics-frontier-detector-2026-08">Community Forensics
frontier detector</a> (MIT licence).</div>""")
