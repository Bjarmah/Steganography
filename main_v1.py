import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
from pathlib import Path

# --- PRESENTATION SETTINGS ---
BASE_DIR     = Path(__file__).resolve().parent
INPUT_DIR    = BASE_DIR / "input_v1"
RESULTS_DIR  = BASE_DIR / "results_v1"
WEIGHTS_PATH = INPUT_DIR / "stego_v2.pth"
COVER_PATH   = INPUT_DIR / "cover.jpg"
SECRET_PATH  = INPUT_DIR / "secret.jpg"
IMG_SIZE     = 256
GAIN         = 20.0

device = "cuda" if torch.cuda.is_available() else "cpu"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def net(channels_in):
    return nn.Sequential(
        nn.Conv2d(channels_in, 32, 3, padding=1), nn.ReLU(),
        nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
        nn.Conv2d(32, 3, 3, padding=1)
    ).to(device)

enc, dec = net(6), net(3)

def hide(cover, secret):
    return (cover + enc(torch.cat([cover, secret], 1))).clamp(0, 1)

def reveal(stego):
    return torch.sigmoid(dec(stego))

def psnr(a, b):
    mse = F.mse_loss(a, b)
    if mse == 0:
        return float("inf")
    return (-10 * torch.log10(mse)).item()


if not os.path.exists(WEIGHTS_PATH):
    raise FileNotFoundError(f"Missing '{WEIGHTS_PATH}'. Place it in the same folder as demo.py.")

weights = torch.load(WEIGHTS_PATH, map_location=device)
enc.load_state_dict(weights["enc"])
dec.load_state_dict(weights["dec"])
enc.eval()
dec.eval()


tf = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor()
])

def load_img(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing image: '{path}'")
    return tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)

cover = load_img(COVER_PATH)
secret = load_img(SECRET_PATH)


with torch.no_grad():
    stego = hide(cover, secret)
    stego_path = RESULTS_DIR / "stego.png"
    save_image(stego, stego_path)

    stego_png = load_img(stego_path)
    revealed = reveal(stego_png)
    revealed_path = RESULTS_DIR / "revealed.png"
    save_image(revealed, revealed_path)

    actual_diff = stego_png - cover
    residual_vis = (0.5 + actual_diff * GAIN).clamp(0, 1)
    residual_path = RESULTS_DIR / "residual_amplified.png"
    save_image(residual_vis, residual_path)

    strip = torch.cat([cover, secret, stego_png, residual_vis, revealed], dim=0)
    strip_path = RESULTS_DIR / "presentation_strip.png"
    save_image(strip, strip_path, nrow=5)

print(f"Running on: {device.upper()} | Resolution: {IMG_SIZE}x{IMG_SIZE}")
print("-" * 45)
print(f"Stego vs Cover (Stealth):       {psnr(stego_png, cover):.2f} dB")
print(f"Revealed vs Secret (Recovery):  {psnr(revealed, secret):.2f} dB")
print("-" * 45)
print("Saved under results_v1/:")
for path in (stego_path, revealed_path, residual_path, strip_path):
    print(f"  {path.name}")
