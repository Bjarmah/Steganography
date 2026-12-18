import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image

# --- FOLDER PATHS ---
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR   = os.path.join(BASE_DIR, "input_v2")
RESULTS_DIR = os.path.join(BASE_DIR, "results_v2")
os.makedirs(RESULTS_DIR, exist_ok=True)

WEIGHTS_PATH = os.path.join(INPUT_DIR, "stego_v3.pth")
COVER_PATH   = os.path.join(INPUT_DIR, "cover.jpg")
SECRET_PATH  = os.path.join(INPUT_DIR, "secret.jpg")

STEGO_OUT    = os.path.join(RESULTS_DIR, "stego.png")
RESIDUAL_OUT = os.path.join(RESULTS_DIR, "residual_amplified.png")
REVEALED_OUT = os.path.join(RESULTS_DIR, "revealed.png")
STRIP_OUT    = os.path.join(RESULTS_DIR, "presentation_strip.png")

IMG_SIZE = 256
GAIN = 15.0

device = "cuda" if torch.cuda.is_available() else "cpu"


def make_prep():
    return nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
    ).to(device)

def make_net(channels_in):
    return nn.Sequential(
        nn.Conv2d(channels_in, 64, 3, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(64, 3, 3, padding=1),
    ).to(device)

prep = make_prep()
enc = make_net(3 + 64)
dec = make_net(3)

def hide(cover, secret):
    return (cover + enc(torch.cat([cover, prep(secret)], dim=1))).clamp(0, 1)

def reveal(stego):
    return dec(stego).clamp(0, 1)

def psnr(a, b):
    mse = F.mse_loss(a, b)
    if mse == 0:
        return float("inf")
    return (-10 * torch.log10(mse)).item()


if not os.path.exists(WEIGHTS_PATH):
    raise FileNotFoundError(f"Missing weights file: '{WEIGHTS_PATH}'")

w = torch.load(WEIGHTS_PATH, map_location=device, weights_only=True)
prep.load_state_dict(w["prep"])
enc.load_state_dict(w["enc"])
dec.load_state_dict(w["dec"])
prep.eval()
enc.eval()
dec.eval()

tf = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
])

def load_img(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing image: '{path}'")
    return tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)

cover = load_img(COVER_PATH)
secret = load_img(SECRET_PATH)
