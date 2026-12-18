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
