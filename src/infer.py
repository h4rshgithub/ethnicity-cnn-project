from __future__ import annotations

import argparse

import torch
from PIL import Image

from dataset import build_transforms
from models import build_model
from utils import get_device, load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", default="model_b", choices=["model_a", "model_b"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg["device"])
    _, eval_tfms = build_transforms(cfg["image_size"], cfg["center_crop_ratio"])

    model = build_model(args.model, cfg["num_classes"]).to(device)
    ckpt = torch.load(args.weights, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    image = Image.open(args.image).convert("RGB")
    x = eval_tfms(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0)
        pred_idx = int(torch.argmax(probs).item())

    class_names = cfg.get("class_names", [str(i) for i in range(cfg["num_classes"])])
    print(f"Predicted class: {class_names[pred_idx]} ({probs[pred_idx].item():.4f})")
    print("All class probabilities:")
    for i, p in enumerate(probs.tolist()):
        print(f"  {class_names[i]}: {p:.4f}")


if __name__ == "__main__":
    main()
