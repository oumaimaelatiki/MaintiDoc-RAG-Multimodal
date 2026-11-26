
from pathlib import Path
import torch
import open_clip
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGES_DIR = BASE_DIR / "data" / "images"

# Charger CLIP
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="laion2b_s34b_b79k"
)

model.eval()

tokenizer = open_clip.get_tokenizer("ViT-B-32")

# Descriptions candidates pour une première recherche
descriptions = [
    "A diagram showing a neural network architecture",
    "A diagram explaining the Transformer model",
    "A table containing experimental results",
    "A graph comparing machine learning models",
    "A technical illustration with mathematical formulas",
]

text_tokens = tokenizer(descriptions)

with torch.no_grad():
    text_features = model.encode_text(text_tokens)
    text_features /= text_features.norm(dim=-1, keepdim=True)

images = [
    p for p in IMAGES_DIR.iterdir()
    if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
]

if not images:
    print("Aucune image compatible trouvée.")
else:
    for image_path in images:
        image = preprocess(
            Image.open(image_path).convert("RGB")
        ).unsqueeze(0)

        with torch.no_grad():
            image_features = model.encode_image(image)
            image_features /= image_features.norm(
                dim=-1, keepdim=True
            )

            similarities = (
                image_features @ text_features.T
            ).squeeze(0)

        best_idx = similarities.argmax().item()

        print(f"\nImage : {image_path.name}")
        print(f"Description probable : {descriptions[best_idx]}")
        print(f"Score CLIP : {similarities[best_idx].item():.3f}")
        print(f"Dimensions du vecteur : {image_features.shape[-1]}")
