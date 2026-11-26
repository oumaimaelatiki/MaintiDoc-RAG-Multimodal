
from image_caption import generate_caption
from pathlib import Path
import torch
import open_clip
from PIL import Image

from llama_index.core import Document, VectorStoreIndex, StorageContext
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.postgres import PGVectorStore

BASE_DIR = Path(__file__).resolve().parent.parent
IMAGES_DIR = BASE_DIR / "data" / "images"

descriptions = [
    "A diagram showing a neural network architecture",
    "A diagram explaining the Transformer model",
    "A table containing experimental results",
    "A graph comparing machine learning models",
    "A technical illustration with mathematical formulas",
]

# Charger CLIP
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="laion2b_s34b_b79k"
)
model.eval()

tokenizer = open_clip.get_tokenizer("ViT-B-32")

with torch.no_grad():
    text_features = model.encode_text(tokenizer(descriptions))
    text_features /= text_features.norm(dim=-1, keepdim=True)

documents = []

for image_path in sorted(IMAGES_DIR.iterdir()):
    if image_path.suffix.lower() not in {
        ".png", ".jpg", ".jpeg", ".webp"
    }:
        continue

    image = preprocess(
        Image.open(image_path).convert("RGB")
    ).unsqueeze(0)

    with torch.no_grad():
        image_features = model.encode_image(image)
        image_features /= image_features.norm(dim=-1, keepdim=True)

        similarities = (image_features @ text_features.T).squeeze(0)
        best_idx = similarities.argmax().item()

    description = generate_caption(image_path)

    # Récupérer le numéro de page depuis le nom de l'image
    page_number = int(image_path.stem.split("_")[1])

    documents.append(
        Document(
            text=f"Image technique : {description}",
            metadata={
                "source": "attention_is_all_you_need.pdf",
                "page": page_number,
                "type": "image",
                "image_path": str(image_path.relative_to(BASE_DIR)),
                "clip_score": float(similarities[best_idx].item()),
            }
        )
    )

    print(f"Image : {image_path.name}")
    print(f"Description : {description}")

if not documents:
    raise RuntimeError("Aucune image à indexer.")

# Même modèle textuel que pour les 26 chunks
embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

vector_store = PGVectorStore.from_params(
    database="maintidoc_db",
    host="localhost",
    password="maintidoc123",
    port=5433,
    user="maintidoc",
    table_name="maintidoc_documents",
    embed_dim=384,
    perform_setup=True,
)

storage_context = StorageContext.from_defaults(
    vector_store=vector_store
)

VectorStoreIndex.from_documents(
    documents,
    storage_context=storage_context,
    embed_model=embed_model,
    show_progress=True,
)

print(f"\nIndexation terminée : {len(documents)} descriptions d'images.")
