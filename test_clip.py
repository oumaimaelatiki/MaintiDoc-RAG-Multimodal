import io

import pymupdf
from PIL import Image
from sentence_transformers import SentenceTransformer, util

PDF = "data/uploads/Manual_PPAC2026_FR.pdf"
MIN_SIZE = 150

# Encodeur d'images CLIP + encodeur de texte multilingue aligné sur CLIP
img_model = SentenceTransformer("clip-ViT-B-32")
txt_model = SentenceTransformer(
    "sentence-transformers/clip-ViT-B-32-multilingual-v1"
)

# 1. Extraction des images du PDF (sans doublons, sans petites images)
doc = pymupdf.open(PDF)
images = []
infos = []
seen = set()

for page_number, page in enumerate(doc, start=1):
    for img in page.get_images(full=True):
        xref = img[0]
        if xref in seen:
            continue
        seen.add(xref)

        data = doc.extract_image(xref)
        pil = Image.open(io.BytesIO(data["image"])).convert("RGB")

        if pil.width < MIN_SIZE or pil.height < MIN_SIZE:
            continue

        images.append(pil)
        infos.append((page_number, xref, pil.size))

print(f"\n{len(images)} images retenues :")
for page_number, xref, size in infos:
    print(f"  page {page_number} | xref {xref} | {size}")

# 2. Embeddings CLIP des images
emb_img = img_model.encode(images, convert_to_tensor=True, show_progress_bar=True)

# 3. Recherche texte -> image
queries = [
    "photo du compresseur d'air",
    "schéma des composants",
    "une roue",
    "une main qui visse le filtre à air",
    "prise électrique avec mise à la terre",
    "logo Pure Power",
]

emb_q = txt_model.encode(queries, convert_to_tensor=True)
scores = util.cos_sim(emb_q, emb_img)

for q, row in zip(queries, scores):
    print(f"\nRequête : {q}")
    top = row.topk(min(3, len(infos)))
    for s, i in zip(top.values, top.indices):
        page_number, xref, size = infos[int(i)]
        print(f"   page {page_number} | xref {xref} | score {float(s):.3f}")