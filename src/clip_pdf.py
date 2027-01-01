import io
from functools import lru_cache
from pathlib import Path

import pymupdf
from PIL import Image
from sentence_transformers import SentenceTransformer

from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import (
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
)
from llama_index.vector_stores.postgres import PGVectorStore

from src.config import parametres_pg

MIN_SIZE = 150
IMAGES_DIR = Path(__file__).resolve().parent.parent / "data" / "images"
TABLE = "maintidoc_images_clip"


@lru_cache(maxsize=1)
def _img_model():
    return SentenceTransformer("clip-ViT-B-32")


@lru_cache(maxsize=1)
def _txt_model():
    return SentenceTransformer(
        "sentence-transformers/clip-ViT-B-32-multilingual-v1"
    )


@lru_cache(maxsize=1)
def _store():
    return PGVectorStore.from_params(
        **parametres_pg(),
        table_name=TABLE,
        embed_dim=512,
    )


def _pad_square(img):
    """Carré avec fond blanc, pour que CLIP ne coupe pas l'image."""
    side = max(img.size)
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return canvas


TYPES_IMAGES = {
    "schema": "un schéma technique avec des légendes",
    "logo": "un logo de marque",
    "photo": "une photographie",
}


def est_schema(image_path):
    """Vrai si CLIP juge l'image plus proche d'un schéma que d'un logo ou d'une photo."""
    with Image.open(image_path) as img:
        image = _img_model().encode(
            _pad_square(img.convert("RGB")), normalize_embeddings=True
        )
    textes = _txt_model().encode(
        list(TYPES_IMAGES.values()), normalize_embeddings=True
    )
    return list(TYPES_IMAGES)[int((textes @ image).argmax())] == "schema"


def supprimer_source(store, source):
    """Supprime les vecteurs déjà enregistrés pour ce PDF."""
    store.delete_nodes(
        filters=MetadataFilters(
            filters=[MetadataFilter(key="source", value=source)]
        )
    )


def index_pdf_images(pdf_path, source_name=None):
    pdf_path = Path(pdf_path)
    source = source_name or pdf_path.name

    out_dir = IMAGES_DIR / pdf_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open(pdf_path)
    seen = set()
    items = []

    for page_number, page in enumerate(doc, start=1):
        for img in page.get_images(full=True):
            xref = img[0]
            if xref in seen:
                continue
            seen.add(xref)

            data = doc.extract_image(xref)
            pil = Image.open(io.BytesIO(data["image"])).convert("RGB")

            if min(pil.size) < MIN_SIZE:
                continue

            path = out_dir / f"p{page_number}_x{xref}.png"
            pil.save(path)
            items.append((page_number, pil, path))

    if not items:
        supprimer_source(_store(), source)
        return 0

    embeddings = _img_model().encode(
        [_pad_square(pil) for _, pil, _ in items],
        batch_size=8,
    )

    nodes = []
    for (page_number, _, path), emb in zip(items, embeddings):
        nodes.append(
            TextNode(
                text=f"Image page {page_number} de {source}",
                metadata={
                    "source": source,
                    "page": page_number,
                    "type": "image",
                    "image_path": str(path),
                },
                embedding=emb.tolist(),
            )
        )

    supprimer_source(_store(), source)
    _store().add(nodes)
    return len(nodes)


def search_images_clip(query, top_k=3):
    q = _txt_model().encode(query).tolist()

    res = _store().query(
        VectorStoreQuery(query_embedding=q, similarity_top_k=top_k)
    )

    return [
        (node.metadata, score)
        for node, score in zip(res.nodes, res.similarities)
    ]


if __name__ == "__main__":

    n = index_pdf_images("data/uploads/Manual_PPAC2026_FR.pdf")
    print(f"{n} images indexées dans PGVector")

    for q in [
        "photo du compresseur d'air",
        "schéma des composants",
        "une roue",
        "une main qui visse le filtre à air",
        "prise électrique avec mise à la terre",
        "logo Pure Power",
    ]:
        print(f"\nRequête : {q}")
        for meta, score in search_images_clip(q):
            print(f"   page {meta['page']} | score {score:.3f} | {meta['image_path']}")