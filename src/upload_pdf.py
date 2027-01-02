
import io
from pathlib import Path
import pymupdf as fitz
from PIL import Image


from src.clip_pdf import est_schema, index_pdf_images, supprimer_source
from src.image_caption import generate_caption


from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import MetadataMode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.vector_stores.postgres import PGVectorStore

from src.config import parametres_pg



# ======================================
# CONFIGURATION
# ======================================


BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


MAX_IMAGES = 5         # schémas décrits par Gemma 3 au maximum, par PDF
MIN_IMAGE_SIZE = 150   # ignorer les images plus petites (logos, icônes)
MAX_SIDE = 512         # réduire les images avant description



def _prepare_small_image(image_bytes, out_path):
    """Retourne True si l'image est utilisable, False sinon."""
    try:
        img = Image.open(io.BytesIO(image_bytes))
        if img.width < MIN_IMAGE_SIZE or img.height < MIN_IMAGE_SIZE:
            return False
        img = img.convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        img.save(out_path, "PNG")
        return True
    except Exception:
        return False



def texte_tableau(page, table):
    """Texte d'un tableau, une ligne par rangée, cellules séparées par " | ".

    Chaque cellule est relue dans la page à partir de ses coordonnées :
    table.extract() colle les mots et déplace les points ("4.8" devenait "48 .").
    """
    return "\n".join(
        " | ".join(
            " ".join(page.get_text("text", clip=cell).split()) if cell else ""
            for cell in row.cells
        )
        for row in table.rows
    )



# ======================================
# FONCTION D'INDEXATION DU PDF
# ======================================


def index_uploaded_pdf(uploaded_file, progress_callback=None):


    def log(message):
        print(message, flush=True)
        if progress_callback:
            progress_callback(message)


    # 1. Enregistrer le fichier PDF
    filename = Path(uploaded_file.name).name


    if not filename.lower().endswith(".pdf"):
        raise ValueError("Seuls les fichiers PDF sont acceptés.")


    pdf_path = UPLOAD_DIR / filename
    pdf_path.write_bytes(uploaded_file.getvalue())


    documents = []
    image_count = 0
    table_count = 0
    seen_xrefs = set()


    image_dir = UPLOAD_DIR / pdf_path.stem / "images"
    image_dir.mkdir(parents=True, exist_ok=True)


    # 2. Extraire le contenu du PDF
    with fitz.open(pdf_path) as pdf:


        page_count = len(pdf)


        for page_num, page in enumerate(pdf, start=1):


            log(f"Page {page_num}/{page_count} : texte et tableaux...")


            # Extraction du texte
            text = page.get_text("text")


            if text.strip():
                documents.append(
                    Document(
                        text=text,
                        metadata={
                            "source": filename,
                            "page": page_num,
                            "type": "texte",
                        },
                    )
                )


            # 3. Extraction des tableaux
            tables = page.find_tables()


            for table_num, table in enumerate(
                tables.tables, start=1
            ):


                table_text = texte_tableau(page, table)


                if table_text.strip():
                    documents.append(
                        Document(
                            text=table_text,
                            metadata={
                                "source": filename,
                                "page": page_num,
                                "type": "tableau",
                                "table_id": table_num,
                            },
                        )
                    )


                    table_count += 1


            # 4. Extraction des images
            for image_num, image_info in enumerate(
                page.get_images(full=True), start=1
            ):


                if image_count >= MAX_IMAGES:
                    break


                xref = image_info[0]


                # Ignorer les images déjà traitées (logo répété...)
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)


                try:
                    image_data = pdf.extract_image(xref)
                except Exception:
                    continue


                if not image_data:
                    continue


                small_path = (
                    image_dir
                    / f"page_{page_num}_image_{image_num}_small.png"
                )


                # Ignorer les petites images
                if not _prepare_small_image(
                    image_data["image"], small_path
                ):
                    continue


                # Décrire seulement les schémas : ni logos, ni photos
                if not est_schema(small_path):
                    continue


                image_path = (
                    image_dir
                    / f"page_{page_num}_image_{image_num}.{image_data['ext']}"
                )


                image_path.write_bytes(image_data["image"])


                log(
                    f"Description de l'image {image_count + 1}/{MAX_IMAGES} "
                    f"(page {page_num})..."
                )


                # Description avec Gemma 3 (sur l'image réduite)
                description = generate_caption(small_path)


                documents.append(
                    Document(
                        text=description,
                        metadata={
                            "source": filename,
                            "page": page_num,
                            "type": "image",
                            "image_path": str(image_path),
                        },
                    )
                )


                image_count += 1


    if not documents:
        raise ValueError(
            "Aucun texte, tableau ou image détecté dans le PDF."
        )


    # 5. DÉCOUPAGE EN CHUNKS
    log("Découpage en chunks...")


    splitter = SentenceSplitter(
        chunk_size=512,
        chunk_overlap=50,
    )


    nodes = splitter.get_nodes_from_documents(documents)


    # 6. MODÈLE D'EMBEDDINGS
    embed_model = OllamaEmbedding(
    model_name="bge-m3",
    base_url="http://localhost:11434",
)


    # 7. CONNEXION POSTGRESQL + PGVECTOR
    vector_store = PGVectorStore.from_params(
        **parametres_pg(),
        table_name="maintidoc_documents_bgem3",
        embed_dim=1024,
)

    # 8. INDEXATION DES DOCUMENTS
    log("Calcul des embeddings...")

    embeddings = embed_model.get_text_embedding_batch(
        [node.get_content(metadata_mode=MetadataMode.EMBED) for node in nodes]
    )
    for node, embedding in zip(nodes, embeddings):
        node.embedding = embedding

    # Les anciens chunks du même PDF sont remplacés : pas de doublons.
    log("Enregistrement dans PGVector...")
    supprimer_source(vector_store, filename)
    vector_store.add(nodes)

    # Images du PDF : recherche texte -> image avec CLIP
    log("Indexation des images avec CLIP...")
    clip_count = index_pdf_images(pdf_path, filename)


    log("Indexation terminée.")


    # 9. RÉSULTATS
    return {
        "filename": filename,
        "pages": page_count,
        "chunks": len(nodes),
        "images": clip_count,
        "descriptions": image_count,
        "tables": table_count,
    }
