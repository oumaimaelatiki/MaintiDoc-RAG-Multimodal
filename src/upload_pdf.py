
from pathlib import Path
import pymupdf as fitz

from src.image_caption import generate_caption

from llama_index.core import (
    Document,
    VectorStoreIndex,
    StorageContext,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.postgres import PGVectorStore


# ======================================
# CONFIGURATION DES DOSSIERS
# ======================================

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ======================================
# FONCTION D'INDEXATION DU PDF
# ======================================

def index_uploaded_pdf(uploaded_file):

    # 1. Enregistrer le fichier PDF
    filename = Path(uploaded_file.name).name

    if not filename.lower().endswith(".pdf"):
        raise ValueError("Seuls les fichiers PDF sont acceptés.")

    pdf_path = UPLOAD_DIR / filename
    pdf_path.write_bytes(uploaded_file.getvalue())

    documents = []
    image_count = 0
    table_count = 0

    # 2. Extraire le contenu du PDF
    with fitz.open(pdf_path) as pdf:

        page_count = len(pdf)

        for page_num, page in enumerate(pdf, start=1):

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

                rows = table.extract()

                table_text = "\n".join(
                    " | ".join(str(cell or "") for cell in row)
                    for row in rows
                )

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
            image_dir = UPLOAD_DIR / pdf_path.stem / "images"
            image_dir.mkdir(parents=True, exist_ok=True)

            for image_num, image_info in enumerate(
                page.get_images(full=True), start=1
            ):

                xref = image_info[0]
                image_data = pdf.extract_image(xref)

                image_path = (
                    image_dir
                    / f"page_{page_num}_image_{image_num}.{image_data['ext']}"
                )

                image_path.write_bytes(image_data["image"])

                # Génération de la description avec Gemma 3
                description = generate_caption(image_path)

                # Ajouter la description aux documents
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

    # ======================================
    # 5. DÉCOUPAGE EN CHUNKS
    # ======================================

    splitter = SentenceSplitter(
        chunk_size=512,
        chunk_overlap=50,
    )

    nodes = splitter.get_nodes_from_documents(documents)

    # ======================================
    # 6. MODÈLE D'EMBEDDINGS
    # ======================================

    embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-small-en-v1.5"
    )

    # ======================================
    # 7. CONNEXION POSTGRESQL + PGVECTOR
    # ======================================

    vector_store = PGVectorStore.from_params(
        database="maintidoc_db",
        host="localhost",
        port=5433,
        user="maintidoc",
        password="maintidoc123",
        table_name="maintidoc_documents",
        embed_dim=384,
    )

    storage_context = StorageContext.from_defaults(
        vector_store=vector_store
    )

    # ======================================
    # 8. INDEXATION DES DOCUMENTS
    # ======================================

    VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )

    # ======================================
    # 9. RÉSULTATS
    # ======================================

    return {
        "filename": filename,
        "pages": page_count,
        "chunks": len(nodes),
        "images": image_count,
        "tables": table_count,
    }
