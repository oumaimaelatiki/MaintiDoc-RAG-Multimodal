
from pathlib import Path
import fitz

from llama_index.core import (
    Document,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.postgres import PGVectorStore

# Chemins
BASE_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = BASE_DIR / "data" / "attention_is_all_you_need.pdf"

if not PDF_PATH.exists():
    raise FileNotFoundError(f"PDF introuvable : {PDF_PATH}")

# 1. Charger les textes et les tableaux
documents = []

with fitz.open(PDF_PATH) as pdf:
    for page_num, page in enumerate(pdf, start=1):
        texte = page.get_text("text")

        if texte.strip():
            documents.append(
                Document(
                    text=texte,
                    metadata={
                        "source": PDF_PATH.name,
                        "page": page_num,
                        "type": "texte",
                    },
                )
            )

        for table_num, table in enumerate(
            page.find_tables().tables, start=1
        ):
            lignes = table.extract()
            contenu = "\n".join(
                " | ".join(str(cell or "") for cell in ligne)
                for ligne in lignes
            )

            if contenu.strip():
                documents.append(
                    Document(
                        text=contenu,
                        metadata={
                            "source": PDF_PATH.name,
                            "page": page_num,
                            "type": "tableau",
                            "table_id": table_num,
                        },
                    )
                )

print(f"Documents chargés : {len(documents)}")

# 2. Découper en chunks
splitter = SentenceSplitter(
    chunk_size=512,
    chunk_overlap=50,
)
nodes = splitter.get_nodes_from_documents(documents)

print(f"Chunks créés : {len(nodes)}")

# 3. Modèle d'embeddings open source
print("Chargement du modèle d'embeddings...")

embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

# 4. Connexion à PGVector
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

# 5. Indexer les chunks
print("Indexation en cours...")

index = VectorStoreIndex(
    nodes,
    storage_context=storage_context,
    embed_model=embed_model,
    show_progress=True,
)

print("Indexation terminée avec succès !")
print(f"Nombre de chunks indexés : {len(nodes)}")
