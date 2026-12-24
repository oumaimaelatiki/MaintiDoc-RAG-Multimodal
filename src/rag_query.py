
from llama_index.core import VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.postgres import PGVectorStore
from langchain_ollama import ChatOllama

# Modèle d'embeddings
embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

# Connexion à PostgreSQL + PGVector
vector_store = PGVectorStore.from_params(
    database="maintidoc_db",
    host="localhost",
    port=5433,
    user="maintidoc",
    password="maintidoc123",
    table_name="maintidoc_documents",
    embed_dim=384,
)

# Charger l'index existant
index = VectorStoreIndex.from_vector_store(
    vector_store=vector_store,
    embed_model=embed_model
)

retriever = index.as_retriever(similarity_top_k=4)

# Connexion à Qwen via Ollama
llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)

print("MaintiDoc RAG est prêt !")

question = input("\nPose ta question : ")

# Recherche vectorielle
retriever = index.as_retriever(
                        similarity_top_k=10
                    )


results = retriever.retrieve(question)

results = rerank(question, results, top_n=4)


 if not results:

  context_parts = []

 for result in results:
    metadata = result.node.metadata
    page = metadata.get("page", "?")
    source = metadata.get("source", "Inconnue")

    context_parts.append(
        f"Source : {source}, page {page}\n"
        f"{result.node.get_content()}"
    )

context = "\n\n---\n\n".join(context_parts)

prompt = f"""
Tu es MaintiDoc, un assistant documentaire intelligent.

Réponds uniquement à partir des documents fournis.
Si la réponse est absente du contexte, indique-le.
Cite les pages utilisées.
N'invente aucune information.

CONTEXTE :
{context}

QUESTION :
{question}

RÉPONSE :
"""

response = llm.invoke(prompt)

print("\n===== RÉPONSE MAINTIDOC =====")
print(response.content)

print("\n===== SOURCES =====")

for result in results:
    print(
        f"Page : {result.node.metadata.get('page', '?')} "
        f"| Type : {result.node.metadata.get('type', '?')} "
        f"| Score : {result.score}"
    )
