"""RAG en ligne de commande : python -m src.rag_query"""

from langchain_ollama import ChatOllama

from src.recherche import rechercher


def main():
    question = input("\nPose ta question : ")
    passages = rechercher(question, top_n=4)

    if not passages:
        print("Aucun passage trouvé.")
        return

    contexte = "\n\n---\n\n".join(
        f"Source : {p['source']}, page {p['page']}\n{p['texte']}" for p in passages
    )

    reponse = ChatOllama(model="qwen2.5:3b", temperature=0).invoke(
        "Tu es MaintiDoc, un assistant documentaire. Réponds uniquement à partir "
        "du contexte et cite les pages. Si la réponse est absente, dis-le.\n\n"
        f"CONTEXTE :\n{contexte}\n\nQUESTION :\n{question}"
    )

    print("\n===== RÉPONSE =====")
    print(reponse.content)

    print("\n===== SOURCES =====")
    for p in passages:
        print(f"{p['source']} | page {p['page']} | {p['type']}")


if __name__ == "__main__":
    main()
