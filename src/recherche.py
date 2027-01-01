"""Recherche PGVector + reranker, en fonction Python ou en service HTTP local.

    python -m src.recherche        # http://127.0.0.1:24003/recherche
"""

from src.agent import load_index
from src.reranker import rerank


def rechercher(question, top_n=6):
    """Passages les plus pertinents, avec leur source et leur page."""
    resultats = load_index().as_retriever(similarity_top_k=20).retrieve(question)

    return [
        {
            "texte": r.node.get_content(),
            "source": r.node.metadata.get("source"),
            "page": r.node.metadata.get("page"),
            "type": r.node.metadata.get("type"),
            "droits_acces": r.node.metadata.get("droits_acces"),
        }
        for r in rerank(question, resultats, top_n=top_n)
    ]


def creer_service():
    from starlette.applications import Starlette
    from starlette.concurrency import run_in_threadpool
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    async def repondre(request):
        corps = await request.json()
        question = str(corps.get("question", "")).strip()
        if not question:
            return JSONResponse({"erreur": "question vide"}, status_code=422)
        return JSONResponse(
            {"passages": await run_in_threadpool(rechercher, question)}
        )

    return Starlette(routes=[Route("/recherche", repondre, methods=["POST"])])


if __name__ == "__main__":
    import uvicorn

    # Écoute locale uniquement : le service n'a pas d'authentification.
    uvicorn.run(creer_service(), host="127.0.0.1", port=24003)
