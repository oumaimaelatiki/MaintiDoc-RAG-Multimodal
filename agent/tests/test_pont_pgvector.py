"""Pont PGVector : schéma imposé au modèle et citations vérifiées."""

import asyncio

import pytest

from maintidoc.retrieval import pont_pgvector as pont


def test_le_schema_oblige_le_modele_a_citer():
    assert "citations" in pont.ReponseStructuree.model_json_schema()["required"]


@pytest.mark.parametrize("citations,pages", [([2, 9], [2]), ([], [])])
def test_seules_les_citations_existantes_deviennent_des_sources(
    monkeypatch, citations, pages
):
    async def rechercher(question):
        return [
            pont.normaliser({"texte": f"Extrait {n}", "source": "m.pdf", "page": n})
            for n in (1, 2)
        ]

    class Modele:
        def with_structured_output(self, schema, **kwargs):
            return self

        async def ainvoke(self, messages):
            return pont.ReponseStructuree(reponse="R", citations=citations)

    monkeypatch.setattr(pont, "rechercher", rechercher)
    monkeypatch.setattr(pont, "modele", Modele)
    resultat = asyncio.run(pont.repondre_documentation("Q", droits=["technicien"]))
    assert [source["page"] for source in resultat["sources"]] == pages
    assert bool(resultat["incertitude"]) == (not pages)
