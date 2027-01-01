"""Réglages lus dans .env : aucun mot de passe dans le code."""

import os
from pathlib import Path
from urllib.parse import quote

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def parametres_pg():
    """Connexion PostgreSQL pour PGVectorStore.from_params."""
    password = os.getenv("POSTGRES_PASSWORD")
    if not password:
        raise RuntimeError(
            "POSTGRES_PASSWORD manque : copiez .env.example vers .env et remplissez-le."
        )
    return {
        "database": os.getenv("POSTGRES_DB", "maintidoc_db"),
        "host": os.getenv("POSTGRES_HOST", "localhost"),
        "port": int(os.getenv("POSTGRES_PORT", "5433")),
        # LlamaIndex place ces valeurs dans une URL : @, :, / ou # doivent être encodés.
        "user": quote(os.getenv("POSTGRES_USER", "maintidoc"), safe=""),
        "password": quote(password, safe=""),
    }
