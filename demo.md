# Démo MaintiDoc : commandes dans l'ordre

Chaque bloc se lance dans PowerShell. Les services occupent leur terminal : ouvrez un nouveau terminal pour chacun et laissez-le ouvert. Aucune clé ne figure ici : gardez la clé du compte `tech.casa` à part.

Le PC n'a pas de GPU NVIDIA et la RAM est juste : suivez les parties l'une après l'autre, sans tout lancer en même temps.

## 0. Avant de passer (15 minutes avant)

1. Branchez le PC sur secteur, fermez Edge, Discord et les applications inutiles. Gardez un seul navigateur.
2. Lancez **Docker Desktop** et **Ollama** depuis le menu Démarrer, puis attendez une minute.
3. Vérifiez :

```powershell
docker start maintidoc_postgres
docker ps --filter "name=maintidoc_postgres" --format "{{.Names}} {{.Status}}"
(Invoke-RestMethod http://localhost:11434/api/tags).models.name
```

Attendu : `maintidoc_postgres Up ...`, et dans la liste `gemma3:4b`, `bge-m3:latest`, `qwen2.5:3b`.

Ne réindexez rien : le manuel PPAC2026 est déjà indexé.

## 1. Recherche documentaire (`app.py`)

```powershell
cd C:\Users\user\OneDrive\Bureau\MaintiDoc-RAG-Multimodal
.\venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

Ouvrez http://localhost:8501, onglet **RAG classique**. Posez chaque question une fois avant la présentation : la première charge les modèles.

| Question à copier | Réponse attendue | Page |
| --- | --- | --- |
| Quel est le débit en CFM à 90 PSI ? | 3.8 | 2 |
| Quelle huile faut-il utiliser ? | Huile non détergente de 30 W | 7 |
| Que signifie le voyant orange ? | Information absente du manuel | aucune |
| Montre le schéma des composants | Liste des composants, schéma en première image | 9 |

Temps mesurés : 66 à 103 s par question au premier passage, 13 à 54 s quand la même question est reposée.

Ensuite, arrêtez `app.py` (Ctrl+C dans son terminal) et libérez la RAM :

```powershell
foreach ($m in "gemma3:4b", "bge-m3") {
    Invoke-RestMethod http://localhost:11434/api/generate -Method Post -Body (@{ model = $m; keep_alive = 0 } | ConvertTo-Json) | Out-Null
}
```

## 2. Ticket avec validation humaine (`agent/`)

### Choix A, en direct avec qwen2.5:3b (36 à 60 s)

Terminal 1, serveur de maintenance :

```powershell
cd C:\Users\user\OneDrive\Bureau\MaintiDoc-RAG-Multimodal\agent
.\.venv\Scripts\maintidoc-maintenance.exe
```

Terminal 2, API (port 8011, car 8010 est pris par un autre projet) :

```powershell
cd C:\Users\user\OneDrive\Bureau\MaintiDoc-RAG-Multimodal\agent
.\.venv\Scripts\maintidoc-api.exe
```

Terminal 3, interface :

```powershell
cd C:\Users\user\OneDrive\Bureau\MaintiDoc-RAG-Multimodal\agent
.\.venv\Scripts\python.exe -m streamlit run clients/streamlit_app.py
```

Ouvrez http://127.0.0.1:8503, connectez-vous avec la clé de `tech.casa`, puis envoyez :

> IMP-CASA-01 fait des bourrages papier depuis ce matin, prépare un ticket

Montrez le brouillon et les boutons **Approuver** et **Annuler**. Pendant les répétitions, cliquez sur **Annuler** : un ticket approuvé reste enregistré, et la même demande pourrait ensuite ne plus proposer de brouillon.

La liste « PDF indexés » affiche « indisponible » : elle dépend de Qdrant, qui n'est pas utilisé ici.

### Choix B, secours sans Ollama ni clé (environ 30 s)

À utiliser si le choix A dépasse 90 secondes ou affiche une erreur :

```powershell
cd C:\Users\user\OneDrive\Bureau\MaintiDoc-RAG-Multimodal\agent
.\.venv\Scripts\python.exe scripts/demo_etape3.py --modele-simule
```

Le résumé s'affiche à la fin : historique, brouillon, approbation, second clic sans doublon, annulation, refus d'accès (403). L'analyse est simulée, mais l'API, le serveur MCP et le graphe LangGraph sont les vrais. Dites-le au jury.

## En cas de problème

| Symptôme | Action |
| --- | --- |
| Erreur de connexion PostgreSQL | Docker Desktop n'est pas prêt : attendez, puis `docker start maintidoc_postgres` |
| Erreur de connexion à Ollama | Relancez Ollama depuis le menu Démarrer |
| « API injoignable » | Vérifiez le terminal 2 |
| Réponse très lente | Ne recliquez pas, attendez ; fermez des applications |
| Port déjà utilisé | Un ancien terminal tourne encore : Ctrl+C dans celui-ci |

## À la fin

Ctrl+C dans chaque terminal. Ne lancez pas `docker compose down -v` : cette commande effacerait l'index.
