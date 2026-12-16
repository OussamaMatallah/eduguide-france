# 🎓 EduGuide France — Assistant Administratif Étudiant (RAG)

🚀 **Démo en ligne :** [Tester EduGuide France](https://eduguide-france-eoazqv7owwk9gefhtrihk6.streamlit.app/)
![Démo de l'interface EduGuide France](assets/demo.png)

**EduGuide France** est un assistant IA basé sur une architecture **RAG (Retrieval-Augmented Generation)** conçu pour aider les étudiants en France dans leurs démarches administratives (logement, aides financières, CVEC). 

Il s'appuie **exclusivement** sur des fiches officielles vérifiées et applique un contrôle strict des hallucinations en citant systématiquement ses sources et en refusant de répondre aux questions hors périmètre.

---

## Fonctionnalités clés

- **Réponses ancrées dans des sources officielles** : couvre l'APL, l'ALS, la CVEC, la garantie Visale et le logement CROUS.
- **Anti-hallucination à deux niveaux** :
  1. Filtrage par distance cosinus dans la base vectorielle (`DISTANCE_THRESHOLD`).
  2. *System prompt* strict (`temperature=0.1`) imposant la citation exacte des URLs officielles et le refus explicite si l'information est absente du contexte.
- **Interface web intuitive** : chatbot interactif développé avec **Streamlit**, affichant l'historique de conversation et les sources utilisées.
- **Pipeline d'évaluation automatisé** : script `src/eval.py` permettant de tester le moteur sur un jeu de questions (dont des questions hors-sujet) et de générer un rapport Markdown.

---

## Stack technique

| Composant | Technologie |
| :--- | :--- |
| **Langage** | Python 3.x |
| **Base vectorielle** | [ChromaDB](https://www.trychroma.com/) (persistance locale dans `chroma_db/`) |
| **Embeddings** | `intfloat/multilingual-e5-small` (via `sentence-transformers`) |
| **LLM** | `openai/gpt-oss-120b` via l'API **Groq** (compatible Gemini / OpenAI) |
| **Interface Web** | [Streamlit](https://streamlit.io/) |
| **Gestion d'environnement** | `python-dotenv` |

---

## Architecture du projet

```text
eduguide-france/
├── data/
│   ├── 01_apl_etudiant.md         # Fiche officielle APL
│   ├── 02_als_etudiant.md         # Fiche officielle ALS
│   ├── 03_cvec_inscription.md     # Fiche officielle CVEC
│   ├── 04_garant_visale.md        # Fiche officielle Garantie Visale
│   ├── 05_logement_crous.md       # Fiche officielle Logement CROUS
│   ├── questions_test.txt         # Jeu de 9 questions d'évaluation
│   └── eval_results.md            # Rapport généré par eval.py
├── src/
│   ├── ingest.py                  # Découpage (chunking) et indexation dans ChromaDB
│   ├── rag.py                     # Moteur RAG (Retrieval + Generation)
│   └── eval.py                    # Évaluation automatisée sur questions_test.txt
├── app.py                         # Interface web Streamlit
├── requirements.txt               # Dépendances Python
├── .env.example                   # Modèle de configuration des clés API (non commité)
├── .gitignore
└── README.md