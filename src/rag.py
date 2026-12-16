import os
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from openai import OpenAI

# Chargement des variables d'environnement (.env)
load_dotenv()

# Configuration ChromaDB & Embeddings (identique à ingest.py)
DB_DIR = "chroma_db"
COLLECTION_NAME = "eduguide_france"
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

# Seuil de distance cosinus : au-delà de ce score, le chunk est jugé hors-sujet
DISTANCE_THRESHOLD = 0.45


def get_llm_client() -> tuple[OpenAI, str]:
    """Détecte automatiquement la clé API configurée dans .env (Groq, Gemini ou OpenAI)."""
    if os.getenv("GROQ_API_KEY"):
        return (
            OpenAI(
                api_key=os.getenv("GROQ_API_KEY"),
                base_url="https://api.groq.com/openai/v1",
            ),
            "openai/gpt-oss-120b",
        )
    elif os.getenv("GEMINI_API_KEY"):
        return (
            OpenAI(
                api_key=os.getenv("GEMINI_API_KEY"),
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            ),
            "gemini-2.5-flash",
        )
    elif os.getenv("OPENAI_API_KEY"):
        return OpenAI(api_key=os.getenv("OPENAI_API_KEY")), "gpt-4o-mini"
    else:
        raise ValueError(
            "Aucune clé API trouvée dans .env (GROQ_API_KEY, GEMINI_API_KEY ou OPENAI_API_KEY)."
        )


class EduGuideRAG:
    def __init__(self):
        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
        self.chroma_client = chromadb.PersistentClient(path=DB_DIR)
        self.collection = self.chroma_client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=self.ef,
        )
        self.llm_client, self.model_name = get_llm_client()

    def retrieve(self, question: str, top_k: int = 4) -> list[dict]:
        """Recherche les passages les plus pertinents dans ChromaDB."""
        # Le modèle multilingual-e5 attend le préfixe "query: " pour la question
        query_text = f"query: {question}"

        results = self.collection.query(
            query_texts=[query_text],
            n_results=top_k,
            include=["metadatas", "distances"],
        )

        retrieved_chunks = []
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for meta, dist in zip(metadatas, distances):
            if dist <= DISTANCE_THRESHOLD:
                retrieved_chunks.append(
                    {
                        "titre": meta["titre"],
                        "source": meta["source"],
                        "date_verification": meta["date_verification"],
                        "texte": meta["raw_text"],
                        "distance": round(dist, 4),
                    }
                )

        return retrieved_chunks

    def generate_answer(self, question: str, chunks: list[dict]) -> str:
        """Génère une réponse strictement ancrée dans les extraits récupérés."""
        if not chunks:
            return (
                "Je ne dispose pas d'informations officielles sur ce sujet dans ma base "
                "documentaire (qui couvre uniquement l'APL, l'ALS, la CVEC, la garantie "
                "Visale et le logement CROUS)."
            )

        # Construction du contexte numéroté pour le LLM
        context_blocks = []
        for i, c in enumerate(chunks, start=1):
            context_blocks.append(
                f"[Document {i} | Titre : {c['titre']} | Source : {c['source']} | Vérifié le : {c['date_verification']}]\n"
                f"{c['texte']}"
            )
        context_str = "\n\n---\n\n".join(context_blocks)

        system_prompt = (
            "Tu es EduGuide France, un assistant administratif spécialisé pour les étudiants en France.\n"
            "RÈGLES STRICTES :\n"
            "1. Réponds UNIQUEMENT à partir des extraits officiels fournis dans le CONTEXTE ci-dessous.\n"
            "2. N'invente JAMAIS de montants, de dates ou de conditions absents du contexte.\n"
            "3. Si le contexte ne contient pas la réponse exacte à la question, dis-le clairement.\n"
            "4. Structure ta réponse de manière claire et concise (listes à puces si pertinent).\n"
            "5. Termine TOUJOURS ta réponse par une section 'Sources officielles :' listant les URLs exactes utilisées."
        )

        user_prompt = f"CONTEXTE :\n{context_str}\n\nQUESTION DE L'ÉTUDIANT :\n{question}"

        response = self.llm_client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,  # Température basse pour éviter les hallucinations
        )

        return response.choices[0].message.content

    def ask(self, question: str, top_k: int = 4) -> dict:
        """Pipeline complet : Retrieval + Augmented Generation."""
        chunks = self.retrieve(question, top_k=top_k)
        answer = self.generate_answer(question, chunks)
        return {
            "question": question,
            "answer": answer,
            "sources": list({c["source"] for c in chunks}),
            "chunks_count": len(chunks),
        }


if __name__ == "__main__":
    rag = EduGuideRAG()
    print(f"Moteur RAG initialisé avec le modèle : {rag.model_name}\n")

    test_questions = [
        "Quel est le montant de la CVEC pour 2026-2027 et qui est exonéré ?",
        "Quel est le prix du tramway à Nice ?",
    ]

    for q in test_questions:
        print("=" * 60)
        print(f"QUESTION : {q}")
        res = rag.ask(q)
        print(f"(Chunks retenus : {res['chunks_count']})\n")
        print(res["answer"])
        print()