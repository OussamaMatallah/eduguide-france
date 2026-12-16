import os
import glob
import chromadb
from chromadb.utils import embedding_functions

# Configuration des chemins
DATA_DIR = "data"
DB_DIR = "chroma_db"
COLLECTION_NAME = "eduguide_france"

# Modèle d'embedding multilingue léger et très performant sur le français
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


def parse_markdown_file(filepath: str) -> tuple[dict, str]:
    """Extrait les métadonnées de l'en-tête (SOURCE, TITRE, DATE_VERIFICATION) et le corps du texte."""
    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    metadata = {
        "source": "",
        "titre": "",
        "date_verification": "",
        "fichier": os.path.basename(filepath),
    }

    body_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("SOURCE:"):
            metadata["source"] = stripped.replace("SOURCE:", "", 1).strip()
        elif stripped.startswith("TITRE:"):
            metadata["titre"] = stripped.replace("TITRE:", "", 1).strip()
        elif stripped.startswith("DATE_VERIFICATION:"):
            metadata["date_verification"] = stripped.replace("DATE_VERIFICATION:", "", 1).strip()
        else:
            body_lines.append(line)

    body_text = "".join(body_lines).strip()
    return metadata, body_text


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Découpe le texte en chunks de taille ~800 caractères avec chevauchement sans couper au milieu d'un mot."""
    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Ajustement pour ne pas couper un mot en deux
        if end < text_len:
            last_space = text.rfind(" ", start, end)
            if last_space > start:
                end = last_space

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        start = max(end - overlap, start + 1)

    return chunks


def main():
    # 1. Récupération des fichiers .md
    md_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.md")))
    if not md_files:
        print(f"Aucun fichier .md trouvé dans '{DATA_DIR}/'.")
        return

    print(f"{len(md_files)} fichiers Markdown trouvés.")

    # 2. Initialisation de ChromaDB persistant et du modèle d'embedding
    print(f"Chargement du modèle d'embedding '{EMBEDDING_MODEL}'...")
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )

    client = chromadb.PersistentClient(path=DB_DIR)

    # Réinitialisation propre de la collection pour éviter les doublons lors des ré-exécutions
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=sentence_transformer_ef,
        metadata={"hnsw:space": "cosine"},
    )

    # 3. Découpage et préparation des documents
    all_ids = []
    all_documents = []
    all_metadatas = []

    for filepath in md_files:
        meta, body = parse_markdown_file(filepath)
        chunks = chunk_text(body, chunk_size=800, overlap=150)
        print(f" - {meta['fichier']} ({meta['titre']}) -> {len(chunks)} chunks")

        for idx, chunk in enumerate(chunks):
            # Le modèle multilingual-e5 attend le préfixe "passage: " pour les documents indexés
            prefixed_chunk = f"passage: {meta['titre']} - {chunk}"

            chunk_id = f"{meta['fichier']}_chunk_{idx}"
            chunk_meta = {
                **meta,
                "chunk_index": idx,
                "raw_text": chunk,  # Texte propre sans préfixe pour l'affichage au LLM
            }

            all_ids.append(chunk_id)
            all_documents.append(prefixed_chunk)
            all_metadatas.append(chunk_meta)

    # 4. Insertion dans ChromaDB
    print(f"Vectorisation et indexation de {len(all_documents)} chunks dans '{DB_DIR}/'...")
    collection.add(
        ids=all_ids,
        documents=all_documents,
        metadatas=all_metadatas,
    )

    print(f"\nIngestion terminée avec succès ! Total indexé : {collection.count()} chunks.")


if __name__ == "__main__":
    main()