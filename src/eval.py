import os
import time
from src.rag import EduGuideRAG

QUESTIONS_FILE = "data/questions_test.txt"
OUTPUT_FILE = "data/eval_results.md"


def main():
    if not os.path.exists(QUESTIONS_FILE):
        print(f"Fichier '{QUESTIONS_FILE}' introuvable.")
        return

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        questions = [line.strip() for line in f if line.strip()]

    print(f"Chargement du moteur RAG pour évaluer {len(questions)} questions...")
    rag = EduGuideRAG()

    report_lines = [
        "# Rapport d'évaluation — EduGuide France",
        f"**Modèle LLM :** `{rag.model_name}`  ",
        f"**Nombre de questions testées :** {len(questions)}\n",
        "---\n",
    ]

    for idx, q in enumerate(questions, start=1):
        print(f"[{idx}/{len(questions)}] Question : {q}")
        start = time.time()
        res = rag.ask(q)
        elapsed = round(time.time() - start, 2)

        report_lines.append(f"## {idx}. {q}")
        report_lines.append(f"*Chunks retenus : {res['chunks_count']} | Temps : {elapsed}s*\n")
        report_lines.append(res["answer"])
        report_lines.append("\n---\n")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"\nÉvaluation terminée ! Rapport généré dans '{OUTPUT_FILE}'.")


if __name__ == "__main__":
    main()