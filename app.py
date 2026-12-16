import os
import streamlit as st
import streamlit.components.v1 as components
from src.rag import EduGuideRAG
from src.ingest import main as ingest_data

if not os.path.exists("chroma_db"):
    ingest_data()
# Configuration de la page
st.set_page_config(
    page_title="EduGuide France — Assistant Administratif Étudiant",
    page_icon="🎓",
    layout="centered",
)

# En-tête
st.title("🎓 EduGuide France")
st.caption(
    "Assistant administratif IA basé uniquement sur les fiches officielles "
    "(APL, ALS, CVEC, Garantie Visale, Logement CROUS)."
)

# Chargement unique du moteur RAG (mis en cache pour éviter de recharger le modèle à chaque clic)
@st.cache_resource
def load_rag():
    return EduGuideRAG()

try:
    rag = load_rag()
except Exception as e:
    st.error(f"Erreur d'initialisation du moteur RAG : {e}")
    st.stop()

# Barre latérale (informations utiles + bouton reset)
with st.sidebar:
    st.header("À propos")
    st.markdown(
        f"**Modèle LLM :** `{rag.model_name}`\n\n"
        "**Base vectorielle :** ChromaDB (`multilingual-e5-small`)\n\n"
        "**Thématiques couvertes :**\n"
        "- APL & ALS (CAF)\n"
        "- CVEC (Inscription)\n"
        "- Garantie Visale (Action Logement)\n"
        "- Logement CROUS"
    )
    st.divider()
    if st.button("Effacer la conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Initialisation de l'historique de chat
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Bonjour ! Pose-moi une question sur l'**APL**, l'**ALS**, la **CVEC**, "
                "la **garantie Visale** ou les **logements CROUS**. Je te répondrai "
                "uniquement à partir des sources officielles."
            ),
        }
    ]

# Affichage de l'historique
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Zone de saisie utilisateur
if prompt := st.chat_input("Ex : Quel est le montant de la CVEC pour 2026-2027 ?"):
    # Affichage de la question utilisateur
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Génération de la réponse RAG
    with st.chat_message("assistant"):
        with st.spinner("Recherche dans les fiches officielles..."):
            result = rag.ask(prompt)
            response_text = result["answer"]

        st.markdown(response_text)

        # Petit bandeau discret pour inspecter le nombre de passages retenus
        with st.expander(f"Détails de recherche ({result['chunks_count']} extraits utilisés)"):
            if result["sources"]:
                for src in result["sources"]:
                    st.write(f"- {src}")
            else:
                st.write("Aucun extrait officiel assez proche n'a été trouvé.")

    st.session_state.messages.append({"role": "assistant", "content": response_text})
    # Scroll automatique vers le bas après chaque nouvelle réponse
    components.html(
        """
        <script>
            const main = window.parent.document.querySelector('section.main');
            if (main) {
                main.scrollTo({ top: main.scrollHeight, behavior: 'smooth' });
            }
        </script>
        """,
        height=0,
    )