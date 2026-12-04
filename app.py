import os

import streamlit as st
from dotenv import load_dotenv
from src.config import(
    BM25_INDEX_PATH,
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    LLM_MODEL_NAME,
)
from src.generation.answer_generator import AnswerGenerationError, AnswerGenerator
from src.ingestion.embedder import Encoder
from src.ingestion.indexer import VectorAndKeywordIndexer
from src.retrieval.hybrid_retriever import HybridRetriever
load_dotenv()
st.set_page_config(
    layout="wide",
)

#  load HybridRetriever in ram first time in the session
@st.cache_resource
def load_retriever()->HybridRetriever:
    encoder = Encoder(model_name=EMBEDDING_MODEL_NAME)
    indexer = VectorAndKeywordIndexer(
        chroma_path=CHROMA_PATH,
        collection_name=COLLECTION_NAME,
        bm25_path=BM25_INDEX_PATH
    )
    indexer.load_bm25()
    return HybridRetriever(encoder=encoder,indexer=indexer)

retriever=load_retriever()
answer_generator = AnswerGenerator(model_name=LLM_MODEL_NAME)

st.title("Generative Question Answering from Documents")
st.caption("Ask questions grounded in your indexed research papers with verifiable citations.")

# sidebar
with st.sidebar:
    st.header("Knowledge base")
    total_chunks = retriever.indexer.collection.count()
    st.metric(label="chunks",value=total_chunks)
    if not os.getenv("GEMINI_API_KEY"):
        st.warning("Set GEMINI_API_KEY in your .env file to enable answer generation.")
    st.divider()

    if st.button("New Chat",use_container_width=True):
        st.session_state.messages=[]
        st.rerun()
    st.divider()

    with st.expander("Retrieval Settings",expanded=False):
        top_k = st.slider(
            "Top-K Passages",
            min_value=1,
            max_value=10,
            value=3,
            help="Number of Top-K Passages"
        )


# render_sources and chat

def render_sources(sources):
    if not sources:
        return
    with st.expander("Sources and Citations",expanded=False):
        for i , chunk in enumerate(sources,start=1):
            meta = chunk.get("metadata")or {}
            source_file = meta.get("source_file","Unknown File")
            page_num = meta.get("page_number", "?")
            rrf_score = chunk.get("rrf_score", 0.0)
            st.markdown(
                f"**[{i}] {source_file}** — Page `{page_num}` | "
                f"RRF Score: `{rrf_score:.4f}`"
            )
            st.caption(chunk.get("text",""))
            if i < len(sources):
                st.divider()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            render_sources(msg["sources"])

# welcome page
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

welcome_box = st.empty()

if not st.session_state.messages and not st.session_state.pending_prompt:
    with welcome_box.container():
        st.markdown(
            """
            <style>
            [data-testid="stMain"] .stButton button p,
            section.main .stButton button p {
                font-size: 16px !important;
                font-weight: 500 !important;
            }
            [data-testid="stMain"] .stButton button,
            section.main .stButton button {
                padding: 0.55rem 1.2rem !important;
                border-radius: 10px !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        st.info("Welcome! Pick a sample question below or type your own question at bottom")
        sample_questions = [
            "How does Retrieval-Augmented Generation (RAG) reduce hallucinations?",
            "What is LoRA and how does it reduce trainable parameters?",
            "How does Chain-of-Thought prompting improve reasoning in LLMs?",
            "How does REALM train its knowledge retriever during pre-training?",
            "What is the 'Lost in the Middle' effect in long-context LLMs?",
            "What is the difference between RAG-Sequence and RAG-Token?",
            "Why does LoRA add zero inference latency compared to adapter layers?",
            "How does RAG's indexing strategy differ from REALM?",
        ]
        for i, question in enumerate(sample_questions):
            if st.button(question, key=f"sample_{i}"):
                st.session_state.pending_prompt = question
                st.rerun()


# run search and generate answer
def generate_answer(query,retrieved_chunks):
    return answer_generator.generate(query, retrieved_chunks)

user_input = st.chat_input("Ask a question about the research papers...")
prompt = user_input or st.session_state.pending_prompt
st.session_state.pending_prompt = None

if prompt:
    welcome_box.empty()
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching papers......"):
            retrieved_chunks = retriever.retrieve(query=prompt,top_k=top_k)
            try:
                answer = generate_answer(query=prompt,retrieved_chunks=retrieved_chunks)
            except AnswerGenerationError as exc:
                answer = str(exc)
                st.error(answer)
            else:
                st.markdown(answer)
        render_sources(retrieved_chunks)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": retrieved_chunks,
    })
