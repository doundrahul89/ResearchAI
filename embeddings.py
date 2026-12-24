
from sentence_transformers import SentenceTransformer
import streamlit as st

@st.cache_resource
def load_model():

    model = SentenceTransformer(
        "all-MiniLM-L6-v2",
        device="cpu"
    )

    return model

def generate_embeddings(chunks):

    model = load_model()

    embeddings = model.encode(
        chunks,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return embeddings