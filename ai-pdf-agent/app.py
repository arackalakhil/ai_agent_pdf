# app.py
# type: ignore

import os
import requests
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# -------------------------
# Config / env
# -------------------------
load_dotenv()
PPX_API_KEY = os.getenv("PERPLEXITY_API_KEY")
if not PPX_API_KEY:
    st.warning("Please set PERPLEXITY_API_KEY in your .env file before using the app.")

PPX_API_URL = "https://api.perplexity.ai/chat/completions"
VALID_MODELS = ["sonar", "sonar-deep-research", "pplx-70b-online"]
DEFAULT_PPX_MODEL = VALID_MODELS[0]

# -------------------------
# Utility
# -------------------------
def call_perplexity_inference(model_id: str, prompt: str, max_new_tokens: int = 512, temperature: float = 0.2) -> str:
    headers = {"Authorization": f"Bearer {PPX_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_new_tokens,
    }

    resp = requests.post(PPX_API_URL, headers=headers, json=payload, timeout=120)

    if resp.status_code != 200:
        try:
            body = resp.json()
        except Exception:
            body = resp.text

        if isinstance(body, dict) and "error" in body and "Invalid model" in body["error"].get("message", ""):
            st.warning(f"⚠️ Invalid model '{model_id}' — switching to fallback model...")
            for fb in VALID_MODELS:
                if fb != model_id:
                    return call_perplexity_inference(fb, prompt, max_new_tokens, temperature)

        raise RuntimeError(f"Perplexity API error {resp.status_code}: {body}")

    data = resp.json()
    try:
        return data["choices"][0]["message"]["content"]
    except Exception:
        return str(data)

# -------------------------
# Page setup
# -------------------------
st.set_page_config(page_title="AI PDF Agent - FUTURIX", layout="wide")
st.title("📄 AI Agent FUTURIX")
model_id = st.text_input(" model id", value=DEFAULT_PPX_MODEL)
# Sidebar = Uploads + Settings
with st.sidebar:
    st.header("📤 Upload & Settings")

    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
    # model_id = st.text_input(" model id", value=DEFAULT_PPX_MODEL)
    max_tokens = st.number_input("Max tokens", value=512, min_value=16, max_value=4096, step=16)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)

    # Ensure data folder exists
    os.makedirs("data", exist_ok=True)

    if uploaded_file:
        file_path = os.path.join("data", uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success(f"Uploaded {uploaded_file.name} ✅")

        # Process PDF
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        docs = splitter.split_documents(documents)
        st.session_state.docs = docs

        with st.spinner("🔎 Generating embeddings..."):
            embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
            vs = FAISS.from_documents(docs, embeddings)
            st.session_state.vectorstore = vs
        st.success("✅ Embeddings stored in FAISS!")

# Init session states
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "docs" not in st.session_state:
    st.session_state.docs = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -------------------------
# Futuristic Chat UI (Main area)
# -------------------------
st.subheader("🤖 AI vs 🧑 You")

# ✅ Custom CSS
st.markdown(
    """
    <style>
    .chat-container {
        max-height: 600px;
        overflow-y: auto;
        padding: 15px;
        border-radius: 16px;
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        box-shadow: 0 0 20px rgba(0,0,0,0.4);
        font-family: 'Segoe UI', sans-serif;
    }
    .chat-bubble {
        padding: 12px 16px;
        border-radius: 16px;
        margin: 10px 0;
        max-width: 75%;
        word-wrap: break-word;
        font-size: 15px;
        line-height: 1.5;
        animation: fadeIn 0.4s ease-in-out;
    }
    .user-bubble {
        background: linear-gradient(135deg, #00c6ff, #0072ff);
        margin-left: auto;
        text-align: right;
        color: white;
        box-shadow: 0px 0px 10px rgba(0, 114, 255, 0.6);
    }
    .ai-bubble {
        background: linear-gradient(135deg, #8e2de2, #4a00e0);
        margin-right: auto;
        text-align: left;
        color: white;
        box-shadow: 0px 0px 10px rgba(142, 45, 226, 0.6);
    }
    .chat-label {
        font-size: 13px;
        opacity: 0.8;
        margin-bottom: 4px;
    }
    @keyframes fadeIn {
        from {opacity: 0; transform: translateY(10px);}
        to {opacity: 1; transform: translateY(0);}
    }
    .stTextInput, .stButton {
        position: fixed;
        bottom: 20px;
    }
    .stTextInput {
        width: 80%;
        left: 10px;
    }
    .stButton {
        right: 20px;
    }
  

    </style>
    """,
    unsafe_allow_html=True,
)

# Chat input box
if st.session_state.vectorstore is None:
    st.info("Upload and process a PDF to enable Q&A in the sidebar.")
else:
    user_input = st.chat_input("Type your message...")

    if user_input:
            st.session_state.chat_history.append(("user", user_input))
            clean_input = user_input.strip().lower()
            greetings = ["hi", "hello", "hey", "good morning", "good evening"]

            if clean_input in greetings:
                # Special case: greetings
                text = "👋 Hi there! Please ask me something about the uploaded PDF."
            
            else:
                # Retrieve docs from FAISS
                retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 4})
                relevant_docs = retriever.get_relevant_documents(user_input)

                if not relevant_docs:
                    text = "⚠️ I couldn’t find anything related in the document. Please ask a document-specific question."
                else:
                    snippets = []
                    for i, d in enumerate(relevant_docs):
                        short = d.page_content.strip().replace("\n", " ")[:400]
                        snippets.append(f"[Doc {i+1}] {short}")
                    context_text = "\n\n".join(snippets)

                    prompt = (
                        "You are an AI assistant. Answer strictly based on the context below.\n\n"
                        f"{context_text}\n\n"
                        f"Question: {user_input}\n\n"
                        "If the answer is not in the context, say: '⚠️ I couldn’t find anything related in the document.'"
                    )

                    try:
                        with st.spinner("⚡ Thinking..."):
                            text = call_perplexity_inference(
                                model_id=model_id,
                                prompt=prompt,
                                max_new_tokens=int(max_tokens),
                                temperature=float(temperature),
                            )
                    except Exception as e:
                        text = f"⚠️ Error: {e}"

            # Add AI response to history
            st.session_state.chat_history.append(("ai", text))


    # ✅ Chat history display
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    for role, msg in st.session_state.chat_history:
        if role == "user":
            st.markdown(
                f'<div class="chat-bubble user-bubble"><div class="chat-label">🧑 You</div>{msg}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="chat-bubble ai-bubble"><div class="chat-label">🤖 AI</div>{msg}</div>',
                unsafe_allow_html=True,
            )
    st.markdown('</div>', unsafe_allow_html=True)
