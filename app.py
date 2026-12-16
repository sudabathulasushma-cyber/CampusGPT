
import streamlit as st
import tempfile
import os

from rag_backend import process_documents, ask

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="CampusGPT",
    page_icon="🎓",
    layout="wide"
)

# --------------------------------
# CUSTOM CSS
# --------------------------------

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #F5F8FC;
}

/* Main content text colours */
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3 {
    color: #176B87 !important;
}

[data-testid="stMain"] p,
[data-testid="stMain"] li,
[data-testid="stMain"] label,
[data-testid="stMain"] .stMarkdown {
    color: #334155 !important;
}

/* Main title */
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #176B87 !important;
}

/* Subtitle */
.subtitle {
    color: #64748B !important;
    font-size: 16px;
}

/* Welcome heading */
.welcome-title {
    color: #176B87 !important;
    font-size: 28px;
    font-weight: 700;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    border-radius: 14px;
}

[data-testid="stChatMessage"] p {
    color: #243447 !important;
}

/* Buttons */
.stButton button {
    border-radius: 10px;
    background-color: #176B87;
    color: white !important;
    border: none;
}

.stButton button:hover {
    background-color: #12566D;
    color: white !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #1F1F1F;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #FFFFFF !important;
}

/* Sidebar captions */
[data-testid="stSidebar"] .stCaption {
    color: #BDBDBD !important;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# SESSION STATE
# --------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "index" not in st.session_state:
    st.session_state.index = None

if "chunks" not in st.session_state:
    st.session_state.chunks = None

if "documents_ready" not in st.session_state:
    st.session_state.documents_ready = False


# --------------------------------
# SIDEBAR
# --------------------------------

with st.sidebar:

    st.title("🎓 CampusGPT")

    st.caption("Your AI-powered learning assistant")

    st.divider()

    st.subheader("📚 Upload Study Materials")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    process_button = st.button(
        "Process Documents",
        use_container_width=True
    )

    # PROCESS DOCUMENTS
    if process_button:

        if not uploaded_files:
            st.warning("Please upload at least one PDF.")

        else:

            temp_paths = []

            try:

                with st.spinner("Reading and processing PDFs..."):

                    for file in uploaded_files:

                        with tempfile.NamedTemporaryFile(
                            delete=False,
                            suffix=".pdf"
                        ) as temp_file:

                            temp_file.write(file.getvalue())
                            temp_paths.append(temp_file.name)

                    index, chunks = process_documents(temp_paths)

                    st.session_state.index = index
                    st.session_state.chunks = chunks
                    st.session_state.documents_ready = True
                    st.session_state.messages = []

                st.success("Documents processed successfully!")

            except Exception as e:

                st.error(f"Processing failed: {e}")

                st.session_state.documents_ready = False
                st.session_state.index = None
                st.session_state.chunks = None

            finally:

                for path in temp_paths:

                    if os.path.exists(path):
                        os.remove(path)

    st.divider()

    if st.session_state.documents_ready:

        st.success("Documents ready")

        st.caption(
            f"Total chunks: {len(st.session_state.chunks)}"
        )

    # CLEAR CHAT
    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()


# --------------------------------
# MAIN PAGE
# --------------------------------

st.markdown(
    '<div class="main-title">CampusGPT 🎓</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Upload your study materials and ask questions intelligently.</div>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------
# WELCOME MESSAGE
# --------------------------------

if not st.session_state.messages:

    st.markdown(
        '<div class="welcome-title">👋 Welcome to CampusGPT!</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Your personal AI study assistant. "
        "Ask questions from your uploaded documents."
    )

    st.info(
        "First upload your PDF documents from the sidebar "
        "and click Process Documents."
    )


# --------------------------------
# DISPLAY CHAT HISTORY
# --------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("📖 View Sources"):

                for source in message["sources"]:

                    st.write(
                        f"**{source['source']}** – "
                        f"Page {source['page']}"
                    )


# --------------------------------
# CHAT INPUT
# --------------------------------

question = st.chat_input(
    "Ask anything from your documents..."
)


if question:

    if not st.session_state.documents_ready:

        st.warning(
            "Please upload and process your PDFs first."
        )

    else:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("CampusGPT is thinking..."):

                try:

                    answer, sources = ask(
                        question,
                        st.session_state.index,
                        st.session_state.chunks,
                        st.session_state.messages[:-1]
                    )

                    st.markdown(answer)

                    if sources:

                        with st.expander("📖 View Sources"):

                            for source in sources:

                                st.write(
                                    f"**{source['source']}** – "
                                    f"Page {source['page']} "
                                    f"(Score: {source['score']:.3f})"
                                )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as e:

                    st.error(f"Error: {e}")
