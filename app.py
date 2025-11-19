
import streamlit as st
st.set_page_config(
    page_title="AI Chatbot",
    layout="wide",
    initial_sidebar_state="expanded",  # 👈 Always open on load
)
import pandas as pd
import os
from dotenv import load_dotenv
from datetime import datetime

# --- LangChain Imports ---
from langchain.prompts import PromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_cohere import ChatCohere, CohereEmbeddings

# --- Load Environment Variables ---
load_dotenv()


# --- Caching Mechanism for Performance ---
@st.cache_resource
def get_retrieval_chain(_cohere_api_key):
    """
    Loads a cached retrieval chain from the persisted Chroma vector database.
    """
    persist_directory = 'chroma_persist'

    if not os.path.exists(persist_directory) or not os.listdir(persist_directory):
        st.warning(
            "Vector database not found. Please run 'preprocess.py' first to build the database."
        )
        return None

    embeddings = CohereEmbeddings(model="embed-v4.0", cohere_api_key=_cohere_api_key)
    vector_store = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
        collection_name="jharkhand_policies"
    )

    prompt_template = """
    You are an assistant that MUST answer using ONLY the information in the provided Context.
    Your answer should be clear, concise, and directly address the question.
    If the answer cannot be found exactly in the Context, reply with:
    "It seems that this specific information isn't covered in the provided government policies."

    Context:
    {context}

    Question:
    {input}

    Answer:
    """
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "input"])

    llm = ChatCohere(model="command-a-03-2025", api_key=_cohere_api_key, temperature=0.1)
    document_chain = create_stuff_documents_chain(llm, prompt)
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})

    retrieval_chain = create_retrieval_chain(retriever, document_chain)
    return retrieval_chain


def inject_external_style():
    """Load external CSS styling"""
    style_path = "style.txt"
    if os.path.exists(style_path):
        with open(style_path, "r", encoding="utf-8") as f:
            style_content = f.read()
        st.markdown(style_content, unsafe_allow_html=True)
    else:
        st.warning("style.txt not found. Using default style.")


def display_sample_questions():
    """Display clickable sample questions"""
    st.markdown("""
        <div class="sample-questions">
            <h3>💡 Try asking questions like:</h3>
        </div>
    """, unsafe_allow_html=True)
    
    sample_questions = [
        "What are the key provisions for protecting children's rights?",
        "How are women's rights safeguarded in the policy?",
        "What measures are in place for minority rights protection?",
        "What are the complaint mechanisms for human rights violations?",
        "How does the policy address freedom of expression?"
    ]
    
    cols = st.columns(2)
    for idx, question in enumerate(sample_questions):
        with cols[idx % 2]:
            if st.button(f"📝 {question}", key=f"sample_{idx}", use_container_width=True):
                return question
    return None


def display_sources(context_docs):
    """Display source citations from retrieved documents"""
    if context_docs and len(context_docs) > 0:
        with st.expander("📚 View Source Documents", expanded=False):
            st.markdown("""
                <div class="source-citation">
                    <div class="source-citation-title">
                        🔍 Information retrieved from the following sources:
                    </div>
                </div>
            """, unsafe_allow_html=True)
            
            for idx, doc in enumerate(context_docs[:3], 1):  # Show top 3 sources
                source = doc.metadata.get('source', 'Unknown')
                page = doc.metadata.get('page', 'N/A')
                content_preview = doc.page_content[:150] + "..." if len(doc.page_content) > 150 else doc.page_content
                
                st.markdown(f"""
                    <div class="source-item">
                        <span class="source-page">Source {idx}:</span> {source} (Page {page})
                        <br><small>{content_preview}</small>
                    </div>
                """, unsafe_allow_html=True)


def display_footer():
    """Display footer with resources and information"""
    # Using components.html as a more reliable method
    import streamlit.components.v1 as components
    
    footer_html = """
    <style>
    .footer {
        background: linear-gradient(135deg, #1e293b 0%, #334155 100%);
        color: #e2e8f0;
        padding: 2rem;
        border-radius: 12px;
        margin-top: 2rem;
        box-shadow: 0 -4px 12px rgba(0, 0, 0, 0.1);
    }
    .footer h3 {
        color: #93c5fd;
        font-size: 1.15rem;
        margin-bottom: 1rem;
        font-weight: 600;
    }
    .footer p {
        color: #e2e8f0;
        line-height: 1.7;
        margin: 0.5rem 0;
        font-size: 0.93rem;
    }
    .footer a {
        color: #93c5fd;
        text-decoration: none;
        transition: color 0.3s ease;
        font-weight: 500;
    }
    .footer a:hover {
        color: #bfdbfe;
        text-decoration: underline;
    }
    .footer-links {
        display: flex;
        gap: 1.5rem;
        margin-top: 1rem;
        flex-wrap: wrap;
    }
    .footer-link-item {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 0.93rem;
        color: #e2e8f0;
    }
    .footer-link-item strong {
        color: #f1f5f9;
    }
    </style>
    
    <div class="footer">
        <h3>📋 Important Human Rights Resources</h3>
        <p>This chatbot provides information from official government policies on human rights protection. For urgent matters or to report violations, please contact the appropriate authorities.</p>
        
        <div class="footer-links">
            <div class="footer-link-item">
                📞 <strong>National Human Rights Commission:</strong> 1800-11-4000
            </div>
            <div class="footer-link-item">
                🌐 <strong>Website:</strong> <a href="https://nhrc.nic.in" target="_blank">nhrc.nic.in</a>
            </div>
            <div class="footer-link-item">
                📧 <strong>Email:</strong> covdnhrc@nic.in
            </div>
        </div>
        
        <p style="margin-top: 1.5rem; font-size: 0.85rem; color: #cbd5e1;">
            ⚖️ <strong>Disclaimer:</strong> This chatbot is for informational purposes only and does not constitute legal advice. 
            For specific legal concerns, please consult with a qualified legal professional.
        </p>
        
        <p style="font-size: 0.85rem; color: #cbd5e1; margin-top: 0.5rem;">
            🤖 Powered by AI • Built with Streamlit & LangChain • Data from Official Government Policies
        </p>
    </div>
    """
    
    components.html(footer_html, height=350)


# --- Main Application Logic ---
def main():
    # Set up the Streamlit page configuration
    st.set_page_config(
        page_title="Protection of Human Rights Policies ChatBot",
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={
            'Get Help': None,
            'Report a bug': None,
            'About': None
        }
    )
    
    # Hide default Streamlit elements
    hide_streamlit_style = """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    # header {visibility: hidden;}
    </style>
    """
    st.markdown(hide_streamlit_style, unsafe_allow_html=True)
    
    # Apply custom styling
    inject_external_style()
    
    # Header with logo
    Jharkhand_state_logo = "logo.png"
    col1, col2 = st.columns([2, 8])  # Adjust ratio for spacing

    with col1:
        if os.path.exists(Jharkhand_state_logo):
            st.image(Jharkhand_state_logo, width=100)

    with col2:
        st.markdown(
            """
            <h1 id="human-rights-policies-chat-bot" style="color: #0f172a !important; background: none !important;">Protection of Human Rights Policies ChatBot</h1>
            <p class="subtitle">Ask questions about human rights policies and get instant, accurate answers from official government documents.</p>
            """,
            unsafe_allow_html=True
        )

    # Check for API key
    cohere_api_key = os.getenv("CO_API_KEY")
    if not cohere_api_key:
        st.error("CO_API_KEY not found. Please set up your environment variables.")
        st.stop()

    # Initialize session state
    if "history" not in st.session_state:
        st.session_state.history = []

    # --- Enhanced Sidebar ---
    with st.sidebar:
        st.title("⚙️ Menu")
        
        # Info box
        st.markdown("""
            <div class="sidebar-info">
                💬 <strong>Chat Statistics</strong><br>
                Messages: {}<br>
                Session Started: {}
            </div>
        """.format(
            len(st.session_state.history),
            datetime.now().strftime("%I:%M %p")
        ), unsafe_allow_html=True)
        
        # Reset button
        if st.button("🔄 Reset Chat", use_container_width=True):
            st.session_state.history = []
            st.rerun()

        # Download history
        if st.session_state.history:
            st.markdown("---")
            st.markdown("### 📥 Export Chat")
            df = pd.DataFrame(
                [(msg["Role"], msg["Message"], msg["Timestamp"].strftime("%Y-%m-%d %H:%M:%S")) 
                 for msg in st.session_state.history],
                columns=["Role", "Message", "Timestamp"]
            )
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📄 Download as CSV",
                data=csv,
                file_name=f"chat_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        # Additional info
        st.markdown("---")
        st.markdown("### ℹ️ About")
        st.markdown("""
            This chatbot uses **Retrieval-Augmented Generation (RAG)** 
            to provide accurate information from government policy documents.
            
            🔒 Your conversations are private  
            🎯 Answers are based on official sources  
            ⚡ Powered by Cohere AI
        """)

    # Load retrieval chain
    retrieval_chain = get_retrieval_chain(cohere_api_key)
    if retrieval_chain is None:
        st.stop()

    # Display sample questions if no chat history
    selected_question = None
    if len(st.session_state.history) == 0:
        selected_question = display_sample_questions()

    # Display chat history
    for message in st.session_state.history:
        with st.chat_message(message["Role"]):
            st.markdown(message["Message"])
            # Display sources if available
            if message["Role"] == "assistant" and "sources" in message:
                display_sources(message["sources"])

    # Handle user input (either from sample questions or chat input)
    user_question = selected_question if selected_question else st.chat_input("Ask a question about human rights policies...")
    
    if user_question:
        # Add user message
        st.session_state.history.append({
            "Role": "user",
            "Message": user_question,
            "Timestamp": datetime.now()
        })
        
        with st.chat_message("user"):
            st.markdown(user_question)
        
        # Get bot response
        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching through policy documents..."):
                response = retrieval_chain.invoke({"input": user_question})
                response_output = response["answer"]
                context_docs = response.get("context", [])
            
            # Display response
            st.markdown(response_output)
            
            # Display sources
            display_sources(context_docs)
            
            # Add to history
            st.session_state.history.append({
                "Role": "assistant",
                "Message": response_output,
                "Timestamp": datetime.now(),
                "sources": context_docs
            })
            
            st.rerun()

    # Display footer
    st.markdown("<br>", unsafe_allow_html=True)
    display_footer()


if __name__ == "__main__":
    main()