# Human Rights Policy Chatbot 🤖⚖️

A powerful and user-friendly chatbot built to help citizens understand human rights policies through an interactive Q&A interface. The chatbot leverages advanced AI technology to provide accurate information directly from official government policy documents.

## 🌟 Key Features

- **Intelligent Policy Understanding**: Uses Retrieval-Augmented Generation (RAG) to provide accurate answers from official documents
- **Interactive Q&A Interface**: Clean, modern UI with sample questions for easy starting points
- **Source Citations**: Transparent referencing of source documents for all answers
- **Chat History**: Maintains conversation history with download capability
- **Responsive Design**: Professional styling with dark mode sidebar and gradient backgrounds
- **Real-time Processing**: Efficient document chunking and embedding for fast responses

## 🛠️ Technology Stack

- **Frontend**: Streamlit - for the interactive web interface
- **AI/ML**: 
  - LangChain - for document processing and chain creation
  - Cohere - for embeddings and chat completion
  - ChromaDB - for vector storage and retrieval
- **Document Processing**: PyPDF for PDF handling
- **Additional Tools**: python-dotenv for environment management

## 📋 Project Structure

```
├── app.py                 # Main application file
├── preprocess_pdfs.py     # PDF processing and vector store creation
├── requirements.txt       # Project dependencies
├── style.txt             # Custom CSS styling
├── Documents/            # Directory for policy PDFs
└── chroma_persist/       # Vector store persistence directory
```

## 🚀 Getting Started

1. **Clone the Repository**
   ```bash
   git clone <repository-url>
   cd Chatbot-main
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Environment Setup**
   - Create a `.env` file in the root directory
   - Add your Cohere API key:
     ```
     CO_API_KEY=your_api_key_here
     ```

4. **Prepare Documents**
   - Place your PDF documents in the `Documents` directory
   - Run the preprocessing script:
     ```bash
     python preprocess_pdfs.py
     ```

5. **Run the Application**
   ```bash
   streamlit run app.py
   ```

## 💡 Key Implementation Details

### Document Processing Pipeline
1. PDF documents are loaded from the Documents directory
2. Documents are split into chunks with overlap for context preservation
3. Chunks are embedded using Cohere's embedding model
4. Embeddings are stored in ChromaDB for efficient retrieval

### Query Processing
1. User questions are processed through a retrieval chain
2. Relevant document chunks are retrieved based on semantic similarity
3. Context is provided to the LLM for generating accurate answers
4. Sources are cited for transparency

### Performance Optimizations
- Batch processing for document embedding
- Caching mechanism for retrieval chain
- Controlled chunk size and overlap for optimal context

## 🎯 Use Cases

- **Citizens**: Quick access to human rights policy information
- **Government Officials**: Efficient policy reference tool
- **Legal Professionals**: Rapid policy information retrieval
- **Researchers**: Easy navigation of policy documents

## 🔒 Security & Privacy

- User conversations remain private
- All information sourced from official documents
- No personal data storage
- Transparent source citations

## 📊 Presentation Points

1. **Problem Statement**
   - Challenge of accessing and understanding complex policy documents
   - Need for quick, accurate policy information

2. **Solution**
   - AI-powered chatbot for policy Q&A
   - User-friendly interface with professional design
   - Accurate information with source tracking

3. **Technical Innovation**
   - RAG implementation for accurate responses
   - Vector database for efficient retrieval
   - Modern web interface with Streamlit

4. **Impact**
   - Improved accessibility to policy information
   - Reduced time in policy research
   - Enhanced public understanding of human rights

## 📫 Support

For urgent matters or to report human rights violations:
- National Human Rights Commission: 1800-11-4000
- Website: [nhrc.nic.in](https://nhrc.nic.in)
- Email: covdnhrc@nic.in