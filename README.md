# RAG Based Document Chatbot

A simple Retrieval Augmented Generation (RAG) chatbot that answers questions from uploaded documents.

## Features

- Upload PDF, DOCX, or TXT documents
- Extract text from uploaded files
- Split text into chunks
- Create Gemini embeddings for each chunk
- Retrieve relevant chunks using cosine similarity
- Generate answers using Gemini LLM
- Works on laptop and mobile after deployment
- Ready for GitHub and Streamlit Community Cloud deployment

## Tech Stack

- Python
- Streamlit
- Google Gemini API
- Gemini Embeddings
- NumPy
- PyPDF
- python-docx

## How RAG Works in This Project

1. User uploads a document.
2. The app extracts text from the document.
3. Text is split into smaller chunks.
4. Embeddings are created for each chunk.
5. When the user asks a question, the app creates an embedding for the question.
6. The app compares the question embedding with document chunk embeddings.
7. The most relevant chunks are sent to Gemini.
8. Gemini generates an answer using only the retrieved context.

## Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-username/rag-chatbot-project.git
cd rag-chatbot-project
```

### 2. Create virtual environment

```bash
python -m venv venv
```

### 3. Activate virtual environment

Windows:

```bash
venv\Scripts\activate
```

Mac/Linux:

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Add API key

Create a file:

```bash
.streamlit/secrets.toml
```

Add this:

```toml
GEMINI_API_KEY="your_gemini_api_key_here"
```

### 6. Run the app

```bash
streamlit run app.py
```

## Deployment on Streamlit Community Cloud

1. Upload this project to GitHub.
2. Go to Streamlit Community Cloud.
3. Sign in using GitHub.
4. Click **New app**.
5. Select your GitHub repository.
6. Set main file path as:

```text
app.py
```

7. Open **Advanced settings**.
8. Add this secret:

```toml
GEMINI_API_KEY="your_gemini_api_key_here"
```

9. Click **Deploy**.
10. Copy the generated live link and submit it.

## GitHub Upload Commands

```bash
git init
git add .
git commit -m "Initial RAG chatbot project"
git branch -M main
git remote add origin https://github.com/your-username/rag-chatbot-project.git
git push -u origin main
```

## Important Note

Do not upload your real API key to GitHub. Always use Streamlit secrets or environment variables.
