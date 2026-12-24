
# ResearchAI

## AI-Based Research Paper Question-Answering Assistant Using Retrieval-Augmented Generation

ResearchAI is an AI-powered research assistant designed to help
students, researchers, and academics interact with scientific
research papers using natural language.

The system combines semantic retrieval, keyword-based retrieval,
neural re-ranking, and large language model-based answer
generation to provide evidence-grounded responses.

## Project Objectives

- Simplify research paper understanding.
- Enable natural language question answering.
- Support multiple research documents.
- Generate answers with document and page citations.
- Compare different information retrieval techniques.
- Evaluate answer correctness and retrieval performance.

## Key Features

- Multiple PDF document uploads
- Automatic PDF text extraction
- Overlapping text chunking
- Semantic vector search
- BM25 keyword retrieval
- Reciprocal Rank Fusion
- Cross-Encoder re-ranking
- Gemini-powered answer generation
- Conversational question answering
- Research paper summarization
- Multi-document comparison
- Research gap identification
- Document and page citations
- Retrieved evidence inspection
- Conversation export
- Retrieval performance benchmarking
- Human answer quality evaluation
- Statistical analysis dashboard

## System Architecture

PDF Documents
    |
    v
Text Extraction using PyMuPDF
    |
    v
Overlapping Text Chunking
    |
    +----------------------+
    |                      |
    v                      v
Sentence Embeddings     BM25 Index
    |                      |
    v                      |
FAISS Vector Search        |
    |                      |
    +----------+-----------+
               |
               v
    Reciprocal Rank Fusion
               |
               v
    Cross-Encoder Re-ranking
               |
               v
       Relevant Context
               |
               v
          Gemini LLM
               |
               v
    Answer with Source Citations

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| User Interface | Streamlit |
| PDF Processing | PyMuPDF |
| Embeddings | all-MiniLM-L6-v2 |
| Vector Search | FAISS |
| Keyword Retrieval | BM25 |
| Rank Fusion | Reciprocal Rank Fusion |
| Re-ranking | Cross-Encoder |
| Generative AI | Google Gemini |
| Data Analysis | Pandas and NumPy |
| Statistical Analysis | SciPy |
| Evaluation | Scikit-learn |
| Visualization | Matplotlib |
| Development Environment | VS Code |

## Installation

Clone the repository:

    git clone YOUR_REPOSITORY_URL

Navigate to the project directory:

    cd ResearchAI

Create a virtual environment:

    python -m venv venv

Activate the environment on Windows:

    venv\Scripts\activate

Install dependencies:

    python -m pip install -r requirements.txt

Create a .env file using .env.example as a template.

Add your Gemini API key:

    GEMINI_API_KEY=your_api_key_here
    GEMINI_MODEL=gemini-3.5-flash-lite

Never commit your API key to version control.

## Running the Application

Main research assistant:

    python -m streamlit run app.py --server.port 8501

Retrieval evaluation dashboard:

    python -m streamlit run evaluation_app.py --server.port 8502

Answer quality evaluation dashboard:

    python -m streamlit run answer_evaluation_app.py --server.port 8503

Statistical analysis dashboard:

    python -m streamlit run statistics_app.py --server.port 8504

## Research Methodology

The project compares three retrieval configurations:

1. Dense retrieval using FAISS.
2. Hybrid retrieval using FAISS and BM25.
3. Hybrid retrieval with Cross-Encoder re-ranking.

The same document collection and evaluation questions are used
for controlled comparisons.

## Evaluation Metrics

### Retrieval Evaluation

- Precision@K
- Recall@K
- F1-score
- Mean Reciprocal Rank
- Hit Rate
- Retrieval Latency

### Answer Quality Evaluation

- Answer Correctness
- Faithfulness
- Completeness
- Citation Accuracy
- Answer Relevance
- End-to-End Latency

### Statistical Evaluation

- Descriptive Statistics
- Bootstrap Confidence Intervals
- Weighted Cohen's Kappa
- Wilcoxon Signed-Rank Test
- Holm Correction
- Rank-Biserial Effect Size

## Limitations

- Scanned PDFs may require OCR.
- Complex tables and mathematical equations may not be
  extracted accurately.
- Generated answers require independent verification.
- API usage is subject to provider quotas.
- Re-ranking introduces computational overhead.
- Research findings depend on dataset quality and size.

## Future Scope

- OCR integration
- Multilingual research paper support
- Mathematical equation understanding
- Advanced document layout analysis
- Local language model integration
- Larger benchmark datasets

## Project Status

Core application implemented.
Evaluation frameworks implemented.
Formal experimental validation is in progress.

## Authors

- [Student Name 1]
- [Student Name 2]

## Institution

Zeal College

Department: [Department Name]

Academic Year: 2026-2027

## Acknowledgements

This academic project uses open-source information retrieval,
machine learning, and document processing libraries, along with
Google Gemini for answer generation.
