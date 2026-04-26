AgriBrain — A Domain-Specific Agricultural NLP Assistant

Course: NLP  |  Code: T2-25-26-AID 829
Team: Dayanithaa M, Abbareddy S, Vinay Reddy Y, Ravi Abhinav, Rendla Venkata Pranav


What is AgriBrain?

AgriBrain is a retrieval-augmented agricultural chatbot that answers farming questions
using a local knowledge base built from ICAR and TNAU PDF sources — not just a raw
language model. It was built as part of our NLP course project to demonstrate how a
domain-specific RAG pipeline can produce grounded, practical answers for farmers and
agricultural students.

It supports crop disease and pest identification, fertilizer and nutrient advice,
irrigation guidance, cultivation and sowing help, and multi-turn conversation with
crop memory across a session. Under the hood it uses semantic search via FAISS and
SentenceTransformers, with answer generation handled by Qwen 2.5-1.5B-Instruct.


System Requirements

  OS       : Linux, macOS, WSL, or Windows
  Python   : 3.10 or higher
  RAM      : 4 GB minimum (8 GB recommended)
  GPU      : Optional — works on CPU, but responses will be slower


Quick Start

Linux / macOS:
  bash start.sh

Windows:
  Double-click start.bat

That is all. The script will create a virtual environment, install all dependencies,
and launch the assistant. No manual configuration needed.


Manual Setup (if needed)

  1. cd final_package/run_here
  2. python -m venv venv
  3. Activate the environment:
       Linux/macOS : source venv/bin/activate
       Windows     : venv\Scripts\activate
  4. pip install -r requirements.txt
  5. python agribrain_nlp_core.py


Example Queries

  hi
  how to grow rice in kharif season
  whitefly in cotton — how to control
  banana fertilizer schedule
  tomato yellow leaves
  mango disease symptoms
  what should I spray on wheat rust
  exit


Chat Commands

  crops   — list all supported crops
  reset   — clear current crop / session memory
  help    — show what AgriBrain can do
  exit    — end the session


Project Structure

  run_here/
    agribrain_nlp_core.py   — main chatbot (run this file)
    agri_index.index        — FAISS semantic search index
    agri_docs.pkl           — chunked knowledge store
    start.sh / start.bat    — one-command launchers
    requirements.txt        — Python dependencies

  pipeline/
    extract_pdfs.py         — extracts text from source PDFs
    clean_merge_knowledge.py — cleans and merges extracted text
    build_index.py          — builds FAISS index from corpus

  sample_data/
    agri_clean_corpus.txt   — cleaned agricultural text corpus

  docs/
    AgriBrain_Report.pdf    — full project report
    AgriBrain_Report.docx   — editable version of the report


How the Pipeline Works

  1. Agricultural PDFs were collected from ICAR and TNAU
  2. Text is extracted page by page using PyMuPDF
  3. Text is cleaned — symbols, URLs, and encoding noise removed
  4. Corpus is chunked into overlapping 900-character passages
  5. Chunks are encoded using all-MiniLM-L6-v2 embeddings
  6. FAISS index is built for fast semantic retrieval
  7. At query time, the active crop is detected and the query is rewritten with context
  8. The top 4 matching chunks are retrieved from FAISS
  9. Qwen 2.5-1.5B-Instruct generates the final answer from those chunks


Rebuilding the Index (optional)

If you want to rebuild the FAISS index from the corpus:

  cd pipeline
  python build_index.py

This reads sample_data/agri_clean_corpus.txt and writes fresh agri_index.index
and agri_docs.pkl into run_here/.


Troubleshooting

  Missing torch               :  pip install torch
  Missing transformers        :  pip install transformers
  Missing faiss               :  pip install faiss-cpu
  Missing sentence-transformers: pip install sentence-transformers
  Slow responses              :  normal on CPU — use a GPU machine for demos
  Model download slow         :  Qwen downloads around 3 GB on first run, be patient


Dependencies (requirements.txt)

  torch
  transformers
  sentence-transformers
  faiss-cpu
  numpy
  accelerate
  safetensors
  scipy


Note: Use the same test queries during demo for consistent results.
Run on GPU if available for faster responses.
