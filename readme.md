# Universal Finance RAG Engine 📊✈️🚗

A high-precision Retrieval-Augmented Generation (RAG) system engineered to analyze complex financial filings (10-K, 10-Q) across diverse industries, including Automotive (Tesla, GM), Aerospace (Boeing), and beyond.

## 🌟 Core Capability: Beyond Simple Text
Standard RAG systems often fail on financial PDFs because they treat tables as plain text. This engine implements **Vision-Augmented Ingestion** to solve three major pain points:
1. **Structural Integrity**: Preserves multi-column table layouts using OCR (Tesseract/Poppler).
2. **Contextual Awareness**: Distinguishes between "Consolidated Main Tables" and "Supplementary Footnotes" through optimized chunking.
3. **Cross-Industry Flexibility**: Successfully tested on various corporate filing styles (e.g., Tesla's tech-focused reporting vs. Boeing's asset-heavy disclosures).

## 🚀 Key Technical Breakthroughs

- **Multi-Query Semantic Search**: Generates multiple variations of user prompts to ensure high recall across different accounting terminologies.
- **Hierarchical Chunking (4000 tokens)**: Captures entire financial statements in single vector embeddings to prevent data fragmentation.
- **Metadata-Driven Auditing**: Every answer includes a [Source | Page Number] tag, ensuring 100% traceability for financial compliance.

## 🔍 Performance Case Study: The "Footnote Challenge"
In testing with 140+ page documents, the system faced "Semantic Drift" where AI would confuse consolidated assets with subsidiary data found in footnotes.
- **Solution**: Developed a metadata tracking framework to monitor retrieval distribution. By tuning the **Top-K (50)** and **Chunk Overlap (800)**, the engine achieved a 95%+ accuracy rate in identifying primary balance sheet figures.

## 🛠️ Tech Stack
- **LLM**: Qwen-2.5-7B
- **Orchestration**: LangChain
- **Vector DB**: ChromaDB
- **Vision Engine**: Tesseract OCR & Poppler (hi_res mode)

## 📦 Installation & Setup
1. **External Dependencies**: Requires [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) and [Poppler](https://github.com/oschwartz10612/poppler-windows).
2. **Environment**:
   ```bash
   pip install -r requirements.txt

Usage: Place any financial PDF in the data folder and run:

Bash

finance_assistant_Qwen.py