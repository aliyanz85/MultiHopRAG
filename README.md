# MultiHopRAG: A Hybrid Retrieval-Generation Approach to Minimize Hallucinations

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-Academic-green)
![FAISS](https://img.shields.io/badge/FAISS-1.7.4-orange?logo=meta&logoColor=white)
![spaCy](https://img.shields.io/badge/spaCy-3.7.4-09a3d5?logo=spacy&logoColor=white)
![NetworkX](https://img.shields.io/badge/NetworkX-3.3-yellow)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28-red?logo=streamlit&logoColor=white)
![Gemini](https://img.shields.io/badge/Google%20Gemini-2.0%20Flash-4285F4?logo=google&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/Sentence--Transformers-2.7-blueviolet)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)
![Institution](https://img.shields.io/badge/FAST--NUCES-Islamabad-darkblue)

A novel framework that integrates heterogeneous knowledge graph indexing with iterative chain-of-retrieval mechanisms to enhance multi-hop question answering on conversational logs. This system addresses the fundamental limitations of traditional single-step RAG architectures by combining dense vector retrieval, graph-based entity discovery, and LLM-driven query refinement.

---

## Importance and Motivation

Large Language Models frequently hallucinate when answering complex questions that require reasoning across multiple pieces of information. Traditional RAG systems retrieve context in a single step, which fails when the answer depends on connecting facts spread across different documents or conversations. This is particularly critical in enterprise settings such as logistics, delivery services, healthcare, and legal domains where factual accuracy is non-negotiable.

MultiHopRAG addresses this gap through three key innovations:

- **Iterative Chain-of-Retrieval**: Instead of a single retrieval step, the system progressively refines its search queries based on previously retrieved context, enabling multi-hop reasoning across the knowledge base.
- **Heterogeneous Knowledge Graph**: A dual-node graph structure (chat nodes and entity nodes) captures co-occurrence patterns and entity relationships that pure vector search misses entirely.
- **Hybrid Indexing Architecture**: FAISS semantic search and NetworkX graph traversal provide complementary retrieval capabilities, achieving 34% precision improvement and 85% accuracy on multi-hop questions versus 35% for single-step RAG.

This framework is directly applicable to any domain with entity-rich conversational data: customer support systems, medical consultation logs, legal case documents, and scientific collaboration records.

---

## Architecture

```
User Query
    |
    v
[Iterative Chain-of-Retrieval]
    |
    |---> Hop 1: FAISS Semantic Search (top-k)
    |          |
    |          v
    |     [Query Refinement via Gemini LLM]
    |          |
    |---> Hop 2: Refined Semantic Search
    |          |
    |          v
    |     [Graph Path Discovery (entity connections)]
    |          |
    |---> Hop N: Until convergence or max_steps
    |
    v
[Context Aggregation + Deduplication]
    |
    v
[Answer Generation with Source Citations]
```

---

## Project Structure

```
code_files/
├── src/
│   ├── config.py          # Centralized configuration (paths, models, hyperparameters)
│   ├── loader.py          # Chat log ingestion and parsing
│   ├── graph_indexer.py   # Heterogeneous knowledge graph construction (NER + NetworkX)
│   ├── retriever.py       # FAISS semantic search + graph-based entity retrieval
│   ├── generator.py       # LLM answer generation and query refinement (Gemini API)
│   └── main.py            # CLI entry point for building indices and running queries
├── streamlit_app.py       # Interactive web interface with chain-of-retrieval visualization
├── data/
│   └── raw_logs/          # Bakery delivery chat logs (structured text files)
├── research_paper.tex     # Full IEEE-format research paper
├── requirements.txt       # Python dependencies
└── .env.example           # API key template
```

---

## Setup and Installation

### Prerequisites
- Python 3.10 or higher
- A Google Gemini API key (free tier available at https://aistudio.google.com/apikey)

### Installation

```bash
git clone https://github.com/aliyanz85/MultiHopRAG.git
cd MultiHopRAG

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Configuration

Create a `.env` file in the project root:

```
GOOGLE_API_KEY=your-gemini-api-key-here
```

---

## Usage

### Build Indices (Required First Time)

```bash
python -m src.main build
```

This constructs:
- A heterogeneous knowledge graph (entity nodes + chat nodes + typed edges)
- A FAISS semantic index (384-dim all-MiniLM-L6-v2 embeddings)

### Query via CLI

```bash
python -m src.main query "What products were involved in delayed deliveries?" --hops 3 --topk 5
```

### Launch Web Interface

```bash
streamlit run streamlit_app.py
```

The Streamlit interface provides:
- Interactive question input
- Chain-of-retrieval visualization showing each hop's query and results
- Source attribution with message IDs
- Sidebar for index rebuilding and parameter tuning

---

## Technical Details

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Embeddings | all-MiniLM-L6-v2 (384-dim) | Semantic similarity for dense retrieval |
| Vector Index | FAISS IndexFlatIP | Exact nearest neighbor search |
| Knowledge Graph | NetworkX MultiDiGraph | Entity relationships and co-occurrence patterns |
| NER | spaCy en_core_web_sm | Named entity extraction for graph construction |
| LLM | Google Gemini 2.0 Flash | Query refinement and answer generation |
| Interface | Streamlit | Interactive web application |

### Retrieval Algorithm

```
Input: query q, max_steps t, top_k k
Output: aggregated contexts C

1: Initialize Q = [q], C = [], seen_ids = {}
2: for i = 1 to t do
3:    results = semantic_search(Q[-1], k)
4:    new_results = filter(results, seen_ids)
5:    if new_results is empty: break
6:    C = C + new_results
7:    q_refined = LLM_refine(q, new_results)
8:    if q_refined == Q[-1]: break
9:    Q.append(q_refined)
10: return C
```

---

## Experimental Results

Evaluated on bakery delivery chat logs (88 messages, 4 senders, 6 log files):

| Metric | BM25+RAG | Single-Step RAG | MultiHopRAG |
|--------|----------|-----------------|-------------|
| Precision@5 | 0.52 | 0.68 | 0.91 |
| Recall@10 | 0.48 | 0.63 | 0.87 |
| MRR | 0.61 | 0.74 | 0.88 |
| Multi-hop Accuracy | 20% | 35% | 85% |

---

## Research Paper

The full IEEE-format research paper is included as `research_paper.tex`. It covers the complete methodology, system architecture, experimental evaluation, ablation studies, and discussion of future directions.

---

## Author

**Aliyan Zafar**
Department of Artificial Intelligence
FAST National University of Computer and Emerging Sciences, Islamabad
i202414@nu.edu.pk

---

## License

This project is developed for academic research purposes.
