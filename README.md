# Vertex Vector Search LangChain Retriever (GCS + BigQuery)

This repository provides two custom `LangChain` retrievers that integrate with **Google Cloud Vertex AI Vector Search**, enabling you to retrieve documents based on vector similarity, whether your content is stored in **Google Cloud Storage (GCS)** or **BigQuery**.

## Use Case

LangChain does not natively support **Vertex AI Vector Search**. This repo bridges that gap by enabling semantic search over your documents stored in GCS or BigQuery using custom retrievers and Vertex AI's embedding + vector indexing infrastructure.

---

## Supported Backends

### 1. GCS-Based Retrieval
- Embedding model: Vertex AI `textembedding-gecko`
- Vector similarity via: Vertex Matching Engine
- Document store: JSONL file in GCS bucket

### 2. BigQuery-Based Retrieval
- Embedding model: Vertex AI `textembedding-gecko`
- Vector similarity via: Vertex Matching Engine
- Document store: BigQuery table with `id` and `page_content` fields

---

## Folder Structure

```
vertex-vector-langchain-retriever/
├── retriever.py          # Contains GCSCustomRetriever & BigQueryCustomRetriever
├── requirements.txt
└── README.md
```

---

## Configuration

Before using, set your GCP credentials:

```bash
gcloud auth application-default login
```

Then update the following fields in the code:

| Parameter | Description |
|----------|-------------|
| `BUCKET_NAME` | Name of your GCS bucket |
| `batch_root/content.json` | JSONL file path inside the bucket |
| `project.dataset.table` | Your BigQuery table |
| `INDEX_ID` | Vertex Matching Engine index resource ID |
| `DEPLOYED_INDEX_ID` | Deployed index endpoint ID |

---

## JSONL File Format (GCS)

Example: `content.json`

```json
{"id": "doc1", "page_content": "Introduction to LangChain and Vertex AI"}
{"id": "doc2", "page_content": "Using BigQuery as a document source"}
```

---

## Example Usage

### GCS Retriever

```python
from retriever import GCSCustomRetriever
from langchain.chains import RetrievalQA
from langchain.llms import VertexAI

retriever = GCSCustomRetriever()
llm = VertexAI(model_name="gemini-1.5-flash-002")

qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
print(qa.run("question"))
```

### BigQuery Retriever

```python
from retriever import BigQueryCustomRetriever
from langchain.chains import RetrievalQA
from langchain.llms import VertexAI

retriever = BigQueryCustomRetriever()
llm = VertexAI(model_name="gemini-1.5-flash-002")

qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
print(qa.run("question"))
```

---

## Notes

- `get_embedding()` uses Vertex AI's `textembedding-gecko` model.
- `_get_relevant_documents()` uses `endpoint.find_neighbors()` from Matching Engine to fetch top-K vectors.
- GCS-based retriever parses a JSONL file.
- BigQuery retriever dynamically queries based on returned vector IDs.

---

## Reference

- [LangChain](https://python.langchain.com/docs/how_to/custom_retriever/)