import json
from typing import List
from langchain.schema import Document
from langchain.schema.retriever import BaseRetriever
from langchain.schema.callbacks import CallbackManagerForRetrieverRun
from langchain.embeddings.vertexai import TextEmbeddingInput
from google.cloud import storage, bigquery
from vertexai.language_models import TextEmbeddingModel
from google.cloud import aiplatform
from pydantic import Field

# Load Vertex embedding model
model = TextEmbeddingModel.from_pretrained("textembedding-gecko")

# Replace with actual Vertex AI Index and Endpoint
index = aiplatform.MatchingEngineIndex("INDEX_ID")
endpoint = aiplatform.MatchingEngineIndexEndpoint("ENDPOINT_ID")

# GCS-Based Retriever
class GCSCustomRetriever(BaseRetriever):
    documents: List[Document] = Field(default_factory=list)

    def __init__(self, documents: List[Document] = None):
        super().__init__()
        self.documents = []

    def get_embedding(self, text: str) -> list:
        inputs = [TextEmbeddingInput(text, task_type="RETRIEVAL_DOCUMENT")]
        result = model.get_embeddings(inputs)
        embedding = result[0].values
        return embedding

    def fetch_documents_by_ids(self, response_ids: List[str]) -> List[Document]:
        documents = []
        client = storage.Client()
        bucket = client.bucket("BUCKET_NAME")
        blob = bucket.blob("batch_root/content.json")

        jsonl_content = blob.download_as_text(encoding="utf-8")

        for line in jsonl_content.splitlines():
            record = json.loads(line)

            if record.get("id") in response_ids:
                page_content = record.get("page_content", "")

                if not isinstance(page_content, str):
                    page_content = str(page_content)

                metadata = {"id": record.get("id")}
                doc = Document(page_content=page_content, metadata=metadata)
                documents.append(doc)

        return documents

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        query_embedding = self.get_embedding(query)
        response = endpoint.find_neighbors(
            deployed_index_id='DEPLOYED_INDEX_ID',
            queries=[query_embedding],
            num_neighbors=100,
        )

        response_ids = [i.id for i in response[0]]
        return self.fetch_documents_by_ids(response_ids)


# BigQuery-Based Retriever
class BigQueryCustomRetriever(BaseRetriever):
    documents: List[Document] = Field(default_factory=list)

    def __init__(self, documents: List[Document] = None):
        super().__init__()
        self.documents = []
        self.client = bigquery.Client()

    def get_embedding(self, text: str) -> list:
        inputs = [TextEmbeddingInput(text, task_type="RETRIEVAL_QUERY")]
        result = model.get_embeddings(inputs)
        embedding = result[0].values
        return embedding

    def fetch_documents_by_ids(self, response_ids: List[str]) -> List[Document]:
        id_string = ', '.join(f"'{id}'" for id in response_ids)

        query = f"""
        SELECT id, page_content
        FROM `project.dataset.table`  
        WHERE id IN ({id_string})
        """

        query_job = self.client.query(query)
        results = query_job.result()

        content_mapping = {row.id: row.page_content for row in results}
        documents = []

        for pubmed_id in response_ids:
            page_content = content_mapping.get(pubmed_id, None)

            if page_content is not None:
                if isinstance(page_content, dict):
                    page_content = str(page_content)
                elif not isinstance(page_content, str):
                    page_content = str(page_content)

                metadata = {"id": pubmed_id}
                doc = Document(page_content=page_content, metadata=metadata)
                documents.append(doc)

        return documents

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        query_embedding = self.get_embedding(query)
        response = endpoint.find_neighbors(
            deployed_index_id='DEPLOYED_INDEX_ID',
            queries=[query_embedding],
            num_neighbors=150,
        )

        response_ids = [i.id for i in response[0]]
        return self.fetch_documents_by_ids(response_ids)
