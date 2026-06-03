from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from src.dto.busqueda_dto import ElementoBusqueda
from src.integrations.db_vectorial_integration import DbVectorialIntegration
from src.utils.environment import CHROMA_COLLECTION_NAME, CHROMA_PERSIST_DIR, OPENAI_API_KEY, OPENAI_EMBEDDING_MODEL


class ChromaIntegration(DbVectorialIntegration):
    def __init__(self):
        embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY, model=OPENAI_EMBEDDING_MODEL)

        self._vector_store = Chroma(
            collection_name=CHROMA_COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=CHROMA_PERSIST_DIR,
        )

    def search(self, vector: list[float], limit: int = 5) -> list[ElementoBusqueda]:
        results = self._vector_store._collection.query(
            query_embeddings=[vector],
            n_results=limit,
            include=["documents", "metadatas", "distances"],
        )
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]
        return [
            ElementoBusqueda(
                id=str(metadatas[i].get('chunk_index', '')),
                source_file=metadatas[i].get('source_file', ''),
                document_name=metadatas[i].get('document_name', ''),
                content=documents[i],
                score=float(distances[i]),
            )
            for i in range(len(documents))
        ]
