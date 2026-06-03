from decouple import config

OPENAI_API_KEY: str = config("OPENAI_API_KEY")
OPENAI_EMBEDDING_MODEL: str = config("OPENAI_EMBEDDING_MODEL", default="text-embedding-3-small")

QDRANT_URL: str = config("QDRANT_URL", default="")
QDRANT_KEY: str = config("QDRANT_KEY", default="")
QDRANT_COLLECTION_NAME: str = config("QDRANT_COLLECTION_NAME", default="")

CHROMA_PERSIST_DIR: str = config("CHROMA_PERSIST_DIR", default="../setup/chroma_db")
CHROMA_COLLECTION_NAME: str = config("CHROMA_COLLECTION_NAME", default="mi_coleccion")
