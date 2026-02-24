from enum import StrEnum
from pathlib import Path

import psycopg2
from psycopg2.extras import RealDictCursor

from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.utils.text import chunk_text


class SearchMode(StrEnum):
    EUCLIDIAN_DISTANCE = "euclidean"  # Euclidean distance (<->)
    COSINE_DISTANCE = "cosine"  # Cosine distance (<=>)


class TextProcessor:
    """Processor for text documents that handles chunking, embedding, storing, and retrieval"""

    def __init__(self, embeddings_client: DialEmbeddingsClient, db_config: dict):
        self.embeddings_client = embeddings_client
        self.db_config = db_config

    def _get_connection(self):
        """Get database connection"""
        return psycopg2.connect(
            host=self.db_config['host'],
            port=self.db_config['port'],
            database=self.db_config['database'],
            user=self.db_config['user'],
            password=self.db_config['password']
        )

    def _truncate_table(self) -> None:
        """Clear all rows from the vectors table."""
        conn = self._get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE vectors")
            conn.commit()
        finally:
            conn.close()

    def _save_chunk(
        self, conn, document_name: str, text: str, embedding_list: list[float]
    ) -> None:
        """Insert a single chunk with its embedding into the vectors table."""
        embedding_str = "[" + ",".join(str(x) for x in embedding_list) + "]"
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO vectors (document_name, text, embedding) VALUES (%s, %s, %s::vector)",
                (document_name, text, embedding_str),
            )

    def process_text_file(
        self,
        file_path: str,
        document_name: str,
        chunk_size: int,
        overlap: int,
        dimensions: int,
        truncate_table: bool,
    ) -> None:
        """Load file, chunk, embed, and store chunks in the vectors table."""
        if truncate_table:
            self._truncate_table()
        content = Path(file_path).read_text()
        chunks = chunk_text(content, chunk_size, overlap)
        if not chunks:
            return
        embeddings_by_index = self.embeddings_client.get_embeddings(chunks, dimensions)
        conn = self._get_connection()
        try:
            for i, chunk in enumerate(chunks):
                embedding = embeddings_by_index.get(i)
                if embedding is not None:
                    self._save_chunk(conn, document_name, chunk, embedding)
            conn.commit()
        finally:
            conn.close()


    def search(
        self,
        mode: SearchMode,
        user_request: str,
        top_k: int,
        min_score: float,
        dimensions: int,
    ) -> list[str]:
        """Return top_k text chunks most similar to the user request."""
        query_embeddings = self.embeddings_client.get_embeddings(
            [user_request], dimensions
        )
        query_embedding = query_embeddings.get(0)
        if query_embedding is None:
            return []
        embedding_str = "[" + ",".join(str(x) for x in query_embedding) + "]"
        if mode == SearchMode.EUCLIDIAN_DISTANCE:
            order_op = "<->"
        else:
            order_op = "<=>"
        conn = self._get_connection()
        try:
            with conn.cursor() as cur:
                if mode == SearchMode.COSINE_DISTANCE:
                    max_distance = 1.0 - min_score
                    cur.execute(
                        f"""
                        SELECT text FROM vectors
                        WHERE (embedding {order_op} %s::vector) <= %s
                        ORDER BY embedding {order_op} %s::vector
                        LIMIT %s
                        """,
                        (embedding_str, max_distance, embedding_str, top_k),
                    )
                else:
                    cur.execute(
                        f"""
                        SELECT text FROM vectors
                        ORDER BY embedding {order_op} %s::vector
                        LIMIT %s
                        """,
                        (embedding_str, top_k),
                    )
                rows = cur.fetchall()
            return [row[0] for row in rows]
        finally:
            conn.close()

