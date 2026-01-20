from enum import StrEnum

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

    def _truncate_table(self):
        """Truncate the vectors table to remove all existing data"""
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE vectors")
                conn.commit()

    def _save_chunk(self, document_name: str, text: str, embedding: list[float]):
        """
        Save a single chunk with its embedding to the database.
        
        Args:
            document_name: Name of the source document
            text: The text chunk
            embedding: The embedding vector as a list of floats
        """
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                # Convert embedding list to string format for PostgreSQL
                embedding_str = '[' + ','.join(map(str, embedding)) + ']'
                
                # Insert with vector casting
                cur.execute(
                    "INSERT INTO vectors (document_name, text, embedding) VALUES (%s, %s, %s::vector)",
                    (document_name, text, embedding_str)
                )
                conn.commit()

    def process_text_file(
        self,
        file_name: str,
        chunk_size: int,
        overlap: int,
        dimensions: int,
        truncate_table: bool = False
    ):
        """
        Process a text file: load, chunk, generate embeddings, and store in database.
        
        Args:
            file_name: Path to the text file to process
            chunk_size: Size of each text chunk
            overlap: Character overlap between chunks
            dimensions: Number of dimensions for embeddings
            truncate_table: If True, truncate the vectors table before processing
        """
        # Truncate table if requested
        if truncate_table:
            self._truncate_table()

        # Load file content
        with open(file_name, 'r', encoding='utf-8') as f:
            text_content = f.read()

        # Generate chunks
        chunks = chunk_text(text_content, chunk_size, overlap)
        
        if not chunks:
            print(f"No chunks generated from {file_name}")
            return

        print(f"Generated {len(chunks)} chunks from {file_name}")

        # Generate embeddings for all chunks at once
        embeddings_dict = self.embeddings_client.get_embeddings(chunks, dimensions=dimensions)

        # Save each chunk with its embedding
        document_name = file_name.split('/')[-1]  # Get just the filename
        saved_count = 0
        
        for index, chunk in enumerate(chunks):
            if index in embeddings_dict:
                embedding = embeddings_dict[index]
                self._save_chunk(document_name, chunk, embedding)
                saved_count += 1

        print(f"Saved {saved_count} chunks with embeddings to database")

    def search(
        self,
        search_mode: SearchMode,
        user_request: str,
        top_k: int,
        min_score: float,
        dimensions: int
    ) -> list[str]:
        """
        Search for relevant text chunks using semantic similarity.
        
        Args:
            search_mode: Search mode (EUCLIDIAN_DISTANCE or COSINE_DISTANCE)
            user_request: The user's query text
            top_k: Number of top results to return
            min_score: Minimum similarity score threshold
            dimensions: Number of dimensions for embeddings
        
        Returns:
            List of relevant text chunks
        """
        # Generate embedding for user request
        embeddings_dict = self.embeddings_client.get_embeddings([user_request], dimensions=dimensions)
        
        if 0 not in embeddings_dict:
            raise ValueError("Failed to generate embedding for user request")
        
        query_embedding = embeddings_dict[0]
        embedding_str = '[' + ','.join(map(str, query_embedding)) + ']'

        # Determine distance operator based on search mode
        if search_mode == SearchMode.EUCLIDIAN_DISTANCE:
            distance_operator = '<->'
            # For Euclidean distance, lower is better (closer)
            order_by = 'ASC'
        elif search_mode == SearchMode.COSINE_DISTANCE:
            distance_operator = '<=>'
            # For Cosine distance, lower is better (closer)
            order_by = 'ASC'
        else:
            raise ValueError(f"Unknown search mode: {search_mode}")

        # Build and execute search query
        with self._get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                # Get top_k results ordered by distance
                # Filter by min_score threshold to ensure quality
                query = f"""
                    SELECT text, embedding {distance_operator} %s::vector AS distance
                    FROM vectors
                    WHERE embedding {distance_operator} %s::vector <= %s
                    ORDER BY embedding {distance_operator} %s::vector {order_by}
                    LIMIT %s
                """
                
                cur.execute(query, (embedding_str, embedding_str, min_score, embedding_str, top_k))
                results = cur.fetchall()
                
                # Extract text from results
                return [row['text'] for row in results]

