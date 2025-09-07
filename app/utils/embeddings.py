# app/utils/embeddings.py

from sentence_transformers import SentenceTransformer
from pathlib import Path
import numpy as np
import json
from dotenv import load_dotenv

load_dotenv()


class EmbeddingGenerator:
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        output_dir: str = "../data/faiss_index",
    ):
        self.model = SentenceTransformer(model_name)
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _normalize(self, vectors: np.ndarray) -> np.ndarray:
        """
        L2 normalize vectors for cosine similarity.
        """
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

    def generate_embeddings(
        self,
        chunks_file: str = "chunks.json",
        embeddings_file: str = "embeddings.json",
        metadata_file: str = "metadata.json",
    ):
        """
        Load chunks from JSON, generate embeddings, and save:
        - embeddings.json (id, text, metadata, embedding)
        - metadata.json   (id, text, metadata)  [no vectors]
        """
        chunks_path = self.output_dir / chunks_file
        if not chunks_path.exists():
            raise FileNotFoundError(f"Chunk file {chunks_path} does not exist.")

        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)

        texts = [c["text"] for c in chunks]
        embeddings = self.model.encode(
            texts, convert_to_numpy=True, show_progress_bar=True
        )
        embeddings = self._normalize(embeddings).astype("float32")

        # Write embeddings.json
        emb_output = []
        for chunk, vector in zip(chunks, embeddings):
            emb_output.append(
                {
                    "id": chunk["id"],
                    "text": chunk["text"],
                    "metadata": chunk["metadata"],
                    "embedding": vector.tolist(),
                }
            )

        with open(self.output_dir / embeddings_file, "w", encoding="utf-8") as f:
            json.dump(emb_output, f, ensure_ascii=False, indent=2)

        # Write metadata.json (no vector payload)
        meta_output = [
            {"id": c["id"], "text": c["text"], "metadata": c["metadata"]}
            for c in chunks
        ]
        with open(self.output_dir / metadata_file, "w", encoding="utf-8") as f:
            json.dump(meta_output, f, ensure_ascii=False, indent=2)

        return emb_output
