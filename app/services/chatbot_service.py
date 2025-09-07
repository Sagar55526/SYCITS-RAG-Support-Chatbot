# app/services/chatbot_service.py

import os
from typing import List, Dict

import faiss
import numpy as np
import google.generativeai as genai


class ChatbotService:
    def __init__(self, app, top_k: int = 5, min_score: float = 0.20):
        self.app = app
        self.top_k = top_k
        self.min_score = min_score

        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        self.llm = genai.GenerativeModel("gemini-1.5-flash")

    def _normalize(self, vector: np.ndarray) -> np.ndarray:
        """L2-normalize vectors; guards against zero division."""
        denom = np.linalg.norm(vector, axis=-1, keepdims=True) + 1e-12
        return vector / denom

    def retrieve_context(self, question: str) -> List[Dict]:
        """
        Embed user question, search FAISS, return top contexts (deduped + thresholded).
        Assumes the FAISS index was built with L2-normalized vectors and IndexFlatIP.
        """
        model = self.app.state.embedding_model
        index: faiss.Index = self.app.state.faiss_index
        metadata: List[Dict] = self.app.state.metadata  # 1:1 with index vectors

        ntotal = index.ntotal
        if ntotal == 0:
            return []

        # Encode & normalize query
        q = model.encode([question], convert_to_numpy=True).astype("float32")
        q = self._normalize(q)

        # Clamp k to avoid FAISS returning duplicates when k > ntotal
        safe_k = max(1, min(self.top_k, ntotal))
        D, I = index.search(q, safe_k)

        # Dedupe + score floor
        seen = set()
        retrieved: List[Dict] = []
        for idx, score in zip(I[0].tolist(), D[0].tolist()):
            if idx < 0 or idx in seen:
                continue
            seen.add(idx)
            if score < self.min_score:
                continue
            chunk = metadata[idx]
            retrieved.append(
                {
                    "score": float(score),
                    "metadata": chunk["metadata"],
                    "text": chunk["text"],
                }
            )

        # Lightweight keyword fallback if vector search yields nothing
        if not retrieved:
            q_lower = question.lower()
            candidates: List[Dict] = []
            for c in metadata:
                txt = (c.get("text") or "").lower()
                if not txt:
                    continue
                if any(tok for tok in q_lower.split() if tok and tok in txt):
                    candidates.append(
                        {"score": 0.0, "metadata": c["metadata"], "text": c["text"]}
                    )
                if len(candidates) >= safe_k:
                    break
            retrieved = candidates

        return retrieved

    def build_prompt(self, question: str, retrieved: List[Dict]) -> str:
        """Construct a Marathi RAG prompt from retrieved contexts."""
        if retrieved:
            context_texts = "\n\n".join(
                [f"(पृष्ठ {c['metadata']['page']}) {c['text']}" for c in retrieved]
            )
        else:
            context_texts = "—"

        prompt = f"""तुम्ही एक बुद्धिमान, सहाय्यक चॅटबॉट आहात जो खालील संदर्भांचा वापर करून मराठीमध्ये उत्तर देतो.
संदर्भ:
{context_texts}

प्रश्न: {question}

सूचना:
- फक्त संदर्भातील माहितीवर आधारित, स्पष्ट आणि संक्षिप्त उत्तर लिहा.
- जर आवश्यक माहिती संदर्भात नसेल तर "माहिती उपलब्ध नाही" असे सांगा.
"""
        return prompt.strip()

    def answer(self, question: str) -> Dict:
        """End-to-end RAG flow: retrieve → prompt → generate → return with sources."""
        retrieved = self.retrieve_context(question)
        prompt = self.build_prompt(question, retrieved)

        resp = self.llm.generate_content(prompt)
        answer_text = (resp.text or "").strip() if hasattr(resp, "text") else ""

        # Build sources list (unique source+page pairs)
        seen = set()
        sources = []
        for c in retrieved:
            sp = (c["metadata"]["source"], c["metadata"]["page"])
            if sp in seen:
                continue
            seen.add(sp)
            sources.append({"source": sp[0], "page": sp[1]})

        return {
            "answer": answer_text if answer_text else "माहिती उपलब्ध नाही",
            "sources": sources,
            "retrieved_chunks": retrieved,
        }
