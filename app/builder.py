# app/builder.py

from pathlib import Path
import json
import sys

from repositories.pdf_repository import PDFRepository
from utils.embeddings import EmbeddingGenerator
from repositories.vector_repository import VectorRepository


def build_pipeline(
    pdfs_dir: Path | str = None,
    faiss_dir: Path | str = None,
    glob_pattern: str = "*.pdf",
):
    # === Resolve project root (parent of ./app) ===
    project_root = Path(__file__).resolve().parent.parent
    pdfs_path = Path(pdfs_dir) if pdfs_dir else (project_root / "data" / "pdfs")
    out_path = Path(faiss_dir) if faiss_dir else (project_root / "data" / "faiss_index")
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"Project root: {project_root}")
    print(f"PDFs dir   : {pdfs_path}")
    print(f"Output dir : {out_path}")

    if not pdfs_path.exists():
        raise FileNotFoundError(f"PDFs directory not found: {pdfs_path}")

    # === Step 1: chunk all PDFs and merge ===
    pdf_repo = PDFRepository(data_dir=str(pdfs_path))
    all_chunks = []

    # Gather PDFs (case-insensitive)
    pdf_files = sorted(
        [p for p in pdfs_path.glob(glob_pattern)]
        + [p for p in pdfs_path.glob(glob_pattern.upper())]
    )
    if not pdf_files:
        raise FileNotFoundError(
            f"No PDFs found in {pdfs_path}. Put your files in {pdfs_path} or pass pdfs_dir."
        )

    for pdf_file in pdf_files:
        print(f"📄 Processing: {pdf_file.name}")
        chunks = pdf_repo.load_and_chunk(pdf_file.name)
        print(f"   → {len(chunks)} chunks")
        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError(
            "No text chunks were produced from the PDFs. "
            "Check that your PDFs contain extractable text (not only images), "
            "and that PyPDFLoader is working."
        )

    # === Step 2: assign global numeric ids ===
    for idx, chunk in enumerate(all_chunks):
        chunk["id"] = idx

    # === Step 3: write combined chunks.json ===
    chunks_file = out_path / "chunks.json"
    with open(chunks_file, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
    print(f"✅ chunks.json written: {chunks_file} (total chunks: {len(all_chunks)})")

    # === Step 4: embeddings + metadata ===
    embedder = EmbeddingGenerator(output_dir=str(out_path))
    embedder.generate_embeddings(
        chunks_file="chunks.json",
        embeddings_file="embeddings.json",
        metadata_file="metadata.json",
    )
    print(f"✅ embeddings.json and metadata.json written in {out_path}")

    # === Step 5: FAISS index ===
    # VectorRepository expects a path relative to project_root when passing index_dir
    vr = VectorRepository(index_dir=str(Path("data") / "faiss_index"))
    vr.build_index(embeddings_file="embeddings.json")
    print(f"🎉 index.faiss written in {out_path}")


if __name__ == "__main__":
    # Optional CLI overrides:
    # python app/builder.py [pdfs_dir] [faiss_dir]
    argv = sys.argv[1:]
    build_pipeline(
        pdfs_dir=argv[0] if len(argv) >= 1 else None,
        faiss_dir=argv[1] if len(argv) >= 2 else None,
    )
