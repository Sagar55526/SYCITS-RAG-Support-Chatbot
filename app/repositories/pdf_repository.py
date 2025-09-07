# app/repositories/pdf_repository.py

from langchain_community.document_loaders import PyPDFLoader
from utils.text_splitter import TextSplitter
from pathlib import Path
import re
import unicodedata


class PDFRepository:
    def __init__(self, data_dir: str = "../data/pdfs"):
        # Only the PDFs directory is relevant here; outputs are handled by the builder
        self.data_dir = Path(data_dir).resolve()

        # Precompile regexes once
        # Unicode ranges:
        #   Devanagari letters & signs: \u0900-\u097F
        #   Matras & diacritics (incl. halant/virama): \u093A-\u094C, \u094D, \u094E-\u094F, \u0951-\u0954, \u0962-\u0963, plus \u0900-\u0903, \u0950
        self._re_zero_width = re.compile(
            r"[\u200B\u200C\u200D\uFEFF]"
        )  # ZWSP, ZWNJ, ZWJ, BOM
        self._re_soft_nbsp = re.compile(r"[\u00AD\u00A0]")  # soft hyphen, NBSP

        # base + (spaces) + combining/diacritic → glue
        self._re_base_matras = re.compile(
            r"([\u0900-\u097F])\s+(["
            r"\u093A-\u094C\u094D\u094E-\u094F\u0951-\u0954\u0962-\u0963"  # matras/diacritics/halant
            r"\u0900-\u0903\u0950"  # chandrabindu/anusvara/visarga/om
            r"])"
        )

        # consonant + (spaces?) + halant + (spaces) + consonant → glue around halant
        self._re_halant_conjunct = re.compile(
            r"([\u0900-\u097F])\s*\u094D\s+([\u0900-\u097F])"
        )

        # overly aggressive intra-word spacing inside Devanagari words:
        # letter + space + letter (both Devanagari) → glue
        self._re_intra_word = re.compile(r"([\u0900-\u097F])\s+([\u0900-\u097F])")

        # collapse multi spaces (not specific to Devanagari)
        self._re_multi_space = re.compile(r"[ \t]{2,}")

    def _clean_devanagari_text(self, text: str) -> str:
        if not text:
            return text

        s = unicodedata.normalize("NFC", text)

        # Remove zero-width chars and normalize spaces
        s = self._re_zero_width.sub("", s)  # ZWSP, ZWNJ, ZWJ, BOM
        s = self._re_soft_nbsp.sub(" ", s)  # NBSP/soft hyphen → space

        # Iteratively fix only the *necessary* joins
        for _ in range(2):
            s_new = s
            # base + spaces + matra/diacritic → glue
            s_new = self._re_base_matras.sub(r"\1\2", s_new)
            # consonant + [spaces] + halant + spaces + consonant → glue around halant
            s_new = self._re_halant_conjunct.sub(
                lambda m: m.group(1) + "\u094d" + m.group(2), s_new
            )

            # NOTE: DO NOT collapse generic spaces between two Devanagari letters.
            # That rule was over-aggressive and removed real word boundaries.
            if s_new == s:
                break
            s = s_new

        # Collapse runs of ASCII spaces/tabs to a single space, preserve newlines
        s = self._re_multi_space.sub(" ", s)
        s = s.replace(" \n", "\n").replace("\n ", "\n")

        return s.strip()

    def load_and_chunk(self, filename: str):
        """
        Load a single PDF file and return a list of chunk dicts (without 'id').
        The builder assigns global numeric IDs and writes combined chunks.json.
        """
        file_path = self.data_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"File {file_path} not found.")

        pdf_loader = PyPDFLoader(str(file_path))
        pdf_content = pdf_loader.load()

        splitter = TextSplitter()
        chunks = []

        for page_num, page in enumerate(pdf_content, start=1):
            raw_text = page.page_content or ""
            page_text = self._clean_devanagari_text(raw_text)
            if not page_text:
                continue

            page_chunks = splitter.split_text(page_text)
            for i, chunk in enumerate(page_chunks):
                chunks.append(
                    {
                        # No numeric 'id' here; builder will assign globally
                        "text": chunk,
                        "metadata": {
                            "source": filename,
                            "page": page_num,
                            "chunk_id": f"{filename}_{page_num}_{i}",
                        },
                    }
                )

        return chunks

    def load_all_pdfs(self, glob_pattern: str = "*.pdf"):
        """
        Convenience helper: returns a dict of {filename: [chunks]} for all PDFs in folder.
        Still does NOT write to disk.
        """
        results = {}
        for pdf_path in sorted(self.data_dir.glob(glob_pattern)):
            chunks = self.load_and_chunk(pdf_path.name)
            results[pdf_path.name] = chunks
        return results
