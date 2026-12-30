from pathlib import Path
from typing import List, Any
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader


def _normalize_metadata(docs: List[Any], file_path: Path, file_type: str) -> List[Any]:
    """Ensure consistent 1-based page numbers and normalized source fields across all loaders."""
    for doc in docs:
        meta = dict(doc.metadata or {})
        meta["source"] = file_path.name
        meta["source_file"] = file_path.stem
        meta["file_type"] = file_type
        if "page" in meta and isinstance(meta["page"], int):
            meta["page"] = meta["page"] + 1
        elif file_type == "pdf":
            meta["page"] = 1
        doc.metadata = meta
    return docs


def load_all_documents(data_dir: str) -> List[Any]:
    """
    Load all supported files from the data directory and convert to LangChain document structure.
    Supported: PDF, TXT, CSV, Excel, Word, JSON (optional loaders imported lazily).
    """
    data_path = Path(data_dir).resolve()
    print(f"[DEBUG] Data path: {data_path}")
    documents = []

    # PDF files
    pdf_files = list(data_path.glob("**/*.pdf"))
    print(f"[DEBUG] Found {len(pdf_files)} PDF files")
    for pdf_file in pdf_files:
        try:
            loaded = PyPDFLoader(str(pdf_file)).load()
            documents.extend(_normalize_metadata(loaded, pdf_file, "pdf"))
        except Exception as e:
            print(f"[ERROR] Failed to load PDF {pdf_file}: {e}")

    # TXT files
    for txt_file in data_path.glob("**/*.txt"):
        try:
            loaded = TextLoader(str(txt_file), encoding="utf-8").load()
            documents.extend(_normalize_metadata(loaded, txt_file, "txt"))
        except Exception as e:
            print(f"[ERROR] Failed to load TXT {txt_file}: {e}")

    # CSV files
    for csv_file in data_path.glob("**/*.csv"):
        try:
            loaded = CSVLoader(str(csv_file)).load()
            documents.extend(_normalize_metadata(loaded, csv_file, "csv"))
        except Exception as e:
            print(f"[ERROR] Failed to load CSV {csv_file}: {e}")

    # Excel files
    xlsx_files = list(data_path.glob("**/*.xlsx"))
    if xlsx_files:
        from langchain_community.document_loaders.excel import UnstructuredExcelLoader
        for xlsx_file in xlsx_files:
            try:
                loaded = UnstructuredExcelLoader(str(xlsx_file)).load()
                documents.extend(_normalize_metadata(loaded, xlsx_file, "xlsx"))
            except Exception as e:
                print(f"[ERROR] Failed to load Excel {xlsx_file}: {e}")

    # Word files
    docx_files = list(data_path.glob("**/*.docx"))
    if docx_files:
        from langchain_community.document_loaders import Docx2txtLoader
        for docx_file in docx_files:
            try:
                loaded = Docx2txtLoader(str(docx_file)).load()
                documents.extend(_normalize_metadata(loaded, docx_file, "docx"))
            except Exception as e:
                print(f"[ERROR] Failed to load Word {docx_file}: {e}")

    # JSON files
    json_files = list(data_path.glob("**/*.json"))
    if json_files:
        from langchain_community.document_loaders import JSONLoader
        for json_file in json_files:
            try:
                loaded = JSONLoader(str(json_file), jq_schema=".", text_content=False).load()
                documents.extend(_normalize_metadata(loaded, json_file, "json"))
            except Exception as e:
                print(f"[ERROR] Failed to load JSON {json_file}: {e}")

    print(f"[DEBUG] Total loaded documents: {len(documents)}")
    return documents
