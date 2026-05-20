# my_agent/rag.py
"""
RAG pipeline:
- Load files from FILES_DIR
- Extract text from PDF/DOCX/CSV/TXT/MD/JSON
- Split into chunks
- Embed chunks locally with Ollama nomic-embed-text
- Store vectors in local Qdrant
- Retrieve relevant chunks for RAG Agent

This file does NOT generate final answers.
nodes.py handles answer generation using OpenRouter LLMs.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import fitz
import pandas as pd
from docx import Document as DocxDocument
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

load_dotenv()


# ============================================================
# CONFIG
# ============================================================

FILES_DIR = os.getenv("FILES_DIR", os.getenv("RAW_PDFS_DIR", "data/raw_pdfs"))
QDRANT_PATH = os.getenv("QDRANT_PATH", "data/vectorstore/qdrant")
META_FILE = os.getenv("RAG_META_FILE", "data/vectorstore/rag_meta.json")

COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "cybersecurity_docs")

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBEDDING_MODEL_NAME", "nomic-embed-text:latest")
EMBED_DIM = int(os.getenv("EMBEDDING_DIM", "768"))

CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "120"))

DEFAULT_K = int(os.getenv("RAG_RETRIEVAL_K", "4"))
DEFAULT_FETCH_K = int(os.getenv("RAG_FETCH_K", "10"))

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".csv", ".txt", ".md", ".json"}


# ============================================================
# BASIC HELPERS
# ============================================================

def ensure_dirs() -> None:
    Path(QDRANT_PATH).mkdir(parents=True, exist_ok=True)
    Path(META_FILE).parent.mkdir(parents=True, exist_ok=True)
    Path(FILES_DIR).mkdir(parents=True, exist_ok=True)


def normalize_text(text: str) -> str:
    return "\n".join(line.strip() for line in text.splitlines() if line.strip()).strip()


def file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save_meta(meta: Dict[str, Any]) -> None:
    ensure_dirs()
    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def load_meta() -> Dict[str, Any]:
    if not os.path.exists(META_FILE):
        return {}

    try:
        with open(META_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def get_all_files_from_folder(folder_path: str = FILES_DIR) -> List[Path]:
    folder = Path(folder_path)

    if not folder.exists():
        return []

    return [
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]


# ============================================================
# OLLAMA EMBEDDINGS + QDRANT
# ============================================================

def get_qdrant_client() -> QdrantClient:
    ensure_dirs()
    return QdrantClient(path=QDRANT_PATH)


@lru_cache(maxsize=1)
def get_embeddings() -> OllamaEmbeddings:
    """
    Local embeddings through Ollama.

    Make sure:
        ollama serve
        ollama list
    includes:
        nomic-embed-text:latest
    """
    return OllamaEmbeddings(
        model=EMBED_MODEL,
        base_url=OLLAMA_URL,
    )


def collection_exists(client: QdrantClient, collection_name: str) -> bool:
    try:
        response = client.get_collections()

        if hasattr(response, "collections"):
            collections = response.collections
        elif hasattr(response, "result") and hasattr(response.result, "collections"):
            collections = response.result.collections
        elif isinstance(response, dict):
            if "collections" in response:
                collections = response["collections"]
            elif "result" in response and "collections" in response["result"]:
                collections = response["result"]["collections"]
            else:
                collections = []
        else:
            collections = []

        names = []

        for item in collections:
            if hasattr(item, "name"):
                names.append(item.name)
            elif isinstance(item, dict) and "name" in item:
                names.append(item["name"])

        return collection_name in names

    except Exception:
        return False


def is_index_valid() -> bool:
    meta = load_meta()

    if not meta.get("index_signature"):
        return False

    if meta.get("files_count", 0) <= 0:
        return False

    if meta.get("chunks_count", 0) <= 0:
        return False

    try:
        client = get_qdrant_client()
        return collection_exists(client, COLLECTION_NAME)
    except Exception:
        return False


# ============================================================
# DOCUMENT EXTRACTION
# ============================================================

def extract_pdf(file_path: Path) -> List[Document]:
    docs: List[Document] = []

    pdf = fitz.open(file_path)

    try:
        for page_num, page in enumerate(pdf, start=1):
            text = normalize_text(page.get_text("text"))

            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": file_path.name,
                            "source_name": file_path.name,
                            "source_path": str(file_path),
                            "page": page_num,
                            "file_type": "pdf",
                        },
                    )
                )
    finally:
        pdf.close()

    return docs


def extract_docx(file_path: Path) -> List[Document]:
    doc = DocxDocument(str(file_path))

    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

    table_rows = []
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(
                cell.text.strip()
                for cell in row.cells
                if cell.text.strip()
            )
            if row_text:
                table_rows.append(row_text)

    text = "\n".join(paragraphs + table_rows).strip()

    return [
        Document(
            page_content=text if text else "[Empty DOCX]",
            metadata={
                "source": file_path.name,
                "source_name": file_path.name,
                "source_path": str(file_path),
                "page": None,
                "file_type": "docx",
            },
        )
    ]


def extract_csv(file_path: Path) -> List[Document]:
    try:
        df = pd.read_csv(file_path)
        text = df.astype(str).to_csv(index=False)
    except Exception:
        text = file_path.read_text(encoding="utf-8", errors="ignore")

    return [
        Document(
            page_content=text if text.strip() else "[Empty CSV]",
            metadata={
                "source": file_path.name,
                "source_name": file_path.name,
                "source_path": str(file_path),
                "page": None,
                "file_type": "csv",
            },
        )
    ]


def extract_text_file(file_path: Path) -> List[Document]:
    text = file_path.read_text(encoding="utf-8", errors="ignore")

    return [
        Document(
            page_content=text if text.strip() else "[Empty Text File]",
            metadata={
                "source": file_path.name,
                "source_name": file_path.name,
                "source_path": str(file_path),
                "page": None,
                "file_type": file_path.suffix.lower().replace(".", ""),
            },
        )
    ]


def extract_documents(file_path: Path) -> List[Document]:
    ext = file_path.suffix.lower()

    if ext == ".pdf":
        return extract_pdf(file_path)

    if ext == ".docx":
        return extract_docx(file_path)

    if ext == ".csv":
        return extract_csv(file_path)

    if ext in {".txt", ".md", ".json"}:
        return extract_text_file(file_path)

    return []


# ============================================================
# SPLITTING + BUILDING INDEX
# ============================================================

def split_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    return splitter.split_documents(documents)


def build_vectorstore(chunks: List[Document]) -> None:
    """
    Create/rebuild Qdrant collection and add chunks.
    """
    client = get_qdrant_client()

    if collection_exists(client, COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
    )

    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=get_embeddings(),
    )

    batch_size = 100

    for i in range(0, len(chunks), batch_size):
        vectorstore.add_documents(chunks[i:i + batch_size])


def build_index_from_folder(folder_path: str = FILES_DIR) -> Dict[str, Any]:
    """
    Full indexing pipeline.

    Files
    -> extract text
    -> split chunks
    -> embed chunks with Ollama
    -> store vectors in Qdrant
    -> save meta
    """
    ensure_dirs()

    files = get_all_files_from_folder(folder_path)

    if not files:
        raise ValueError(f"No supported files found in: {folder_path}")

    all_docs: List[Document] = []
    file_info = []

    for file_path in files:
        file_bytes = file_path.read_bytes()
        docs = extract_documents(file_path)

        all_docs.extend(docs)

        file_info.append(
            {
                "name": file_path.name,
                "path": str(file_path),
                "size_bytes": len(file_bytes),
                "sha256": file_sha256(file_bytes),
            }
        )

    if not all_docs:
        raise ValueError("Files found but no readable text could be extracted.")

    chunks = split_documents(all_docs)

    if not chunks:
        raise ValueError("Documents extracted but no chunks were created.")

    build_vectorstore(chunks)
    get_cached_vectorstore.cache_clear()

    index_signature = hashlib.sha256(
        json.dumps(file_info, sort_keys=True).encode("utf-8")
    ).hexdigest()

    meta = {
        "folder": folder_path,
        "files_count": len(files),
        "pages_or_docs_count": len(all_docs),
        "chunks_count": len(chunks),
        "embedding_model": EMBED_MODEL,
        "embedding_dim": EMBED_DIM,
        "ollama_base_url": OLLAMA_URL,
        "collection_name": COLLECTION_NAME,
        "qdrant_path": QDRANT_PATH,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "index_signature": index_signature,
        "files": file_info,
    }

    save_meta(meta)
    return meta


# Alias عشان لو عايز تستخدم نفس الاسم اللي اتكلمنا عنه قبل كده.
ingest_pdfs_to_vectorstore = build_index_from_folder


# ============================================================
# LOADING + RETRIEVAL
# ============================================================

def load_vectorstore() -> QdrantVectorStore:
    client = get_qdrant_client()

    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=get_embeddings(),
    )


@lru_cache(maxsize=1)
def get_cached_vectorstore() -> QdrantVectorStore:
    return load_vectorstore()


def get_active_vectorstore() -> Optional[QdrantVectorStore]:
    if not is_index_valid():
        return None

    try:
        return get_cached_vectorstore()
    except Exception:
        get_cached_vectorstore.cache_clear()
        return None


def retrieve_documents(
    query: str,
    *,
    k: int = DEFAULT_K,
    fetch_k: int = DEFAULT_FETCH_K,
) -> List[Document]:
    vectorstore = get_active_vectorstore()

    if vectorstore is None:
        return []

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": fetch_k,
        },
    )

    return retriever.invoke(query)


_RAG_QUERY_STOPWORDS = {
    "what", "are", "is", "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "within",
    "from", "my", "file", "files", "document", "documents", "docs", "knowledge", "base", "knowledgebase",
    "tell", "me", "explain", "describe", "show", "give", "please", "about", "difference", "between",
    "ما", "هو", "هي", "من", "في", "على", "عن", "اشرح", "وضح", "هات", "الملفات", "الملف", "المستندات",
}


def _normalize_rag_query(query: str) -> str:
    text = (query or "").strip()
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"(?i)\b(?:knowledge\s*base|knowledgebase|knowldgebase|knowlegebase|knowledgbase|kb|rag|qdrant|vector\s*(?:db|database))\b", " ", text)
    text = re.sub(r"(?i)\b(?:from|using|use|according\s+to|based\s+on|inside|in)\s+(?:the\s+|my\s+|local\s+|indexed\s+|uploaded\s+)?(?:files?|documents?|docs?|pdfs?)\b", " ", text)
    text = re.sub(r"(?i)^\s*(?:tell\s+me|explain|describe|show\s+me|give\s+me|summari[sz]e)\s+", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" .,:;؟?،-")
    return text or (query or "").strip()


def _rag_terms(query: str) -> list[str]:
    terms: list[str] = []
    for token in re.findall(r"\b[A-Z][A-Z0-9]{2,}\b", query or ""):
        terms.append(token.lower())
    for token in re.findall(r"[A-Za-z0-9_\-]{3,}|[\u0600-\u06FF]{3,}", (query or "").lower()):
        token = token.strip("_-.:")
        if token and token not in _RAG_QUERY_STOPWORDS:
            terms.append(token)
    seen = set()
    unique: list[str] = []
    for term in terms:
        if term not in seen:
            seen.add(term)
            unique.append(term)
    return unique[:16]


def build_rag_query_variants(query: str) -> List[str]:
    """Build retrieval-friendly query variants before embedding search."""
    original = (query or "").strip()
    cleaned = _normalize_rag_query(original)
    lowered = cleaned.lower()
    terms = _rag_terms(cleaned)

    variants: List[str] = []
    for item in [original, cleaned, " ".join(terms)]:
        item = re.sub(r"\s+", " ", item or "").strip(" .,:;؟?،-")
        if item and item.lower() not in [v.lower() for v in variants]:
            variants.append(item)

    auth_terms = any(term in lowered for term in [
        "authentication", "authorization", "auth", "login", "session", "password", "token", "credential",
        "biometric", "face authentication", "authentication keys", "keys",
    ])
    mobile_terms = any(term in lowered for term in ["mobile", "android", "application", "apps", "app", "emm", "mdm"])

    if auth_terms:
        variants.extend([
            "Authentication Authorization Session Management Authentication Factors Trust Boundaries mobile applications",
            "Authentication verifying user identity Authorization determining access rights Session Management mobile application security",
            "client authentication authentication keys unauthorized use Android applications",
        ])

    if mobile_terms and auth_terms:
        variants.extend([
            "mobile application authentication authorization session management security requirements",
            "mobile app login session tokens authentication factors authorization risks",
        ])

    if "masvs" in lowered or "owasp" in lowered:
        variants.extend([
            "Mobile Application Security Verification Standard authentication authorization MASVS",
            "OWASP MASVS authentication authorization session management mobile application",
            "MASVS AUTH authentication authorization mobile app security",
        ])

    if "emm" in lowered or "enterprise mobility" in lowered or "mobility management" in lowered:
        variants.extend([
            "Enterprise Mobility Management EMM vulnerabilities exploitation underlying platform mobile device management",
            "underlying EMM platform vulnerabilities exploitation enterprise mobility management security",
            "MDM EMM platform mobile device management vulnerability exploitation security controls",
        ])

    if "exploitation" in lowered or "vulnerabilities" in lowered or "vulnerability" in lowered:
        variants.extend([
            "exploitation vulnerabilities underlying platform mobile security attack surface",
            "vulnerability exploitation mobile platform risks enterprise mobile management",
        ])

    unique: List[str] = []
    seen = set()
    for item in variants:
        item = re.sub(r"\s+", " ", item or "").strip(" .,:;؟?،-")
        key = item.lower()
        if item and key not in seen:
            seen.add(key)
            unique.append(item)
    return unique[:10]


def _doc_to_source_item(doc: Document, query: str, variant: str, *, lexical: bool = False) -> Dict[str, Any]:
    metadata = doc.metadata or {}
    source_name = metadata.get("source_name") or metadata.get("source") or "unknown"
    source_path = metadata.get("source_path") or metadata.get("source") or ""
    page = metadata.get("page")
    file_type = metadata.get("file_type", "document")
    title = source_name
    if page:
        title = f"{source_name} - page {page}"
    source_hash = hashlib.sha1((source_name + str(page) + doc.page_content[:120]).encode("utf-8", errors="ignore")).hexdigest()[:10]
    return {
        "source_id": f"rag_{'lex_' if lexical else ''}{source_hash}",
        "type": file_type,
        "title": title,
        "url": None,
        "path": source_path,
        "content": doc.page_content,
        "snippet": doc.page_content[:700],
        "score": None,
        "metadata": {
            **metadata,
            "query": query,
            "query_variant": variant,
            "retrieval": "lexical_fallback" if lexical else "vector",
            "embedding_model": EMBED_MODEL,
        },
    }


def _lexical_score(text: str, terms: list[str]) -> int:
    lowered = (text or "").lower()
    score = 0
    for term in terms:
        if not term:
            continue
        count = lowered.count(term.lower())
        if count:
            score += min(count, 5) * (5 if term.isupper() else 3)
    # Boost exact phrase fragments for long headings.
    return score


def lexical_fallback_documents(query: str, k: int = DEFAULT_K) -> List[Document]:
    """Search extracted local files directly when vector retrieval returns nothing.

    This keeps answers grounded in local files while avoiding false "not found"
    messages caused by an embedding/vectorstore issue or a weak natural-language query.
    """
    ensure_dirs()
    terms = _rag_terms(_normalize_rag_query(query))
    if not terms:
        return []

    scored: list[tuple[int, Document]] = []
    for file_path in get_all_files_from_folder(FILES_DIR):
        try:
            docs = extract_documents(file_path)
            chunks = split_documents(docs)
        except Exception:
            continue
        for doc in chunks:
            score = _lexical_score(doc.page_content, terms)
            if score > 0:
                scored.append((score, doc))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in scored[:k]]


def retrieve_from_documents(query: str, k: int = DEFAULT_K) -> List[Dict[str, Any]]:
    """
    Function used by nodes.py/workflow_engine.py RAG agents.

    It tries multiple vector-search query variants, then falls back to a local
    lexical scan of the same files if the vectorstore returns no useful chunks.
    """
    if not query or not query.strip():
        return []

    try:
        variants = build_rag_query_variants(query)
        results: List[Dict[str, Any]] = []
        seen_ids = set()

        for variant in variants:
            docs = retrieve_documents(
                variant,
                k=max(k, DEFAULT_K),
                fetch_k=max(DEFAULT_FETCH_K, 20),
            )
            for doc in docs:
                item = _doc_to_source_item(doc, query, variant)
                source_id = item["source_id"]
                if source_id in seen_ids:
                    continue
                seen_ids.add(source_id)
                results.append(item)
            if len(results) >= k:
                break

        if not results:
            for doc in lexical_fallback_documents(query, k=max(k, DEFAULT_K)):
                item = _doc_to_source_item(doc, query, "lexical_fallback", lexical=True)
                source_id = item["source_id"]
                if source_id not in seen_ids:
                    seen_ids.add(source_id)
                    results.append(item)

        return results[:max(k, DEFAULT_K)]

    except Exception as exc:
        return [
            {
                "source_id": "rag_error",
                "type": "tool",
                "title": "RAG retrieval error",
                "url": None,
                "path": "",
                "content": str(exc),
                "snippet": str(exc),
                "score": 0.0,
                "metadata": {"error": True, "query": query, "embedding_model": EMBED_MODEL},
            }
        ]


# ============================================================
# STATUS + CLEAR
# ============================================================

def rag_status() -> Dict[str, Any]:
    meta = load_meta()
    ready = is_index_valid()

    return {
        "index_ready": ready,
        "meta": meta,
        "files_dir": FILES_DIR,
        "qdrant_path": QDRANT_PATH,
        "collection_name": COLLECTION_NAME,
        "embedding_model": EMBED_MODEL,
        "ollama_base_url": OLLAMA_URL,
    }


def clear_vectorstore() -> Dict[str, Any]:
    try:
        client = get_qdrant_client()

        if collection_exists(client, COLLECTION_NAME):
            client.delete_collection(COLLECTION_NAME)

        if os.path.exists(META_FILE):
            os.remove(META_FILE)

        get_cached_vectorstore.cache_clear()

        return {
            "success": True,
            "message": "RAG vectorstore and metadata cleared.",
            "collection_name": COLLECTION_NAME,
        }

    except Exception as exc:
        return {
            "success": False,
            "message": str(exc),
        }