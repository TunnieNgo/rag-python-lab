"""Đọc tài liệu, Recursive/Semantic Chunking và lưu ChromaDB."""
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import chromadb
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from .config import (SKIP_FIRST_PDF_PAGES, SECTION_PATTERN, CHUNK_SIZE, CHUNK_OVERLAP,
                     SEMANTIC_PERCENTILE, SEMANTIC_BUFFER, EMBEDDING_MODEL, INDEX_BATCH_SIZE)

def load_documents(data_path, skip=SKIP_FIRST_PDF_PAGES):
    data_path = Path(data_path)
    supported = {".pdf", ".txt", ".md"}
    paths = ([data_path] if data_path.is_file() else sorted(
        p for p in data_path.rglob("*") if p.is_file() and p.suffix.lower() in supported))
    if not paths or any(p.suffix.lower() not in supported for p in paths):
        raise FileNotFoundError(f"Không tìm thấy PDF/TXT/MD hợp lệ tại {data_path}")
    documents = []
    for path in paths:
        is_pdf = path.suffix.lower() == ".pdf"
        loaded = (PyPDFLoader(str(path), mode="page").load() if is_pdf else
                  TextLoader(str(path), encoding="utf-8").load())
        source = path.relative_to(data_path).as_posix() if data_path.is_dir() else path.name
        for doc in loaded:
            page = int(doc.metadata["page"]) + 1 if is_pdf else 0
            if (is_pdf and page <= skip) or not doc.page_content.strip():
                continue
            match = re.search(SECTION_PATTERN, doc.page_content) if SECTION_PATTERN else None
            doc.metadata = {"source": source, "page_number": page,
                            "section_id": match.group(1) if match else ""}
            documents.append(doc)
    if not documents:
        raise ValueError("Không có văn bản để lập chỉ mục. PDF scan cần OCR trước.")
    return documents



def attach_chunk_ids(docs, page_texts):
    for doc in docs:
        m = doc.metadata
        start = m["start_index"]
        end = start + len(doc.page_content)
        if start < 0 or page_texts[(m["source"], m["page_number"])][start:end] != doc.page_content:
            raise ValueError("Không xác định được offset chunk trong văn bản nguồn.")
        m["end_index"] = end
        raw = json.dumps([m, doc.page_content], ensure_ascii=False, sort_keys=True)
        m["chunk_id"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]
    if not docs or len({d.metadata["chunk_id"] for d in docs}) != len(docs):
        raise ValueError("Chunk rỗng hoặc ID trùng.")
    return docs



def recursive_split(documents, page_texts, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, add_start_index=True)
    return attach_chunk_ids(splitter.split_documents(documents), page_texts)



def semantic_split(documents, embeddings, page_texts, percentile=SEMANTIC_PERCENTILE, buffer=SEMANTIC_BUFFER):
    result = []
    for doc in documents:
        text = doc.page_content
        # Xác định vị trí bắt đầu của câu/đoạn, giữ nguyên văn bản gốc.
        starts = [0] + [m.end() for m in re.finditer(r"(?<=[.!?。！？])\s+|\n\s*\n", text)
                        if m.end() < len(text)]
        ends = starts[1:] + [len(text)]
        sentences = [text[a:b] for a, b in zip(starts, ends)]

        cuts = [0]
        if len(sentences) > 1:
            # Embedding từng câu kèm ngữ cảnh lân cận.
            windows = ["".join(sentences[max(0, i-buffer):i+buffer+1])
                       for i in range(len(sentences))]
            vectors = np.asarray(embeddings.embed_documents(windows), dtype=float)
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
            distances = 1 - np.clip(np.sum(vectors[:-1]*vectors[1:], axis=1), -1, 1)
            threshold = np.percentile(distances, percentile)
            cuts += [starts[i+1] for i, d in enumerate(distances) if d > threshold]
        cuts.append(len(text))

        for a, b in zip(cuts, cuts[1:]):
            content = text[a:b].strip()
            if content:
                start = a + len(text[a:b]) - len(text[a:b].lstrip())
                result.append(Document(page_content=content,
                                       metadata={**doc.metadata, "start_index": start}))
    return attach_chunk_ids(result, page_texts)



def build_store(docs, config, embeddings, db_path):
    ids = [d.metadata["chunk_id"] for d in docs]
    index_config = {"schema": "notebook-v1", "model": EMBEDDING_MODEL,
                    "metric": "cosine", "ids": ids, **config}
    fingerprint = hashlib.sha256(json.dumps(index_config, sort_keys=True).encode()).hexdigest()
    collection_name = f"rag_{fingerprint[:24]}"
    client = chromadb.PersistentClient(path=str(db_path))
    collection = client.get_or_create_collection(
        name=collection_name, embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"fingerprint": fingerprint}
    )
    if (collection.metadata or {}).get("fingerprint") != fingerprint:
        raise RuntimeError("Collection không khớp cấu hình hiện tại.")
    if collection.configuration.get("hnsw", {}).get("space") != "cosine":
        raise RuntimeError("Collection không sử dụng cosine distance.")
    vectorstore = Chroma(client=client, collection_name=collection_name,
                         embedding_function=embeddings, create_collection_if_not_exists=False)
    existing_ids = set(collection.get(include=[])["ids"])
    assert existing_ids <= set(ids)
    missing = [d for d in docs if d.metadata["chunk_id"] not in existing_ids]
    for i in range(0, len(missing), INDEX_BATCH_SIZE):
        batch = missing[i:i+INDEX_BATCH_SIZE]
        vectorstore.add_documents(batch, ids=[d.metadata["chunk_id"] for d in batch])
    assert collection.count() == len(docs)
    print(collection_name, "| Tổng:", collection.count(), "| Mới:", len(missing),
          "| Tái sử dụng:", len(existing_ids))
    return vectorstore, {"collection": collection_name, "total": collection.count(), "embedded_now": len(missing), "reused": len(existing_ids)}
