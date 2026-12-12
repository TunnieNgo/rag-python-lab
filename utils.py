import re
from config import REFUSAL, PREVIEW_CHARS

def format_context(docs):
    return "\n\n".join(f"[S{i}]\n{doc.page_content}" for i, doc in enumerate(docs, 1))


def citation_report(answer, docs):
    source_map = {f"S{i}": doc for i, doc in enumerate(docs, 1)}
    refs = list(dict.fromkeys(re.findall(r"\[(S\d+)\]", answer)))
    cited = [ref for ref in refs if ref in source_map]
    invalid = [ref for ref in refs if ref not in source_map]
    refused = answer.strip().casefold().rstrip(".") == REFUSAL.casefold().rstrip(".")
    return {"cited": cited, "invalid": invalid, "refused": refused,
            "missing": not refs and not refused, "source_map": source_map}


def show_answer(answer, docs):
    print(answer)
    report = citation_report(answer, docs)
    if report["invalid"] or report["missing"]:
        print("CẢNH BÁO citation:", report["invalid"], "| thiếu ID:", report["missing"])
    for ref in report["cited"]:
        doc = report["source_map"][ref]
        m = doc.metadata
        print(f"\n[{ref}] {m['source']} | trang: {m['page_number'] or 'không có trang'}")
        print(f"Mục: {m['section_id'] or '-'} | chunk: {m['chunk_id']} | ký tự: [{m['start_index']}, {m['end_index']})")
        print("Đoạn nguồn:\n", doc.page_content)
    return report


def tokenize(text):
    return re.findall(r"\w+(?:[-.]\w+)*", text.casefold())


def normalize(text):
    return " ".join(text.casefold().split())


def retrieval_metrics(docs, evidence, source):
    if not evidence:
        return {"Hit@K": None, "MRR@K": None, "Coverage": None}
    ranks = []
    for alternatives in evidence:
        matches = [i for i, doc in enumerate(docs, 1)
                   for page, span in alternatives
                   if doc.metadata["source"] == source
                   and doc.metadata["page_number"] == page
                   and normalize(span) in normalize(doc.page_content)]
        if matches:
            ranks.append(min(matches))
    return {"Hit@K": int(bool(ranks)), "MRR@K": 1/min(ranks) if ranks else 0.0,
            "Coverage": len(ranks)/len(evidence)}


def show_docs(docs, limit=PREVIEW_CHARS):
    """Chỉ dùng để hiển thị kết quả, không thay đổi pipeline."""
    for rank, doc in enumerate(docs, 1):
        m = doc.metadata
        page = m["page_number"] or "không có trang"
        print(f"#{rank} | {m['source']} | trang: {page} | mục: {m['section_id'] or '-'} | ID: {m['chunk_id'][:10]}")
        print(doc.page_content[:limit], "\n")




def metadata_filter(source=None, page=None, section=None):
    parts = []
    for key, value in [("source", source), ("page_number", page), ("section_id", section)]:
        if value is not None:
            parts.append({key: value})
    return {"$and": parts} if len(parts) > 1 else (parts[0] if parts else None)


def in_scope(doc, filt):
    if not filt:
        return True
    if "$and" in filt:
        return all(in_scope(doc, part) for part in filt["$and"])
    return all(doc.metadata.get(key) == value for key, value in filt.items())


def valid_ranking(order, k, n):
    return len(order) == k and len(set(order)) == k and all(1 <= i <= n for i in order)
