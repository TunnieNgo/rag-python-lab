"""Hiển thị kết quả và nguồn trích dẫn trên terminal."""
from .config import PREVIEW_CHARS
from .utils import citation_report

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



def show_docs(docs, limit=PREVIEW_CHARS):
    """Chỉ dùng để hiển thị kết quả, không thay đổi pipeline."""
    for rank, doc in enumerate(docs, 1):
        m = doc.metadata
        page = m["page_number"] or "không có trang"
        print(f"#{rank} | {m['source']} | trang: {page} | mục: {m['section_id'] or '-'} | ID: {m['chunk_id'][:10]}")
        print(doc.page_content[:limit], "\n")
