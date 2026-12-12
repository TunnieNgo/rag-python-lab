# Thực hành Advanced RAG — Python scripts

Chuyển từ `RAG_Practice_Advanced.ipynb` mới nhất. Dùng Python 3.11, LangChain 1.x, OpenAI và ChromaDB local. Không cần notebook để chạy. Thư mục `src/` chứa toàn bộ các module dùng chung, đã được tổ chức lại theo cấu trúc project cũ. Đây là một bộ đồng nhất: hãy thay cả script và `src/`, không trộn module cũ/mới. Chạy lệnh từ thư mục chứa các script. Không ghi đè mã cũ trước khi sao lưu.

## Chuẩn bị

1. Giải nén toàn bộ ZIP. Chép thư mục dữ liệu và `.env` từ project của bạn, hoặc sửa `DATA_PATH` trong `src/config.py`. Đường dẫn mặc định `data/viettree/raw`, hỗ trợ PDF (theo trang), TXT, MD. PDF scan cần OCR trước.
2. Tạo môi trường Python 3.11 và cài đặt `python -m pip install -r requirements.txt`, sau đó `python -m pip check`.
3. Tạo `.env` theo `.env.example`, điền `OPENAI_API_KEY`. Không đưa key lên GitHub. Chỉ sử dụng tài liệu được phép gửi đến OpenAI: ChromaDB local không đồng nghĩa với xử lý offline.
4. Chạy `python 00_prepare.py --index-only` để tạo index. Bỏ `--index-only` nếu muốn kiểm tra kết nối LLM.

Các tham số giữ theo notebook: gpt-4.1-mini, text-embedding-3-small, chunk 800 ký tự, overlap 150, top_k 5, fetch_k 20, cosine distance, weights Dense/BM25 0.5/0.5, RRF c=60, semantic percentile 85 và buffer 1. Sửa ở `src/config.py`. Có thể truyền `--data`, `--db`, `--size`, `--overlap`, `--k`, `--fetch-k`, `--question` theo từng lệnh. Các collection fingerprint theo nội dung, model, splitter và tham số, dùng lại index tương thích của notebook nếu đặt đúng đường dẫn DB. Không xóa collection cũ tự động.

## Chạy Advanced RAG tổng hợp

```bash
python 14_advanced.py
python 14_advanced.py --question "Điều khoản VT-TT-05 quy định gì?"
python 14_advanced.py --mode all
python 10_chat.py
```

Luồng mặc định: Document Loading → **Recursive Chunking** → OpenAI Embedding → ChromaDB cosine → Query Rewriting → tìm kiếm cả query gốc và mới bằng Dense + BM25 → RRF (fusion Dense/BM25 và fusion hai query) → LLM Reranking → Grounded Prompt → LLM → Answer + Citation. Nếu query viết lại giống query gốc thì không tìm lần hai. Nếu không có chunk, trả lời từ chối. `14_advanced.py` thể hiện rõ các bước gọi hàm; `src/pipeline.py` điều phối, `src/retrieval.py` và `src/generation.py` triển khai các kỹ thuật. `10_chat.py` hỏi đáp từng lượt độc lập, không phải conversational memory hay Agentic RAG.

MMR, cosine threshold và metadata filtering không bắt buộc ghép vào pipeline mặc định (đúng notebook). Có thể bật:

```bash
python 14_advanced.py --dense-mode mmr --threshold 0.35
python 14_advanced.py --source "ten_file.pdf" --page 15
python 14_advanced.py --dense-mode mmr --threshold 0.35 --section VT-TT-05
```

`--source` phải đúng giá trị source relative, `--page` là trang vật lý từ 1 (TXT/MD: 0), `--section` là mã điều khoản đã đọc được. Các bộ lọc kết hợp AND và áp dụng cho cả Dense và BM25. MMR thay thế similarity search của nhánh Dense, pool MMR là max(fetch_k, 2*k_nhanh) với k_nhanh là số kết quả cần cho nhánh; khi dùng Hybrid, k_nhanh=fetch_k để MMR thực sự có thể chọn từ pool lớn hơn. Threshold chỉ lọc nhánh Dense (cosine=1-distance); BM25 có thể vẫn đưa chunk vào pool qua RRF, nên threshold này không phải gate cuối toàn pipeline. MMR kèm threshold dùng thêm embedding query để tính cosine cho chunk MMR. Không dùng ngưỡng cosine cho điểm BM25 hoặc RRF. Citation ID hợp lệ không đảm bảo faithfulness; cần kiểm chứng nguyên văn. Không tự động thực thi quyết định nghiệp vụ.

## Các bài thực hành

| File | Nội dung |
|---|---|
| 00_prepare.py | Chuẩn bị index, kiểm tra API và phiên bản |
| 01_index.py | Loading, Recursive, vector và metadata |
| 02_basic.py | Naive baseline ngắn, Citation; `--include-no-rag` tùy chọn |
| 03_prompt.py | Basic vs Grounded, cùng context |
| 04_retrieval.py | Cosine, Top-K, threshold, MMR, metadata |
| 05_hybrid.py | Dense, BM25, Hybrid RRF |
| 06_rerank.py | LLM reranking với structured output, cùng candidate pool |
| 07_rewrite.py | Query gốc + rewrite, RRF |
| 08_semantic.py | Recursive vs Semantic, collection riêng |
| 09_evaluate.py | Benchmark retrieval |
| 10_chat.py | Hỏi đáp terminal |
| 11_tune_threshold.py | Tune dev, báo cáo test |
| 12_chunk_experiments.py | So sánh kích thước Recursive trên dev |
| 13_inspect_db.py | Kiểm tra dữ liệu thực lưu trong Chroma |
| 14_advanced.py | Pipeline tích hợp Recursive |
| 16_evaluate_pipeline.py | Benchmark generation, đánh giá tùy chọn bằng LLM |
| quickstart.py | Grounded dense RAG tối giản |
| rag_faiss.py / llm_no_rag.py | Hai baseline độc lập cũ, giữ nguyên nội dung và tham số; không phải pipeline Advanced |

```bash
python 08_semantic.py --percentile 85 --buffer 1
python 08_semantic.py --retrieval-only --percentile 95
python 09_evaluate.py --split dev --limit 2
python 09_evaluate.py --split dev --include-llm --skip-semantic
python 16_evaluate_pipeline.py --split dev --limit 2 --judge
python 11_tune_threshold.py
python 12_chunk_experiments.py --sizes 400 800 --overlap 100
```

`08_semantic.py` sử dụng đúng thuật toán nhóm câu, embedding, cosine distance và percentile từ notebook, không yêu cầu langchain-experimental. Semantic phải embedding trong bước chia mỗi lần chạy, kể cả khi index đã có. `--retrieval-only` không sinh câu trả lời nhưng vẫn gọi embedding. Các file 09/16 xuất CSV và JSON nguồn vào `artifacts/`; `--skip-semantic` để chỉ đánh giá Recursive. `src/gold.py` giữ bộ nhãn của notebook cho tài liệu VietTree, không phải bộ nhãn tổng quát. Nếu nhiều file, truyền `--eval-source "ten_file.pdf"`. Khi dùng dữ liệu khác, thay src/gold.py hoặc cung cấp `--gold-file` (JSON có cấu trúc `{"dev": [["id", "câu hỏi", "đáp án", [[[1, "đoạn bằng chứng"]]]]], "test": [...]}`). Câu ngoài phạm vi có danh sách bằng chứng rỗng. Mã kiểm tra evidence với nguồn trước khi chấm. Hit@K, MRR@K và Coverage bỏ qua câu ngoài phạm vi. Correctness/Faithfulness để trống cho chấm thủ công, hoặc bật `--judge`. Không dùng test để chọn tham số.

## Giới hạn kiểm thử

Bản tổ chức lại được kiểm tra cú pháp, import nội bộ và luồng pipeline bằng dữ liệu giả lập. Không có bộ dữ liệu VietTree, `.env`, LangChain/ChromaDB được cài sẵn trong môi trường tạo file, nên chưa chạy tích hợp API, Chroma hay benchmark thật. Các script đánh giá yêu cầu dữ liệu và gold khớp; không có kết quả benchmark được tạo giả. Reranker trong notebook là LLM, không phải cross-encoder; tùy chọn cross-encoder cũ không được đưa sang. Các cờ CLI cũ dựa vào `src/` như `--profile` được thay bằng `--data`; không cần phụ thuộc các module src cũ. Với hai baseline cũ, điều chỉnh model/cấu hình thủ công nếu muốn so sánh công bằng với notebook mới.

## Cấu trúc thư mục src

```text
src/
├── __init__.py
├── cli.py          # đối số CLI và khởi tạo Lab
├── config.py       # tham số và câu hỏi minh họa
├── display.py      # in chunk, câu trả lời và citation
├── evaluation.py   # đánh giá và benchmark
├── generation.py   # prompt, rewrite và generation
├── indexing.py     # loading, chunking, ChromaDB
├── pipeline.py     # Lab, điều phối các kỹ thuật
├── retrieval.py    # dense, MMR, hybrid, RRF, rerank
├── utils.py        # context, citation, metrics, metadata
└── gold.py         # bộ nhãn đánh giá VietTree
```

`Lab` kế thừa `RetrievalMixin` và `GenerationMixin` để giữ nguyên các lời gọi `lab.retrieve`, `lab.rerank`, `lab.generate` trong script. Chạy script từ thư mục gốc project. Không thay riêng thư mục src vào bộ script cũ vì API và tham số CLI có khác. Giữ lại data, .env và DB của bạn, sao lưu mã nguồn cũ trước khi thay thế.
