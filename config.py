from pathlib import Path

# ===== Cấu hình dữ liệu =====
DATA_PATH = Path("data/viettree/raw")  # Đổi sang thư mục/file tài liệu của bạn
DB_PATH = Path("chroma_db/notebook")
SKIP_FIRST_PDF_PAGES = 0  # Nếu cần bỏ bìa/mục lục, đặt số trang đầu cần bỏ
SECTION_PATTERN = r"Mã điều khoản:\s*([\w-]+)"  # Tùy chọn nhận diện mã mục

# ===== Cấu hình model =====
CHAT_MODEL = "gpt-4.1-mini"
EMBEDDING_MODEL = "text-embedding-3-small"
TEMPERATURE = 0
API_TIMEOUT = 60

# ===== Cấu hình RAG =====
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
SEMANTIC_PERCENTILE = 85  # Phân vị khoảng cách giữa các nhóm câu
SEMANTIC_BUFFER = 1  # Số câu lân cận ở mỗi phía khi embedding
TOP_K = 5
FETCH_K = 20
SIMILARITY_THRESHOLD = 0.35  # Ngưỡng minh họa
MMR_LAMBDA = 0.5
HYBRID_WEIGHTS = [0.5, 0.5]  # Dense / BM25
RRF_C = 60
INDEX_BATCH_SIZE = 64
PREVIEW_CHARS = 350
REFUSAL = "Không đủ thông tin trong tài liệu."

# ===== Câu hỏi minh họa: thay theo dữ liệu đang dùng =====
QUESTION = "Khách S2 vừa kích hoạt thiết bị mới 4 giờ trước muốn chuyển 100 triệu qua Mobile, có được không? Nêu lý do và trần mỗi lệnh."
SEARCH_QUESTION = "Điều khoản VT-TT-05 quy định thời hạn tạo tra soát chuyển khoản bao lâu?"
OUTSIDE_QUESTION = "Tỷ giá bán USD chính xác hôm nay của ngân hàng là bao nhiêu?"


