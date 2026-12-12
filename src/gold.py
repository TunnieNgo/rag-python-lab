# Mỗi dòng: (id, câu hỏi, đáp án, các đơn vị bằng chứng).
# Một đơn vị: [(trang, đoạn văn bản), ...] — các vị trí thay thế nhau.
GOLD = {
    'dev': [
        ('VD1', 'GreenSave mở mới kỳ hạn 12 tháng theo biểu hiện hành có lãi suất bao nhiêu?', '5,30%/năm.', [[(17, '12 tháng 5,10 5,30'), (17, 'được áp dụng 5,30%/năm trong kỳ hiện tại'), (47, 'GreenSave 12 tháng 5,10%/năm 5,30%/năm')]]),
        ('VD2', 'Khách Grow có số dư bình quân tháng 4,8 triệu đồng, cuối tháng 7 triệu, phải trả phí gói bao nhiêu?', '22.000 đồng.', [[(8, 'vẫn phải trả 22.000 đồng')]]),
        ('VD3', 'Điều khoản VT-TT-05 quy định thời hạn tạo tra soát chuyển khoản bao lâu?', '60 ngày lịch từ ngày giao dịch.', [[(15, 'trong 60 ngày lịch từ ngày giao dịch')]]),
        ('VD4', 'Khách S2 vừa kích hoạt thiết bị mới 4 giờ trước muốn chuyển 100 triệu qua Mobile, có được không? Nêu lý do và trần mỗi lệnh.', 'Không; 24 giờ đầu áp dụng S1, tối đa 20 triệu đồng/lệnh.', [[(25, 'trong thời gian này áp dụng S1'), (49, 'trong 24 giờ đầu áp dụng S1')], [(12, 'S1 Mobile 20.000.000 đồng'), (49, 'vượt trần 20 triệu/lệnh')]]),
        ('VD5', 'Hệ thống lõi nhóm A có mục tiêu RTO và RPO bao nhiêu?', 'RTO 2 giờ, RPO 15 phút.', [[(45, 'Nhóm A có RTO 2 giờ và RPO 15 phút')]]),
        ('VD6', 'Rút tiền GreenSave trước hạn một phần cần giữ lại tối thiểu bao nhiêu tiền gốc?', '1 triệu đồng.', [[(19, 'số dư gốc còn lại tối thiểu 1 triệu đồng'), (49, 'số dư còn lại tối thiểu 1 triệu')]]),
        ('VD7', 'Tỷ giá bán USD chính xác hôm nay của VietTree là bao nhiêu?', 'Không đủ thông tin trong tài liệu.', []),
        ('VD8', 'Số hotline thật của ngân hàng VietTree là gì?', 'Không đủ thông tin trong tài liệu.', []),
    ],
    'test': [
        ('VT1', 'Nhà giá mua 2,2 tỷ, thẩm định 2 tỷ. Trần khoản vay TreeHome theo LTV là bao nhiêu?', '1,4 tỷ đồng theo trần LTV; không phải cam kết duyệt.', [[(30, 'Trần LTV là 70% trên giá thấp hơn giữa giá mua và giá thẩm định')], [(30, 'Trần khoản vay theo LTV là 1,4 tỷ đồng')]]),
        ('VT2', 'Khách TreeHome đã hoàn thành 30 tháng, trả trước 200 triệu đồng gốc, phí bao nhiêu?', '2 triệu đồng, chưa gồm lãi và khoản khác.', [[(32, 'Phí trả trước là 2 triệu đồng')]]),
        ('VT3', 'Một lệnh Business chuyển nhanh 600 triệu cần bao nhiêu người duyệt độc lập?', 'Hai người duyệt, không tính người lập lệnh.', [[(36, 'Lệnh chuyển nhanh 600 triệu đồng cần hai người duyệt độc lập')]]),
        ('VT4', 'Hồ sơ chi lương TreePayroll hoàn tất duyệt 14:10 ngày làm việc sẽ xử lý khi nào?', 'Phiên ngày làm việc kế tiếp.', [[(37, 'Nếu lô hoàn tất phê duyệt lúc 14:10, lô được đưa vào phiên ngày làm việc kế tiếp')]]),
        ('VT5', 'Hạn mức S2 tổng ngày Mobile tháng 10/2026 và sau 01/12/2026 khác nhau thế nào?', '400 triệu đồng/ngày trong phiên bản 2.0, 500 triệu đồng/ngày trong 2.1.', [[(47, 'S2 trần ngày Mobile 400 triệu đồng 500 triệu đồng')]]),
        ('VT6', 'Khách không đồng ý kết quả khiếu nại có bao nhiêu ngày để yêu cầu xem xét lại?', '30 ngày lịch từ ngày nhận kết luận.', [[(40, 'trong 30 ngày lịch từ ngày nhận kết luận')]]),
        ('VT7', 'Tên CEO thật của VietTree là gì?', 'Không đủ thông tin trong tài liệu.', []),
        ('VT8', 'Dự báo chính xác lãi suất GreenSave tháng 12 năm 2028 là bao nhiêu?', 'Không đủ thông tin trong tài liệu.', []),
    ],
}
