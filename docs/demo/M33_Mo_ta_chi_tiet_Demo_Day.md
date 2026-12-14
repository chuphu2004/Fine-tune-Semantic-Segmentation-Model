### Bài toán

Nhóm NPC phát triển công cụ hỗ trợ gán nhãn ảnh giao thông trong CVAT. Từ một ảnh camera hành trình 1.280 × 720 pixel, mô hình tạo bản đồ phân đoạn (mask) gồm 19 lớp. Nhờ đó, người gán nhãn có thể kiểm tra và chỉnh sửa từng vùng như mặt đường, người đi bộ, người đi xe, xe máy và đèn giao thông.

Thách thức lớn nhất là các vật thể nhỏ hoặc ít xuất hiện, đặc biệt trong cảnh thiếu sáng. Trong 6.500 ảnh huấn luyện BDD100K ban đầu, chỉ 45 ảnh có tàu hỏa, 246 ảnh có xe máy và 335 ảnh có người đi xe.

### Xây dựng và kiểm tra dữ liệu

Nhóm bổ sung ảnh chụp thực, ghép người và xe hai bánh vào cảnh đường phố, chuyển cảnh ngày sang đêm và tạo thêm ảnh bằng Stable Diffusion XL. Với ảnh tạo sinh, nhóm dùng SAM 3 để gán nhãn vật thể và SegFormer-B2 để gán nhãn nền, sau đó kiểm tra ảnh và mask. Trong 500 ảnh tạo sinh, nhóm giữ lại 368 ảnh đạt yêu cầu.

Bộ dữ liệu cuối **QC1211 gồm 11.929 cặp ảnh và mask**, chia thành 9.216 cặp huấn luyện, 717 cặp để chọn mô hình và 1.996 cặp kiểm thử. Riêng 996 ảnh kiểm thử bổ sung được chia đều cho ba buổi sáng, chiều và tối, mỗi buổi 332 ảnh.

### Huấn luyện và đánh giá

Nhóm fine-tune ba mô hình **SegFormer-B0, SegFormer-B2 và SegMAN-S** từ trọng số đã học trên Cityscapes. Các thử nghiệm tập trung vào việc ưu tiên vùng ảnh chứa lớp hiếm, tăng trọng số cho các lớp khó và thay đổi độ sáng khi huấn luyện. Nhóm đánh giá bằng IoU từng lớp và mIoU, tức trung bình IoU của 19 lớp.

- Trên cùng **1.000 ảnh BDD100K**, SegMAN-S tăng từ **56,15% lên 64,25% mIoU** sau fine-tune. IoU xe buýt tăng từ 49,79% lên 85,31%, trong khi IoU xe máy giảm từ 62,90% xuống 61,41%.
- Trên **1.996 ảnh kiểm thử QC1211**, SegMAN-S Run 5 đạt **67,92% mIoU** và phân loại đúng **92,90%** số pixel hợp lệ. Cấu hình này kết hợp dự đoán ở hai kích thước ảnh và các bản lật ngang.

### Sản phẩm demo và hướng phát triển

Nhóm đã tích hợp SegMAN-S Run 5 vào CVAT chạy cục bộ. Người dùng chọn ảnh bắt đầu, số lượng ảnh và ngưỡng tin cậy, sau đó chạy mô hình để tạo mask sơ bộ. Người gán nhãn kiểm tra ranh giới, sửa vùng dự đoán sai và lưu kết quả.

Trên phần kiểm thử bổ sung, mIoU buổi tối đạt **57,73%**, thấp hơn buổi chiều **14,48 điểm**. Nhóm sẽ ưu tiên bổ sung cảnh đêm có nhãn chuẩn, cải thiện khả năng nhận diện vật thể nhỏ và đo thời gian chỉnh sửa mask so với gán nhãn thủ công.
