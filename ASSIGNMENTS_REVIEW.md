
### File Organization
```
ds102_lab5/
├── src/                    # Core algorithms (KMeans, GaussianMixture)
│   ├── base_clustering.py  # Base class with common attributes
│   ├── kmeans.py
│   └── gaussian_mixture.py
├── utils/                  # Utilities
│   ├── data_generator.py   # Dataset generation
│   ├── visualization.py    # Plotting (all save to outputs/)
│   └── metrics.py          # Silhouette score, etc.
└── assignments/            # Scripts for each assignment
```
## Assignment 1
### Đánh giá & Nhận xét: Ảnh hưởng của việc khởi tạo tâm cụm ngẫu nhiên
Vị trí tâm cụm ban đầu ảnh hưởng trực tiếp đến tốc độ hội tụ và độ chính xác của thuật toán K-Means. Nếu khởi tạo ngẫu nhiên rơi vào các vị trí không thuận lợi (ví dụ: các tâm quá gần nhau hoặc hội tụ chung vào một cụm thực tế), thuật toán rất dễ mắc kẹt tại cực tiểu địa phương (local minima), dẫn đến kết quả phân cụm sai lệch. Để khắc phục, thực tiễn yêu cầu chạy thuật toán nhiều lần (multiple initializations) với các tham số ngẫu nhiên khác nhau và chọn mô hình có giá trị **Inertia** nhỏ nhất để đảm bảo kết quả tối ưu.

## Assignment 2
### Đánh giá & Nhận xét: Ảnh hưởng của kích thước cụm chênh lệch
Thuật toán K-Means có xu hướng phân chia không gian dữ liệu thành các vùng có kích thước và bán kính tương đương nhau do bản chất sử dụng khoảng cách trung bình. Khi áp dụng vào tập dữ liệu mất cân bằng nghiêm trọng (tỉ lệ 1200:200:1000), cụm có kích thước quá nhỏ sẽ bị trọng lượng của các cụm lớn lân cận lấn át. Hậu quả là đường biên quyết định bị đẩy lệch, khiến các điểm dữ liệu thuộc cụm nhỏ rất dễ bị gán nhãn sai (misclassified) hoặc gộp nhầm vào các cụm lớn.

## Assignment 3
### Đánh giá & Nhận xét: Ảnh hưởng của ma trận hiệp phương sai khác biệt
Do hàm mục tiêu tối ưu hóa được tính toán dựa trên khoảng cách Euclidean, K-Means ngầm định (assumption) các cụm dữ liệu luôn có dạng hình cầu (đẳng hướng, phương sai bằng nhau theo mọi trục). Khi đối mặt với cụm dữ liệu phân phối theo $\Sigma_2$ có cấu trúc hình Elip kéo dài, K-Means hoàn toàn thất bại trong việc nắm bắt hình học không gian của dữ liệu và có xu hướng cắt xẻ cụm này. Đặc tính này cho thấy nhược điểm của K-Means, đồng thời làm nổi bật sự tối ưu của thuật toán GMM (assignment 4) khi xử lý dữ liệu có phương sai không đồng đều.
