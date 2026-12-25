# 📈 Web App Tối ưu hóa Danh mục Đầu tư (RSI Pullback + SMA Trend Filter → Minimum Variance)

Ứng dụng web tương tác xây dựng bằng **Streamlit**, chuyển thể và mở rộng từ notebook nghiên cứu định lượng **`Báo_cáo_kết_quả_nhóm_4.ipynb`**.

## ✨ Tính năng chính

1. **Đọc & kiểm định dữ liệu linh hoạt**
   - Hỗ trợ tải lên file CSV dữ liệu thực (như `HOSE_2020_2023.csv`) và file lịch sử thành viên `MEMBERSHIP` (tùy chọn).
   - Tự động nhận diện cột giá (`adj_open`/`adj_close` hoặc `open`/`close`) và định dạng ngày (`%m/%d/%Y`, `%Y-%m-%d`, `%d/%m/%Y`...).
   - Tích hợp **Dữ liệu Demo mô phỏng** chạy ngay lập tức mà chưa cần tải file lên.
   - Kiểm tra chặt chẽ giá không hợp lệ (`<= 0`, NaN), khối lượng âm và trùng lặp (`date`, `ticker`).

2. **Chiến lược định lượng chuẩn không Look-ahead Bias**
   - **Trend Filter:** `Close[t] > SMA_short[t]`, `SMA_short[t] > SMA_long[t]` và `SMA_short[t] > SMA_short[t-5]`.
   - **RSI Pullback & Recovery:** `RSI` từng `<= rsi_pullback_thresh` trong `N` phiên gần đây và cắt lên `rsi_recovery_thresh`, đồng thời `Close[t] > Close[t-1]`.
   - **Chấm điểm & Chọn Top N:** `Score = weight_rsi * Rank(RSI) + (1 - weight_rsi) * Rank(TrendStrength)`.
   - **Tối ưu tỷ trọng Minimum Variance:** Tối thiểu hóa phương sai danh mục $w^T \Sigma w$ bằng ma trận hiệp phương sai ước lượng **Ledoit-Wolf Shrinkage** và thuật toán **SLSQP**, có ràng buộc trần tỷ trọng `max_weight`.
   - **Tái cân bằng & Thoát lệnh T+1:** Tín hiệu tạo cuối ngày `T`, khớp lệnh tại giá `Open` phiên kế tiếp (`T+1`) có tính phí giao dịch chính xác bằng `scipy.optimize.brentq`. Hỗ trợ 3 chế độ thoát lệnh (`EXIT_MODE`: A, B, C).

3. **Tối ưu hóa Grid Search & Đánh giá Out-of-Sample**
   - Tự động chia tập **Training / Test** theo ranh giới tháng (`TRAIN_RATIO`, mặc định 70%).
   - Tối ưu hóa **Grid Search** trên tập Training theo mục tiêu **Sharpe Ratio sau phí**.
   - Đối chứng công bằng với chiến lược **Equal Weight** trên cùng danh sách cổ phiếu và lịch khớp lệnh.

4. **Trực quan hóa tương tác & Xuất báo cáo**
   - 5 tab chuyên nghiệp: **Tổng quan & Hiệu suất**, **Grid Search (Training)**, **Tái cân bằng & Giao dịch**, **Chỉ báo & Quét tín hiệu**, **Kiểm định & Xuất báo cáo**.
   - Biểu đồ Plotly tương tác: đường cong Equity (Base 100), Drawdown (%), bản đồ nhiệt lợi suất tháng, cơ cấu danh mục theo thời gian, biểu đồ Giá + SMA + RSI kèm điểm Mua/Bán/Exit.
   - Tích hợp **Quét tín hiệu cổ phiếu** tại bất kỳ ngày giao dịch nào.
   - **Xuất báo cáo Excel (12 sheet)** tương thích hoàn toàn với notebook gốc (`SMA_RSI_Portfolio_Results.xlsx`).

---

## 📁 Cấu trúc repository

```text
├── app.py              # Mã nguồn ứng dụng Streamlit
├── requirements.txt    # Danh sách thư viện Python cần cài đặt
└── README.md           # Tài liệu hướng dẫn sử dụng & triển khai
```

---

## 📄 Định dạng file CSV đầu vào

| Cột | Bắt buộc | Mô tả |
|---|---|---|
| `date` | Có | Ngày giao dịch (ví dụ `01/15/2023` với `%m/%d/%Y` hoặc `2023-01-15`) |
| `ticker` | Có | Mã cổ phiếu (ví dụ `FPT`, `HDB`, `VCB`...) |
| `open`, `close` hoặc `adj_open`, `adj_close` | Có | Giá mở cửa và đóng cửa dương |
| `volume` | Khuyến nghị | Khối lượng giao dịch (`>= 0`) để kiểm tra thanh khoản |

> **Lưu ý về dữ liệu HOSE:** File `HOSE_2020_2023.csv` dùng định dạng ngày `%m/%d/%Y`. Trên thanh bên trái của ứng dụng, chọn **Tải lên file CSV**, chọn định dạng `%m/%d/%Y` (hoặc để **Tự động phát hiện**) rồi tải file lên.

---

## 💻 Chạy ứng dụng trên máy cá nhân (Local)

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Khởi chạy Streamlit
streamlit run app.py
```

Ứng dụng sẽ mở tự động tại địa chỉ `http://localhost:8501`.

---

## 🚀 Hướng dẫn triển khai (Deploy) lên Streamlit Community Cloud

1. **Tạo Repository mới trên GitHub** (ví dụ: `portfolio-optimizer-rsi-sma`).
2. **Tải 3 file lên repository:** `app.py`, `requirements.txt`, `README.md`.
   - Có thể tải trực tiếp trên giao diện GitHub (*Add file → Upload files*) hoặc dùng Git CLI:
     ```bash
     git init
     git add app.py requirements.txt README.md
     git commit -m "Initial commit: RSI-SMA Min Variance Portfolio Optimizer"
     git branch -M main
     git remote add origin https://github.com/<tai-khoan>/<ten-repo>.git
     git push -u origin main
     ```
3. Truy cập [share.streamlit.io](https://share.streamlit.io/) và đăng nhập bằng tài khoản GitHub.
4. Nhấn **Create app** (hoặc **New app**):
   - **Repository:** `<tai-khoan>/<ten-repo>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Nhấn **Deploy!** và chờ vài phút để hệ thống cài đặt thư viện từ `requirements.txt` và khởi chạy ứng dụng.

---

## 🔍 Lưu ý kỹ thuật quan trọng

- Trong notebook gốc, hàm `optimize_weights` đặt `adjusted_max_weight = max(cfg.max_weight, 0.35)` để tạo không gian tối ưu hóa khi số mã vượt lọc ít. Trên Web App, mặc định ứng dụng **giữ đúng `max_weight` bạn chọn** và cung cấp tùy chọn checkbox *"Cho phép nới trần tối thiểu 35% (giống Notebook gốc)"* nếu bạn muốn tái lập chính xác kết quả notebook.
- Dữ liệu Demo chỉ phục vụ kiểm thử kỹ thuật và minh họa quy trình, không phải khuyến nghị đầu tư thực tế.
