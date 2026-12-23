"""Kiểm định và báo cáo trên dự báo đã ghi (T063–T067): không chọn lại mô hình, không đổi cấu hình.

Mỗi bước đọc dự báo của ``train baselines`` và ``train lgbm``, ghi bảng ra đĩa (cổng duyệt đọc lại) và một run MLflow
cho mỗi vai. Luật kết luận của từng giả thuyết (H6–H10) được khai trước khi chạy, trong log của task.
"""
