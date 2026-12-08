# Tái lập Nested LOSO

Tại thư mục gốc, cài [môi trường chạy](../requirements.txt) và xác minh [bốn input](../data/README.md). Dùng thư mục `.runtime` riêng, không ghi đè kết quả đã công bố.

```text
python -m research07.run_primary_comparison --inputs data/gmdcsa24 --output .runtime/primary-smoke --smoke
python -m research07.run_primary_comparison --inputs data/gmdcsa24 --output .runtime/primary
python -m research07.run_a3_extended --inputs data/gmdcsa24 --output .runtime/extended-preflight --preflight-only
python -m research07.run_a3_extended --inputs data/gmdcsa24 --output .runtime/extended
```

Hai lệnh full lần lượt chạy bốn cấu hình chính và khảo sát 27 cấu hình chứa `velocity_central`; thời gian dài hơn nhiều so với suy luận. Dùng `--workers 1 --threads 2` trên máy ít tài nguyên. Ba seed của nghiên cứu thành phần và của đối chiếu bổ sung là các đợt riêng; xem nguồn trong [trang kết quả](../results/final/README.md).
