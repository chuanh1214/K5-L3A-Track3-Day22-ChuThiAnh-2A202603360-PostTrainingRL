# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | _(điền)_ |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | _(điền)_ |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | _(điền)_ |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Xem phần phân tích mục 4 bên dưới. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | _(điền)_ |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | _(điền)_ |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

## 4 · Đánh giá dev và tiêu chí chấp nhận

Nguồn: `results/dev.json`, các trường `coverage`, `checkpoints`, `comparisons` và `failures_by_family`. Tập dev có 160 bài thuộc 4 họ. Mỗi checkpoint có 4 mẫu thường và 1 mẫu greedy trên mỗi bài, tức 800 completion; cả ba checkpoint có 2.400 completion. pass@k được trung bình đều theo 160 bài trên các mẫu thường; greedy accuracy tính trên 160 mẫu greedy; format rate và truncation rate tính trên 800 completion của mỗi checkpoint.

| Checkpoint | pass@1 | pass@4 | Greedy accuracy | Format rate | Truncation rate |
|---|---:|---:|---:|---:|---:|
| Base | 0.5546875 | 0.8125 | 0.54375 | 0.99375 | 0.0 |
| GRPO | 0.975 | 1.0 | 1.0 | 0.9975 | 0.00125 |
| DAPO | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 |

Các giá trị trong bảng là tỷ lệ từ 0 đến 1. CI 95% của chênh lệch được tính bằng paired bootstrap phân tầng theo họ, 2.000 vòng, seed 2209 (`results/dev.json`: `bootstrap`).

| So sánh trên dev | Δ pass@1 | CI 95% của Δ pass@1 | Δ pass@4 | CI 95% của Δ pass@4 |
|---|---:|---|---:|---|
| GRPO − Base | 0.4203125 | [0.375, 0.4640625] | 0.1875 | [0.13125, 0.24375] |
| DAPO − Base | 0.4453125 | [0.4015625, 0.4875] | 0.1875 | [0.13125, 0.24375] |
| DAPO − GRPO | 0.025 | [0.0140625, 0.0390625] | 0.0 | [0.0, 0.0] |

Theo `ACCEPTANCE.yaml`, chọn các ngưỡng sau trước khi sinh completion held-out:

| Ngưỡng | Giá trị | Lý do |
|---|---:|---|
| `min_delta_pass_at_1` | 0.03 | Yêu cầu cải thiện ít nhất 3 điểm phần trăm để có lợi ích thực tế so với Base. |
| `min_ci_lower_pass_at_1` | 0.0 | Cận dưới CI 95% phải lớn hơn 0 để có bằng chứng cải thiện trên tập đánh giá. |
| `min_delta_pass_at_4` | 0.0 | Không đánh đổi khả năng tìm được câu đúng trong 4 mẫu. |
| `min_format_rate` | 0.99 | Yêu cầu ít nhất 99% completion tuân thủ định dạng C1. |
| `max_family_drop_pass_at_1` | 0.05 | Không chấp nhận mức giảm quá 5 điểm phần trăm ở bất kỳ họ bài nào. |

Cả GRPO và DAPO đều thỏa các tiêu chí này trên dev, bao gồm điều kiện theo từng họ (`checkpoints.*.by_family`). DAPO có pass@1 cao nhất trên dev. Quyết định cuối cùng về thay Base: **CHƯA ĐO**, vì chưa sinh và đánh giá held-out; cần khóa protocol, commit và push trước pha này. Bảng và CI held-out sẽ được bổ sung từ `results/metrics.json` sau khi đánh giá.

Ví dụ lỗi cụ thể trên dev: `pack_damage-0300`, checkpoint Base, `sample_idx=0` có đáp án chuẩn `9571` nhưng trả `Đáp số: 8971`. Completion ghi sai phép nhân `457 × 22 = 9454`, trong khi tích đúng là 10054; do đó `457 × 22 − 483 = 9571`. Câu trả lời đúng định dạng nhưng sai số học và không bị truncated (nguồn: `results/dev.json`, `failures_by_family.pack_damage`).

Giới hạn của CI: bootstrap phản ánh biến động khi lấy mẫu lại các bài quan sát trong những họ dev hiện có; không bao quát biến động giữa các seed huấn luyện hoặc bảo đảm hiệu quả trên họ mới. Kết quả DAPO đạt 100% trên dev không bảo đảm đúng tuyệt đối ngoài tập này. Vì ngưỡng được chọn sau khi xem dev, kết luận cuối cần dựa trên held-out đã tách riêng.

Giới hạn so sánh thuật toán: GRPO và DAPO thay đổi đồng thời dữ liệu chọn offline, Dynamic Sampling, clip, cách gộp loss, mask truncated và phạt độ dài. Chênh lệch đo được là hiệu quả của toàn bộ cấu hình; chưa thể quy nguyên nhân cho một thành phần riêng. Thí nghiệm tiếp theo nên làm ablation trên dev, giữ cùng seed và các cấu hình khác, chỉ đổi một thành phần mỗi lần.
