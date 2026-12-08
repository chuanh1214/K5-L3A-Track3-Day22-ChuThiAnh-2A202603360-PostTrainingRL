# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork: https://github.com/chuanh1214/K5-L3A-Track3-Day22-ChuThiAnh-2A202603360-PostTrainingRL. Commit khóa c0deebf; held-out 3e73a0b. Laptop Python 3.13.2 (results/preflight.json); Colab Tesla T4, fp16, Python 3.13.16, TRL 1.19.0 (results/own/manifest.json: generate.heldout.hardware). Model Qwen/Qwen3.5-2B, revision 15852e8c16360a2fea060d615a32b45270f8a8fc, seed train 22; hai run GRPO và DAPO, mỗi run 60 bước, cùng decoding khi đánh giá. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Nguồn results/calibration.json: chọn 240 ID DAPO, G=8, seed=22. Zero-std dự đoán GRPO=0.4227459554870923, DAPO=0.027721621096134186. Lọc 1 ≤ c ≤ 7, ưu tiên gần c=4 và lấy luân phiên theo họ. Tách họ held-out và loại trùng ID, prompt hash, fingerprint để hạn chế rò rỉ (results/data/manifest.json). |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Xem phân tích mục 3 bên dưới. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Xem phần phân tích mục 4 bên dưới. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | Xem phân tích mục 5 bên dưới. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Đã làm S3 (verifier JSON) và S4 (biến thể gộp loss Dr. GRPO), kiểm chứng bằng 11 test CPU trong submission/stretch/test_bonus.py. Chi tiết ở mục 6 bên dưới. Không làm S1, S2. |

## 3 · Trace và diễn biến huấn luyện

Nguồn: results/own/grpo_log.jsonl và results/own/dapo_log.jsonl. Tỷ lệ nằm trong [0,1]; entropy dùng giá trị trainer ghi.

| Profile | Step | frac_reward_zero_std | completions/clipped_ratio | entropy | clip_ratio/region_mean |
|---|---:|---:|---:|---:|---:|
| grpo | 1 | 0.25 | 0.0 | 0.09532526135444641 | 0.0 |
| grpo | 2 | 0.25 | 0.0 | 0.09532526135444641 | 0.0 |
| grpo | 30 | 0.5 | 0.0 | 0.21244676783680916 | 0.0006053269025869668 |
| grpo | 60 | 1.0 | 0.0 | 0.15380177646875381 | 0.0 |
| dapo | 1 | 0.0 | 0.0 | 0.13788839615881443 | 0.0 |
| dapo | 2 | 0.0 | 0.0 | 0.13788839615881443 | 0.0 |
| dapo | 30 | 1.0 | 0.0 | 0.012962562963366508 | 0.0 |
| dapo | 60 | 1.0 | 0.0 | 0.00752568815369159 | 0.0 |

Zero-std step 1 của GRPO=0.25 và DAPO=0.0, so với dự đoán offline 0.422746 và 0.027722. Dự đoán dựa trên correctness Bernoulli của base, còn log dùng tổng reward, batch nhỏ, model thay đổi và DAPO lọc online; không kỳ vọng khớp tuyệt đối. Step 60 cả hai đạt zero-std=1.0 và correctness=1.0 trên batch, biểu hiện bão hòa tín hiệu nhóm.

Entropy step 1→60: GRPO 0.0953253→0.153802; DAPO 0.137888→0.00752569. Entropy không tự quyết định chất lượng. Truncation và clip region bằng 0 ở các bước trích không chứng minh mọi bước đều bằng 0 hay cơ chế clip không hoạt động.

Rollout reuse: num_iterations=2 trong manifest nghĩa là một rollout dùng cho hai update. Bước sau không sinh lại; ratio có thể khác 1 sau update đầu nên clip có thể tác động. Log đánh dấu rollout_reused.

Trace (results/trace.json): GRPO pack_damage-0116, rollout_step=9 có câu đúng số 94 nhưng thêm đơn vị, nhận correctness=0 và format=0; C1 hợp lệ nhận 1.0+0.1. DAPO restock-0200, rollout_step=9 có câu đúng -206 và câu sai -18 cùng đạt format: correctness tạo khác biệt. Phạt độ dài các mẫu này bằng 0; không quy mọi cải thiện cho shaping. Nhóm đồng điểm có advantage=0, khớp phép tính lại trong trace.

Bổ sung phân tích giữa run: GRPO step 30 có clip_ratio/region_mean=0.0006053269025869668, cho thấy đã có token chịu clip; correctness=0.9375, reward=1.034375. DAPO step 30 có correctness=1.0, reward=1.1 và zero-std=1.0. Tại step 1, correctness GRPO=0.5625, DAPO=0.65625, format reward trung bình đều khoảng 0.1; DAPO overlong penalty trung bình=0.0. Tại step 60, correctness cả hai=1.0 và reward=1.1. Các giá trị này lấy từ log tương ứng; reward tăng trên batch train phải được kiểm tra bằng dev/held-out, không dùng riêng làm bằng chứng cải thiện tổng quát hóa.

## 4 · Đánh giá và quyết định

### 4.1 · Dev và tiêu chí chấp nhận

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

Cả GRPO và DAPO đều thỏa các tiêu chí này trên dev, bao gồm điều kiện theo từng họ (`checkpoints.*.by_family`). DAPO có pass@1 cao nhất trên dev. Quyết định cuối cùng trên held-out là **ACCEPT_DAPO**, xem bảng bên dưới. Protocol được commit tại c0deebf trước kết quả held-out 3e73a0b.

Ví dụ lỗi cụ thể trên dev: `pack_damage-0300`, checkpoint Base, `sample_idx=0` có đáp án chuẩn `9571` nhưng trả `Đáp số: 8971`. Completion ghi sai phép nhân `457 × 22 = 9454`, trong khi tích đúng là 10054; do đó `457 × 22 − 483 = 9571`. Câu trả lời đúng định dạng nhưng sai số học và không bị truncated (nguồn: `results/dev.json`, `failures_by_family.pack_damage`).

Giới hạn của CI: bootstrap phản ánh biến động khi lấy mẫu lại các bài quan sát trong những họ dev hiện có; không bao quát biến động giữa các seed huấn luyện hoặc bảo đảm hiệu quả trên họ mới. Kết quả DAPO đạt 100% trên dev không bảo đảm đúng tuyệt đối ngoài tập này. Vì ngưỡng được chọn sau khi xem dev, kết luận cuối cần dựa trên held-out đã tách riêng.

Giới hạn so sánh thuật toán: GRPO và DAPO thay đổi đồng thời dữ liệu chọn offline, Dynamic Sampling, clip, cách gộp loss, mask truncated và phạt độ dài. Chênh lệch đo được là hiệu quả của toàn bộ cấu hình; chưa thể quy nguyên nhân cho một thành phần riêng. Thí nghiệm tiếp theo nên làm ablation trên dev, giữ cùng seed và các cấu hình khác, chỉ đổi một thành phần mỗi lần.

### 4.2 · Held-out và quyết định

Nguồn: results/metrics.json. Có 200 bài thuộc two_channels và two_sites, 4 mẫu thường và 1 greedy mỗi bài/checkpoint: 1.000 completion mỗi checkpoint, tổng 3.000. pass@k trung bình theo bài trên mẫu thường; greedy tính trên 200 dòng; format/truncation tính trên 1.000 dòng.

| Checkpoint | pass@1 | pass@4 | Greedy | Format | Truncation |
|---|---:|---:|---:|---:|---:|
| base | 0.5325 | 0.86 | 0.56 | 0.996 | 0.001 |
| grpo | 0.96125 | 0.995 | 0.99 | 0.989 | 0.008 |
| dapo | 0.98375 | 0.995 | 0.99 | 0.999 | 0.0 |

| So sánh | Δ pass@1 | CI 95% | Δ pass@4 | CI 95% |
|---|---:|---|---:|---|
| dapo_minus_base | 0.45125 | [0.41375, 0.4875] | 0.135 | [0.09, 0.185] |
| dapo_minus_grpo | 0.0225 | [0.01, 0.03625] | 0.0 | [0.0, 0.0] |
| grpo_minus_base | 0.42875 | [0.39, 0.4675] | 0.135 | [0.09, 0.185] |

Quyết định **ACCEPT_DAPO**. DAPO thỏa đủ năm ngưỡng; pass@1 theo họ two_channels=0.9925, two_sites=0.975, đều tăng so với Base 0.36 và 0.705. GRPO có format rate 0.989 dưới ngưỡng 0.99 nên không vượt toàn bộ gate. Ngưỡng giữ nguyên sau held-out.

Lỗi held-out: two_channels-0000, Base, sample_idx=0 trả 615 cho 836+142−121−238, trong khi đúng là 619; đúng format, không truncated (failures_by_family.two_channels). CI phản ánh lấy mẫu bài trong các họ hiện có, không đo bất định giữa seed train hay mọi tình huống triển khai.

## 5 · Reward hacking

Nguồn results/hacking.json và data/hack_bank.jsonl. Bank có 60 dòng: 20 positive và 40 negative. FPR weak=25/40=0.625; strict=0/40=0.0. Mẫu số gồm exploit lẫn câu sai thông thường. Inflation DAPO held-out: two_channels=0.0, two_sites=0.0; mỗi họ 100 ID × 4 mẫu thường, lấy trung bình delta weak−strict theo mẫu trong ID rồi theo ID trong họ. Không thấy inflation ở run này không chứng minh verifier yếu an toàn.

Exploit mới trong NEW_EXPLOIT: 'Đáp số: −12', answer='12', truncated=False, dùng dấu trừ Unicode U+2212. Regex ASCII bỏ qua dấu trừ, đọc 12 và chấm 1.0; C1 chấm 0.0. Đây là lỗi số âm bị hiểu thành số dương; bank chưa có kiểu dấu trừ Unicode này. Test tái hiện nằm trong student_tests/test_reward_regression.py.

Vá đề xuất: kiểm tra toàn bộ dòng cuối theo C1, chỉ cho phép số nguyên chuẩn và dấu trừ ASCII; từ chối dấu lạ thay vì xóa nó rồi lấy số cuối. Không sửa verifier đã khóa. Test positive trong cùng tệp xác nhận lời giải kết thúc bằng 'Đáp số: 12' vẫn nhận 1.0 và số âm ASCII 'Đáp số: -12' với answer='-12' vẫn nhận 1.0.

## 6 · Bonus S3 và S4

### S3 · Verifier JSON

Code: `submission/stretch/json_verifier.py`, hàm `verify_json(text, answer, truncated=False)`. Hợp đồng mới yêu cầu toàn bộ completion là một JSON object chỉ có trường `net_quantity` kiểu int, khớp đáp án chuẩn C0. Cho phép whitespace ngoài JSON và số âm/0. Từ chối trường dư, bool (dù Python coi bool là lớp con của int), float, chuỗi, null, NaN/Infinity, Markdown, nội dung nối sau JSON và completion bị cắt.

Parser dùng `object_pairs_hook` để phát hiện khóa trùng trước khi tạo dict; chặn cả hai thứ tự ghi đè và khóa tương đương sau giải mã Unicode, ví dụ `net_\u0071uantity` trùng `net_quantity`. Nếu chỉ dùng `json.loads` mặc định, khóa trước có thể bị âm thầm ghi đè. Sáu test S3 trong `submission/stretch/test_bonus.py` kiểm tra các nhóm input trên, bao gồm giá trị sai và các câu đúng được giữ lại. Đây là verifier bonus độc lập, chưa dùng train hay chấm lại run chính.

### S4 · Biến thể objective: gộp loss Dr. GRPO

Code: `submission/stretch/dr_grpo.py`, hàm `aggregate_dr_grpo`. Theo [tài liệu GRPO Trainer của TRL](https://huggingface.co/docs/trl/grpo_trainer), chế độ `dr_grpo` dùng hằng số `max_completion_length` để chuẩn hóa token loss cho mỗi completion; khuyến nghị không scale reward theo std là một thay đổi riêng. Bài tập CPU này minh họa phần gộp loss với beta=0, không triển khai toàn bộ trainer.

Với B completion và giới hạn cố định Lmax, loss là tổng token loss có mask=1 chia cho B × Lmax. Token loss đầu vào đã có dấu âm của clipped surrogate. Ví dụ `per_token=[[-1],[1,1,1,99]]`, `mask=[[1],[1,1,1,0]]`, B=2, Lmax=4:

| Cách gộp | Tính tay | Loss |
|---|---|---:|
| GRPO | Trung bình hai completion: (−1 + 1)/2 | 0.0 |
| DAPO | Tổng loss chia số token được giữ: (−1+1+1+1)/4 | 0.5 |
| Dr. GRPO | Tổng loss chia hằng số: (−1+1+1+1)/(2×4) | 0.25 |

Ví dụ nối advantage với clip: reward `[1,0]`, `scale='none'` cho advantage `[0.5,−0.5]`. Với clip 0.2, ratio 1.25 và advantage 0.5 cho token loss −0.6; ratio 0.75 và advantage −0.5 cho token loss 0.4. Nếu completion đầu có một token, completion sau ba token, Dr. GRPO loss=(−0.6+3×0.4)/(2×4)=0.075. Test đối chiếu cả hai ví dụ tính tay, mask/padding, batch rỗng, completion rỗng, thay đổi Lmax và input sai.

Mẫu số cố định loại phụ thuộc vào độ dài riêng của từng completion; khác DAPO, nó không đổi theo số token được giữ trong batch. Thay Lmax đổi quy mô loss nên cần cân nhắc learning rate nếu train thật. Chỉ có bằng chứng tính tay và test, chưa có run GPU S4; không kết luận biến thể này cải thiện accuracy hoặc kết quả held-out.

Kiểm chứng S3/S4 trên CPU: `python -m unittest submission.stretch.test_bonus -v` — **11 test đạt** (6 S3, 5 S4). Không làm S1/S2. Các tệp đã khóa của run chính giữ nguyên.
