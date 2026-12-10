# IDD Data Profiling, Selection & Harmonization Report

**Project:** M33 — Fine-tune Semantic Segmentation Model  
**Source:** IDD train split | **Target taxonomy:** BDD100K-19, mapping v2  
**Scope:** IDD_B001 (40 samples), IDD_B002 (500 samples)  
**Status:** Descriptive only — Not QC approval.  
**Date:** 2026-12-10

## 1. Executive summary

Mục tiêu của công việc là tìm kiếm, mô tả và chuẩn hóa dữ liệu IDD bổ sung cho bốn class mục tiêu: `traffic_light`, `rider`, `motorcycle`, `bicycle`. Báo cáo cung cấp bằng chứng về độ bao phủ class, mất cân bằng pixel, đặc điểm diện tích class, đồng xuất hiện, hiệu quả lựa chọn mẫu và sự bảo toàn thông tin khi harmonize. Đây là đầu vào cho QC và thiết kế thí nghiệm fine-tune, không phải bằng chứng model đã cải thiện.

- B001: 40/40 valid; pilot kiểm tra pipeline.
- B002: 496 valid, 4 warning, 0 invalid; thống kê bao gồm cả 500 mẫu.
- Quota sampling tăng số ảnh có annotation traffic_light 5.41 lần và bicycle 3.43 lần so với class-blind cùng ngân sách 500 ảnh.
- Dù tăng coverage, traffic_light và bicycle vẫn chỉ chiếm 0.0525% và 0.0782% pixel có nhãn của B002.
- Tất cả mẫu vẫn `unreviewed`, `qc_approved=false`, `training_ready=false`.

## 2. Phương pháp và phạm vi

B001 dùng seed 17; B002 dùng seed 18 và quota tối thiểu 125 ảnh chứa annotation traffic_light, 125 ảnh chứa annotation bicycle. Chỉ sử dụng IDD train; val/test bị chặn theo policy. Pipeline: selection manifest → mapping IDD sang BDD100K-19 → rasterization → resize letterbox 1280×720 → thống kê output mask. Ignore label là 255.

Báo cáo tổng hợp từ README, ba REPORT.md và tài liệu visualize-handoff của gói IDD_SHIP_v1. Không chạy lại pipeline, không kiểm tra độc lập CSV, code, ảnh hoặc mask gốc. Các số liệu dưới đây là số đã được báo cáo, không phải kết quả kiểm định độc lập.

## 3. Class coverage và pixel imbalance

| Target | B001 presence | B002 presence | B002 pixel có nhãn | B002 mean px/ảnh có class | B002 median px/ảnh có class |
|---|---:|---:|---:|---:|---:|
| traffic_light | 10/40 (25%) | 145/500 (29%) | 0.0525% | 1,368.7 | 596 |
| rider | 38/40 (95%) | 470/500 (94%) | 1.2129% | 9,749.9 | 3,079.5 |
| motorcycle | 38/40 (95%) | 483/500 (96.6%) | 1.8469% | 14,447 | 6,511 |
| bicycle | 11/40 (27.5%) | 141/500 (28.2%) | 0.0782% | 2,094.3 | 584 |

Presence là số ảnh có ít nhất một pixel class trong output mask. Pixel share dùng mẫu số là tổng pixel có nhãn, loại ignore 255. Mean/median chỉ tính trên ảnh có class.

**Ý nghĩa:** Coverage đo số cơ hội model gặp class; pixel share đo tỷ trọng giám sát ở cấp pixel. Hai đại lượng không tương đương. Road chiếm 32.2416% pixel có nhãn, vegetation 22.4616%, sky 15.2284%; terrain và train bằng 0 theo output mapping v2 của B002. Không suy diễn rằng hai class này không tồn tại trong toàn bộ IDD.

### Phân bố toàn bộ 19 class — B002

| Class | Presence (%) | Pixel share (%) |
|---|---:|---:|
| road | 98.4 | 32.2416 |
| sidewalk | 51.0 | 1.4902 |
| building | 93.2 | 9.5108 |
| wall | 77.6 | 3.0053 |
| fence | 34.8 | 0.7549 |
| pole | 99.0 | 1.3151 |
| traffic_light | 29.0 | 0.0525 |
| traffic_sign | 43.4 | 0.1135 |
| vegetation | 99.2 | 22.4616 |
| terrain | 0 | 0 |
| sky | 98.6 | 15.2284 |
| person | 77.8 | 0.9037 |
| rider | 94.0 | 1.2129 |
| car | 90.4 | 6.1663 |
| truck | 63.2 | 1.9859 |
| bus | 42.2 | 1.6321 |
| train | 0 | 0 |
| motorcycle | 96.6 | 1.8469 |
| bicycle | 28.2 | 0.0782 |

### Diện tích class và small-object segmentation

Median traffic_light và bicycle tương đương khoảng 0.06% diện tích canvas 1280×720. Mean cao hơn median cho thấy cần quan sát phân bố thay vì chỉ trung bình. Boxplot hỗ trợ nhận diện độ phân tán và các mẫu cực trị. Đây là tổng diện tích class trên mỗi ảnh, không phải kích thước từng instance; chưa đủ để kết luận chính xác về phân bố kích thước vật thể. Team AI có thể dùng kết quả để đặt giả thuyết về input resolution, crop và loss weighting.

## 4. Class co-occurrence

Ma trận số ảnh đồng xuất hiện trong output mask B002:

| Class | traffic_light | rider | motorcycle | bicycle |
|---|---:|---:|---:|---:|
| traffic_light | 145 | 139 | 139 | 22 |
| rider | 139 | 470 | 459 | 135 |
| motorcycle | 139 | 459 | 483 | 133 |
| bicycle | 22 | 135 | 133 | 141 |

459/470 (97.7%) ảnh có rider cũng có motorcycle. Mining một class có thể đồng thời tăng class khác. Đây là tín hiệu cần xem xét contextual bias và đa dạng tổ hợp class, không phải bằng chứng model đã học shortcut. Đồng xuất hiện ở cấp ảnh không xác nhận quan hệ giữa từng instance.

## 5. Hiệu quả target-aware mining

So sánh ở cấp annotation (`matched_classes`), không phải pixel:

| Class | Pool presence | Class-blind (500) | Quota (500) | Quota / class-blind |
|---|---:|---:|---:|---:|
| traffic_light | 7.50% | 27 | 146 | 5.41× |
| rider | 94.92% | 471 | 470 | 1.00× |
| motorcycle | 97.71% | 492 | 483 | 0.98× |
| bicycle | 10.09% | 42 | 144 | 3.43× |

Quota đạt mục tiêu annotation và vẫn đạt ít nhất 125 ảnh có pixel output cho hai class hiếm. Đây là bằng chứng hiệu quả lựa chọn theo coverage trong lần so sánh cụ thể, không chứng minh hiệu quả training hoặc ưu thế trên mọi seed. B002 là tập chọn có chủ đích, không đại diện phân bố tự nhiên IDD và không nên dùng làm tập đánh giá đại diện.

## 6. Harmonization và bảo toàn thông tin

| Class | Intended | Present output | Intended but absent | Objects native | Survived | Lost | Occluded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| traffic_light | 146 | 145 | 1 | 323 | 323 | 0 | 2 |
| rider | 470 | 470 | 0 | 2564 | 2564 | 0 | 4 |
| motorcycle | 483 | 483 | 0 | 2820 | 2816 | 4 | 13 |
| bicycle | 144 | 141 | 3 | 163 | 163 | 0 | 3 |

Giữ nguyên các trường object theo report nguồn; không cộng occluded vào lost hoặc suy diễn chúng là các nhóm loại trừ nhau. Intended vs present kiểm tra mất class ở cấp ảnh; object survival kiểm tra cấp object theo định nghĩa pipeline. Bốn warning `intended_class_lost` được handoff mô tả là polygon bị polygon vẽ sau đè khi rasterize:

| Sample ID | Class |
|---|---|
| 164__377058 | bicycle |
| 48__167027 | bicycle |
| 85__041126 | bicycle |
| 32__463476 | traffic_light |

| Class | Native labeled pixel share | Output labeled pixel share |
|---|---:|---:|
| traffic_light | 0.0549% | 0.0525% |
| rider | 1.1758% | 1.2129% |
| motorcycle | 1.9067% | 1.8469% |
| bicycle | 0.0886% | 0.0782% |

So sánh tỷ trọng trước/sau giúp phát hiện thay đổi phân bố khi resize; không chứng minh bảo toàn từng đường biên. Bicycle giảm khoảng 11.7% tương đối về tỷ trọng pixel có nhãn. README ghi nhận crosscheck rasterizer với label chính thức trên 8 mẫu; báo cáo này không tái thực hiện kiểm tra đó.

## 7. Batch profiling và mở rộng quy mô

| Metric | B001 | B002 |
|---|---:|---:|
| Valid | 40 | 496 |
| Warning | 0 | 4 |
| Invalid | 0 | 0 |
| Padding share of output | 1.6823% | 1.8187% |
| Ignore inside image | 16.0779% | 16.4907% |
| Consistency mismatches | 0 | 0 |
| Median bicycle px/ảnh có class | 2,022 | 584 |
| Median traffic_light px/ảnh có class | 605 | 596 |

Padding và ignore trong ảnh có mẫu số khác nhau, không cộng trực tiếp. Training cần xử lý ignore_index=255 đúng cách. Các tỷ lệ tương đối ổn định khi tăng quy mô nhưng diện tích bicycle điển hình giảm mạnh; pilot không phản ánh đầy đủ batch lớn. Hai batch có chiến lược chọn khác nhau nên đây không phải thí nghiệm đối chứng. Valid là trạng thái validation kỹ thuật, không phải QC approval.

## 8. Giới hạn được thừa nhận và ranh giới phạm vi

Các nội dung sau chưa được chứng minh trong báo cáo. Việc ghi nhận chúng không đồng nghĩa cam kết triển khai trong milestone profiling hiện tại.

| Khoảng trống | Hệ quả | Giai đoạn/đầu mối đề xuất |
|---|---|---|
| Domain gap IDD–BDD100K chưa đo | Không biết khả năng transfer sang BDD | Domain Gap Analysis / AI |
| Chưa phân tầng thời tiết, ánh sáng, scene, instance size | Chưa biết độ đa dạng và coverage theo tình huống | Data mining iteration sau khi có yêu cầu AI |
| Chưa có evidence QC trực quan, near-duplicate/leakage trong report | Chưa đủ điều kiện release | QC/Data owner |
| Chưa có baseline, per-class IoU, confusion, ablation | Không thể kết luận dữ liệu cải thiện model | AI training & evaluation |
| Chưa đánh giá uncertainty/calibration | Không thể dùng confidence làm tiêu chí mining đã kiểm chứng | AI error analysis |
| Chỉ một lần so sánh selection được báo cáo | Chưa biết độ ổn định qua seed | Thí nghiệm selection tiếp theo nếu cần |
| Visualize chưa hoàn tất theo handoff | Thiếu log-scale, so sánh trực tiếp B001/B002, histogram chất lượng và VISUAL_REPORT.md tổng hợp | Visualization follow-up riêng, không chặn việc đọc report hiện tại |

Không mở rộng milestone này sang Domain Adaptation, huấn luyện model, phê duyệt QC hoặc release. Các đề xuất tiếp theo là định hướng phối hợp, chưa phải quyết định được team thông qua.

## 9. Đề xuất feedback loop từ AI cho lần mining tiếp theo

### 9.1. Đo model trước khi yêu cầu thêm dữ liệu

Team AI nên cung cấp baseline trên BDD validation cố định và kết quả sau fine-tune (chỉ dùng batch đã QC). Giữ nguyên split, taxonomy, preprocessing đánh giá và ghi lại model checkpoint, seed, training budget. Test set giữ cho đánh giá cuối, không dùng để chọn mẫu hay điều chỉnh quota.

| Phép đo đề xuất | Câu hỏi trả lời | Chuyển thành yêu cầu mining |
|---|---|---|
| mIoU và per-class IoU trước/sau | Class nào yếu, class nào cải thiện hoặc suy giảm? | Xếp ưu tiên target theo khoảng thiếu hụt và tác động |
| Per-class precision, recall, TP/FP/FN, support | Model bỏ sót hay dự đoán nhầm? | Recall thấp: bổ sung positive khó; precision thấp: bổ sung hard negatives có nhãn đúng |
| Confusion matrix theo GT/prediction | Class nào bị nhầm với class nào? | Mining tình huống phân biệt cặp class hay nhầm, ví dụ rider/person nếu evidence xác nhận |
| IoU/recall theo instance size hoặc class-area bins | Model yếu ở vật thể nhỏ hay lớn? | Quota theo kích thước, không chỉ số ảnh; nếu chỉ có semantic mask thì dùng class-area hoặc connected components như proxy và ghi rõ |
| Metrics theo scene, ánh sáng, thời tiết (nếu có metadata đáng tin) | Lỗi tập trung ở điều kiện nào? | Quota theo class × điều kiện |
| Metrics theo co-occurrence | Model yếu khi thiếu class đi kèm? | Bổ sung tổ hợp ngữ cảnh thiếu, nếu pool có đủ |
| Uncertainty và calibration trên validation | Model có tự tin sai hoặc bất định ở đâu? | Xếp hạng ứng viên theo uncertainty đã kiểm chứng; không coi uncertainty là ground truth lỗi |
| So sánh domain trên các tập đánh giá hợp lệ | IDD có giúp target BDD hay gây negative transfer? | Điều chỉnh tỷ lệ IDD/BDD hoặc ưu tiên nguồn gần target domain |

Mọi slice cần kèm số ảnh, số pixel hoặc instance support; không kết luận mạnh từ slice quá nhỏ. Các ngưỡng size, confidence, IoU và quota phải được thống nhất dựa trên baseline và khả năng pool, không tự đặt thành acceptance criteria ở report này.

### 9.2. Thí nghiệm đo giá trị dữ liệu

Đề xuất các nhánh, tùy tài nguyên và sau QC:

| Run | Training data | Mục đích |
|---|---|---|
| A | BDD baseline | Mốc tham chiếu |
| B | BDD + IDD class-blind | Đo giá trị bổ sung dữ liệu không ưu tiên class |
| C | BDD + IDD quota | Đo giá trị tăng coverage theo target |
| D (optional) | BDD + IDD error-aware mining | Đo giá trị chọn mẫu theo lỗi thực tế |

B/C/D nên dùng cùng ngân sách mẫu bổ sung, cùng checkpoint khởi tạo và protocol huấn luyện/đánh giá; ghi rõ số optimizer steps, sampling ratio, augmentation và seed. Nếu có thể lặp seed, báo mean và độ biến thiên. Đo delta per-class IoU (điểm phần trăm), delta mIoU và regression của non-target classes. Nếu chỉ đủ tài nguyên cho A/C, vẫn đo được tác động tổng hợp của batch quota nhưng không tách riêng lợi ích quota khỏi lợi ích thêm dữ liệu.

### 9.3. Handoff AI → Data: hợp đồng yêu cầu mining đề xuất

Team AI bàn giao `AI_MINING_FEEDBACK.csv` (tên file đề xuất), mỗi dòng là một class × failure slice:

```csv
run_id,eval_split,class_name,failure_type,condition,size_definition,size_bin,support_images,support_pixels,baseline_iou,finetuned_iou,precision,recall,confused_with,priority,requested_min_images,requested_min_pixels,selection_rule,acceptance_metric,evidence_ref
```

Các trường chưa đo để trống hoặc đánh dấu NA, không điền số giả. Kèm model/checkpoint, cấu hình evaluation, định nghĩa slice, confusion matrix và lý do ưu tiên. Data team phản hồi số ứng viên khả dụng, quota khả thi, coverage dự kiến, giới hạn license và các trade-off. AI/Data owner xác nhận mục tiêu trước khi chạy batch tiếp theo.

Ví dụ hướng quyết định (giả thuyết, không phải kết quả model hiện có): nếu traffic_light recall thấp chủ yếu ở vật thể nhỏ, yêu cầu mining thêm traffic_light theo size bins phù hợp thay vì chỉ tăng quota tổng. Nếu bicycle precision thấp do nhầm motorcycle, ưu tiên ngữ cảnh phân biệt và hard negatives. Nếu thêm IDD làm BDD IoU giảm, đánh giá domain gap và tỷ lệ trộn trước khi tăng batch.

### 9.4. Vòng lặp vận hành

```mermaid
flowchart TD
 A[BDD baseline and error analysis] --> B[AI defines failure slices and priorities]
 B --> C[Data checks pool and agrees quotas]
 C --> D[Mining and harmonization]
 D --> E[Profiling and QC gate]
 E --> F[Controlled fine-tuning]
 F --> G[Evaluate delta IoU and regressions]
 G --> B
```

Mục tiêu chuyển từ **class-aware mining** sang **model-error-aware mining**, tối ưu giá trị dữ liệu thay vì chỉ tối đa hóa số ảnh. QC là gate bắt buộc trước training; feedback không thay thế QC.

## 10. Reproducibility và license

Theo README của gói, EULA IDD hạn chế phân phối dữ liệu gốc và bản chỉnh sửa; mỗi thành viên tự đăng ký, chấp nhận license, tải archive và dựng lại batch bằng manifest, mapping, config, script đi kèm. Đối chiếu SHA-256 archive và image/mask với metadata. Chỉ chia sẻ metadata và chart theo policy gói; không đính kèm ảnh, mask, preview hoặc crop IDD. Tuân thủ điều kiện non-commercial và trích dẫn IDD theo README/license. Báo cáo này không xác minh pháp lý độc lập.

## 11. Evidence index

Các đường dẫn sau tính từ root `IDD_SHIP_v1`; đặt báo cáo này ở root nếu muốn dùng cùng gói.

| Nguồn | Nội dung |
|---|---|
| `README.md` | Scope, license, reproduction, status |
| `outputs/reports/IDD_B001/REPORT.md` | Pilot statistics |
| `outputs/reports/IDD_B002/REPORT.md` | Quota batch statistics |
| `outputs/reports/selections_idd_b002_compare/REPORT.md` | Annotation-level selection comparison |

Mỗi thư mục report B001/B002 có `class_pixel_share.png`, `target_presence.png`, `target_pixels_boxplot.png`, `target_cooccurrence.png`. Thư mục selection comparison có `selection_class_images.png`. Các hình là chart mô tả, không phải ảnh IDD. Báo cáo này tham chiếu hình hiện có, không tạo lại hình hoặc xác nhận số trên hình độc lập.

## 12. Kết luận

Milestone cung cấp evidence định lượng về lựa chọn dữ liệu theo target và đặc điểm batch sau harmonize. Kết quả cho thấy tăng coverage chưa giải quyết pixel imbalance, đặc biệt với traffic_light và bicycle. Bước tiếp theo nên là QC và thí nghiệm AI có kiểm soát, sau đó dùng lỗi model trên validation để xác định mục tiêu mining mới. Không tuyên bố batch training-ready hoặc model đã cải thiện khi chưa có evidence tương ứng.
