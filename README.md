# streamfork-lab

Mô phỏng exact (số hữu tỉ `Fraction`, thư viện chuẩn thuần) cơ chế
**phục vụ song song trợ lý video streaming**: mỗi update phải quyết
định im lặng hay trả lời, trả lời rất hiếm nên chi phí chủ yếu là
chờ; monitor nhẹ chấm điểm không decode, chỉ gọi responder đóng băng
khi cần, encode mỗi update một lần vào cache dùng chung mọi request,
mỗi request một nhánh fork riêng — lấy cảm hứng từ paper
*StreamFork: Ultra-Fast Parallel Streaming Video Reasoning*
(arXiv:2612.41453, nộp 24/12/2026, https://arxiv.org/abs/2612.41453).

> **Phạm vi trung thực:** lab này chỉ đọc abstract của paper. Nó
> **không** tái lập 4 benchmark proactive, số giảm 41,4–99,4% lần gọi
> OneStreamer-4B, độ chính xác cảnh báo đầu 50,5%→64,0%, giảm thời
> gian phục vụ 3,53 lần hay monitoring nhanh 8,36 lần ở 16 request
> của tác giả. Lab tự hình thức hoá câu hỏi ở quy mô nhỏ nhất giải
> được exact: **encode dùng chung + fork thắng ở đâu, trần tăng tốc
> nằm ở đâu, và ngưỡng CUSUM canh cảnh báo đầu nên đặt thế nào?**

## Mô hình

- **Chi phí mỗi update** (hiệu chuẩn mặc định): encode `E=8`,
  monitor `M=1`, nhánh fork `F=1/4`, responder `R=40`, tỉ lệ cảnh
  báo `a=1/50` mỗi request mỗi update. Ba kiến trúc: gọi generator
  mọi bước `K(E+R)`; monitor riêng re-encode `K(E+M)+KaR`; encode
  dùng chung + fork `E+K(M+F)+KaR`.
- **CUSUM cảnh báo đầu:** điểm monitor bước +1 với xác suất `p`
  (nhiễu) / `q` (tín hiệu, từ update `tau`), −1 còn lại;
  `S=max(0,S+bước)`, cảnh báo khi `S>=h`. Mọi xác suất/delay tính
  bằng **DP exact trên trạng thái S**, không Monte Carlo. Chi phí
  episode = gọi responder + phạt delay + phạt cảnh báo giả + phạt
  bỏ sót.
- **Fork attention:** trọng số attention hữu tỉ trên cache dùng
  chung + token riêng; nhánh fork so với lượt tách riêng và nhánh
  dùng chung bị nhiễm token của request khác.
- **Cache giới hạn / request lệch pha:** encode trả theo hợp các
  khoảng update; request vào muộn cần ngữ cảnh đã bị evict phải
  re-encode phần tiền tố mất.

## Phát hiện chính (hiệu chuẩn mặc định, exact)

- **Encode dùng chung chỉ thắng từ K=2, và ở K=1 nó thua đúng bằng
  chi phí fork:** K=1 shared 10,05 so separate 9,80 (chênh đúng
  `F=1/4`); hoà vốn K=2 (12,10 so 19,60), K=16 speedup 3,8431,
  K=64 là 4,5057.
- **Trần tăng tốc là Amdahl, không phải số request:** giới hạn
  K→∞ là `(E+M+aR)/(M+F+aR) = 196/41 ≈ 4,7805`. Monitor nặng gấp
  4 (M=4) trần tụt còn 2,5347; encode rẻ (E=2) trần 1,8537; encode
  đắt (E=20) trần 10,6341 — chia sẻ chỉ đáng khi phần dùng chung
  chiếm phần lớn chi phí, và monitor+fork+responder là phần không
  chia được.
- **Độ hiếm cảnh báo quyết định cả hai con số:** a=1/200 tránh
  99,5% lần gọi generator, shared rẻ hơn generator 24,6 lần ở K=16
  và speedup encode-dùng-chung 4,7179; a=1/2 (trả lời không còn
  hiếm) chỉ tránh 50%, tỉ lệ còn 2,207 và speedup tụt 1,3333 vì
  responder — phần không chia sẻ được — nuốt chi phí.
- **Ngưỡng một-bước (h=1) là thảm hoạ cảnh báo giả:** p=1/4,
  tau=20: P(cảnh báo giả trước tín hiệu)=0,9968. CUSUM h=3 cắt còn
  0,2278 với delay kỳ vọng 4,5585 update và chi phí episode thấp
  nhất 53,8737 (h=1: 69,9133); h=8 gần như không cảnh báo giả
  (0,0005) nhưng delay 14,2413 lại đắt hơn. Census 25 ô p×q: h tối
  ưu không bao giờ là 1, nằm 2–6 và tăng theo độ nhiễu p.
- **Episode tuning vỡ dưới dịch chuyển phân phối:** tune h trên
  p=1/10 cho h=2; triển khai ở p=2/5 thì P(cảnh báo giả)=0,9242,
  chi phí 68,1336 so h=5 tối ưu tại chỗ 57,7242 (P giả 0,1916).
  Ngưỡng học trên episode yên tĩnh là ngưỡng sai cho episode ồn.
- **Giá delay và giá cảnh báo giả kéo h ngược nhau:** delay_cost
  0→20 đưa h* 8→1; false_cost 0→300 đưa h* 1→6. Không có ngưỡng
  đúng tuyệt đối, chỉ có ngưỡng đúng theo bảng giá.
- **Fork exact, nhánh dùng chung nhiễm thì không:** nhánh fork bằng
  hệt lượt tách riêng trong số học hữu tỉ ((5/6, 2/3) cả hai);
  để token riêng của request khác lọt vào với trọng số 1/4, 1, 3, 9
  thì độ lệch L1 là 0,06 / 0,2143 / 0,5000 / 0,9000 — độ lệch tăng
  theo trọng số rò, nên tính riêng của nhánh là yêu cầu đúng đắn,
  không phải tối ưu.
- **Request lệch pha ăn mòn chia sẻ:** 16 request cùng bắt đầu,
  mỗi request 60 update: encode hợp 60 so tách riêng 960 (tỉ lệ
  16,0); lệch pha 1 update/request còn 75 (12,8); lệch 5 còn 135
  (7,111). Cache giới hạn 20 update, request vào muộn 40 update
  phải re-encode 20 update tiền tố đã evict; cache 60 thì lag 80
  vẫn mất 20.
- **Chi phí nhánh theo tiền tố là bậc hai nhưng nhỏ ở hiệu chuẩn
  này:** attention nhánh trên cache t update, tổng H=60 K=16 đơn
  vị 1/64 là 457,5 so phần encode tiết kiệm 7.200 cùng khoảng —
  fork rẻ hơn encode tiết kiệm hơn một bậc độ lớn, trừ khi cache
  dài hơn nhiều hoặc đơn vị nhánh lớn hơn.

## Chạy

```bash
python3 -m unittest discover -s tests   # 23 test, ~1 giây
python3 -m benchmarks.run               # 10 bảng, ~1 giây
```

## English summary

Exact rational (`Fraction`, standard library only) simulation of
parallel streaming-video serving, inspired by StreamFork
(arXiv:2612.41453; abstract only — the authors' benchmark numbers
are not reproduced). Three architectures (generator every step /
separate monitors re-encoding / shared encode + private fork
branches), CUSUM first-alert rule analysed by exact DP, rational
fork attention, bounded-cache and staggered-request sharing.
Findings: shared encode loses at K=1 by exactly the fork overhead
and breaks even at K=2; its speedup is Amdahl-capped at 196/41 ≈
4.78 in the default calibration (3.84 at K=16) and collapses when
alerts stop being rare; a one-step alert threshold false-alarms
with probability 0.9968 while CUSUM h=3 cuts it to 0.2278 at the
lowest episode cost; thresholds tuned on quiet episodes break under
noise shift (false-alert 0.9242 deployed); fork branches match
separate passes exactly while a contaminated shared branch deviates
by up to 0.9 L1; staggered request starts erode encode sharing from
16.0x to 7.1x.
