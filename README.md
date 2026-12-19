# spancompiler-lab

Mô phỏng đồ chơi của **tái dùng KV cache không phụ thuộc vị trí
(position-independent KV cache reuse)** và trình biên dịch span
(arXiv:2612.28635, *A Compiler for Position-independent KV Cache Reuse*,
nộp 17/12/2026).

Ý tưởng của bài báo: prefix KV cache chỉ tái dùng được khi ngữ cảnh mới là
phần mở rộng dần của một tiền tố cũ — đúng với chatbot, sai với workload
agent hiện đại có phụ thuộc dữ liệu phức tạp (tài liệu dùng chung xuất hiện
ở vị trí khác nhau, nhánh, vòng lặp). Thế hệ mô hình mới cho phép tái dùng
KV của một *span* bất kể nó nằm ở đâu trong ngữ cảnh. Bài báo xây ngôn ngữ
hình thức cho chương trình gọi LM, lý thuyết suy luận tượng trưng + cận tài
nguyên, và JIT compiler SpanCompiler. Tác giả công bố (chưa tự tái lập ở
đây): trên 111 chương trình, tối ưu bộ nhớ giảm peak device memory 27%
trung bình nhân ở 1,25× latency; tối ưu latency đạt 0,96× chương trình gốc
không rewrite.

## Mô hình ở đây

Python thuần. Chương trình là DAG các lần gọi LM; mỗi lần gọi đọc ngữ cảnh
gồm các span (system prompt, tài liệu, output trước) có độ dài token.
Hai substrate: **prefix cache** (radix tree LRU trên dãy span, chỉ tái dùng
tiền tố chung dài nhất) và **span cache** (cache nguyên span theo dung
lượng token, eviction LRU/FIFO/largest/density/Belady). "Compiler" được
đổi thứ tự các call độc lập, chọn evict/recompute (rematerialisation),
chia nhỏ span, và ở chế độ JIT quyết định sau khi biết nhánh đã đi.
Oracle chính xác: DP trên trạng thái resident-set cho dãy cố định, và DP
(done-set × resident-set) cho lịch + evict chung trên DAG nhỏ. Cận dưới:
mọi span phân biệt (không phải output sinh ra) phải prefill ít nhất một
lần; peak ít nhất bằng ngữ cảnh lớn nhất. Chi phí: token prefill (tuyến
tính hoặc bậc hai theo vị trí attention), peak resident, và lỗi chất lượng
khi span tái dùng có hàng xóm khác lúc nó được tính (substrate thật chỉ
xấp xỉ position independence).

Số dưới đây là số mô phỏng đồ chơi, không phải số của bài báo.

## Phát hiện chính

- **Prefix cache sụp vì thứ tự/tập con, không cần "ngoài tiền tố".**
  Chương trình shared 16 call: span cache đạt cận unique 4.800 token
  prefill, prefix cache 16.800 ngay cả khi dung lượng vô hạn. Ngay cả khi
  tỉ lệ non-prefix = 0 (span dùng chung luôn đứng đầu ngữ cảnh), prefix
  vẫn tốn 12.000 so 4.800 (2,5×) vì mỗi call chọn tập con/thứ tự span
  khác nhau nên tiền tố chung gãy ở span thứ hai. Non-prefix 0→1 chỉ đẩy
  prefix 12.000→18.933. Chatbot thuần thì prefix = span = unique 2.220;
  agent loop (doc xoay vòng giữa ngữ cảnh) prefix 20.795 so span 3.300 ở
  dung lượng vô hạn, cap 2.000 thì 28.805 so 11.092.
- **Dưới ngưỡng một ngữ cảnh, mọi chính sách evict bằng nhau.** Cap 1.200
  (dưới context điển hình): LRU/FIFO/largest/density/Belady/exact đều
  11.250 — context bị ghim chiếm hết, không còn quyết định nào để tối ưu.
  Trên ngưỡng đó, density (độ dài / khoảng cách tới lần dùng sau) khớp
  Belady và exact tới cap 3.200, LRU thua dần (cap 2.400: 10.400 so
  8.950), FIFO tệ nhất ở cap lớn (4.500: 7.500 so 5.400 — nó evict span
  dùng chung cũ nhất trước), largest-first luôn tệ nhất nhóm span.
- **Giá trị của việc đổi lịch tỉ lệ với độ song song, và heuristic
  shared-first có thể gây hại.** Cap chặt: exact schedule prefill giảm
  3.030 (width 1) → 2.790 (width 8) trong khi thứ tự gốc đứng ~3.300.
  Greedy "ưu tiên call có nhiều span resident" tệ hơn cả thứ tự gốc ở
  width 1 (3.480 so 3.390) và chỉ thắng ở width 8 (3.210). Peak bị ghim
  bởi context + output (~1.730) ở mọi lịch — đổi lịch cắt prefill chứ
  không cắt peak trong chế độ này.
- **Đường Pareto peak–prefill dốc hơn con số của bài báo khi chương trình
  bị xích.** Call nối chuỗi, mỗi call dùng 2/8 span dùng chung: peak =
  1,0× context lớn nhất thì prefill 2,00× cận unique; 1,5× → 1,55×;
  2,2× → 1,30×; 3,0× → 1,06×. Cắt peak 27% từ điểm tối ưu latency tốn
  1,465× prefill trong đồ chơi (bài báo 1,25× latency trên chương trình
  thật có tự do rewrite/đổi lịch); trong ngân sách 1,25× prefill chỉ cắt
  được 13,3% peak. Đánh đổi rẻ hay đắt do tự do lịch của chương trình
  quyết định, không phải hằng số của substrate.
- **Cận tượng trưng lỏng gấp đôi khi có nhánh; JIT thu hồi một phần.**
  Chương trình hai nhánh: cận peak tượng trưng (hợp cả hai nhánh) 3.200
  so live peak thật 1.575 (2,05×). Prefill cap 1.600: lịch tĩnh + LRU
  2.414, JIT exact (biết nhánh đã đi) 2.171 (−10%).
- **Chia span: bước nhảy đầu tiên là tất cả.** Call dùng cửa sổ 400 token
  không căn lưới của tài liệu 1.600: span nguyên tốn 7.700 prefill,
  block 400 còn 3.700, block 25 chỉ còn 3.612 nhưng peak + metadata
  (8 token/block) tăng 3.732 → 4.124. Block thô cỡ cửa sổ dùng điển hình
  đã lấy gần hết lợi ích; mịn hơn chỉ trả metadata.
- **Lỗi lệch hàng xóm không sửa rẻ được.** Không bao giờ recompute:
  prefill 4.800, lỗi chất lượng tích luỹ 8.907 (đơn vị đồ chơi). Ngưỡng
  recompute 0,55: prefill 15.533 (3,2×) mới cắt lỗi xuống 1.450 (−84%);
  ngưỡng 0,35 là recompute toàn bộ. Vì lệch hàng xóm lan khắp nơi trong
  workload shared, chọn lọc theo ngưỡng gần như không có vùng rẻ — hoặc
  substrate phải thật sự position-independent, hoặc trả gần đủ giá
  recompute.
- **Attention bậc hai khuếch đại giá trị tái dùng.** Agent loop cap 3.000:
  tỉ số prefill prefix/span tăng 3,48 (tuyến tính) → 5,48 (quad = 4) vì
  phần suffix bị miss của prefix cache nằm ở vị trí cao, nơi mỗi token
  prefill đắt nhất.
- **Đuôi nặng độ dài span mở khoảng cách tới oracle.** Spread lognormal
  0: density = Belady = exact 4.960. Spread 1,5: exact 7.572, Belady
  7.606, density 7.677, LRU 7.839, largest 8.447 — evict theo kích thước
  thuần là chính sách tệ nhất ở mọi spread.
- **Span cache cũng thrash khi lịch sử vượt dung lượng.** Agent loop cap
  3.000 cố định: unique đứng 3.300 nhưng span prefill tăng 2.862 (4 bước)
  → 39.050 (64 bước) vì context lịch sử bị ghim vượt cap; prefix cùng lúc
  292.322 (7,5× span). Position independence không cứu được chương trình
  mà một ngữ cảnh đơn lẻ đã lớn hơn cache.
- **Offload rẻ hơn recompute nhiều.** Cap 1.600: 1.967 token phải tính
  lại trên cận unique; nếu evict xuống CPU và nạp lại ở 0,1× chi phí
  prefill, prefill hiệu dụng còn 0,738× so recompute (0,05× → 0,724×).
- **Khoảng trống tối ưu của compiler lớn khi cap chặt, nhưng heuristic
  ngây thơ bỏ phí.** 40 DAG ngẫu nhiên cap 1.100: greedy + Belady regret
  trung bình 37,4% so exact joint (tối ưu 1/40), thứ tự gốc + LRU 50,5%.
  Đảo ngược con số latency của bài báo: exact/as-written = 0,856 trung
  bình (bài báo 0,96×) — đồ chơi cap chặt hơn nên headroom lớn hơn;
  span/prefix ≤ 0,404 ngay cả khi non-prefix = 0.

## Chạy

```bash
python3 -m unittest discover -s tests -v
python3 benchmarks/bench_spancompiler.py
```

20 test, benchmark 14 bảng ~4 giây. Không phụ thuộc ngoài thư viện chuẩn.

## Giới hạn

Span là đơn vị nguyên tử (trừ bảng chia block), chi phí prefill tuyến
tính/bậc hai đơn giản hoá, không mô hình decode/KV theo lớp, lỗi lệch hàng
xóm là mô hình tuyến tính tự chế, oracle DP chỉ chạy được DAG nhỏ, và
prefix cache evict lá LRU có bảo vệ path vừa nạp. Kết luận định tính
(thứ tự/tập con gãy prefix, ngưỡng một-context, Pareto phụ thuộc tự do
lịch, JIT thu hồi độ lỏng của cận) bền hơn các con số tuyệt đối.

---

*English summary: a pure-Python toy simulation of position-independent
KV-cache reuse (arXiv:2612.28635). Programs are DAGs of LM calls over
shared spans; a prefix (radix) cache is compared against a whole-span
cache with pluggable eviction, exact DP oracles for scheduling+eviction,
and a peak/prefill Pareto frontier. Prefix caching collapses from subset/
order variation alone (2.5x the span cache even with zero non-prefix
sharing), all eviction policies coincide below one-context capacity,
density eviction tracks Belady/exact, cutting peak 27% costs 1.47x
prefill in chained programs (vs the paper's 1.25x latency on real
programs with rewrite freedom), symbolic branch bounds are 2.05x loose
with JIT recovering ~10% prefill, coarse span splitting captures nearly
all reuse benefit, neighbour-mismatch quality cannot be bought back
cheaply by selective recompute, and quadratic attention amplifies the
value of reuse (prefix/span ratio 3.5x -> 5.5x).*
