# fp8simd — CPU 向け OCP FP8 (E4M3 / E5M2) SIMD カーネル

MIT License。変更履歴とバージョンごとのベンチ結果は [CHANGELOG.md](CHANGELOG.md) と `benchmarks/` にあります。

FP8 で格納し、SIMD で BF16/FP32 に展開して高速積和する、という方針の試作です。
バックエンドは関数テーブルなので、将来のネイティブ FP8 命令 (Armv9.5 FP8 / AVX10.2) を
別バックエンドとして差し込めます。

## 形式と丸め
| | E4M3 | E5M2 |
|---|---|---|
| bias | 7 | 15 |
| 最大値 | 448 (0x7E) | 57344 (0x7B) |
| 最小サブノーマル | 2^-9 | 2^-16 |
| Inf | なし | S.11111.00 |
| NaN | S.1111.111 のみ | S.11111.{01,10,11} |

- FP32→FP8 は最近接偶数丸め (RNE)。
- `saturate=0`: オーバーフロー/±Inf → E4M3 は NaN、E5M2 は Inf。
- `saturate=1`: オーバーフロー/±Inf → ±最大有限値（NVIDIA/PyTorch の satfinite 相当）。
- NaN 入力は符号を保ったまま 0x7F|s。NaN のペイロードは規定しない（テストでも NaN 性と符号のみ比較）。

## API（`src/fp8.h`）
```c
const fp8_backend *be = fp8_backend_best();   // 環境変数 FP8_BACKEND=scalar|avx2|avx512|neon|neon_bf16 で上書き可
fp8_set_num_threads(8);                        // GEMM のスレッド数（既定は環境変数 FP8_THREADS、なければ 1。"all" で全コア）
be->to_f32 (FP8_E4M3, src, dst_f32, n);
be->to_bf16(FP8_E4M3, src, dst_bf16, n);       // FP8→BF16 は両形式とも厳密
be->from_f32(FP8_E4M3, src_f32, dst, n, /*saturate=*/1);
float d = be->dot(FP8_E4M3, a, FP8_E4M3, b, n);
be->gemm_nt(FP8_E4M3, FP8_E5M2, M, N, K, alpha, A, lda, B, ldb, C, ldc); // C = alpha·A·Bᵀ (FP32)
```
重み（B）を何度も使う場合は事前パックすると速くなります：
```c
fp8_packed_b *W = fp8_pack_b(be, FP8_E4M3, N, K, B, ldb, FP8_PACK_GEMM); // FP8_PACK_GEMM: 大きい M 用のパネルも保持（+2〜4 バイト/重み）
fp8_gemm_packed(FP8_E4M3, M, A, lda, W, alpha, C, ldc);                  // 何度でも
fp8_packed_free(W);
```
フラグ 0 なら FP8 のまま（1 バイト/重み）で、GEMV 向けの 0 詰めと NaN フラグだけを持ちます。

A と B の形式は別々に指定可（例: 重み E4M3 × 勾配 E5M2）。`alpha` にテンソル単位のスケール (scale_a·scale_b) を入れる想定。

## 実装
| バックエンド | FP8→BF16/FP32 | FP32→FP8 | dot / GEMM |
|---|---|---|---|
| scalar | 256 エントリ LUT | 整数演算の参照実装 | LUT + FP32 の素朴なループ（"純ソフトエミュ" の基準） |
| avx2 (+FMA, F16C) | FP16 へビット配置して VCVTPH2PS（E5M2 は FP16 の上位バイトそのもの、E4M3 は 2^8 倍＋NaN 補正） | 整数 RNE（正規数域）＋ FP 加算マジック（サブノーマル域、HW の RNE を利用） | FP32 FMA。GEMM は 6×16 マイクロカーネル |
| avx512 (F/BW/VL+VBMI+BF16) | **VPERMI2B による 128 エントリのレジスタ内テーブル引き**（BF16 の下位/上位バイト表を zmm 4 本に保持、1 命令で 64 個）。符号は OR、BF16→FP32 はシフト | 同上（VADDPS{rn-sae} で丸めモード明示） | **VDPBF16PS**（積は厳密、FP32 累算）。GEMM は K ペアインタリーブのパネル＋8×32 マイクロカーネル（B は 32 行×256 の L1 ブロック単位で使う直前にパック） |
| neon (AArch64) | **TBL/TBX** で 128 エントリ表（4 レジスタ表 ×2）、ZIP で BF16、SHLL #16 で FP32 | 同上 | dot / GEMV: **表を使わない「スケール付き FP16」デコード**（E5M2 は `USHLL #8`、E4M3 は `SSHLL #7` + `BIC` で `s<<15 \| mag<<7` = 値×2^-8、8 要素あたり 1〜2 命令）→ FCVTL → FP32 FMA。GEMM（M>24）は FP32 8×8 カーネル |
| neon_bf16 (AArch64 + BF16 + FHM) | 同上 | 同上 | dot / GEMV: スケール付き FP16 を **FMLAL/FMLAL2** に直接（FP16×FP16→FP32 で積は厳密）。GEMM は K ペアパネル＋ **BFDOT** 8×8。実行時検出（Linux: HWCAP2_BF16+HWCAP_ASIMDFHM、macOS: hw.optional.arm.FEAT_BF16/FEAT_FHM）。C4A (Neoverse V2)、Apple M2 以降で有効 |

M が小さい GEMM（AVX-512 は M ≤ 8、他は M ≤ 24）（LLM のトークン生成のような GEMV 的形状）は B をパックせず、
A の行だけを一度展開して L1 に置き、B は FP8 のまま読んで**レジスタ内で展開して即積和**します（B 2 行 × A 最大 4 行のブロック）。
E4M3 の NaN（S.1111.111）はスケール付き FP16 では有限値になってしまうので、行ごとのバイト走査で検出し、該当する出力を NaN にします。

GEMM は `fp8_set_num_threads()` / `FP8_THREADS` で並列化します（パッキングとタイル計算の両方。小さい問題は自動で少ないスレッド数になります）。

## ビルドと実行
```sh
make            # x86_64 なら AVX2/AVX-512 も同梱し実行時ディスパッチ、arm64 (Apple Silicon 含む) なら NEON
make test       # 全数テスト（TEST_STRIDE=N で 2^32 パターンを N 個おきに間引き）
make bench
```
macOS の Apple clang では OpenMP なしでビルドされ、テストは単一スレッドになります（全数だと数十分かかる可能性があるので、まず `TEST_STRIDE=97 make test` 推奨）。

## テスト内容（`tests/test_fp8.c`）
1. スカラー参照の FP32→FP8 を、ライブラリと独立に書いた「表現可能値の中から最近接を選び、同距離なら偶数コード」オラクルと **全 2^32 ビットパターン × 2 形式 × 2 モード** で照合。
2. 各 SIMD バックエンドを参照実装と照合：デコードは全 256 コード（長さ 1..300、オフセット 0..3 で端数処理も確認、書き込みはみ出しも検査）、エンコードは **全 2^32 パターン × 2 形式 × 2 モード**。
3. dot / GEMM を倍精度の参照と比較（ランダムな有限 FP8、半端なサイズ・lda、形式の混在、alpha）。
4. NaN / Inf（E5M2 の Inf×0 を含む）の伝播を dot・小 M・大 M の各経路で確認。
`FP8_THREADS=4 make test` のようにすると並列 GEMM も同じテストを通ります。

### 結果
バージョンごとに `benchmarks/<version>/` に置いています（テストログ、開発 VM と GCP のベンチ）。

## GCP 実機ベンチ（`gcp/run_gcp_bench.sh`）
自分の gcloud 認証で実行します。C4A (Axion) / T2A (Ampere Altra) / C4 (Xeon) を 1 台ずつ並列に作成し、
ソースを転送、ビルド、全数テスト、ベンチ ×2 を実行して `gcp_results/<日時>/<機種>/` に回収、最後に必ず削除します。
```sh
ESTIMATE_ONLY=1 ./gcp/run_gcp_bench.sh       # 見積もりだけ
PROJECT=my-proj ./gcp/run_gcp_bench.sh       # 実行（既定 us-central1、オンデマンド、全数テスト）
PROJECT=my-proj SPOT=1 MACHINES="c4a c4" ./gcp/run_gcp_bench.sh
```
最新の main を測ってリリースタグも付けるなら（タグ名は `VERSION` から決まり、既にあれば飛ばします）:
```sh
git pull && make tag; SPOT=1 PROJECT=my-proj ./gcp/run_gcp_bench.sh
```
- 安全策: trap で終了時/エラー時/Ctrl-C 時に削除。加えて `--max-run-duration 60m --instance-termination-action DELETE` で GCP 側でも 60 分後に自動削除。ラベル `purpose=fp8bench` 付き。
- リージョン: T2A は us-central1 / europe-west4 / asia-southeast1 のみなので、3 機種そろえるなら既定の us-central1 が無難。ゾーンは提供ゾーンから自動選択（`ZONE_T2A=...` などで固定可）。
- クォータ: 新しいプロジェクトでは機種別 CPU クォータ（T2A_CPUS / C4A_CPUS / C4_CPUS など）が足りないことがあります。失敗した機種だけログに出て、ほかは続行します。
- C4 / C4A は Hyperdisk のみ対応なのでブートディスクは hyperdisk-balanced、T2A は pd-balanced。
- 外部 IP を禁止する組織ポリシーがある場合は `USE_IAP=1`（IAP 経由 SSH。ファイアウォールで 35.235.240.0/20 からの 22 番許可が必要）。

## 次の一手
- 大きい M でも FP8 のままのパネル（カーネル内でデコード）にしてメモリを 1 バイト/重みに保つ
- Arm: BFMMLA / SME（Apple M4、Neoverse V3 以降）での GEMM、x86: AMX-BF16
- ネイティブ FP8（Armv9.5 FDOT/FMLALB、AVX10.2）バックエンド、ReLU 用の符号なし形式
