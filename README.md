# fp8proto — CPU 向け OCP FP8 (E4M3 / E5M2) SIMD カーネル試作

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
const fp8_backend *be = fp8_backend_best();   // 環境変数 FP8_BACKEND=scalar|avx2|avx512|neon で上書き可
be->to_f32 (FP8_E4M3, src, dst_f32, n);
be->to_bf16(FP8_E4M3, src, dst_bf16, n);       // FP8→BF16 は両形式とも厳密
be->from_f32(FP8_E4M3, src_f32, dst, n, /*saturate=*/1);
float d = be->dot(FP8_E4M3, a, FP8_E4M3, b, n);
be->gemm_nt(FP8_E4M3, FP8_E5M2, M, N, K, alpha, A, lda, B, ldb, C, ldc); // C = alpha·A·Bᵀ (FP32)
```
A と B の形式は別々に指定可（例: 重み E4M3 × 勾配 E5M2）。`alpha` にテンソル単位のスケール (scale_a·scale_b) を入れる想定。

## 実装
| バックエンド | FP8→BF16/FP32 | FP32→FP8 | dot / GEMM |
|---|---|---|---|
| scalar | 256 エントリ LUT | 整数演算の参照実装 | LUT + FP32 の素朴なループ（"純ソフトエミュ" の基準） |
| avx2 (+FMA, F16C) | FP16 へビット配置して VCVTPH2PS（E5M2 は FP16 の上位バイトそのもの、E4M3 は 2^8 倍＋NaN 補正） | 整数 RNE（正規数域）＋ FP 加算マジック（サブノーマル域、HW の RNE を利用） | FP32 FMA。GEMM は 6×16 マイクロカーネル |
| avx512 (F/BW/VL+VBMI+BF16) | **VPERMI2B による 128 エントリのレジスタ内テーブル引き**（BF16 の下位/上位バイト表を zmm 4 本に保持、1 命令で 64 個）。符号は OR、BF16→FP32 はシフト | 同上（VADDPS{rn-sae} で丸めモード明示） | **VDPBF16PS**（積は厳密、FP32 累算）。GEMM は K ペアインタリーブのパネル＋8×32 マイクロカーネル |
| neon (AArch64) | **TBL/TBX** で 128 エントリ表（4 レジスタ表 ×2）、ZIP で BF16、SHLL #16 で FP32 | 同上 | FP32 FMA。GEMM は 8×8 マイクロカーネル |
| neon_bf16 (AArch64 + FEAT_BF16) | 同上 | 同上 | **BFDOT**（VDPBF16PS の Arm 版）。GEMM は K ペアパネル＋8×8 BFDOT カーネル。実行時検出（Linux: HWCAP2_BF16、macOS: hw.optional.arm.FEAT_BF16）なので同じバイナリが T2A (N1) でも動く。C4A (Neoverse V2)、Apple M2 以降で有効 |

全バックエンド共通で、M ≤ 24 の GEMM（LLM のトークン生成のような GEMV 的形状）は B をパックせず、
B の行を L1 上で BF16/FP32 に展開して A の全行で再利用する経路に切り替えます。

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

### 結果
- x86 (Xeon, AVX-512 VBMI/BF16 あり): scalar / avx2 / avx512 すべて全数で一致 → `results_test_x86.txt`
- NEON: qemu-aarch64 上で全数一致 → `results_test_neon_qemu.txt`（実機 Mac での確認はこれから）
- neon_bf16: qemu-aarch64 -cpu max で間引きテスト一致（エンコードは neon と共通コード）。-cpu neoverse-n1 では正しく無効化されることも確認
- GEMM / dot の最大相対誤差（|誤差| / Σ|a·b|）: 4.7e-7 以下

## ベンチマーク（単一スレッド、共有 VM の Xeon 2.3GHz、E4M3）
共有 VM のため実行ごとに ±30% 程度ぶれます。下表は静かなときの 1 回分、`results_bench_x86.txt` は別の 1 回分です（倍率は scalar 比）。

| | fp8→f32 | fp8→bf16 | f32→fp8 | dot |
|---|---|---|---|---|
| scalar (Gelem/s) | 3.6 | 3.6 | 0.53 | 1.9 |
| avx2 | 5.6 (×2) | 4.8 (×1.3) | 2.7 (×5) | 2.7 (×1.4) |
| avx512 | 8.6 (×2) | 17.9 (×5) | 4.5 (×9) | 14.4 (×7) |

| GEMM GFLOP/s（パック込み） | scalar | avx2 | avx512 |
|---|---|---|---|
| 256×256×256 | 4.0 | 73 (×18) | 100 (×25) |
| 512×512×512 | 3.8 | 64 (×17) | 92 (×24) |
| 1024×1024×1024 | 2.9 | 65 (×22) | 95 (×33) |
| 1×4096×4096 (GEMV) | 3.1 | 4.1 (×1.3) | 12 (×4) |
| 16×4096×4096 | 2.6 | 23 (×9) | 40 (×15) |

## GCP 実機ベンチ（`gcp/run_gcp_bench.sh`）
自分の gcloud 認証で実行します。C4A (Axion) / T2A (Ampere Altra) / C4 (Xeon) を 1 台ずつ並列に作成し、
ソースを転送、ビルド、全数テスト、ベンチ ×2 を実行して `gcp_results/<日時>/<機種>/` に回収、最後に必ず削除します。
```sh
ESTIMATE_ONLY=1 ./gcp/run_gcp_bench.sh       # 見積もりだけ
PROJECT=my-proj ./gcp/run_gcp_bench.sh       # 実行（既定 us-central1、オンデマンド、全数テスト）
PROJECT=my-proj SPOT=1 MACHINES="c4a c4" ./gcp/run_gcp_bench.sh
```
- 安全策: trap で終了時/エラー時/Ctrl-C 時に削除。加えて `--max-run-duration 60m --instance-termination-action DELETE` で GCP 側でも 60 分後に自動削除。ラベル `purpose=fp8bench` 付き。
- リージョン: T2A は us-central1 / europe-west4 / asia-southeast1 のみなので、3 機種そろえるなら既定の us-central1 が無難。ゾーンは提供ゾーンから自動選択（`ZONE_T2A=...` などで固定可）。
- クォータ: 新しいプロジェクトでは機種別 CPU クォータ（T2A_CPUS / C4A_CPUS / C4_CPUS など）が足りないことがあります。失敗した機種だけログに出て、ほかは続行します。
- C4 / C4A は Hyperdisk のみ対応なのでブートディスクは hyperdisk-balanced、T2A は pd-balanced。
- 外部 IP を禁止する組織ポリシーがある場合は `USE_IAP=1`（IAP 経由 SSH。ファイアウォールで 35.235.240.0/20 からの 22 番許可が必要）。

## わかったことと次の一手
- AVX-512 の VPERMI2B テーブル引き＋VDPBF16PS の組み合わせが最も効く（dot ×7、GEMM ×25〜33）。
- fp8→f32 は出力が 4 倍に膨らみストア帯域で頭打ち。GEMM では展開結果をメモリに書かず、レジスタ内で BF16 のまま積和に流すのが重要。
- AVX2 のデコードは 16 要素あたり命令数が多く、dot ではほぼ伸びない。AVX2 機では GEMM（パックで変換コストを償却）以外は効果が薄い。
- GEMV（M=1）は現状 B 行を一旦バッファに展開している。dot のようにレジスタ内展開で融合すれば約 2 倍見込み。
- 次の候補: 重みの事前パック API、マルチスレッド化、AMX-BF16（このマシンにもある）、Apple Silicon の BFDOT/BFMMLA・SME、
  ネイティブ FP8 (Armv9.5 FDOT/FMLALB、AVX10.2) バックエンド、ReLU 用の符号なし形式。
