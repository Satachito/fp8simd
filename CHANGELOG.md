# Changelog

各バージョンのベンチマーク結果は `benchmarks/<version>/` に置いています。
（GFLOP/s は単一スレッド・パッキング込み、倍率はスカラー実装比）

## v0.2.0 — 2026-12-08 (speed-up)
- 修正：静的ライブラリ（libfp8.a）で neon_bf16 がリンクされなかった問題（weak 参照 → 強参照）。C4A / Apple M2 以降で BF16 版が使われるようになる
- Arm dot / GEMV / 小 M GEMM を作り直し：表引きをやめ「スケール付き FP16」デコード（2〜3 命令）にし、
  neon_bf16 では FMLAL/FMLAL2、neon では FCVTL+FMA でレジスタ内で直接積和。E4M3 NaN は行単位の走査で処理
- neon_bf16 の検出条件を BF16 + FHM に変更（Linux HWCAP / macOS sysctl）
- x86 小 M GEMM（M ≤ 24）：B をバッファに展開せず、AVX-512 は VPERMI2B→VDPBF16PS、AVX2 は F16C→FMA でレジスタ内融合
- GEMM のマルチスレッド化（pthread、`fp8_set_num_threads()` / `FP8_THREADS`、パッキングも並列、小さい問題はスレッド数を自動で抑制）
- テスト追加：NaN / Inf（E5M2 の Inf×0 を含む）の伝播を dot・小 M・大 M の各経路で確認
- ベンチに「全コア vs 1 スレッド」の GEMM 表を追加。GCP スクリプトはディレクトリ名に依存しないよう修正し、VERSION を記録
- テスト結果：x86（scalar/avx2/avx512）全 2^32 合格、NEON / NEON+BF16 は qemu-aarch64 上で全 2^32 合格

開発 VM（Xeon 4 vCPU、共有のため ±30% 程度ぶれる）での主な変化（avx512、単一スレッド）：

| | v0.1.0 | v0.2.0 |
|---|---|---|
| GEMV 1×4096×4096 | 12〜14 GFLOP/s | 34〜38 GFLOP/s |
| GEMM 1024³（4 スレッド） | —（単一のみ） | 220〜240 GFLOP/s |
| 16×4096×4096（4 スレッド） | — | 140〜146 GFLOP/s |

Arm 実機（C4A / T2A）の数値は GCP スクリプトで再計測して `benchmarks/v0.2.0/` に追加予定。

## v0.1.0 — 2026-12-08 (prototype)
- OCP OFP8 E4M3 / E5M2：スカラー参照実装（RNE、saturate あり/なし）
- バックエンド：scalar（LUT）/ AVX2+F16C / AVX-512 VBMI+BF16（VPERMI2B テーブル引き + VDPBF16PS）/ NEON（TBL）/ NEON+BF16（BFDOT）
- API：to_f32 / to_bf16 / from_f32 / dot / gemm_nt（形式の混在と alpha スケールに対応）
- テスト：FP32→FP8 を全 2^32 パターンで独立オラクルと照合、各 SIMD 実装を参照と全数照合、dot/GEMM を倍精度と比較
- GCP 実機ベンチスクリプト（C4A / T2A / C4、終了時に必ず削除）
- 既知の問題：静的ライブラリで neon_bf16 がリンクされず、C4A でも BFDOT 版が使われない

| GCP (us-central1) | dot Gelem/s | GEMM 1024³ GFLOP/s | GEMV 1×4096×4096 GFLOP/s |
|---|---|---|---|
| C4 Xeon 8581C (avx512) | 14.8 (×7) | 107 (×26) | 13.8 (×3) |
| C4A Neoverse V2 (neon) | 1.7 (×1.1) | 40 (×13) | 2.6 (×0.9) |
| T2A Neoverse N1 (neon) | 1.1 (×1.1) | 19 (×8) | 1.9 (×0.8) |
