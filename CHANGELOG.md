# Changelog

各バージョンのベンチマーク結果は `benchmarks/<version>/` に置いています。
（GFLOP/s は単一スレッド・パッキング込み、倍率はスカラー実装比）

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
