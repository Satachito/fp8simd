# Changelog

各バージョンのベンチマーク結果は `benchmarks/<version>/` に置いています。
（GFLOP/s は単一スレッド・パッキング込み、倍率はスカラー実装比）

## v0.3.1 — 2026-12-08 (small-M tuning from GCP data)
- 小 M の切り替え点を v0.3.0 の GCP 実測から決定：neon_bf16（FMLAL）は M ≤ 16 で reg、neon（FCVTL+FMA）は M ≥ 8 で buf
- neon の buf モードで B のデコードを TBL（厳密・スケールなし）に変更。v0.1.0 の TBL バッファ方式が T2A の 16×4096² で 10 GFLOP/s 出ていた実績による（v0.3.0 の FCVTL バッファは 7.6）
- テスト：変更は小 M 経路のみ。qemu（-cpu max / neoverse-n1）で reg・buf・既定の各モードを 1/9973 間引きで合格。変換コードは v0.3.0 から変更なし（全数合格済み）
- 未計測：この版の Arm 実機の数値は次回の GCP 実行で確認

### v0.3.0 の GCP 実測（`benchmarks/v0.3.0/gcp-us-central1.txt`）
- small-M 表：C4A（neon_bf16）は M ≤ 16 で reg が有利（M=4 で 30.2 対 25.1）、M=24 でほぼ同等。T2A（neon）は M ≥ 8 で buf が有利だが差は小さい（M=16 で 7.6 対 7.0）
- GEMV（M=1）は C4A 14.7、T2A 4.1 GFLOP/s で v0.2.0 からほぼ変化なし。4 スレッドで C4A 54.6、T2A 15.8
- T2A 16×4096² は 7.5（v0.2.0 7.1、v0.1.0 10.0）。v0.3.0 では回復しきれなかった

## v0.3.0 — 2026-12-08 (Arm small-M)
- Arm 小 M GEMM：B の供給方法を 2 通りにした
  - `reg`（M ≤ 4 の既定）：B をレジスタ内でデコードして即積和（v0.2.0 と同じ方式）。内側ループから末尾処理の分岐を外した
  - `buf`（M > 4 の既定）：B 行ペアの K チャンク（512 要素）を一度だけ L1 にデコードし、A の全行で再利用。
    v0.2.0 では A の 4 行ブロックごとに B をデコードし直していたため、FCVTL が重い N1（T2A）で 16×4096² が v0.1.0 より遅くなっていた
  - `FP8_SMALLM_MODE=reg|buf` で強制できる（チューニング用）
- ベンチに Arm 用の「small-M strategies」表を追加（M = 1, 2, 4, 8, 16, 24 で reg / buf を比較）。次回の GCP 実行で既定の切り替え点を決める
- テスト：x86 全 2^32 合格、NEON / NEON+BF16（qemu -cpu max）全 2^32 合格、Neoverse N1 相当（qemu -cpu neoverse-n1）は 1/61 間引きで合格。reg / buf の両モードで合格を確認
- x86 は変更なし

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

GCP 実機（us-central1、`benchmarks/v0.2.0/gcp-us-central1.txt`）。括弧内は v0.1.0 からの変化：

| GCP | dot Gelem/s | GEMM 1024³ 1T | GEMM 1024³ 4T | GEMV 1×4096² 1T → 4T | 16×4096² 1T → 4T |
|---|---|---|---|---|---|
| C4A Neoverse V2 (neon_bf16) | 3.9 (1.7→, ×2.3) | 110 (40→, ×2.8) | 419 | 14.4 (2.6→) → 54 | 33 (13→) → 134 |
| T2A Neoverse N1 (neon) | 1.2 (1.1→) | 19 (同等) | 74 | 4.1 (1.9→) → 15.6 | 7.1 (10→, 低下) → 28 |
| C4 Xeon 8581C (avx512) | 15.6 (14.8→) | 108 (同等) | 213 | 42.5 (13.8→, ×3) → 77 | 67 (68→) → 125 |

- C4A は BFDOT 版が有効になり、GEMM は単一スレッドで約 2.8 倍、4 コアで 419 GFLOP/s（3.8 倍スケール）。
- C4 の 4 スレッドが約 1.9 倍止まりなのは、c4-standard-4 の 4 vCPU が物理 2 コア × SMT のため（C4A / T2A の vCPU は物理コア）。
- 残課題：Arm の GEMV はまだ 14 GFLOP/s 程度（C4 の 1/3）。T2A の 16×4096² は v0.1.0 より遅くなった（B のデコードを A の 4 行ごとにやり直しているため。N1 では FCVTL が重い）。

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
