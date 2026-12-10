# Changelog

各バージョンのベンチマーク結果は `benchmarks/<version>/` に置いています。
（GFLOP/s は単一スレッド・パッキング込み、倍率はスカラー実装比）

## v0.4.1 の GCP 実測（`benchmarks/v0.4.1/gcp-us-central1.txt`、比較用に v0.4.0 も `benchmarks/v0.4.0/gcp-us-central1.txt` に追加）
- C4 の事前パック表（gemm_nt、GFLOP/s）：64×4096² が 1 スレッド 36.5 → 100.3、4 スレッド 82.0 → 199.0。256×4096² は 69.7 → 105.7、152.4 → 211.8。M=64 の落ち込みは解消
- C4 の 16×4096²（M ≤ 8 の変更でタイル経路に移った）は 59.6 → 75.5。パネル事前パックなら 109.9
- C4 の変換（avx512 fp8→f32 11.8 → 8.8、fp8→bf16 24.1 → 17.6、scalar fp8→bf16 1.8 → 3.6）は v0.4.1 で触っていない関数。v0.3.1 の C4 実測（8.79 / 17.86 / 3.65）とほぼ同じなので、v0.4.0 の回だけ別個体・別ホストで振れたものと見ています
- Arm（C4A / T2A）は変更なしで、値も誤差内
- ツール：`make tag` を追加（`VERSION` から `v<VERSION>` を付けて push、既存なら飛ばす）。手打ちの `git tag v0.4.0 ...` を履歴から再実行して `fatal: tag 'v0.4.0' already exists` になる問題の対策

## v0.4.1 — 2026-12-10 (AVX-512: M=32〜128 の GEMM 低速化を修正)
- GCP c4（Xeon Platinum 8581C）で 64×4096×4096 の gemm_nt が 36.5 GFLOP/s と、M=16（60）や M=256（70）より遅かった件の修正
- 原因：大 M 経路が呼び出しごとに B 全体（4096² なら 32 MiB の BF16）を新規確保したバッファへパックしていた。4 バイト単位・128 バイト飛びの散らばったストアで約 17 ms、新規 32 MiB のページフォルトと memset で約 13 ms、計約 30 ms/回。M=64 の積和本体は約 24 ms なので、パックが半分以上を占めていた（M=256 では相対的に薄まり、M ≤ 24 は小 M 経路でパックしないため影響なし）
- 修正：B は 32 行×K 256 のブロック（16 KiB、L1 に載る）ごとに、使う直前に各スレッドがパック（GotoBLAS 方式）。32 行を BF16 に展開してから 16×16 dword 転置でキャッシュライン単位に書く。N×K の大きな一時バッファは不要になった。`FP8_PACK_GEMM` のパネル作成も同じ転置を使う（約 30 → 約 12 ms）
- パックが軽くなったので AVX-512 の小 M 経路の上限を M ≤ 24 → M ≤ 8 に変更（開発 VM 実測で M=12〜16 からタイル経路が速い）
- 開発 VM（Xeon 4 vCPU、avx512）での gemm_nt、1 スレッド：M=32 が 26 → 80、M=64 が 38 → 90、M=128 が 58 → 90、M=16 が 52 → 67〜70 GFLOP/s。共有 VM なので 4 スレッドの値は振れが大きい

## v0.4.0 — 2026-12-08 (pre-packed weights)
- **重みの事前パック API**：`fp8_pack_b()` / `fp8_gemm_packed()` / `fp8_packed_bytes()` / `fp8_packed_free()`
  - B を FP8（1 バイト/重み）のまま、行を 64 の倍数まで 0 詰めし、行ごとの E4M3 NaN フラグを事前計算 → 小 M カーネルから末尾処理と NaN 走査が消える
  - `FP8_PACK_GEMM` を付けると、バックエンドのパネル形式（AVX-512 / NEON+BF16 は BF16、NEON は FP32）も保持 → 大きい M で毎回の B パッキングを省略
  - AVX-512 / NEON / NEON+BF16 は専用実装、scalar / AVX2 は gemm_nt への汎用フォールバック
- Arm の E4M3 デコードを 16 要素あたり 6 → 4 命令に短縮（符号付き SSHLL #7 で符号を bit15/14 に広げ、BIC で bit14 を消す）。E5M2 は USHLL #8
- Arm 小 M の既定を全 M で `reg` に統一（v0.3.1 の実測で buf が勝つ M がなかったため）。v0.3.1 の「neon の buf で TBL デコード」は遅かったので取り消し
- テスト：パック版 GEMM も参照と照合（パネルあり/なし、NaN/Inf を含む）。x86 全 2^32 合格、NEON / NEON+BF16（qemu -cpu max）全 2^32 合格
- ベンチ：「pre-packed B」表を追加（gemm_nt / パック FP8 / パック + パネル、1 スレッドと全コア）

開発 VM（Xeon 4 vCPU、avx512、`benchmarks/v0.4.0/dev-vm-xeon-avx512.txt`）での事前パックの効果：

| 形状 | gemm_nt | パック + パネル（1T） | gemm_nt（4T） | パック + パネル（4T） |
|---|---|---|---|---|
| 64×4096×4096 | 38 | 94 | 68 | 248 |
| 256×4096×4096 | 75 | 101 | 182 | 369 |
| 1×4096×4096 | 26〜38 | 37 | 69 | 71 |

x86 の GEMV は既にメモリ帯域に近く、パックの効果は小さい。Arm 実機は次回の GCP 実行で確認。

## v0.3.1 の GCP 実測（`benchmarks/v0.3.1/gcp-us-central1.txt`）
- small-M 表では、C4A・T2A とも M ≤ 24 のすべてで reg ≥ buf。T2A の buf は TBL にして悪化（M=16 で 7.3、v0.3.0 の FCVTL 版は 7.6）
- T2A の 16×4096²（既定経路）は 7.3。reg は 7.8 だった → v0.4.0 で既定を reg に変更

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
