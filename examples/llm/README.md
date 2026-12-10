# fp8llm — fp8simd で動く最小の FP8 LLM 推論器

FP8 (OCP E4M3) で配布されている LLM を、fp8simd の GEMV でそのまま CPU 推論する llama2.c 風の試作です。
目標は Raspberry Pi 5 クラスの CPU。C 1 ファイル（`fp8llm.c`、外部依存なし）＋ Python の変換スクリプトです。

| ファイル | 内容 |
|---|---|
| `fp8llm.c` | 推論器本体（モデル読み込み mmap、スレッドプール、W8A8 線形層、RoPE/GQA attention、BPE トークナイザ、サンプリング） |
| `convert_hf.py` | Hugging Face の safetensors → `.fp8l`（重み）＋ `.tok`（トークナイザ）。numpy と ml_dtypes だけで動く（torch 不要） |
| `rag.py` | 最新情報を答えるための最小 RAG。質問ごとに Wikipedia を公式 API で検索し（API キー不要）、関係する段落や表の行を選んでプロンプトに入れてから fp8llm に答えさせる（標準ライブラリのみ） |
| `compare_ref.py` | transformers (CPU) との突き合わせ。トークナイザ一致、位置ごとのロジット、greedy 生成を比較 |

## 対応モデルと FP8 形式
- アーキテクチャ：`LlamaForCausalLM`（Llama 3.x、llama3 RoPE スケーリング込み）、`Qwen3ForCausalLM`（q/k norm 込み）
- 重みスケール（テンソルごとに自動判別）
  - Qwen 公式 FP8：128×128 ブロック（`weight_scale_inv`）＋動的・トークン×128 グループの活性化量子化
  - compressed-tensors（RedHatAI など）：テンソル単位 or 出力チャネル単位（`weight_scale`）、静的活性化スケール（`input_scale`）があればそれを使用、なければ動的・トークン単位
  - 量子化されていない BF16 の線形層：変換時に E4M3・出力チャネル単位に量子化
- 線形層はすべて W8A8：活性化を参照実装（transformers / vLLM）と同じ方式で E4M3 に量子化し、`backend->gemm_nt(M=1)` で FP8×FP8 の積を取ります。ノルム・RoPE・attention・KV キャッシュは FP32。
- 埋め込み／lm_head はチェックポイント通り BF16 のまま（既定）。`--head fp8` で行単位 E4M3 に再量子化すると 1 トークンあたりの読み出し量が 2〜3 割減ります（精度は少し落ちる、下表）。

確認済み：`Qwen/Qwen3-0.6B-FP8`、`RedHatAI/Llama-3.2-1B-Instruct-FP8`（テンソル単位・静的活性化）、`RedHatAI/Llama-3.2-1B-Instruct-FP8-dynamic`（チャネル単位・動的活性化）。

## 使い方
```sh
# 1) モデル取得（例）と変換
pip install numpy ml_dtypes huggingface_hub
huggingface-cli download Qwen/Qwen3-0.6B-FP8 --local-dir Qwen3-0.6B-FP8
python3 convert_hf.py Qwen3-0.6B-FP8 qwen3-0.6b.fp8l          # qwen3-0.6b.tok も出力

# 2) ビルド（ライブラリ ../../build/libfp8.a も作る）
make

# 3) 実行
./fp8llm qwen3-0.6b.fp8l -c -i "日本の首都はどこですか?"          # チャットテンプレート付き
./fp8llm qwen3-0.6b.fp8l -i "Once upon a time" -n 128 -t 0.7 -p 0.9
./fp8llm qwen3-0.6b.fp8l -r                                     # 対話チャット（REPL）
```
`-r` は複数ターンの対話モードです。KV キャッシュを会話の間ずっと持ち続け、各ターンでは新しい発言だけを prefill するので、続けて質問してもすぐに答え始めます。`/reset` で会話をクリア、`/quit` か Ctrl-D で終了、生成中の Ctrl-C でその返答だけを止めます。行末を `\` にすると次の行に続けて入力できます。`-r` のときの既定は `-n 1024`（1 返答あたり）、`-l 4096`、`-t 0.7` です。コンテキストがいっぱいになると、その発言から新しい会話を始めます。
主なオプション：`-r` 対話モード（REPL）、`-c` チャットテンプレート（Qwen3 は thinking 無効の形）、`-y` システムプロンプト、`-n` 生成トークン数、`-t` 温度（0 = greedy、既定）、`-p` top-p、`-s` シード、`-T` スレッド数（既定は全コア、macOS では高性能コアの数）、`-l` コンテキスト長（既定 2048）、`-I` トークン ID 列で入力、`-L` 全位置のロジットをダンプ、`-q` トークン ID を出力。
終了時に prefill / decode の tok/s を stderr に出します。`FP8LLM_PROFILE=1` で線形層・lm_head・attention の時間内訳も出ます。

## 正しさの確認（transformers 5.x / torch 2.15、CPU、x86 AVX-512）
`compare_ref.py` は FP8 重みを `w × scale` で FP32 に戻した transformers モデルを作り、各線形層の入力を fp8llm と同じ方式で E4M3 に量子化して（`--mode w8a8`）比較します。
W8A8 は E4M3 の丸めが 1 つ反転するだけで値が最大 6% 動くカオス的な計算なので、**参照自身を FP32 と FP64 で走らせたときの差（noise floor）** を基準にしています。

| モデル（英日混在の文 112〜116 トークン＋生成 16） | fp8llm vs 参照: top-1 一致 / KL | 参照 FP32 vs FP64: top-1 一致 / KL | greedy 16 トークン |
|---|---|---|---|
| Qwen3-0.6B-FP8 | 94.7% / 0.0165 | 95.5% / 0.0148 | 16/16 一致 |
| Qwen3-0.6B-FP8（`--head fp8`） | 89.4% / 0.0331 | 95.5% / 0.0148 | 6/16 |
| Llama-3.2-1B-Instruct-FP8 | 94.5% / 0.0117 | 93.0% / 0.0101 | 16/16 一致 |
| Llama-3.2-1B-Instruct-FP8-dynamic | 96.1% / 0.0098 | 96.9% / 0.0096 | 16/16 一致 |

- C 実装の BPE トークナイザは、試したプロンプト（英語・日本語・チャットテンプレート）すべてで HF tokenizers と同じ ID 列。
- 最初のトークン位置の各層出力は参照と FP32 丸め誤差レベル（最大差 1e-6〜1e-3）で一致。
- aarch64 版（qemu、`-cpu cortex-a76` = neon / `-cpu max` = neon_bf16）も x86 版と top-1 一致。

例：Qwen3-0.6B に「日本の首都はどこですか?」と聞くと「大阪市」と答えることがありますが、参照でも「东京 22.7% / 大阪 19.8%」の僅差で、モデル自体の弱さです（Llama-3.2-1B は「東京です。」）。

## 速度
1 トークンの decode ではすべての重みを 1 回読むので、メモリ帯域か GEMV カーネルの速さで決まります。

| 1 トークンあたりの読み出し | FP8 線形層 | lm_head BF16（既定） | lm_head FP8 |
|---|---|---|---|
| Qwen3-0.6B | 440 MB | +311 MB | +156 MB |
| Llama-3.2-1B | 973 MB | +525 MB | +263 MB |

開発用 VM（Xeon 2.3 GHz 4 vCPU、AVX-512、4 スレッド）での decode：Qwen3-0.6B 24〜28 tok/s（`--head fp8` で 35〜38）、Llama-3.2-1B 12〜13 tok/s（`--head fp8` で 14〜15）。

Apple M4 Pro（macOS、`make CC=clang`、neon_bf16、高性能コア 8 スレッド）での decode：Qwen3-0.6B 約 125 tok/s、Llama-3.2-1B 約 96 tok/s。全 12 コアを使うと高効率コアが遅れて Qwen3-0.6B で 69 tok/s まで落ちるため、macOS の既定は高性能コアの数にしています。

Raspberry Pi 5 の実測はまだありません。参考までに、v0.2.0 の Neoverse-N1（Cortex-A76 と同系統）での NEON GEMV は 4 スレッドで 15.6 GFLOP/s（重み 7.8 GB/s 相当）。Pi 5 でもこれが上限になるとすると、Qwen3-0.6B で 10 tok/s 前後、Llama-3.2-1B で 5〜7 tok/s です（Pi 5 の実効メモリ帯域は 10 GB/s 前後）。Arm の GEMV カーネルが速くなれば、推論器はそのまま速くなります。

実装メモ：
- ブロック単位スケールの重みは変換時に K ブロック順 `[nbk][N][128]` に並べ替えて保存しています。行優先のまま 128 バイトずつ飛び飛びに読むと、帯域が半分以下になったためです（開発用 VM で decode 約 2.5 倍）。
- GEMV 1 回は数十 µs しかないので、呼び出しごとに pthread_create するライブラリのスレッドは使わず、推論器側に常駐スレッドプールを持っています（`fp8_set_num_threads(1)` で呼ぶ）。q/k/v と gate/up はそれぞれ 1 回のディスパッチにまとめています。

## RAG（rag.py）
```sh
python3 rag.py ~/fp8llm-models/qwen3-8b.fp8l                    # 対話
python3 rag.py ~/fp8llm-models/qwen3-8b.fp8l -q "2026年のノーベル物理学賞は誰が受賞した？"
```
1. モデルが質問から Wikipedia の記事名に近い英語の検索語を作る（`--no-rewrite` で質問をそのまま検索）
2. Wikipedia を検索し、上位 2 記事を読む。表は 1 行を「国 | 値 | …」の 1 行にし、表の見出しを各段落の先頭に付ける
3. BM25 で質問に近い段落を `--budget`（既定 1800 文字）まで選び、出典番号付きで fp8llm に渡す

M4 Pro・Qwen3-8B での例：「2026年の名目GDP上位4か国」は IMF 2026 の値（米 32.6 兆・中 21.5 兆・独 5.5 兆・日 4.3 兆ドル）を正しく答え、全体で約 2 分。「2026年のノーベル物理学賞」は記事どおり Francis Halzen と答えて約 1 分。時間のほとんどは prefill（約 13 tok/s で 600〜1200 トークン）です。1B 級のモデルでは検索語づくりも回答もうまくいきませんでした。
DuckDuckGo の HTML 版はスクリプトからのアクセスにボット確認を返すため使っていません。

## 未対応・次の候補
- prefill はトークンごとに GEMV を回しています（M>1 の GEMM でまとめると長いプロンプトが速くなる）
- KV キャッシュは FP32（FP16/FP8 にすると長文でメモリと帯域が減る）
- Qwen の NFC 正規化は省略（入力が NFC である前提）。Qwen2 系（attention bias あり）、MoE、E5M2 重みは未対応
