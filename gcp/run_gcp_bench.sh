#!/usr/bin/env bash
# fp8simd を GCP の実機 (C4A / T2A / C4) でビルド・全数テスト・ベンチして結果を回収する。
# インスタンスは終了時 (正常/エラー/Ctrl-C) に必ず削除。保険として GCP 側でも
# --max-run-duration で一定時間後に自動削除される。
#
# 使い方:
#   PROJECT=my-proj ./gcp/run_gcp_bench.sh             # 3 機種を並列で実行
#   PROJECT=my-proj MACHINES="c4a" ./gcp/run_gcp_bench.sh
#   ESTIMATE_ONLY=1 ./gcp/run_gcp_bench.sh             # 費用見積もりだけ表示
#
# 環境変数:
#   PROJECT       GCP プロジェクト (省略時は gcloud config の値)
#   REGION        既定 us-central1 (T2A は us-central1 / europe-west4 / asia-southeast1 のみ)
#   ZONE_<KEY>    機種ごとのゾーン固定 (例 ZONE_T2A=us-central1-b)。省略時は REGION 内で自動選択
#   MACHINES      "c4a t2a c4" から選択 (既定: 全部)
#   SPOT=1        Spot VM を使う (安いが途中で回収されることがある)
#   TEST_STRIDE   全数テストの間引き (既定 1 = 2^32 全パターン)
#   MAX_RUN       GCP 側の自動削除までの時間 (既定 60m)
#   USE_IAP=1     外部 IP なし + IAP トンネル経由で SSH (組織ポリシーで外部 IP 禁止の場合)
#   JPY_PER_USD   見積もり表示用の為替 (既定 155)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$(cd "$HERE/.." && pwd)"
REGION="${REGION:-us-central1}"
MACHINES="${MACHINES:-c4a t2a c4}"
TEST_STRIDE="${TEST_STRIDE:-1}"
MAX_RUN="${MAX_RUN:-60m}"
JPY_PER_USD="${JPY_PER_USD:-155}"
EST_MIN="${EST_MIN:-20}"           # 1 台あたりの想定稼働分数 (見積もり用)
OUT="${OUT:-$SRC/gcp_results/$(date +%Y%m%d-%H%M%S)}"

# key | machine type | image family | boot disk type | on-demand $/h | spot $/h  (us-central1, 2026-12 時点の目安)
spec() {
  case "$1" in
    c4a) echo "c4a-standard-4 ubuntu-2404-lts-arm64 hyperdisk-balanced 0.1796 0.0611" ;;  # Google Axion (Neoverse V2): NEON+BF16(BFDOT)+SVE2
    t2a) echo "t2a-standard-4 ubuntu-2404-lts-arm64 pd-balanced        0.1540 0.0447" ;;  # Ampere Altra (Neoverse N1): NEON のみ
    c4)  echo "c4-standard-4  ubuntu-2404-lts-amd64 hyperdisk-balanced 0.2016 0.1207" ;;  # Intel Xeon (Emerald/Granite Rapids): AVX-512 VBMI/BF16, AMX
    *) echo "unknown machine key: $1" >&2; exit 2 ;;
  esac
}

estimate() {
  local total=0 line
  echo "== 費用見積もり (${REGION}, 1 台 ${EST_MIN} 分想定, $( [ "${SPOT:-0}" = 1 ] && echo Spot || echo オンデマンド )) =="
  for k in $MACHINES; do
    read -r mt _ _ od sp <<<"$(spec "$k")"
    local rate=$od; [ "${SPOT:-0}" = 1 ] && rate=$sp
    # + ディスク 20GB (~$0.10/GB月 → ~$0.003/h) + 外部 IPv4 ($0.005/h)
    line=$(awk -v r="$rate" -v m="$EST_MIN" 'BEGIN{printf "%.4f", (r + 0.003 + 0.005) * m / 60}')
    printf "  %-16s %6s \$/h  → 約 \$%s\n" "$mt" "$rate" "$line"
    total=$(awk -v a="$total" -v b="$line" 'BEGIN{printf "%.4f", a + b}')
  done
  awk -v t="$total" -v j="$JPY_PER_USD" 'BEGIN{printf "  合計 約 $%.2f (約 %.0f 円, 1$=%d円)。通信量は数 MB でほぼ 0。\n", t, t*j, j}'
  awk -v t="$total" -v m="$EST_MIN" -v j="$JPY_PER_USD" -v mr="${MAX_RUN%m}" 'BEGIN{printf "  最悪ケース (削除に失敗し MAX_RUN=%s 分で GCP が自動削除): 約 $%.2f (約 %.0f 円)\n", mr, t*mr/m, t*mr/m*j}'
}

if [ "${ESTIMATE_ONLY:-0}" = 1 ]; then estimate; exit 0; fi

command -v gcloud >/dev/null || { echo "gcloud CLI が必要です" >&2; exit 1; }
PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
[ -n "$PROJECT" ] || { echo "PROJECT を指定してください" >&2; exit 1; }
G=(gcloud --project "$PROJECT" --quiet)
SSH_EXTRA=(--strict-host-key-checking=no)
[ "${USE_IAP:-0}" = 1 ] && SSH_EXTRA+=(--tunnel-through-iap)

RUN_ID="r$(date +%s)"
mkdir -p "$OUT"
CREATED="$OUT/.created"; : >"$CREATED"

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  # shellcheck disable=SC2046
  kill $(jobs -p) 2>/dev/null || true
  if [ -s "$CREATED" ]; then
    echo "== 後片付け: インスタンス削除 =="
    while read -r name zone; do
      [ -n "$name" ] || continue
      echo "  delete $name ($zone)"
      "${G[@]}" compute instances delete "$name" --zone "$zone" >/dev/null 2>&1 &
    done <"$CREATED"
    wait
    # 念のため残存確認
    local left
    left=$("${G[@]}" compute instances list --filter="labels.purpose=fp8bench AND labels.run=$RUN_ID" --format="value(name)" 2>/dev/null || true)
    if [ -n "$left" ]; then echo "!! 削除できていない可能性: $left  (GCP コンソールで確認してください)"; fi
  fi
  exit $rc
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# 並列 ssh で鍵生成が競合しないよう先に作っておく
[ -f "$HOME/.ssh/google_compute_engine" ] || ! command -v ssh-keygen >/dev/null || ssh-keygen -q -t rsa -N "" -f "$HOME/.ssh/google_compute_engine"
TARBALL="$OUT/fp8simd-src.tar.gz"
tar czf "$TARBALL" -C "$SRC" --exclude='./build*' --exclude='./gcp_results' --exclude='./.git' --exclude='*.tar.gz' --exclude='*.zip' .

pick_zone() {   # $1=key $2=machine type
  local var
  var="ZONE_$(echo "$1" | tr '[:lower:]' '[:upper:]')"
  if [ -n "${!var:-}" ]; then echo "${!var}"; return; fi
  "${G[@]}" compute machine-types list --filter="name=$2 AND zone~^${REGION}-" --format="value(zone)" 2>/dev/null | sort | head -1
}

run_one() {
  local k=$1 log="$OUT/$1/run.log"
  mkdir -p "$OUT/$k"
  exec >"$log" 2>&1
  read -r mt img disk _ _ <<<"$(spec "$k")"
  local zone; zone=$(pick_zone "$k" "$mt")
  [ -n "$zone" ] || { echo "ERROR: $mt は $REGION で提供されていません"; return 1; }
  local name="fp8bench-$k-$RUN_ID"
  local opts=(--zone "$zone" --machine-type "$mt" --image-family "$img" --image-project ubuntu-os-cloud
              --boot-disk-size 20GB --boot-disk-type "$disk" --labels "purpose=fp8bench,run=$RUN_ID"
              --max-run-duration "$MAX_RUN" --instance-termination-action DELETE)
  [ "${SPOT:-0}" = 1 ] && opts+=(--provisioning-model SPOT)
  [ "${USE_IAP:-0}" = 1 ] && opts+=(--no-address)
  echo "== create $name ($mt, $zone)"
  echo "$name $zone" >>"$CREATED"     # 作成失敗でも削除を試みる (無害)
  "${G[@]}" compute instances create "$name" "${opts[@]}"
  echo "== wait for ssh"
  for i in $(seq 1 30); do
    "${G[@]}" compute ssh "$name" --zone "$zone" "${SSH_EXTRA[@]}" --command true >/dev/null 2>&1 && break
    sleep 10
    [ "$i" = 30 ] && { echo "ERROR: ssh できません"; return 1; }
  done
  "${G[@]}" compute scp --zone "$zone" "${SSH_EXTRA[@]}" "$TARBALL" "$name":fp8simd-src.tar.gz
  echo "== build / test / bench"
  "${G[@]}" compute ssh "$name" --zone "$zone" "${SSH_EXTRA[@]}" --command "bash -s" <<REMOTE
set -e
export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -qq >/dev/null && sudo apt-get install -y -qq build-essential >/dev/null
mkdir -p out fp8simd && tar xzf fp8simd-src.tar.gz -C fp8simd && cd fp8simd
{ echo "fp8simd version: \$(cat VERSION 2>/dev/null)  machine: $mt  zone: $zone"; lscpu; echo; grep -m1 -E '^(flags|Features)' /proc/cpuinfo; gcc --version | head -1; } > ~/out/sysinfo.txt
make -j\$(nproc) > ~/out/build.txt 2>&1
( time TEST_STRIDE=$TEST_STRIDE ./build/test_fp8 ) > ~/out/test.txt 2>&1 || true
./build/bench_fp8 > ~/out/bench.txt 2>&1
./build/bench_fp8 > ~/out/bench_run2.txt 2>&1
tail -1 ~/out/test.txt; grep -E 'PASSED|FAILED' ~/out/test.txt
REMOTE
  "${G[@]}" compute scp --zone "$zone" "${SSH_EXTRA[@]}" "$name:out/*" "$OUT/$k/"
  echo "== done $k"
}

estimate
echo "== 実行: project=$PROJECT region=$REGION machines=[$MACHINES] 出力=$OUT"
pids=()
for k in $MACHINES; do run_one "$k" & pids+=("$!"); done
fail=0
for i in "${!pids[@]}"; do
  k=$(echo $MACHINES | cut -d' ' -f$((i + 1)))
  if wait "${pids[$i]}"; then echo "  [$k] OK   → $OUT/$k/"; else echo "  [$k] 失敗 → $OUT/$k/run.log"; fail=1; fi
done

echo "== 結果まとめ"
for k in $MACHINES; do
  [ -f "$OUT/$k/bench.txt" ] || continue
  echo "---- $k: $(grep -m1 'Model name' "$OUT/$k/sysinfo.txt" | sed 's/.*: *//')  test: $(grep -hE 'PASSED|FAILED' "$OUT/$k/test.txt" | tail -1)"
  cat "$OUT/$k/bench.txt"
done | tee "$OUT/summary.txt"
exit $fail
