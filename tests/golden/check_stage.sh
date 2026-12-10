#!/usr/bin/env bash
# 回帰の確認（CPU．GPU は使わない）: このリポジトリの src で，全試験を回帰の基準とビット単位で比べる．
#
#   PATHSSL_CAPI_PUBLIC=<CAPI の公開コードの model.py と utils.py の場所> tests/golden/check_stage.sh [pytest の引数]
#
# - PYTHONPATH をこのリポジトリの src にし，pathssl がそこから読まれることを確かめる．
# - PATHSSL_GOLDEN_STRICT=1（環境が違っても近さで比べない），--require-capi-public（公開コードとの照合を飛ばさない）．
# - OMP_NUM_THREADS・MKL_NUM_THREADS を 8 に固定し，OMP_DYNAMIC・MKL_DYNAMIC を FALSE にする．
# - PATHSSL_CKPT_CHECK を与えると，最後にその台本を --check で呼ぶ（本物のチェックポイントの照合など．終了コード 0 で通る）．
#   与えなければ，始めと終わりに照合を飛ばすことを警告する（PATHSSL_CKPT_CHECK_REQUIRED=1 なら飛ばさずに失敗にする）．
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="$ROOT/src"
export CUDA_VISIBLE_DEVICES=
export PATHSSL_GOLDEN_STRICT=1
# スレッドの数を基準を作ったときの数に固定する（回帰の基準の試験は torch のスレッドを 1 つにして回し，本物のチェックポイント
# の照合は 8 つ）．OpenMP と MKL が負荷でスレッドの数を変えないようにする
export OMP_NUM_THREADS="${PATHSSL_CHECK_THREADS:-8}" MKL_NUM_THREADS="${PATHSSL_CHECK_THREADS:-8}"
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
unset PATHSSL_GOLDEN_TOLERANT
: "${PATHSSL_CAPI_PUBLIC:?PATHSSL_CAPI_PUBLIC に CAPI の公開コードの場所を与える}"
cd "$ROOT"
skip_warning() {
  echo "警告: PATHSSL_CKPT_CHECK がないので，本物のチェックポイントの照合を飛ばす" >&2
}
if [ -z "${PATHSSL_CKPT_CHECK:-}" ]; then
  if [ "${PATHSSL_CKPT_CHECK_REQUIRED:-}" = "1" ]; then
    echo "PATHSSL_CKPT_CHECK_REQUIRED=1 だが PATHSSL_CKPT_CHECK がない" >&2
    exit 2
  fi
  skip_warning
fi
python - "$ROOT/src" <<'PY'
import sys
from pathlib import Path

import pathssl

got, want = Path(pathssl.__file__).resolve().parent, (Path(sys.argv[1]) / "pathssl").resolve()
if got != want:
    sys.exit(f"pathssl が {got} から読まれている（{want} のはず）")
print(f"pathssl: {got}")
PY
python -m pytest -q -p no:cacheprovider --require-capi-public "$@"
if [ -n "${PATHSSL_CKPT_CHECK:-}" ]; then
  python "$PATHSSL_CKPT_CHECK" --check
else
  skip_warning
fi
