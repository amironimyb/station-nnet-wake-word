#!/bin/sh
# Снимает заводскую модель activation/yandex с колонки в work/base (база для train.py).
# Проверено: Станция Лайт 2 (Plum), прошивка 0.372.1.13.4794666714.20261021.136.
# Ничего на колонке не меняет.
#   sh deploy/pull_base.sh <IP> [порт SSH, по умолчанию 2222]
set -eu
IP=${1:?IP колонки}; PORT=${2:-2222}
# после install.sh в системном каталоге своя модель - тогда база берётся из бэкапа
SRC=$(ssh -p "$PORT" root@"$IP" '[ -d /data/opt/wakeword/system-yandex ] &&
  echo /data/opt/wakeword/system-yandex ||
  echo /system/vendor/quasar/spotter_models/activation/yandex')
echo "база: $SRC"
OUT=$(dirname "$0")/../work/base
mkdir -p "$OUT"
for f in acoustic_model.nnet flags.txt words.txt; do
  ssh -p "$PORT" root@"$IP" "cat $SRC/$f" > "$OUT/$f"
done
grep -q 'string-representations яндекс' "$OUT/flags.txt" || echo 'flags.txt не заводской «Яндекс»' >&2
ls -l "$OUT"
