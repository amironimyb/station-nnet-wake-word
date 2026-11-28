#!/bin/sh
# Возвращает заводскую модель «Яндекс» и снимает запрет перекачки моделей.
# Проверено: Станция Лайт 2 (Plum), прошивка 0.372.1.13.4794666714.20261021.136.
#   sh deploy/rollback.sh <IP> [порт SSH, по умолчанию 2222]
set -eu
IP=${1:?IP колонки}; PORT=${2:-2222}
ssh -p "$PORT" root@"$IP" 'sh -s' <<'REMOTE'
set -eu
B=/data/opt/wakeword
D=/system/vendor/quasar/spotter_models/activation/yandex
J=/data/quasar/data/spotter.json
M=/data/quasar/data/spotter_model
chattr -i $J $M
mount -o remount,rw /
cp $B/system-yandex/acoustic_model.nnet $D/acoustic_model.nnet
sync
mount -o remount,ro /
cp $B/spotter.json.orig $J
if [ -d $B/downloaded-yandex ]; then
  P=$(grep -o '"path":"[^"]*","type":"activation/yandex"' $J | cut -d'"' -f4)
  [ -n "$P" ] && [ ! -e "$P" ] && mv $B/downloaded-yandex "$P"
fi
md5sum $D/acoustic_model.nnet
nohup sh -c 'sleep 1; reboot' >/dev/null 2>&1 </dev/null &
REMOTE
echo "Перезагрузка; после неё сказать «Яндекс»."
