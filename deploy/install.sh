#!/bin/sh
# Ставит свою модель вместо «Яндекс» на Станции Лайт 2 через заводской каталог.
# Проверено: Станция Лайт 2 (Plum), прошивка 0.372.1.13.4794666714.20261021.136.
#
# Что делает:
#  1. бэкап в /data/opt/wakeword: заводской каталог activation/yandex и spotter.json;
#  2. кладёт модель в /system/vendor/quasar/spotter_models/activation/yandex (rootfs rw -> ro);
#  3. в /data/quasar/data/spotter.json очищает crc/path/url у activation/yandex и уносит
#     скачанный каталог в бэкап - иначе движок сверит архив и возьмёт скачанную модель;
#  4. chattr +i на spotter.json и /data/quasar/data/spotter_model (запрет перекачки,
#     в том числе для остальных моделей), перезагрузка.
# Откат: sh deploy/rollback.sh <IP>
#   sh deploy/install.sh <IP> <model.nnet> [порт SSH, по умолчанию 2222]
set -eu
IP=${1:?IP колонки}; MODEL=${2:?файл модели}; PORT=${3:-2222}
R="ssh -p $PORT root@$IP"
$R "mkdir -p /data/opt/wakeword"
$R "cat > /data/opt/wakeword/model.nnet" < "$MODEL"
WANT=$(md5 -q "$MODEL" 2>/dev/null || md5sum "$MODEL" | cut -d' ' -f1)
$R 'sh -s' <<REMOTE
set -eu
B=/data/opt/wakeword
D=/system/vendor/quasar/spotter_models/activation/yandex
J=/data/quasar/data/spotter.json
M=/data/quasar/data/spotter_model
test "\$(md5sum \$B/model.nnet | cut -d' ' -f1)" = "$WANT"
[ -d \$B/system-yandex ] || cp -a \$D \$B/system-yandex
[ -f \$B/spotter.json.orig ] || cp \$J \$B/spotter.json.orig
chattr -i \$J \$M 2>/dev/null || true
OLD=\$(grep -o '"path":"[^"]*","type":"activation/yandex"' \$J | cut -d'"' -f4 || true)
mount -o remount,rw /
cp \$B/model.nnet \$D/acoustic_model.nnet.new
mv \$D/acoustic_model.nnet.new \$D/acoustic_model.nnet
sync
mount -o remount,ro /
sed 's#"crc":"[^"]*","path":"[^"]*","type":"activation/yandex","url":"[^"]*"#"crc":"","path":"","type":"activation/yandex","url":""#' \$J > \$J.new
grep -q '"crc":"","path":"","type":"activation/yandex","url":""' \$J.new
mv \$J.new \$J
if [ -n "\$OLD" ] && [ -d "\$OLD" ]; then mv "\$OLD" \$B/downloaded-yandex; fi
chattr +i \$J \$M
md5sum \$D/acoustic_model.nnet
nohup sh -c 'sleep 1; reboot' >/dev/null 2>&1 </dev/null &
REMOTE
echo "Перезагрузка. Проверка после загрузки:"
echo "  ssh -p $PORT root@$IP 'grep \"created ACTIVATION\" /data/quasar/daemons_logs/maind.log'"
