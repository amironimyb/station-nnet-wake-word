"""Синтез обучающих записей: слово, созвучные слова, бытовые фразы.

Голоса: Piper (work/voices/*.onnx) и macOS say -v Milena. Итог: work/data/*.wav + meta.json.

    WAKE_WORD=Боря python3 gen_tts.py
"""
import os, subprocess, random, json, tempfile
import numpy as np
import soundfile as sf
import torch, torchaudio
from piper import PiperVoice, SynthesisConfig

WORK = os.environ.get('WORK', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work'))
OUT = os.path.join(WORK, 'data')
VOICES = os.path.join(WORK, 'voices')  # модели Piper ru_RU-*-medium.onnx (+ .json)
random.seed(1)

WORD = os.environ.get('WAKE_WORD', 'Боря')
POS = [WORD + p for p in ('', '!', '?', '.', ',', '…')]

# Созвучные слова под «Боря»; для другого слова составить свой список.

CONFUSABLE = ['Варя', 'буря', 'боль', 'бор', 'Борис', 'моря', 'горя', 'поря', 'боры', 'бояре',
              'добро', 'забор', 'сборы', 'бобёр', 'Бора', 'Борю', 'бура', 'Поля', 'Коля', 'Толя',
              'воля', 'доля', 'роль', 'больно', 'вроде', 'борщ', 'бодро', 'бурая', 'Боже', 'боярин',
              'Боб', 'Борн', 'кобра', 'Алиса', 'Яндекс', 'беру', 'бери', 'бурить', 'Галя', 'Юля',
              'Вера', 'ура', 'пора', 'гора', 'нора', 'Тора', 'хора', 'сорок', 'Боинг', 'вор']

SENT = """Включи музыку погромче
Какая погода завтра утром
Поставь будильник на семь часов
Расскажи анекдот
Сколько сейчас времени
Выключи свет в гостиной
Сделай потише пожалуйста
Что нового в мире
Давай поиграем в города
Включи радио Максимум
Найди рецепт борща
Сколько ехать до работы
Поставь таймер на десять минут
Кто выиграл вчерашний матч
Переведи слово собака на английский
Я пошёл в магазин, скоро вернусь
Мама, где мои ключи
Сегодня очень холодно на улице
Ты видел мой телефон
Давай закажем пиццу на ужин
Завтра надо рано вставать
Мы поедем на дачу в субботу
Какой красивый закат сегодня
Позвони бабушке вечером
Купи хлеба и молока
У нас закончился кофе
Дети уже спят, говори тише
Я не успеваю на встречу
Отличная идея, давай так и сделаем
Посмотрим фильм после ужина
Кот опять залез на шкаф
Нужно оплатить квитанции за свет
Где ты был всё это время
Сколько стоит новый телевизор
В пятницу будет дождь
Не забудь выключить утюг
Хочу научиться играть на гитаре
Мы встретимся у метро в шесть
Это была долгая неделя
Приготовь, пожалуйста, чай
Наш поезд отправляется в восемь
Он работает программистом в банке
Я прочитал интересную книгу
Сегодня по телевизору ничего нет
Давай сходим в кино на выходных
Машина опять не заводится
Помоги мне донести сумки
Отправь мне фотографии с праздника
Как прошёл твой день
Учитель задал много домашней работы
Спокойной ночи, до завтра
Доброе утро, как спалось
Нужно позвонить в управляющую компанию
Я забыл зонтик дома
Сколько градусов в комнате
Включи следующую песню
Поставь на паузу
Продолжи воспроизведение
Громкость на пять
Что за песня сейчас играет
Включи сказку для детей
Какие новости в спорте
Напомни мне купить подарок
Бабушка испекла пирожки с капустой
Собака лает на соседей
Мы переезжаем в новую квартиру
На работе сегодня аврал
Борщ получился очень вкусным
Буря мглою небо кроет
Варя пошла гулять с собакой
Боль в спине прошла через неделю
В сосновом бору много грибов
Борис Николаевич приедет завтра
На море сейчас тепло
С горя он съел весь торт
Коля и Толя играют в футбол
Пора собираться домой
Мы поднялись на высокую гору
Воля к победе важнее всего
Доброе слово и кошке приятно
Сборы заняли целый час
Бобёр построил плотину на реке
Голосовой помощник не понял команду
Интересно, а что там у соседей
Подожди минутку, я сейчас
Позови папу ужинать
Где пульт от телевизора
Батарея на телефоне садится
Нужно записаться к врачу
Включи мультики про Смешариков
Сыграй что-нибудь спокойное
Мне нравится эта мелодия
Убавь звук, я разговариваю
Какой сегодня день недели
Сколько будет двадцать на тридцать
Расскажи что-нибудь интересное
Хватит, остановись
Следующий трек
Повтори ещё раз
Ничего не надо, спасибо
Алиса, включи музыку
Яндекс, какая погода""".split('\n')


def trim(w, sr=16000, thr_db=-40):
    if len(w) == 0:
        return w
    frame = int(0.01 * sr)
    n = len(w) // frame
    e = np.array([np.sqrt(np.mean(w[i * frame:(i + 1) * frame] ** 2) + 1e-12) for i in range(n)])
    db = 20 * np.log10(e / (e.max() + 1e-12))
    idx = np.where(db > thr_db)[0]
    if len(idx) == 0:
        return w
    a, b = max(idx[0] - 2, 0), min(idx[-1] + 3, n)
    return w[a * frame:b * frame]


def to16k(w, sr):
    t = torch.tensor(w, dtype=torch.float32)
    if t.ndim > 1:
        t = t.mean(1)
    if sr != 16000:
        t = torchaudio.functional.resample(t, sr, 16000)
    return t.numpy()


def say(text, rate):
    with tempfile.TemporaryDirectory() as d:
        a = os.path.join(d, 'a.aiff')
        subprocess.run(['say', '-v', 'Milena', '-r', str(rate), '-o', a, text], check=True)
        w, sr = sf.read(a, dtype='float32')
    return to16k(w, sr)


def piper_synth(voice, text, ls, ns, nw):
    cfg = SynthesisConfig(length_scale=ls, noise_scale=ns, noise_w_scale=nw)
    chunks = list(voice.synthesize(text, syn_config=cfg))
    w = np.concatenate([c.audio_float_array for c in chunks])
    return to16k(w, chunks[0].sample_rate)


def main():
    os.makedirs(OUT, exist_ok=True)
    pvoices = {}
    for f in sorted(os.listdir(VOICES)):
        if f.endswith('.onnx'):
            pvoices[f.split('-')[1]] = PiperVoice.load(os.path.join(VOICES, f))
    meta = []

    def save(kind, w, text, voice):
        w = trim(w)
        if len(w) < 1600:
            return
        name = f'{kind}_{len(meta):05d}.wav'
        sf.write(os.path.join(OUT, name), w, 16000, subtype='PCM_16')
        meta.append({'file': name, 'kind': kind, 'text': text, 'voice': voice})

    def variants(text, kind, n_piper, n_say):
        for vn, v in pvoices.items():
            for _ in range(n_piper):
                ls = random.uniform(0.75, 1.35)
                ns = random.uniform(0.4, 1.0)
                nw = random.uniform(0.5, 1.1)
                save(kind, piper_synth(v, text, ls, ns, nw), text, vn)
        for _ in range(n_say):
            save(kind, say(text, random.randint(130, 230)), text, 'milena')

    for t in POS:
        variants(t, 'pos', 12, 6)
    for t in CONFUSABLE:
        variants(t, 'conf', 3, 2)
    for t in SENT:
        variants(t, 'neg', 1, 1)
    json.dump(meta, open(os.path.join(OUT, 'meta.json'), 'w'), ensure_ascii=False, indent=0)
    from collections import Counter
    print(Counter(m['kind'] for m in meta))


if __name__ == '__main__':
    main()
