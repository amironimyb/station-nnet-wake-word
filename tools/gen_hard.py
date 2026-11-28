"""Трудные негативы: созвучные «Боря» слова и фразы (дописываются в work/data)."""
import json, os, random
import gen_tts as g
from piper import PiperVoice
random.seed(5)
HARD = ['горя', 'моря', 'Варя', 'буря', 'бурая', 'сборы', 'воля', 'Поля', 'доля', 'Горя', 'хворь',
        'боря́тся', 'пора', 'бора', 'Зоря', 'заря', 'Дуня', 'Таня', 'Соня', 'Боже', 'боров', 'горе',
        'море', 'Бобо', 'Борн', 'Галя', 'Валя', 'Кира', 'Вова', 'Лёва', 'Гоша', 'Тоня', 'Боня', 'Бойко',
        'горя́чо', 'с моря', 'от горя', 'Варя, привет', 'буря мглою', 'на море', 'Зоря Варя', 'бурая собака']
meta = json.load(open(os.path.join(g.OUT, 'meta.json')))
pv = {f.split('-')[1]: PiperVoice.load(os.path.join(g.VOICES, f)) for f in sorted(os.listdir(g.VOICES)) if f.endswith('.onnx')}
def save(kind, w, text, voice):
    w = g.trim(w)
    if len(w) < 1600: return
    name = f'{kind}_{len(meta):05d}.wav'
    g.sf.write(os.path.join(g.OUT, name), w, 16000, subtype='PCM_16')
    meta.append({'file': name, 'kind': kind, 'text': text, 'voice': voice})
for t in HARD:
    for vn, v in pv.items():
        for _ in range(6):
            save('hard', g.piper_synth(v, t, random.uniform(0.75, 1.35), random.uniform(0.4, 1.0), random.uniform(0.5, 1.1)), t, vn)
    for _ in range(4):
        save('hard', g.say(t, random.randint(130, 230)), t, 'milena')
json.dump(meta, open(os.path.join(g.OUT, 'meta.json'), 'w'), ensure_ascii=False, indent=0)
from collections import Counter; print(Counter(m['kind'] for m in meta))
