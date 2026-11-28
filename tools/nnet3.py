"""Чтение и запись acoustic_model.nnet спотера Яндекса (Kaldi nnet3 + слои Q16* Яндекса).

load() -> (config, order, comps); save() пишет файл обратно. Заводская модель
activation/yandex после load+save совпадает с оригиналом байт в байт.

    python3 nnet3.py acoustic_model.nnet   # список слоёв и размеров
"""
import struct, sys
import numpy as np


class R:
    def __init__(self, b):
        self.b, self.i = b, 0

    def skipws(self):
        while self.i < len(self.b) and self.b[self.i] in b' \n\t':
            self.i += 1

    def tok(self):
        self.skipws()
        j = self.b.index(b' ', self.i)
        t = self.b[self.i:j].decode()
        self.i = j + 1
        return t

    def peek(self):
        self.skipws()
        j = self.b.index(b' ', self.i)
        return self.b[self.i:j].decode()

    def expect(self, t):
        got = self.tok()
        assert got == t, (got, t, self.i)

    def int32(self):
        self.skipws()
        assert self.b[self.i] == 4, self.b[self.i]
        v = struct.unpack_from('<i', self.b, self.i + 1)[0]
        self.i += 5
        return v

    def int64(self):
        self.skipws()
        assert self.b[self.i] == 8
        v = struct.unpack_from('<q', self.b, self.i + 1)[0]
        self.i += 9
        return v

    def float32(self):
        self.skipws()
        assert self.b[self.i] == 4
        v = struct.unpack_from('<f', self.b, self.i + 1)[0]
        self.i += 5
        return v

    def fv(self):
        self.expect('FV')
        n = self.int32()
        v = np.frombuffer(self.b, '<f4', n, self.i).copy()
        self.i += 4 * n
        return v

    def sim(self):
        self.expect('SIM')
        r = self.int32()
        c = self.int32()
        m = np.frombuffer(self.b, '<i2', r * c, self.i).reshape(r, c).copy()
        self.i += 2 * r * c
        return m


def load(path):
    b = open(path, 'rb').read()
    assert b[:2] == b'\x00B'
    r = R(b)
    r.i = 2
    r.expect('<Nnet3>')
    j = b.index(b'<NumComponents>')
    config = b[r.i:j].decode()
    r.i = j
    r.expect('<NumComponents>')
    n = r.int32()
    comps = {}
    order = []
    for _ in range(n):
        r.expect('<ComponentName>')
        name = r.tok()
        typ = r.tok()
        c = {'type': typ}
        end = '</' + typ[1:]
        while r.peek() != end:
            key = r.tok()
            r.skipws()
            nxt = '' if r.b[r.i] in (4, 8) else r.peek()
            if nxt == 'FV':
                c[key] = r.fv()
            elif nxt == 'SIM':
                c[key] = r.sim()
            else:
                if key == '<Count>':
                    c[key] = r.int64()
                elif key == '<S>':
                    c[key] = r.float32()
                else:
                    c[key] = r.int32()
        r.expect(end)
        comps[name] = c
        order.append(name)
    return config, order, comps


def save(path, config, order, comps):
    out = bytearray(b'\x00B<Nnet3> ')
    out += config.encode()
    out += b'<NumComponents> ' + b'\x04' + struct.pack('<i', len(order))
    for n in order:
        c = comps[n]
        typ = c['type']
        out += b'<ComponentName> ' + n.encode() + b' ' + typ.encode() + b' '
        for k, v in c.items():
            if k == 'type':
                continue
            out += k.encode() + b' '
            if isinstance(v, np.ndarray) and v.dtype == np.int16:
                r, cc = v.shape
                out += b'SIM ' + b'\x04' + struct.pack('<i', r) + b'\x04' + struct.pack('<i', cc)
                out += v.astype('<i2').tobytes()
            elif isinstance(v, np.ndarray):
                out += b'FV ' + b'\x04' + struct.pack('<i', len(v)) + v.astype('<f4').tobytes()
            elif k == '<Count>':
                out += b'\x08' + struct.pack('<q', v)
            elif k == '<S>':
                out += b'\x04' + struct.pack('<f', v)
            else:
                out += b'\x04' + struct.pack('<i', v)
        out += b'</' + typ[1:].encode() + b' '
    out += b'</Nnet3> \n'
    open(path, 'wb').write(bytes(out))


if __name__ == '__main__':
    cfg, order, comps = load(sys.argv[1])
    for n in order:
        c = comps[n]
        desc = []
        for k, v in c.items():
            if k == 'type':
                continue
            if isinstance(v, np.ndarray):
                desc.append(f'{k}{list(v.shape)}')
            else:
                desc.append(f'{k}={v}')
        print(n, c['type'], ' '.join(desc))
