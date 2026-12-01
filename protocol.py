"""MaixSense A010 packet stream and quantization."""
from dataclasses import dataclass
import struct
import numpy as np

HEAD = b'\x00\xff'
TAILS = (0xdd, 0xcc)
SHAPES = {(100, 100), (50, 50), (25, 25)}
LENGTHS = {16 + r*c for r, c in SHAPES}

@dataclass(frozen=True)
class Frame:
    id: int
    raw: np.ndarray

class FrameParser:
    def __init__(self):
        self.buffer = bytearray()
        self.bad = 0

    def feed(self, chunk):
        self.buffer.extend(chunk)
        frames = []
        b = self.buffer
        while True:
            start = b.find(HEAD)
            if start < 0:
                b[:] = b'\x00' if b.endswith(b'\x00') else b''
                break
            if start:
                del b[:start]
            if len(b) < 4:
                break
            length = struct.unpack_from('<H', b, 2)[0]
            if length not in LENGTHS:
                self.bad += 1
                del b[:1]
                continue
            if len(b) < 20:
                break
            rows, cols = b[14:16]
            if (rows, cols) not in SHAPES or rows*cols != length-16:
                self.bad += 1
                del b[:1]
                continue
            total = length + 6
            if len(b) < total:
                break
            if b[total-1] not in TAILS or (sum(b[:total-2]) & 255) != b[total-2]:
                self.bad += 1
                del b[:1]
                continue
            frame_id = struct.unpack_from('<H', b, 16)[0]
            raw = np.frombuffer(bytes(b[20:total-2]), dtype=np.uint8).reshape(rows, cols)
            frames.append(Frame(frame_id, raw))
            del b[:total]
        return frames


def decode_mm(raw, unit=0, exclude_saturated=True):
    p = raw.astype(np.float32)
    depth = (p/5.1)**2 if unit == 0 else p*unit
    invalid = raw == 0
    if exclude_saturated:
        invalid |= raw == 255
    depth[invalid] = np.nan
    return depth
