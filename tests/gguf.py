"""Small GGUF files for tests: a header with a few entries and one tensor of random bytes."""
import random
import struct


def _text(s):
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def write(path, arch="qwen4exp", file_type=23, size=300_000, seed=1, tensor="token_embd.weight"):
    """general.architecture, general.file_type, a list of texts, and one F32 tensor of about size bytes."""
    rows = size // 4
    pairs = [
        _text("general.architecture") + struct.pack("<I", 8) + _text(arch),
        _text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 3) + _text("a") + _text("bc") + _text("def"),
        _text("general.file_type") + struct.pack("<II", 4, file_type),
    ]
    head = struct.pack("<IIQQ", 0x46554747, 3, 1, len(pairs)) + b"".join(pairs)
    head += _text(tensor) + struct.pack("<IQIQ", 1, rows, 0, 0)
    head += b"\0" * (-len(head) % 32)
    with open(path, "wb") as f:
        f.write(head + random.Random(seed).randbytes(rows * 4))
    return path
