"""Pack unsigned integers that use `bits` bits each into a compact byte string.

Without packing, a 6-bit value would still occupy a whole byte on disk and the
size saving would be fake. Values are written least-significant bit first.
"""

import numpy as np

CHUNK = 1 << 20  # values per chunk; a multiple of 8 so chunks end on byte boundaries


def pack(values: np.ndarray, bits: int) -> bytes:
    """Pack non-negative integers < 2**bits. Returns ceil(len * bits / 8) bytes."""
    if not 1 <= bits <= 32:
        raise ValueError(f"bits must be in 1..32, got {bits}")
    values = np.asarray(values).ravel()
    if values.size and (values.min() < 0 or values.max() >= (1 << bits)):
        raise ValueError(f"values do not fit in {bits} bits")
    if bits == 8:
        return values.astype(np.uint8).tobytes()
    if bits == 16:
        return values.astype("<u2").tobytes()

    values = values.astype(np.uint64)
    shifts = np.arange(bits, dtype=np.uint64)
    out = []
    for start in range(0, values.size, CHUNK):
        chunk = values[start:start + CHUNK]
        bit_matrix = ((chunk[:, None] >> shifts) & 1).astype(np.uint8)   # (n, bits)
        out.append(np.packbits(bit_matrix.ravel(), bitorder="little").tobytes())
    return b"".join(out)


def unpack(data: bytes, bits: int, count: int) -> np.ndarray:
    """Inverse of pack(). Returns `count` values as uint32."""
    if bits == 8:
        return np.frombuffer(data, dtype=np.uint8, count=count).astype(np.uint32)
    if bits == 16:
        return np.frombuffer(data, dtype="<u2", count=count).astype(np.uint32)

    raw = np.frombuffer(data, dtype=np.uint8)
    weights = (np.uint64(1) << np.arange(bits, dtype=np.uint64))
    out = np.empty(count, dtype=np.uint64)
    bytes_per_chunk = CHUNK * bits // 8
    for i, start in enumerate(range(0, count, CHUNK)):
        n = min(CHUNK, count - start)
        chunk_bytes = raw[i * bytes_per_chunk: i * bytes_per_chunk + (n * bits + 7) // 8]
        bit_stream = np.unpackbits(chunk_bytes, bitorder="little")[: n * bits]
        out[start:start + n] = bit_stream.reshape(n, bits).astype(np.uint64) @ weights
    return out.astype(np.uint32)


def packed_size(count: int, bits: int) -> int:
    """Bytes that pack() produces for `count` values."""
    if bits in (8, 16):
        return count * bits // 8
    full, rest = divmod(count, CHUNK)
    return full * (CHUNK * bits // 8) + (rest * bits + 7) // 8
