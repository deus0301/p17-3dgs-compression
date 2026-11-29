"""The on-disk file: one standard .zip archive holding a JSON header plus named
byte blobs, each compressed with LZMA (default) or DEFLATE.

Why zip: it is one file, any zip tool can open it for inspection, Python reads
and writes it with the standard library, and its overhead (about 100 bytes per
entry) is negligible. Everything a decoder needs is inside, so the file size
is the full cost of the compressed scene.
"""

import json
import zipfile

FORMAT_VERSION = 1

_METHODS = {
    "lzma": (zipfile.ZIP_LZMA, None),
    "deflate": (zipfile.ZIP_DEFLATED, 9),
    "none": (zipfile.ZIP_STORED, None),
}


def save(path: str, header: dict, blobs: dict[str, bytes], compression: str = "lzma") -> None:
    """Write header (JSON-serialisable dict) and blobs to one archive."""
    if compression not in _METHODS:
        raise ValueError(f"compression must be one of {list(_METHODS)}")
    method, level = _METHODS[compression]
    header = dict(header, format_version=FORMAT_VERSION, blobs=sorted(blobs))
    with zipfile.ZipFile(path, "w", compression=method, compresslevel=level) as archive:
        archive.writestr("header.json", json.dumps(header, sort_keys=True))
        for name, data in blobs.items():
            archive.writestr(name, data)


def load(path: str) -> tuple[dict, dict[str, bytes]]:
    """Read back (header, blobs)."""
    with zipfile.ZipFile(path) as archive:
        header = json.loads(archive.read("header.json"))
        if header.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"unsupported format version {header.get('format_version')}")
        blobs = {name: archive.read(name) for name in header["blobs"]}
    return header, blobs


def blob_sizes(path: str) -> dict[str, int]:
    """Compressed bytes per entry, for size breakdowns of an encoded file."""
    with zipfile.ZipFile(path) as archive:
        return {info.filename: info.compress_size for info in archive.infolist()}
