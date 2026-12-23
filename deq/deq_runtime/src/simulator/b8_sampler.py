"""Replay the shots of a Stim ``b8`` file, such as one from ``deq sample --simulator jit``.

Each call to ``sample`` returns the next shot's measurements, packed eight per
byte with the first measurement in the least significant bit, which is both the
``b8`` layout and the packed form the runtime accepts. ``config["path"]`` names
the file; a ``.gz`` name is decompressed.
"""

import gzip


class Sampler:
    def __init__(self, circuit_text: str, config: dict) -> None:
        path = config["path"]
        self._file = gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb")
        self._bytes = (int(config["num_measurements"]) + 7) // 8
        skipped = int(config.get("skip_shots", 0)) * self._bytes
        if skipped and len(self._file.read(skipped)) != skipped:
            raise ValueError(f"{path} holds fewer shots than skip_shots")
        self._path = path

    def sample(self) -> bytes:
        shot = self._file.read(self._bytes)
        if len(shot) != self._bytes:
            raise ValueError(f"{self._path} has no more shots")
        return shot
