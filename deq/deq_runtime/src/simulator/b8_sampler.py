"""Replay the shots of a Stim ``b8`` file, such as one from ``deq sample --simulator jit``.

Each call to ``sample`` returns the next shot's measurements, packed eight per
byte with the first measurement in the least significant bit, which is both the
``b8`` layout and the packed form the runtime accepts. ``config["path"]`` names
the file; a ``.gz`` name is decompressed. When ``config["loss_path"]`` is also
provided, ``sample`` returns ``(measurements_bytes, loss_mask_bytes)``.
"""

import gzip


def _open_b8(path: str):
    return gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb")


class Sampler:
    def __init__(self, circuit_text: str, config: dict) -> None:
        path = config["path"]
        self._file = _open_b8(path)
        self._bytes = (int(config["num_measurements"]) + 7) // 8
        skipped = int(config.get("skip_shots", 0)) * self._bytes
        if skipped and len(self._file.read(skipped)) != skipped:
            raise ValueError(f"{path} holds fewer shots than skip_shots")
        self._path = path
        loss_path = config.get("loss_path")
        self._loss_path = loss_path
        self._loss_file = _open_b8(loss_path) if loss_path else None
        if self._loss_file is not None and skipped and len(self._loss_file.read(skipped)) != skipped:
            raise ValueError(f"{loss_path} holds fewer shots than skip_shots")

    def sample(self) -> bytes | tuple[bytes, bytes]:
        shot = self._file.read(self._bytes)
        if len(shot) != self._bytes:
            raise ValueError(f"{self._path} has no more shots")
        if self._loss_file is None:
            return shot
        loss = self._loss_file.read(self._bytes)
        if len(loss) != self._bytes:
            raise ValueError(f"{self._loss_path} has no more shots")
        return shot, loss
