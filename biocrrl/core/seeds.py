"""Order-independent deterministic seed streams for Bio-CR-RL v14.4."""

from __future__ import annotations

import numpy as np
import torch

NAMED_SEED_STREAMS: tuple[str, ...] = (
    "w_in",
    "phi",
    "nulls",
    "noise",
    "ppo",
    "shuffle",
    "plastic",
    "router",
)


class SeedRegistry:
    """Registry pre-spawning isolated deterministic streams in fixed order."""

    def __init__(
        self,
        master_seed: int = 42,
        *,
        _seed_seq: np.random.SeedSequence | None = None,
    ) -> None:
        self.master_seed: int = int(master_seed)
        self._root: np.random.SeedSequence = (
            _seed_seq if _seed_seq is not None else np.random.SeedSequence(self.master_seed)
        )
        children = self._root.spawn(len(NAMED_SEED_STREAMS))
        self._streams: dict[str, np.random.SeedSequence] = dict(
            zip(NAMED_SEED_STREAMS, children, strict=True)
        )

    def _get_stream_seq(self, stream: str) -> np.random.SeedSequence:
        if stream not in self._streams:
            raise KeyError(
                f"Unknown seed stream {stream!r}. Expected one of {NAMED_SEED_STREAMS}."
            )
        seq = self._streams[stream]
        return np.random.SeedSequence(seq.entropy, spawn_key=seq.spawn_key)

    def seed_sequence(self, stream: str) -> np.random.SeedSequence:
        """Return an isolated copy of the named SeedSequence."""
        return self._get_stream_seq(stream)

    def numpy_rng(self, stream: str) -> np.random.Generator:
        """Return a deterministic NumPy Generator for the named stream."""
        return np.random.default_rng(self._get_stream_seq(stream))

    def torch_generator(
        self,
        stream: str,
        device: str | torch.device = "cpu",
    ) -> torch.Generator:
        """Return a deterministic PyTorch Generator for the named stream."""
        seq = self._get_stream_seq(stream)
        seed_63 = int(seq.generate_state(1, dtype=np.uint64)[0]) & ((1 << 63) - 1)
        gen = torch.Generator(device=device)
        gen.manual_seed(seed_63)
        return gen

    def int_seed(self, stream: str) -> int:
        """Return a deterministic 31-bit positive int in [1, 2**31 - 1]."""
        seq = self._get_stream_seq(stream)
        val = int(seq.generate_state(1, dtype=np.uint32)[0]) & 0x7FFFFFFF
        return max(val, 1)

    def fork(self, sub_key: int) -> SeedRegistry:
        """Derive an isolated child SeedRegistry for a fold or null index."""
        key_int = int(sub_key)
        sign_bit = 0 if key_int >= 0 else 1
        child_root = np.random.SeedSequence(
            self._root.entropy,
            spawn_key=(*self._root.spawn_key, sign_bit, abs(key_int)),
        )
        return SeedRegistry(master_seed=self.master_seed, _seed_seq=child_root)


def enable_deterministic_algorithms() -> None:
    """Enable PyTorch deterministic algorithms with warn_only=True."""
    torch.use_deterministic_algorithms(True, warn_only=True)
