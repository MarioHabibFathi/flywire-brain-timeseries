"""Dual-backend (PyTorch + lazy TensorFlow) compressed Actor-Critic (v14.3 §6.6)."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

MASK_LOGIT_FILL: float = -1e9
CANONICAL_WEIGHT_KEYS: tuple[str, ...] = (
    "trunk_w",
    "trunk_b",
    "ln_weight",
    "ln_bias",
    "policy_w",
    "policy_b",
    "value_w",
    "value_b",
)


def apply_action_mask_np(logits: np.ndarray, action_mask: np.ndarray) -> np.ndarray:
    """Apply pre-sample boolean action mask by setting invalid logits to -1e9."""
    logits_f = np.asarray(logits, dtype=np.float32)
    mask_b = np.asarray(action_mask, dtype=bool)
    if logits_f.shape != mask_b.shape:
        raise ValueError(f"logits shape {logits_f.shape} != mask shape {mask_b.shape}.")
    if not np.all(np.any(mask_b, axis=-1)):
        raise ValueError("Each row of action_mask must allow at least one valid action.")
    return np.where(mask_b, logits_f, np.float32(MASK_LOGIT_FILL))


def _masked_softmax_and_log_probs_np(
    logits: np.ndarray, action_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    masked = apply_action_mask_np(logits, action_mask).astype(np.float64)
    shifted = masked - np.max(masked, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    exp_x = np.where(action_mask, exp_x, 0.0)
    sum_exp = np.sum(exp_x, axis=-1, keepdims=True)
    probs = exp_x / np.maximum(sum_exp, 1e-30)
    log_probs = shifted - np.log(np.maximum(sum_exp, 1e-30))
    return probs.astype(np.float32), log_probs.astype(np.float32)


def _sample_categorical_masked(probs: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    batch_size, n_actions = probs.shape
    cdf = np.cumsum(np.where(mask, probs, 0.0), axis=-1)
    row_sums = np.maximum(cdf[:, -1:], 1e-12)
    cdf = cdf / row_sums
    cdf[:, -1] = 1.0
    u = rng.random((batch_size, 1), dtype=np.float64)
    actions = np.sum(u >= cdf, axis=-1).astype(np.int64)
    actions = np.clip(actions, 0, n_actions - 1)
    invalid = ~mask[np.arange(batch_size), actions]
    if np.any(invalid):
        actions[invalid] = np.argmax(np.where(mask[invalid], probs[invalid], -1.0), axis=-1)
    return actions


class PyTorchActorCritic(nn.Module):
    """Compressed Actor-Critic in PyTorch: Linear -> LayerNorm -> GELU -> (Policy, Value)."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_dim: int = 128,
        device: str | torch.device = "cpu",
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.hidden_dim = int(hidden_dim)
        self.trunk_linear = nn.Linear(self.obs_dim, self.hidden_dim)
        self.trunk_ln = nn.LayerNorm(self.hidden_dim, eps=1e-5)
        self.policy_head = nn.Linear(self.hidden_dim, self.n_actions)
        self.value_head = nn.Linear(self.hidden_dim, 1)

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        nn.init.orthogonal_(self.trunk_linear.weight, gain=float(np.sqrt(2.0)), generator=gen)
        nn.init.zeros_(self.trunk_linear.bias)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01, generator=gen)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0, generator=gen)
        nn.init.zeros_(self.value_head.bias)
        self.to(torch.device(device))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw policy logits [B, A] and scalar value estimates [B]."""
        h = F.gelu(self.trunk_ln(self.trunk_linear(obs)))
        return self.policy_head(h), self.value_head(h).squeeze(-1)

    @staticmethod
    def masked_log_probs_and_entropy(
        logits: torch.Tensor, action_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute finite masked log_probs [B, A] and NaN-free entropy [B]."""
        mask_b = action_mask.to(dtype=torch.bool, device=logits.device)
        fill = torch.full_like(logits, MASK_LOGIT_FILL)
        masked_logits = torch.where(mask_b, logits, fill)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        probs = torch.where(mask_b, torch.softmax(masked_logits, dim=-1), torch.zeros_like(logits))
        ent_terms = torch.where(mask_b, probs * log_probs, torch.zeros_like(logits))
        entropy = -torch.sum(ent_terms, dim=-1)
        return log_probs, entropy


def _build_tf_actor_critic(
    obs_dim: int,
    n_actions: int,
    hidden_dim: int,
    device: str,
    seed: int,
) -> Any:
    """Lazily construct TensorFlowActorCritic without top-level TensorFlow imports."""
    import tensorflow as tf  # lazy import (Law 1)

    class TensorFlowActorCritic(tf.keras.Model):  # type: ignore[misc]
        """Compressed Actor-Critic in TensorFlow matching PyTorchActorCritic exactly."""

        def __init__(self) -> None:
            super().__init__(name="compressed_actor_critic")
            self.obs_dim = int(obs_dim)
            self.n_actions = int(n_actions)
            self.hidden_dim = int(hidden_dim)
            dev_lower = str(device).lower()
            has_gpu = bool(tf.config.list_physical_devices("GPU"))
            self._tf_device = "/GPU:0" if (dev_lower.startswith(("cuda", "gpu")) and has_gpu) else "/CPU:0"

            with tf.device(self._tf_device):
                self.trunk_linear = tf.keras.layers.Dense(
                    self.hidden_dim,
                    kernel_initializer=tf.keras.initializers.Orthogonal(gain=float(np.sqrt(2.0)), seed=int(seed)),
                    bias_initializer="zeros",
                    name="trunk_linear",
                )
                self.trunk_ln = tf.keras.layers.LayerNormalization(epsilon=1e-5, name="trunk_ln")
                self.policy_head = tf.keras.layers.Dense(
                    self.n_actions,
                    kernel_initializer=tf.keras.initializers.Orthogonal(gain=0.01, seed=int(seed) + 1),
                    bias_initializer="zeros",
                    name="policy_head",
                )
                self.value_head = tf.keras.layers.Dense(
                    1,
                    kernel_initializer=tf.keras.initializers.Orthogonal(gain=1.0, seed=int(seed) + 2),
                    bias_initializer="zeros",
                    name="value_head",
                )
                dummy = tf.zeros((1, self.obs_dim), dtype=tf.float32)
                self(dummy)

        def call(self, obs: Any, training: bool = False) -> tuple[Any, Any]:
            del training
            with tf.device(self._tf_device):
                obs_t = tf.cast(obs, tf.float32)
                h = tf.nn.gelu(self.trunk_ln(self.trunk_linear(obs_t)), approximate=False)
                logits = self.policy_head(h)
                values = tf.squeeze(self.value_head(h), axis=-1)
                return logits, values

        @staticmethod
        def masked_log_probs_and_entropy(logits: Any, action_mask: Any) -> tuple[Any, Any]:
            mask_b = tf.cast(action_mask, tf.bool)
            fill = tf.fill(tf.shape(logits), tf.constant(MASK_LOGIT_FILL, dtype=tf.float32))
            masked_logits = tf.where(mask_b, logits, fill)
            log_probs = tf.nn.log_softmax(masked_logits, axis=-1)
            probs = tf.where(mask_b, tf.nn.softmax(masked_logits, axis=-1), tf.zeros_like(logits))
            ent_terms = tf.where(mask_b, probs * log_probs, tf.zeros_like(logits))
            entropy = -tf.reduce_sum(ent_terms, axis=-1)
            return log_probs, entropy

    return TensorFlowActorCritic()


class DualBackendActorCritic:
    """Framework-agnostic wrapper over PyTorchActorCritic and lazy TensorFlowActorCritic."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_dim: int = 128,
        backend: Literal["pytorch", "tensorflow"] = "pytorch",
        device: str = "cpu",
        seed: int = 42,
    ) -> None:
        if int(obs_dim) < 1 or int(n_actions) < 2 or int(hidden_dim) < 1:
            raise ValueError(
                f"Invalid dims: obs_dim={obs_dim}, n_actions={n_actions}, hidden_dim={hidden_dim}."
            )
        if backend not in ("pytorch", "tensorflow"):
            raise ValueError(f"Unsupported backend {backend!r}; expected 'pytorch' or 'tensorflow'.")
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.hidden_dim = int(hidden_dim)
        self.backend = backend
        self.device = str(device)
        self.seed = int(seed)

        if backend == "pytorch":
            dev = "cuda" if (self.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
            self.device = dev
            self.model: Any = PyTorchActorCritic(
                self.obs_dim, self.n_actions, self.hidden_dim, device=dev, seed=self.seed
            )
        else:
            self.model = _build_tf_actor_critic(
                self.obs_dim, self.n_actions, self.hidden_dim, device=self.device, seed=self.seed
            )

    def _forward_numpy(self, obs_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        obs_f32 = np.asarray(obs_np, dtype=np.float32)
        if obs_f32.ndim != 2 or obs_f32.shape[1] != self.obs_dim:
            raise ValueError(f"Expected obs shape (B, {self.obs_dim}), got {obs_f32.shape}.")
        if self.backend == "pytorch":
            with torch.no_grad():
                obs_t = torch.as_tensor(obs_f32, dtype=torch.float32, device=self.model.trunk_linear.weight.device)
                logits_t, values_t = self.model(obs_t)
                return logits_t.detach().cpu().numpy(), values_t.detach().cpu().numpy()
        import tensorflow as tf  # lazy import

        logits_t, values_t = self.model(tf.convert_to_tensor(obs_f32, dtype=tf.float32))
        return logits_t.numpy(), values_t.numpy()

    def act_batch(
        self,
        obs_np: np.ndarray,
        mask_np: np.ndarray,
        rng: np.random.Generator,
        greedy: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample or greedily select valid actions returning (actions, log_probs, values)."""
        logits, values = self._forward_numpy(obs_np)
        mask_b = np.asarray(mask_np, dtype=bool)
        probs, log_probs_all = _masked_softmax_and_log_probs_np(logits, mask_b)
        if greedy:
            masked_logits = apply_action_mask_np(logits, mask_b)
            actions = np.argmax(masked_logits, axis=-1).astype(np.int64)
        else:
            actions = _sample_categorical_masked(probs, mask_b, rng)
        action_log_probs = log_probs_all[np.arange(actions.shape[0]), actions]
        return actions, action_log_probs.astype(np.float32), values.astype(np.float32)

    def greedy_actions(self, obs_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
        """Return argmax over pre-sample masked logits."""
        logits, _ = self._forward_numpy(obs_np)
        masked_logits = apply_action_mask_np(logits, np.asarray(mask_np, dtype=bool))
        return np.argmax(masked_logits, axis=-1).astype(np.int64)

    def action_probs(self, obs_np: np.ndarray, mask_np: np.ndarray | None = None) -> np.ndarray:
        """Return masked (or unmasked) softmax probabilities of shape (B, A)."""
        logits, _ = self._forward_numpy(obs_np)
        mask_b = np.ones_like(logits, dtype=bool) if mask_np is None else np.asarray(mask_np, dtype=bool)
        probs, _ = _masked_softmax_and_log_probs_np(logits, mask_b)
        return probs

    def value_batch(self, obs_np: np.ndarray) -> np.ndarray:
        """Return value estimates of shape (B,)."""
        _, values = self._forward_numpy(obs_np)
        return values.astype(np.float32)

    def export_weights_numpy(self) -> dict[str, np.ndarray]:
        """Export canonical float32 weights in (out_features, in_features) orientation."""
        if self.backend == "pytorch":
            m: PyTorchActorCritic = self.model
            return {
                "trunk_w": m.trunk_linear.weight.detach().cpu().numpy().astype(np.float32, copy=True),
                "trunk_b": m.trunk_linear.bias.detach().cpu().numpy().astype(np.float32, copy=True),
                "ln_weight": m.trunk_ln.weight.detach().cpu().numpy().astype(np.float32, copy=True),
                "ln_bias": m.trunk_ln.bias.detach().cpu().numpy().astype(np.float32, copy=True),
                "policy_w": m.policy_head.weight.detach().cpu().numpy().astype(np.float32, copy=True),
                "policy_b": m.policy_head.bias.detach().cpu().numpy().astype(np.float32, copy=True),
                "value_w": m.value_head.weight.detach().cpu().numpy().astype(np.float32, copy=True),
                "value_b": m.value_head.bias.detach().cpu().numpy().astype(np.float32, copy=True),
            }
        m_tf = self.model
        return {
            "trunk_w": np.ascontiguousarray(m_tf.trunk_linear.kernel.numpy().T, dtype=np.float32),
            "trunk_b": np.ascontiguousarray(m_tf.trunk_linear.bias.numpy(), dtype=np.float32),
            "ln_weight": np.ascontiguousarray(m_tf.trunk_ln.gamma.numpy(), dtype=np.float32),
            "ln_bias": np.ascontiguousarray(m_tf.trunk_ln.beta.numpy(), dtype=np.float32),
            "policy_w": np.ascontiguousarray(m_tf.policy_head.kernel.numpy().T, dtype=np.float32),
            "policy_b": np.ascontiguousarray(m_tf.policy_head.bias.numpy(), dtype=np.float32),
            "value_w": np.ascontiguousarray(m_tf.value_head.kernel.numpy().T, dtype=np.float32),
            "value_b": np.ascontiguousarray(m_tf.value_head.bias.numpy(), dtype=np.float32),
        }

    def load_weights_numpy(self, weights: dict[str, np.ndarray]) -> None:
        """Load canonical float32 weights into PyTorch or TensorFlow parameters."""
        missing = [k for k in CANONICAL_WEIGHT_KEYS if k not in weights]
        if missing:
            raise KeyError(f"Missing canonical actor-critic weight keys: {missing}")
        if self.backend == "pytorch":
            m: PyTorchActorCritic = self.model
            dev = m.trunk_linear.weight.device
            with torch.no_grad():
                m.trunk_linear.weight.copy_(torch.as_tensor(weights["trunk_w"], dtype=torch.float32, device=dev))
                m.trunk_linear.bias.copy_(torch.as_tensor(weights["trunk_b"], dtype=torch.float32, device=dev))
                m.trunk_ln.weight.copy_(torch.as_tensor(weights["ln_weight"], dtype=torch.float32, device=dev))
                m.trunk_ln.bias.copy_(torch.as_tensor(weights["ln_bias"], dtype=torch.float32, device=dev))
                m.policy_head.weight.copy_(torch.as_tensor(weights["policy_w"], dtype=torch.float32, device=dev))
                m.policy_head.bias.copy_(torch.as_tensor(weights["policy_b"], dtype=torch.float32, device=dev))
                m.value_head.weight.copy_(torch.as_tensor(weights["value_w"], dtype=torch.float32, device=dev))
                m.value_head.bias.copy_(torch.as_tensor(weights["value_b"], dtype=torch.float32, device=dev))
            return
        m_tf = self.model
        m_tf.trunk_linear.kernel.assign(np.ascontiguousarray(weights["trunk_w"].T, dtype=np.float32))
        m_tf.trunk_linear.bias.assign(np.ascontiguousarray(weights["trunk_b"], dtype=np.float32))
        m_tf.trunk_ln.gamma.assign(np.ascontiguousarray(weights["ln_weight"], dtype=np.float32))
        m_tf.trunk_ln.beta.assign(np.ascontiguousarray(weights["ln_bias"], dtype=np.float32))
        m_tf.policy_head.kernel.assign(np.ascontiguousarray(weights["policy_w"].T, dtype=np.float32))
        m_tf.policy_head.bias.assign(np.ascontiguousarray(weights["policy_b"], dtype=np.float32))
        m_tf.value_head.kernel.assign(np.ascontiguousarray(weights["value_w"].T, dtype=np.float32))
        m_tf.value_head.bias.assign(np.ascontiguousarray(weights["value_b"], dtype=np.float32))


CompressedActorCritic = DualBackendActorCritic
