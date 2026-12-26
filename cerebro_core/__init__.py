"""
cerebro_core: Shared model-agnostic infrastructure for CerebroSpheroid V5, V6, and future versions.

Contains reusable subsystems that live *around* the model:
  - Synchronization & Vault: `cloud_sync`, `hf_utils`, `sync.website_ckpt_sync`
  - Curriculum & Data: `corpus`, `elastic_window`, `rectified_streamer`, `graded_curriculum`, `smart_mixture`
  - Knowledge, Verification & Tooling: `factual_knowledge_engine`, `grpo_verifiers`, `cerebro_reward_model`,
    `agentic_harness`, `identity_sanitizer`, `tools.*`
  - Expansion: `cortical_expansion`
  - JAX Infrastructure & Optimizers: `jax.scmer`, `jax.negative_covariance`, `jax.spheroid_optimizer`,
    `jax.scmer_optimizer`, `jax.sharding`, `jax.oom_recovery`, `jax.quantize`, `jax.rendezvous`, `jax.data_streamer`
  - Model Adapter Seam: `model_registry`
"""

__version__ = "0.1.0"
