from dataclasses import dataclass, field
from typing import List, Literal, Optional

from util.hparams import HyperParams


def validate_min_steps_before_nll_stop(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(
            "solver_min_steps_before_nll_stop must be a positive integer"
        )
    return value


def validate_solver_l1_layer_scales(
    value,
    *,
    num_layers: int,
) -> Optional[List[float]]:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise ValueError("solver_l1_layer_scales must be a list of positive floats")
    if len(value) != num_layers:
        raise ValueError(
            f"solver_l1_layer_scales length {len(value)} must match layers length {num_layers}"
        )

    normalized = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or item <= 0:
            raise ValueError("solver_l1_layer_scales must contain positive floats")
        normalized.append(float(item))

    if normalized[-1] != 1.0:
        raise ValueError(
            "solver_l1_layer_scales must keep the final layer anchored at 1.0"
        )

    return normalized


@dataclass
class STOHyperParams(HyperParams):
    # MEMIT-compatible fields (shared with stock MEMIT for key/cov reuse)
    layers: List[int]
    layer_selection: Literal["all", "random"]
    fact_token: Literal["last", "subject_first", "subject_last", "subject_first_after_last"]
    v_num_grad_steps: int
    v_lr: float
    v_loss_layer: int
    v_weight_decay: float
    clamp_norm_factor: float
    kl_factor: float
    mom2_adjustment: bool
    mom2_update_weight: float

    # Module templates
    rewrite_module_tmp: str
    layer_module_tmp: str
    mlp_module_tmp: str
    attn_module_tmp: str
    ln_f_module: str
    lm_head_module: str

    # Statistics
    mom2_dataset: str
    mom2_n_samples: int
    mom2_dtype: str

    # Sparse residual solver
    solver_l1_lambda: float
    solver_num_steps: int
    solver_lr: float
    solver_weight_decay: float
    solver_kl_factor: float
    solver_early_stop_loss: float = field(default=5e-2, kw_only=True)
    solver_skip_layer_loss_threshold: Optional[float] = field(default=None, kw_only=True)
    solver_skip_layer_nll_threshold: Optional[float] = field(default=None, kw_only=True)
    solver_early_stop_nll: Optional[float] = field(default=None, kw_only=True)
    solver_min_steps_before_nll_stop: int = field(default=1, kw_only=True)
    solver_l1_layer_scales: Optional[List[float]] = field(default=None, kw_only=True)
    solver_sparsity_threshold: float = field(default=0.05, kw_only=True)
    model_dtype: Optional[str] = field(default=None, kw_only=True)
    model_name: Optional[str] = field(default=None, kw_only=True)
    residual_allocation: Literal["dynamic_remaining", "legacy_fixed_scales"] = "dynamic_remaining"
    layer_update_scales: Optional[List[float]] = None

    # Requests optimized together in one compute_r call; 1 keeps the per-request loop.
    solver_batch_size: int = field(default=1, kw_only=True)
    # Closed-form host: MEMIT covariance solve or AlphaEdit null-space solve.
    solver_host: Literal["memit", "alphaedit"] = field(default="memit", kw_only=True)
    nullspace_threshold: Optional[float] = field(default=None, kw_only=True)
    L2: Optional[float] = field(default=None, kw_only=True)

    def __post_init__(self):
        self.solver_min_steps_before_nll_stop = validate_min_steps_before_nll_stop(
            self.solver_min_steps_before_nll_stop
        )
        self.solver_l1_layer_scales = validate_solver_l1_layer_scales(
            self.solver_l1_layer_scales,
            num_layers=len(self.layers),
        )
