"""Custom Metal kernels for Qwen4-35B-A3B verify and decode paths."""

from .drafter_fast import FastDFlash2Draft, grouped_conv_metal
from .gdn_qsa import (
    gated_delta_packed_hist_metal,
    gdn_conv_silu_qknorm_metal,
    qsa_gate_sigmoid_metal,
    rms_norm_gated_sigmoid_metal,
)
from .hc import (
    gated_residual_from_normed,
    gated_residual_fused,
    hc_down_silu_inject_metal,
    hc_inject_and_norm_metal,
    hc_inject_metal,
    hc_norm_metal,
    hc_up_mix_metal,
)
from .moe import (
    moe_gate_bf16_metal,
    moe_reduce_shared_metal,
    moe_route_compact_metal,
    moe_route_runs_metal,
    moe_run_down_6bit,
    moe_run_gate_up_swiglu_6bit,
    sparse_moe_fused,
)
from .qmm8 import concat_quantized_linears, skinny_qmm_8bit
from .topk_fast import topk_exact_metal, topk_sorted_metal

__all__ = [
    "FastDFlash2Draft",
    "concat_quantized_linears",
    "gated_delta_packed_hist_metal",
    "gated_residual_from_normed",
    "gated_residual_fused",
    "gdn_conv_silu_qknorm_metal",
    "grouped_conv_metal",
    "hc_down_silu_inject_metal",
    "hc_inject_and_norm_metal",
    "hc_inject_metal",
    "hc_norm_metal",
    "hc_up_mix_metal",
    "moe_gate_bf16_metal",
    "moe_reduce_shared_metal",
    "moe_route_compact_metal",
    "moe_route_runs_metal",
    "moe_run_down_6bit",
    "moe_run_gate_up_swiglu_6bit",
    "qsa_gate_sigmoid_metal",
    "rms_norm_gated_sigmoid_metal",
    "skinny_qmm_8bit",
    "sparse_moe_fused",
    "topk_exact_metal",
    "topk_sorted_metal",
]
