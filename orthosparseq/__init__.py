"""OrthoSparseQ: Decoupled Orthogonal Dead-Zone Conditioning for Sparse, Quantized, Lipschitz-Controlled Networks."""

from .activations import DecoupledCReLU, DecoupledCST, soft_density
from .quant import CoupledDeadZoneQuantizer, folded_grouped_hadamard_weights, grouped_hadamard_matrix
from .layers import (
    CenterNorm,
    DecoupledLinear,
    DecoupledConv2d,
    SCSLLBlock2d,
    SCSLLLinear,
    SCSA,
)
from .losses import MACSparsityBudgetLoss, parseval_loss, ocnn_toeplitz_loss
from .optim import Muon, split_muon_param_groups

__all__ = [
    "DecoupledCReLU",
    "DecoupledCST",
    "soft_density",
    "CoupledDeadZoneQuantizer",
    "grouped_hadamard_matrix",
    "folded_grouped_hadamard_weights",
    "CenterNorm",
    "DecoupledLinear",
    "DecoupledConv2d",
    "SCSLLBlock2d",
    "SCSLLLinear",
    "SCSA",
    "MACSparsityBudgetLoss",
    "parseval_loss",
    "ocnn_toeplitz_loss",
    "Muon",
    "split_muon_param_groups",
]
