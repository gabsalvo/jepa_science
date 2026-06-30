"""SIGReg: a clean, standalone PyTorch implementation of Sketched Isotropic
Gaussian Regularization from LeJEPA (Balestriero & LeCun, arXiv:2511.08544).

Public API:
    sigreg_loss(embeddings, ...) -> Tensor   # functional
    SIGReg(...)                              # nn.Module
"""

from .sigreg import SIGReg, epps_pulley_quadrature, sigreg_loss

__all__ = ["SIGReg", "sigreg_loss", "epps_pulley_quadrature", "__version__"]

__version__ = "0.1.0"
