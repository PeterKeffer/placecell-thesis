"""Optional GPU implementations for spatial model training."""

from .recurrent import fused_recurrent

__all__ = ["fused_recurrent"]
