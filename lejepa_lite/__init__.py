"""LeJEPA-lite: minimal annotated LeJEPA trainer built on the jepa_science package."""

from .train import Config, Encoder, History, smoke_run, train

__all__ = ["Config", "Encoder", "History", "train", "smoke_run"]
