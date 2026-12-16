"""cuTile Python source emission facade for target-neutral tiled stages."""

from __future__ import annotations

from ._codegen_backward import _embed_passthrough_aliases, emit_cutile_backward_source
from ._codegen_forward import emit_cutile_source

__all__ = [
    "_embed_passthrough_aliases",
    "emit_cutile_backward_source",
    "emit_cutile_source",
]
