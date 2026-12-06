"""Vendored SeedVR2 core (see-through-fast modification).

The upstream package ``__init__`` re-exported ComfyUI glue
(``src.interfaces.comfyui_node``) and eagerly imported every subsystem.
see-through-fast ships the tree without the ComfyUI interfaces directory and
imports submodules directly (``seethrough.vendor.seedvr2.src.core.infer`` etc.),
so this re-export shim is intentionally emptied. See ../VENDORED.md.
"""