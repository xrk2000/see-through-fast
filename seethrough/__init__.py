"""See-through application package. Importing it does not load GPU or web libraries."""
import os

# CLIP uses native PyTorch activations. Set these before Transformers/kernels
# import their decorators, including on the WebUI's first dependency probe.
os.environ.setdefault('USE_HUB_KERNELS', '0')
os.environ.setdefault('DISABLE_KERNEL_MAPPING', '1')  # older Transformers delegates to kernels

__version__ = '1.1.0'
