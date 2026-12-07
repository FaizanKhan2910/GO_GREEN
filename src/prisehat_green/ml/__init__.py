"""Supervised RGB vegetation segmentation tools.

No trained model is shipped with the package. Production inference only opts in
to a locally trained model whose held-out acceptance metadata passes policy.
"""

CLASS_NAMES = ("non_vegetation", "healthy_vegetation", "sparse_vegetation", "dry_vegetation")
VEGETATION_CLASS_IDS = (1, 2, 3)
METHOD_IDENTIFIER = "vegetation_classifier_ml_rgb"

__all__ = ["CLASS_NAMES", "METHOD_IDENTIFIER", "VEGETATION_CLASS_IDS"]
