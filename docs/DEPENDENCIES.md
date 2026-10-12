# Dependency baseline

- ns-3 3.40 release.
- 5G-LENA branch `5g-lena-v2.6.y`, commit `f2412cb6a59377491d692cad46abf8c733bddffd`.
- ns3-gym branch `app-ns-3.36+`, commit `cfff7f3217b7da2c263c717a4540d6adf189eeb1`.
- Python with NumPy and PyTorch; plotting helpers additionally require Matplotlib. Optional gym transport requires ns3-gym Python dependencies. The tested primary transport is stdio.

The NR patch was checked against the exact documented NR commit. Both patches were applied to an isolated copy of baseline files and the outputs matched development sources byte-for-byte. No original installation files were changed.

The complete CP2 Word document is intentionally excluded: it contains a student identifier and personal author/revision metadata. Consult the formula audit and selected methodology excerpts; publication rights and confidentiality of the complete proposal have not been established.
