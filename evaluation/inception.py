"""The Inception features of ADM's evaluator, in PyTorch.

ADM feeds images to the 2015 TensorFlow Inception graph (classify_image_graph_def.pb) and reads

    pool_3:0                     -> pool    [N, 2048]   FID, precision / recall, and the input of the classifier
    mixed_6/conv:0 [..., :7]     -> spatial [N, 2023]   sFID (17 x 17 positions x the first 7 channels)
    pool_3 x softmax weights     -> logits  [N, 1008]   Inception Score (no bias)

torch-fidelity ships a PyTorch port of exactly that graph (weights converted from the .pb, the graph's own
bilinear resize to 299 x 299 and (x - 128) / 128 scaling), with the pool features and the bias-free logits as
outputs. The sFID features are not among its outputs and are taken here with a forward hook: in torch-fidelity's
weight conversion table the TensorFlow scope mixed_6/conv is the module Mixed_6d.branch1x1, and the tensor
mixed_6/conv:0 is that block's output after batch norm and ReLU, i.e. what the module returns.
The order of the 2023 values differs from ADM's (channel-first here), which does not change the Frechet distance.

Needs: torch, torch-fidelity (pip install --no-deps torch-fidelity). The weights (about 90 MB) are downloaded
from torch-fidelity's GitHub release on first use and cached by torch.hub.
torchvision is not needed: see `_inception_class`.
"""
import importlib
import importlib.util
import sys
import types

import torch

SPATIAL_CHANNELS = 7


def _inception_class():
    """
    torch-fidelity's FeatureExtractorInceptionV3, imported without running the package's __init__.py.

    `import torch_fidelity` imports all of its feature extractors and with them torchvision, which the Inception
    module does not use (it needs torch only). An environment whose torchvision does not match its PyTorch fails
    at that import. So the package is registered as an empty shell that only knows its folder, and Python then
    loads just the modules the Inception extractor asks for.
    """
    if "torch_fidelity" not in sys.modules:
        spec = importlib.util.find_spec("torch_fidelity")  # locates the package without importing it
        if spec is None or not spec.submodule_search_locations:
            raise ImportError("torch-fidelity is not installed in this environment: pip install --no-deps torch-fidelity")
        shell = types.ModuleType("torch_fidelity")
        shell.__path__ = list(spec.submodule_search_locations)
        sys.modules["torch_fidelity"] = shell
    return importlib.import_module("torch_fidelity.feature_extractor_inceptionv3").FeatureExtractorInceptionV3


class InceptionFeatures:
    def __init__(self, device, weights_path=None):
        self.device = device
        self.net = _inception_class()("inception-v3-compat", ["2048", "logits_unbiased"],
                                               feature_extractor_weights_path=weights_path).to(device).eval()
        self._spatial = None
        self.net.Mixed_6d.branch1x1.register_forward_hook(self._keep_spatial)

    def _keep_spatial(self, module, inputs, output):
        self._spatial = output[:, :SPATIAL_CHANNELS].flatten(1).float().clone()

    @torch.no_grad()
    def __call__(self, images):
        """images: uint8 [B, 3, H, W], values 0..255 -> (pool [B, 2048], spatial [B, 2023], logits [B, 1008]), float32."""
        if images.dtype != torch.uint8 or images.dim() != 4 or images.shape[1] != 3:
            raise ValueError(f"expected uint8 images [B, 3, H, W], got {images.dtype} {tuple(images.shape)}")
        pool, logits = self.net(images.to(self.device))
        return pool, self._spatial, logits
