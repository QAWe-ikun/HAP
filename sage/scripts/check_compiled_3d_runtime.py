import torch
from pytorch3d import _C as pytorch3d_extension
import nvdiffrast.torch as dr


if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available to PyTorch")

context = dr.RasterizeCudaContext(device="cuda")
print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch3D extension:", pytorch3d_extension.__file__)
print("nvdiffrast context:", type(context).__name__)
