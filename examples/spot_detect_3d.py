# trying to do 3D spot detection with packages other than big-fish


import argparse
from pathlib import Path
import pandas as pd
# import localize_psf
# from ryomen import Slicer
# from ryomen.stitcher import Stitcher
# from examples.localize_ufish_prior import localize_ufish_prior
# import ufish 
# from ufish.api import UFish
import numpy as np
# import zarr
# from yaozarrs import v05
# from yaozarrs import open_group
from localize_psf.config import LocalizationConfig
from localize_psf.localization_io import open_image
from localize_psf.workflow import localize_ufish_prior

def parse_args():
    parser = argparse.ArgumentParser(
        description="Detect smFISH spots in 3D"
    )
    parser.add_argument(
        "root_path",
        type=Path,
        help="Root experiment folder (example: /data/smFISH/20251028_bartelle_smFISH_mm_microglia_newbuffers)",
    )
    return parser.parse_args()

def main(root_path: Path):

    # import cupy as cp
    import torch
    import onnxruntime as ort
    # import dask.array as da

    ort.preload_dlls()
    device = f"cuda:{torch.cuda.current_device()}"
    print(device)

    # print("CUDA available:", torch.cuda.is_available())
    # print("CUDA version:", torch.version.cuda)
    # print("GPU count:", torch.cuda.device_count())

    # for i in range(torch.cuda.device_count()):
    #     print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    #     print(f"  VRAM: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GiB")

    # print("ONNX Runtime version:", ort.__version__)
    # print("Device:", ort.get_device())
    # print("Available providers:", ort.get_available_providers())
    # print("CUDA available:", "CUDAExecutionProvider" in ort.get_available_providers())

    root_path = Path(root_path).expanduser().resolve()

    # construct the file path
    input_path = (
        root_path
        / Path("qi2labdatastore")
        / Path("readouts")
        / Path("tile0000")
        / Path("bit005")
        / Path("registered_decon_data.ome.zarr")
    )

    data, calibration = open_image(str(input_path))
    image = np.asarray(data)  # TCZYX: timepoint 0, channel 0
    print(image.shape)
    config = LocalizationConfig(
        voxel_size_zyx_um=tuple(calibration["voxel_size_zyx_um"]),
        origin_zyx_um=tuple(calibration["origin_zyx_um"]),
        fit_roi_size_um=(3.0, 1.5, 1.5), 
        numerical_aperture=1.35,
        wavelength_um=0.515,
        refractive_index=1.51,
        intensity_threshold=0.1, # cutoff for ufish probability for a spot to be counted
        inference_batch_size=32, # how much parallelization
        roi_batch_size=8196, # how many spots it fits in parallel on GPU
        return_covariance=True,
    )

    result = localize_ufish_prior(image, config, model="3d", ufish_weights="v1.0-alldata-ufish_c32.onnx") # the fitted spots, using the model for FISH data
    accepted = result["success"] & result["filter_pass"] # did the model converge
    parameters = result["fit_params"][accepted] 
    centers_zyx_um = parameters[:, (3, 2, 1)]
    parameter_names = result["parameter_names"]
    print(parameter_names)

if __name__ == "__main__":
    args = parse_args()
    main(args.root_path)