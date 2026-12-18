# trying to do 3D spot detection with packages other than big-fish


import argparse
from pathlib import Path
import pandas as pd
import localize_psf
# from ryomen import Slicer
# from ryomen.stitcher import Stitcher
# from examples.localize_ufish_prior import localize_ufish_prior
import ufish 
from ufish.api import UFish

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

    import cupy as cp
    import torch
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA version:", torch.version.cuda)
    print("GPU count:", torch.cuda.device_count())

    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GiB")


    # local_gpu_id = 1
    # torch.cuda.set_device(local_gpu_id)
    # cp.cuda.Device(local_gpu_id).use() 


    import onnxruntime as ort

    print("ONNX Runtime version:", ort.__version__)
    print("Device:", ort.get_device())
    print("Available providers:", ort.get_available_providers())
    print("CUDA available:", "CUDAExecutionProvider" in ort.get_available_providers())

    session = ort.InferenceSession(
        "model.onnx",
        providers=[
            ("CUDAExecutionProvider", {"device_id": 0}),
            "CPUExecutionProvider",
        ],
    )

    print(session.get_providers())


    root_path = Path(root_path).expanduser().resolve()

    ufish = UFish()
    ufish.load_weights()

    input_path_tiff = root_path / "fused"
    input_path_zarr = root_path / "qi2labdatastore" / "readouts" # stored by tile, bit then look in registered_decon_data.ome.zarr
    output_path = root_path / "big_fish" / "results" / "all_tiles_3D"

    # Create output directory if needed
    output_path.mkdir(parents=True, exist_ok=True)

    # metadata_path = root_path / "scan_metadata.csv"
    # metadata = pd.read_csv(metadata_path, index_col=0)

    # # Obtain camera metadata
    # na = metadata['na'][0]

    # # Wavelengths of the channels
    # lambda_red = 670 # Alexa647
    # lambda_yellow = 590 # Atto565
    
    image = zarr.open(str(input_path_zarr / "tile0000" / "bit001" / "registered_decon_data.ome.zarr" / "0"))

    spots = ufish.predict(image)

    print(spots)

    # metadata = {
    #     "numerical_aperture": 1.3,
    #     "wavelength_um": 0.515,
    #     "refractive_index": 1.51,
    #     "relative_sigma_range": (0.5, 2.0),
    #     "fit_roi_size_um": (3.0, 1.5, 1.5),
    # }
    # result = localize_ufish_prior("spots.ome.zarr", metadata, output_dir="localizations")

    # accepted = result["fit_results"]["success"]
    # parameters = result["fit_results"]["fit_params"][accepted]
    # centers_zyx_um = parameters[:, (3, 2, 1)]


if __name__ == "__main__":
    args = parse_args()
    main(args.root_path)