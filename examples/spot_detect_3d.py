import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

from localize_psf.config import LocalizationConfig
from localize_psf.localization_io import open_image
from localize_psf.workflow import localize_ufish_prior

def parse_args():
    parser = argparse.ArgumentParser(description="Detect smFISH spots across all tiles")
    parser.add_argument("root_path", type=Path, help="Root experiment folder")
    parser.add_argument("--output", type=Path, help="Output Parquet file")
    return parser.parse_args()


def _process_tile_group(gpu_index: int, input_paths: list[Path]) -> list[pd.DataFrame]:
    import torch

    tile_tables = []
    with torch.cuda.device(gpu_index):
        tile_ids = ["tile0000", "tile0001"]

        for input_path in input_paths:
            for tile_id in tile_ids:

                tile_id = input_path.parent.parent.name
                if not input_path.exists():
                    raise FileNotFoundError(f"{tile_id} image not found: {input_path}")

                print(f"GPU {gpu_index}: processing {tile_id}", flush=True)

                data, calibration = open_image(str(input_path))
                image = np.asarray(data) # TCZYX: timepoint 0, channel 0

                config = LocalizationConfig(
                    voxel_size_zyx_um=tuple(calibration["voxel_size_zyx_um"]),
                    origin_zyx_um=tuple(calibration["origin_zyx_um"]),
                    fit_roi_size_um=(3.0, 1.5, 1.5),
                    numerical_aperture=1.35,
                    wavelength_um=0.515,
                    refractive_index=1.51,
                    intensity_threshold=0.1, # cutoff for ufish probability for a spot to be counted
                    inference_batch_size=1, # how much parallelization
                    roi_batch_size=8196, # how many spots it fits in parallel on GPU
                    return_covariance=True,
                )

                # the fitted spots, using the model for FISH data
                result = localize_ufish_prior(
                    image,
                    config,
                    model="3d",
                    ufish_weights="v1.0-alldata-ufish_c32.onnx",
                )
                accepted = result["success"] & result["filter_pass"] # did the model converge

                # Retain all fitted parameters; center coordinates are in micrometers.
                points = pd.DataFrame(
                    result["fit_params"][accepted],
                    columns=result["parameter_names"],
                ).rename(columns={"cx": "x_um", "cy": "y_um", "cz": "z_um"})
                points.insert(0, "tile_id", tile_id)
                points["timepoint"] = result["candidate_timepoints"][accepted]
                points["channel"] = result["candidate_channels"][accepted]
                tile_tables.append(points)

                print(f"  {len(points):,} accepted points")
                del data, image, result
            break


    return tile_tables


def main(
    root_path: Path,
    output: Path | None = None,
):
    import torch

    root_path = root_path.expanduser().resolve()
    readouts = root_path / "qi2labdatastore" / "readouts"
    input_paths = sorted(readouts.glob("tile*/bit001/registered_decon_data.ome.zarr"))

    if not input_paths:
        raise FileNotFoundError(f"No bit001 images found under {readouts}")

    gpu_indices = [
        index
        for index in range(torch.cuda.device_count())
        if "3090" in torch.cuda.get_device_name(index)
    ][:2]
    if len(gpu_indices) < 2:
        raise RuntimeError(
            f"Expected at least two CUDA GPUs with '3090' in the name; found {len(gpu_indices)}"
        )

    print(
        "Using "
        + ", ".join(
            f"GPU {index} ({torch.cuda.get_device_name(index)})" for index in gpu_indices
        ),
        flush=True,
    )
    groups = [input_paths[index::len(gpu_indices)] for index in range(len(gpu_indices))]
    with ProcessPoolExecutor(
        max_workers=len(gpu_indices),
        mp_context=multiprocessing.get_context("spawn"),
    ) as executor:
        futures = [
            executor.submit(_process_tile_group, gpu_index, group)
            for gpu_index, group in zip(gpu_indices, groups, strict=True)
        ]
        tile_tables = [table for future in futures for table in future.result()]

    all_points = pd.concat(tile_tables, ignore_index=True)

    output = (
        root_path / "ufish_spots" / "bit001_localizations.parquet"
        if output is None
        else output.expanduser().resolve()
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    all_points.to_parquet(output, index=False)
    print(f"Saved {len(all_points):,} points to {output}")
    return all_points


if __name__ == "__main__":
    args = parse_args()
    main(args.root_path, args.output)