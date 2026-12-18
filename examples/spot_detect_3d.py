import argparse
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


def main(root_path: Path, output: Path | None = None):
    root_path = root_path.expanduser().resolve()
    readouts = root_path / "qi2labdatastore" / "readouts"
    input_paths = sorted(
        readouts.glob("tile*/bit001/registered_decon_data.ome.zarr")
    )

    if not input_paths:
        raise FileNotFoundError(f"No bit001 images found under {readouts}")

    tile_tables = []

    # for index, input_path in enumerate(input_paths, start=1):
    input_path = readouts / "tile0000" / "bit001" / "registered_decon_data.ome.zarr"
    if not input_path.exists():
        raise FileNotFoundError(f"tile0000 image not found: {input_path}")
    tile_id = "tile0000"
    print(f"Processing {tile_id}", flush=True)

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