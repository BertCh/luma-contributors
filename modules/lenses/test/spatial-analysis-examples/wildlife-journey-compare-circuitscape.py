# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
r"""Compare the wildlife journey GPU capture with Circuitscape.jl.

From the repository root, capture the two scenarios with:

    VITE_WILDLIFE_CIRCUITSCAPE_CAPTURE=1 yarn test-headless wildlife-journey.spec.ts

Save the JSON payload after WILDLIFE_CIRCUITSCAPE_CAPTURE to showcase.json.
With Circuitscape.jl 6.1.0 available in Julia's active environment, run:

    python3 modules/lenses/test/spatial-analysis-examples/wildlife-journey-compare-circuitscape.py \
        showcase.json wildlife-circuitscape-capture

Retain the full output directory as comparison evidence. It contains the GPU
capture, input rasters, configurations, version.txt, raw Circuitscape outputs,
and comparison.json with measured differences after all comparisons pass.
"""

import argparse
import json
import math
from pathlib import Path
import subprocess


WIDTH = 5
HEIGHT = 3
CELL_COUNT = WIDTH * HEIGHT
NO_DATA = -9999
RESISTANCE_TOLERANCE = 8e-6
CURRENT_TOLERANCE = 5e-7


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_ascii_grid(path, values):
    require(len(values) == CELL_COUNT, f"{path.name} must have {CELL_COUNT} cells")
    header = [f"ncols {WIDTH}", f"nrows {HEIGHT}", "xllcorner 0", "yllcorner 0",
              "cellsize 1", f"NODATA_value {NO_DATA}"]
    rows = ["\t".join(str(value) for value in values[start:start + WIDTH])
            for start in range(0, CELL_COUNT, WIDTH)]
    path.write_text("\n".join(header + rows[::-1]) + "\n", encoding="utf-8")


def read_current_map(path):
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    header = dict(line.lower().split() for line in lines[:6])
    require(int(header["ncols"]) == WIDTH and int(header["nrows"]) == HEIGHT
            and float(header["cellsize"]) == 1
            and float(header["xllcorner"]) == float(header["yllcorner"]) == 0,
            f"Unexpected current grid geometry in {path.name}")
    rows = [[float(value) for value in line.split()] for line in lines[6:]]
    require(len(rows) == HEIGHT and all(len(row) == WIDTH for row in rows),
            f"Unexpected current grid data shape in {path.name}")
    return [value for row in reversed(rows) for value in row]


def read_pair_resistance(path):
    rows = [[float(value) for value in line.split()]
            for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    require(len(rows) == 3 and all(len(row) == 3 for row in rows),
            f"Unexpected pair matrix shape in {path.name}")
    require(rows[0][1:] == [1, 2] and [rows[1][0], rows[2][0]] == [1, 2],
            f"Unexpected focal IDs in {path.name}")
    require(rows[1][2] == rows[2][1], f"Asymmetric pair resistance in {path.name}")
    return rows[1][2]


def write_scenario(directory, scenario_name, scenario):
    values = scenario["resistance"]
    mask = scenario["habitatValidity"]
    require(len(values) == len(mask) == CELL_COUNT, f"{scenario_name} needs a full resistance grid")
    blocked = {cell for cell, valid in enumerate(mask) if valid == 0}
    expected_blocked = {7, 12} if scenario_name == "opening" else {2, 7, 12}
    require(set(mask) == {0, 1} and blocked == expected_blocked,
            f"Unexpected barrier mask for {scenario_name}")
    for cell, value in enumerate(values):
        require(value is None if cell in blocked else value is not None and 1 <= value <= 9,
                f"Unexpected resistance at {scenario_name} cell {cell}: {value}")
    write_ascii_grid(directory / f"{scenario_name}.asc",
                     [NO_DATA if cell in blocked else value for cell, value in enumerate(values)])
    configuration = f"""[Wildlife journey]
data_type = raster
scenario = pairwise
habitat_file = {scenario_name}.asc
point_file = foci.asc
output_file = {scenario_name}_results.out
habitat_map_is_resistances = True
connect_four_neighbors_only = True
connect_using_avg_resistances = True
precision = double
solver = cholmod
write_cur_maps = True
write_cum_cur_map_only = False
set_focal_node_currents_to_zero = False
set_null_currents_to_nodata = False
log_transform_maps = False
"""
    (directory / f"{scenario_name}.ini").write_text(configuration, encoding="utf-8")


def compare_capture(capture_path, directory):
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    require(capture["grid"] == {"width": WIDTH, "height": HEIGHT, "affine": [1, 0, 0, 0, 1, 0],
                                "pixelInterpretation": "area"}, "Unexpected showcase grid")
    directory.mkdir()
    (directory / "showcase-capture.json").write_text(json.dumps(capture, indent=2) + "\n",
                                                     encoding="utf-8")
    for scenario_name in ("opening", "closed"):
        scenario = capture[scenario_name]
        require((scenario["source"], scenario["sink"]) == (10, 9),
                f"Unexpected focal cells for {scenario_name}")
        write_scenario(directory, scenario_name, scenario)
    foci = [NO_DATA] * CELL_COUNT
    foci[10], foci[9] = 1, 2
    write_ascii_grid(directory / "foci.asc", foci)
    julia_program = r'''
using Circuitscape
write("version.txt", "Circuitscape.jl $(Base.pkgversion(Circuitscape))\nJulia $(VERSION)\n")
for configuration in ARGS
    Circuitscape.compute(configuration)
end
'''
    subprocess.run([
        "julia", "--startup-file=no", "-e", julia_program, "--",
        "opening.ini", "closed.ini"
    ], cwd=directory, check=True)

    opening = capture["opening"]
    external_resistance = read_pair_resistance(directory / "opening_results_resistances.out")
    actual_resistance = opening["effectiveResistance"]
    require(opening["status"]["converged"] == 1 and actual_resistance is not None
            and math.isclose(actual_resistance, external_resistance, rel_tol=0, abs_tol=RESISTANCE_TOLERANCE),
            f"Opening resistance differs: showcase={actual_resistance}, Circuitscape={external_resistance}")
    maps = [path for path in directory.glob("opening_results_curmap_*.asc")
            if path.stem.rsplit("_", 2)[1:] in (["1", "2"], ["2", "1"])]
    require(len(maps) == 1, "Expected one pairwise current map for focal IDs 1 and 2")
    external_currents = read_current_map(maps[0])
    currents = opening["cellCurrents"]
    require(len(currents) == CELL_COUNT and opening["currentValidity"] == opening["habitatValidity"],
            "Showcase current raster differs from the open input mask")
    differences = []
    for cell, valid in enumerate(opening["habitatValidity"]):
        actual, expected = currents[cell], external_currents[cell]
        if not valid:
            require(actual is None and expected == 0, f"Unexpected value at masked barrier cell {cell}")
            continue
        require(actual is not None and math.isclose(actual, expected, rel_tol=0, abs_tol=CURRENT_TOLERANCE),
                f"Opening cell {cell} differs: showcase={actual}, Circuitscape={expected}")
        differences.append(abs(actual - expected))

    closed = capture["closed"]
    closed_resistance = read_pair_resistance(directory / "closed_results_resistances.out")
    require(closed_resistance == -1, f"Expected Circuitscape disconnection, got {closed_resistance}")
    require(closed["status"]["complete"] == 1 and closed["status"]["reachable"] == 0
            and closed["effectiveResistance"] is None and closed["cellCurrents"] == [None] * CELL_COUNT
            and closed["currentValidity"] == [0] * CELL_COUNT,
            "Showcase did not certify disconnection with a full masked current grid")
    summary = {
        "openingResistanceDifference": abs(actual_resistance - external_resistance),
        "openingMaximumCellCurrentDifference": max(differences),
        "openingComparedCellCount": len(differences),
        "closedCircuitscapeResistance": closed_resistance
    }
    (directory / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("capture", type=Path, help="JSON payload from WILDLIFE_CIRCUITSCAPE_CAPTURE")
    parser.add_argument("output", type=Path, help="New directory for exact inputs, configuration and outputs")
    arguments = parser.parse_args()
    compare_capture(arguments.capture, arguments.output)
