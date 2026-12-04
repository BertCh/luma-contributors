# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Verify this journey's retained source rows with the existing MovingPandas oracle environment.

Uses movingpandas==0.23.0 from modules/analysis/test/oracles/requirements.txt.
The fixture is authored in metres about the equator. The showcase encodes it as WGS84 and
projects back to a tangent plane with sub-centimetre differences, far from the speed cutoff.
Run this offline oracle separately from Vitest. It only reads the synthetic input fixture.
"""

from importlib.metadata import version
import json
from pathlib import Path

import geopandas as gpd
import movingpandas as mpd
import pandas as pd


def verify() -> None:
    if version("movingpandas") != "0.23.0":
        raise ValueError("The trace-flow cleaning oracle requires MovingPandas 0.23.0")
    root = Path(__file__).resolve().parents[4]
    fixture_path = root / (
        "examples/deck/spatial-analysis-showcase/src/scenes/trace-flow-journey/trace-flow-fixture.json"
    )
    walks = json.loads(fixture_path.read_text(encoding="utf-8"))["walks"]
    decoded = [(walk["id"], *fix) for walk in walks for fix in walk["fixes"]]
    decoded.reverse()
    retained_rows = []
    for walk in sorted(walks, key=lambda item: item["id"]):
        observations = sorted(
            (fix[1], source_row, *fix[2:])
            for source_row, fix in enumerate(decoded) if fix[0] == walk["id"]
        )
        # The journey deliberately retains singletons. MovingPandas requires two points.
        if len(observations) == 1:
            retained_rows.append(observations[0][1])
            continue
        seconds, source_rows, eastings, northings = zip(*observations)
        frame = gpd.GeoDataFrame(
            {"source_row": source_rows},
            geometry=gpd.points_from_xy(eastings, northings),
            crs="EPSG:3857",
            index=pd.to_datetime([1_700_000_000 + second for second in seconds], unit="s"),
        )
        cleaned = mpd.OutlierCleaner(mpd.Trajectory(frame, walk["id"])).clean(
            v_max=4, units=("m", "s")
        )
        retained_rows.extend(int(row) for row in cleaned.df["source_row"])
    expected = [row for row in range(29, -1, -1) if row != 27]
    if retained_rows != expected:
        raise ValueError(f"MovingPandas retained {retained_rows}; expected {expected}")
    print(json.dumps(retained_rows))


if __name__ == "__main__":
    verify()
