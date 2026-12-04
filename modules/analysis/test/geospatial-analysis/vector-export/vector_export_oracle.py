# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Read the JavaScript export from stdin with independent geospatial readers."""

import io
import json
from decimal import Decimal
from pathlib import Path
import sys
import tempfile

import geopandas
import pyarrow as arrow
import pyarrow.parquet as parquet
import shapely


PROVENANCE = {
    "sourceDatasetIds": ["synthetic:tracé", "synthetic:survey/rev-2"],
    "computationRecord": {
        "id": "synthetic-polygon",
        "runId": "run-02",
        "executionId": "execution-13",
    },
}
SOURCE_IDS = [4294967294, 8, 19, 7]
FEATURE_IDS = [9007199254740993, -9007199254740995, 170, 1]
LABELS = ["holed", None, "empty", "triangle"]
HOLED = shapely.from_wkt(
    "POLYGON ((-75 40,-69 40,-69 46,-75 46,-75 40),"
    "(-74 41,-74 43,-72 43,-72 41,-74 41))"
)
TRIANGLE = shapely.from_wkt("POLYGON ((-66 41,-64 41,-66 43,-66 41))")
CRS_IDENTITY = {"authority": "EPSG", "code": 4269}
PROVENANCE_KEY = "luma-contributors:vector-provenance"


def require_equal(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, received {actual!r}")


def check_arrow(table, encoding):
    require_equal("Arrow source ID type", table.column("sourceIds").type, arrow.uint32())
    require_equal("Arrow feature ID type", table.column("featureId").type, arrow.int64())
    require_equal("Arrow source IDs", table.column("sourceIds").to_pylist(), SOURCE_IDS)
    require_equal("Arrow feature IDs", table.column("featureId").to_pylist(), FEATURE_IDS)
    require_equal("Arrow labels", table.column("label").to_pylist(), LABELS)
    provenance = json.loads(table.schema.metadata[PROVENANCE_KEY.encode()])
    require_equal("Arrow provenance", provenance, PROVENANCE)
    status = json.loads(table.schema.metadata[b"luma-contributors:geometry-status"])
    require_equal("Arrow completion", status["complete"], 0)
    metadata = table.schema.field("outline").metadata
    require_equal("Arrow extension", metadata[b"ARROW:extension:name"], encoding)
    require_equal("Arrow field metadata", metadata[b"application:geometry-role"], b"result outline")
    geometry_metadata = json.loads(metadata[b"ARROW:extension:metadata"])
    require_equal("Arrow CRS", geometry_metadata["crs"]["id"], CRS_IDENTITY)
    require_equal("Arrow planar edges key", "edges" in geometry_metadata, False)


def check_geopandas(frame):
    require_equal("GeoPandas geometry column", frame.geometry.name, "outline")
    require_equal("GeoPandas CRS", frame.crs.to_epsg(), 4269)
    require_equal("GeoPandas source IDs", frame.sourceIds.tolist(), SOURCE_IDS)
    require_equal("GeoPandas feature IDs", frame.featureId.tolist(), FEATURE_IDS)
    polygon, missing, empty, triangle = frame.geometry
    require_equal("GeoPandas holed polygon", polygon.equals_exact(HOLED, 0), True)
    require_equal("GeoPandas polygon area and holes", (polygon.area, len(polygon.interiors)), (32, 1))
    require_equal("GeoPandas null geometry", missing, None)
    require_equal("GeoPandas empty geometry", (empty.is_empty, empty.geom_type), (True, "Polygon"))
    require_equal("GeoPandas triangle", (triangle.equals_exact(TRIANGLE, 0), triangle.area), (True, 2))


def check_duckdb(path, empty=False):
    import duckdb

    with duckdb.connect() as connection:
        connection.execute("LOAD spatial")
        metadata = dict(connection.execute(
            "SELECT decode(key), decode(value) FROM parquet_kv_metadata(?) WHERE decode(key) IN ('geo', ?)",
            [str(path), PROVENANCE_KEY],
        ).fetchall())
        require_equal("DuckDB direct footer provenance", json.loads(metadata[PROVENANCE_KEY]), PROVENANCE)
        geo = json.loads(metadata["geo"])
        column = geo["columns"]["outline"]
        require_equal("DuckDB primary geometry and version", (geo["primary_column"], geo["version"]), ("outline", "1.1.0"))
        require_equal("DuckDB geometry representation", (column["geometry_types"], column["encoding"]), (["Polygon"], "WKB"))
        require_equal("DuckDB CRS and edges", (column["crs"]["id"], column["edges"]), (CRS_IDENTITY, "planar"))
        if empty:
            (row_count,) = connection.execute("SELECT count(*) FROM read_parquet(?)", [str(path)]).fetchone()
            require_equal("DuckDB empty result row count", row_count, 0)
            return
        rows = connection.execute(
            """SELECT sourceIds, featureId, label, outline IS NULL, ST_IsEmpty(outline),
                      CASE WHEN NOT ST_IsEmpty(outline) THEN ST_NumInteriorRings(outline) END,
                      ST_Area(outline),
                      ST_Contains(outline, ST_Point(-73, 42))
               FROM read_parquet(?) ORDER BY featureId DESC""",
            [str(path)],
        ).fetchall()
        require_equal("DuckDB rows", rows, [
            (4294967294, 9007199254740993, "holed", False, False, 1, 32, False),
            (19, 170, "empty", False, True, None, 0, False),
            (7, 1, "triangle", False, False, 0, 2, False),
            (8, -9007199254740995, None, True, None, None, None, None),
        ])


def check_native_parquet_attributes(table):
    require_equal("lineage element type", table.column("lineage").type.value_type, arrow.uint32())
    require_equal("lineage list, empty list, and null", table.column("lineage").to_pylist(), [[17, 29], [], None])
    observed = table.column("observed")
    require_equal("timestamp unit", observed.type.unit, "us")
    require_equal("timestamp microseconds", observed.cast(arrow.int64()).to_pylist(), [1_000_000, 9_007_199_254_740_993, None])
    day = table.column("day")
    require_equal("day storage type", day.type, arrow.date32())
    require_equal("epoch days", day.cast(arrow.int32()).to_pylist(), [1, -1, None])
    amount = table.column("amount")
    require_equal("decimal precision and scale", (amount.type.precision, amount.type.scale), (9, 2))
    require_equal("decimal logical values", amount.to_pylist(), [Decimal("12.34"), Decimal("-12.34"), None])
    flags = table.column("flags")
    require_equal("map key type", flags.type.key_type, arrow.bool_())
    require_equal("typed map key, empty map, and null", flags.to_pylist(), [[(False, 7)], [], None])


def main():
    file_format = sys.argv[1]
    payload = sys.stdin.buffer.read()
    if file_format == "arrow":
        table = arrow.ipc.open_file(io.BytesIO(payload)).read_all()
        check_arrow(table, b"geoarrow.polygon")
        polygon, missing, empty, triangle = table.column("outline").to_pylist()
        require_equal("Arrow holed polygon", (polygon[0][0], len(polygon)), ([-75, 40], 2))
        require_equal("Arrow remaining geometry", (missing, empty, triangle[0][-1]), (None, [], [-66, 41]))
        check_geopandas(geopandas.GeoDataFrame.from_arrow(table, geometry="outline"))
    elif file_format in ("geoparquet", "geoparquet-empty"):
        with tempfile.TemporaryDirectory(prefix="luma-vector-export-") as directory:
            path = Path(directory) / "outline.parquet"
            path.write_bytes(payload)
            empty = file_format == "geoparquet-empty"
            if not empty:
                check_arrow(parquet.read_table(path), b"geoarrow.wkb")
                check_geopandas(geopandas.read_parquet(path))
            check_duckdb(path, empty)
    elif file_format == "arrow-attributes":
        check_native_parquet_attributes(arrow.ipc.open_file(io.BytesIO(payload)).read_all())
    elif file_format == "parquet-attributes":
        check_native_parquet_attributes(parquet.read_table(io.BytesIO(payload)))
    else:
        raise ValueError(file_format)


if __name__ == "__main__":
    main()
