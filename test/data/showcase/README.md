# Showcase raster fixtures

Node and browser tests, Python oracles, and reference generators share these checked-in inputs. For dataset metadata, use the example's `public/data/<id>/manifest.json`. The test server and
standalone browser oracle checks serve that manifest with the test geometry and omit its live
recipes so scene loading also reads the frozen files. Dixie Spectral's arrays and source metadata
are here alongside the other fixture datasets.

Run `yarn fetch-data --refresh [ids...]` to compare live rebuilds against the lock. To replace fixtures from a verified cache, run `yarn fetch-data --update-fixtures [ids...]` explicitly. Tests use local files regardless of the cache contents.
