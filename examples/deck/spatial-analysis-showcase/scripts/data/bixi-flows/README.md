# bixi-flows
Source: BIXI Montreal open data, trip history 2024 (`https://bixi.com/en/open-data/`, zip `DonneesOuvertes2024_010203040506070809101112.zip`, 500 MB, one 2.6 GB CSV with station name, borough, lat/lng and start/end times).
Licence: bixi.com publishes no licence text on the open-data page. The Montreal open data portal listing of the same data (donnees.iriu.ca, "Travel history") states Creative Commons Attribution with attribution to BIXI Montreal. Attribute BIXI Montréal.
Why raw and not the poopdeck archive: `bixi-flowmap(-dense)` are hub-clustered per zoom and drop pairs under 15 rides, so station net flow would be wrong.
Rides under 60 s and rides without station or borough are dropped (1.93 M of 2.01 M kept). Hours are America/Montreal local time. Rare pairs (under 10 rides) are folded into residual rows to and from a sentinel zone (index = stationCount), so every station total is exact.

## Preparation

From the repository root, run `yarn fetch-data --refresh bixi-flows` to rebuild from the pinned
2024 trip-history ZIP. Set `SHOWCASE_BIXI_ARCHIVE` to use a local copy of that archive, and set
`SHOWCASE_BIXI_PYTHON` if the Python interpreter is outside `PATH`. The builder requires
little-endian Python 3 with `zoneinfo` and `America/Montreal` time-zone data. A provider rebuild
downloads about 500 MB and streams the CSV while holding the August aggregation state in memory.

Preparation checks the byte size and SHA-256 of the attributed manifest and all 18 binary
columns before publishing a rebuild to `.data-cache/showcase/bixi-flows/` by default. Set
`LUMA_CONTRIBUTORS_DATA_CACHE` to change the cache root. A normal showcase start can reuse the
verified cache or seed an absent cache from a complete committed table that matches the lock.
`--refresh` always runs the builder. The showcase serves the prepared aggregates with the
original attributed manifest. The [retained browser sample](../../../../../../test/data/showcase/bixi-flows/README.md)
records selected station indices, directed counts, row ordering and time buckets.

The builder covers August 2024 only. It orders station indices by borough and station name.
The 139,295 directed monthly rows require at least three rides per pair and are ordered by
descending count, then descending origin and destination name. The 609,919 weekday/weekend by
local start hour rows require at least ten monthly rides per pair. The 75,019 sentinel rows
retain rarer departures and arrivals by station, day type and hour. The pair tables and station
arrival and departure totals exclude same-station rides. The 744-hour monthly series includes
them.
