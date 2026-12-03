# BIXI August 2024 fixture

`august-2024-sample.json` retains indexed samples of the original showcase columns and manifest
from `examples/deck/spatial-analysis-showcase/public/data/bixi-flows/`. The column keys are flat
element indices, so station 904 occupies location elements 1808 and 1809. Location expectations
hold the original float32 words in hexadecimal. The sample includes the two directions of the
largest pair, equal-count rows, the minimum-count tail, weekday/weekend boundaries in the hourly
and residual tables, both directions of the station sentinel, and both ends of the monthly series.

BIXI Montréal open data, trip history 2024. The sample is an attributed extract of the aggregated
August 2024 table. The trip-history license is Creative Commons Attribution 4.0.
[BIXI Montréal open data](https://bixi.com/en/open-data/)
[Montréal trip history terms](https://www.donneesquebec.ca/recherche/dataset/vmtl-bixi-historique-des-deplacements)

The Vitest Node cases generate a separate synthetic trip ZIP. Expected rows follow from the
explicit trip groups. The standalone Chromium spec compares the indexed sample and complete file
fingerprints on an isolated Vite dev server and on a `/luma.gl/` build. Verification commands and
the cutover steps are in the stream registry.

The integration case also checks offline cache seeding from a complete legacy table, refusal of
a changed count, and fixture-only startup with only the manifest and no BIXI cache.
