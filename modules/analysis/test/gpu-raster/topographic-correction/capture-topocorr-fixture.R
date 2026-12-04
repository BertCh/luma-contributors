# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

# Run with Rscript --vanilla and capture stdout as landsat-topocorr-fixture.ts.
packageVersion <- as.character(utils::packageVersion("landsat"))
stopifnot(packageVersion == "1.1.2")
invisible(Sys.setlocale("LC_NUMERIC", "C"))

reflectance <- matrix(c(0.125, 0.25, 0.375, 0.5, 0.625, 0.75), nrow = 2L, byrow = TRUE)
slope <- matrix(c(0, 22, 39, 14, 27, 46), nrow = 2L, byrow = TRUE)
aspect <- matrix(c(0, 1, 315, 89, 351, 172), nrow = 2L, byrow = TRUE)
solarAltitude <- 48
solarAzimuth <- 359

incidence <- landsat::topocorr(
  reflectance, slope, aspect, sunelev = solarAltitude, sunazimuth = solarAzimuth,
  method = "illumination", na.value = -9999, GRASS.aspect = FALSE, IL.epsilon = 1e-6
)
corrected <- landsat::topocorr(
  reflectance, slope, aspect, sunelev = solarAltitude, sunazimuth = solarAzimuth,
  method = "cosine", na.value = -9999, GRASS.aspect = FALSE, IL.epsilon = 1e-6
)
stopifnot(
  identical(dim(incidence), dim(reflectance)),
  identical(dim(corrected), dim(reflectance)),
  all(is.finite(incidence) & incidence > 0.0001),
  all(is.finite(corrected))
)

formatRows <- function(values) {
  paste(sprintf("%.17g", as.vector(t(values))), collapse = ", ")
}

cat(
  "// luma.gl",
  "// SPDX-License-Identifier: MIT",
  "// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors",
  "",
  sprintf("// Captured with landsat %s using capture-topocorr-fixture.R.", packageVersion),
  "// Raster row order. Downslope aspect and solar azimuth are clockwise from north.",
  "export const LANDSAT_TOPOCORR_COSINE_CASE = {",
  sprintf("  width: %d, height: %d,", ncol(reflectance), nrow(reflectance)),
  sprintf("  slope: [%s],", formatRows(slope)),
  sprintf("  aspect: [%s],", formatRows(aspect)),
  sprintf("  azimuth: %d, altitude: %d,", solarAzimuth, solarAltitude),
  sprintf("  reflectance: [%s],", formatRows(reflectance)),
  sprintf("  incidenceCosine: [%s],", formatRows(incidence)),
  sprintf("  corrected: [%s]", formatRows(corrected)),
  "};",
  "",
  sep = "\n"
)
