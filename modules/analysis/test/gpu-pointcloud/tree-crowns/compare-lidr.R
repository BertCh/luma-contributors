# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

# Optional external comparison. Supply the headless console transcript captured with
# VITE_COMPARE_TREE_CROWNS_LIDR=1. The independent input CHM isolates differences in
# detection and segmentation from LAS normalization and gridding.
arguments <- commandArgs(trailingOnly = TRUE)
stopifnot(length(arguments) == 1L)
transcript <- readLines(arguments[[1]], warn = FALSE)
record <- trimws(transcript[grepl("^\\s*CROWNCHAIN_LIDR_V1\\|", transcript, perl = TRUE)])
stopifnot(length(record) == 1L)
fields <- strsplit(record, "|", fixed = TRUE)[[1]]
stopifnot(length(fields) == 4L)
parseValues <- function(field) as.numeric(strsplit(field, ",", fixed = TRUE)[[1]])
watershedLabels <- parseValues(fields[[2]])
watershedCells <- parseValues(fields[[3]])
watershedPositions <- parseValues(fields[[4]])
stopifnot(length(watershedLabels) == 70L, all(is.finite(watershedLabels)))
stopifnot(identical(watershedCells, c(18, 25)))
stopifnot(length(watershedPositions) == 6L, all(is.finite(watershedPositions)))
watershedLocations <- matrix(watershedPositions, ncol = 3, byrow = TRUE)[, 1:2, drop = FALSE]
# Independent reference masks and cell centres for the captured GPU result.
expectedWatershed <- rep(4294967295, 70L)
expectedWatershed[16:21] <- 18
expectedWatershed[23:27] <- 25
stopifnot(identical(watershedLabels, expectedWatershed))
stopifnot(identical(as.numeric(watershedLocations), c(23.5, 30.5, 33.5, 33.5)))

lidR::set_lidr_threads(1L)
canopy <- terra::rast(
  ncols = 14L, nrows = 5L, xmin = 20, xmax = 34, ymin = 30, ymax = 35, crs = "EPSG:32631"
)
rasterCRS <- sf::st_crs(terra::crs(canopy))
stopifnot(!terra::is.lonlat(canopy), rasterCRS$units_gdal %in% c("metre", "meter"))
stopifnot(all(terra::res(canopy) == c(1, 1)))
canopyRow <- c(NA, 3, 20 / 3, 32 / 3, 32 / 3, 20 / 3, 3, NA, 3, 16 / 3, 6, 16 / 3, 3, NA)
terra::values(canopy) <- c(rep(NA_real_, 14), canopyRow, rep(NA_real_, 42))

tops <- lidR::locate_trees(canopy, lidR::lmf(ws = 2.5, hmin = 2, shape = "circular"))
locations <- sf::st_coordinates(tops)
detectedCells <- terra::cellFromXY(canopy, locations[, c("X", "Y"), drop = FALSE])
stopifnot(all(detectedCells %in% c(18L, 19L, 25L)))
tallCandidates <- which(detectedCells %in% c(18L, 19L))
shortCandidates <- which(detectedCells == 25L)
stopifnot(length(tallCandidates) > 0L, length(shortCandidates) == 1L)
# A different choice on the equal-height plateau can displace the tall top by one metre.
# When both plateau pixels are returned, take the westernmost for the one-seed comparison.
selected <- c(tallCandidates[which.min(detectedCells[tallCandidates])], shortCandidates)
paired <- tops[selected, ]
paired$crownID <- as.integer(watershedCells)

dalponte <- lidR::dalponte2016(
  canopy, paired, th_tree = 2, th_seed = 0.60, th_cr = 0.55, max_cr = 10, ID = "crownID"
)()
dalponteLabels <- as.vector(terra::values(dalponte))
stopifnot(identical(which(dalponteLabels == 18L), 17:20))
stopifnot(identical(which(dalponteLabels == 25L), 24:26))

overlap <- vapply(watershedCells, function(label) {
  watershedMask <- watershedLabels == label
  dalponteMask <- !is.na(dalponteLabels) & dalponteLabels == label
  sum(watershedMask & dalponteMask) / sum(watershedMask | dalponteMask)
}, numeric(1))
pairedLocations <- locations[selected, c("X", "Y"), drop = FALSE]
displacement <- sqrt(rowSums((pairedLocations - watershedLocations)^2))
stopifnot(isTRUE(all.equal(overlap, c(4 / 6, 3 / 5))))
stopifnot(displacement[1] <= 1, displacement[2] == 0)

print(utils::packageVersion("lidR"))
print(data.frame(
  marker = watershedCells,
  watershedX = watershedLocations[, 1],
  watershedY = watershedLocations[, 2],
  lidRX = pairedLocations[, 1],
  lidRY = pairedLocations[, 2],
  displacementMetres = displacement,
  intersectionOverUnion = overlap
))
