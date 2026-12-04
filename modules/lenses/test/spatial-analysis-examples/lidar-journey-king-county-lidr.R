# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

# Rscript lidar-journey-king-county-lidr.R points.arrow cells.arrow trees.arrow lidar-ground-directory
# Requires arrow, lidR, terra, sf, digest and jsonlite. The IPC files come from exportLidarJourneyAudit.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4L) stop("Expected points.arrow, cells.arrow, trees.arrow and the shipped lidar-ground directory")

read_table <- function(path) arrow::read_ipc_file(path, as_data_frame = FALSE)
point_table <- read_table(args[1])
cell_table <- read_table(args[2])
tree_table <- read_table(args[3])
source_key <- "luma-contributors:lidar-source-id"
grid_key <- "luma-contributors:lidar-grid"
status_key <- "luma-contributors:lidar-status"
frame_key <- "luma-contributors:lidar-source-frame"
source_id <- "USGS_LPC_WA_KingCounty_2021_B21_King_2282:lidar-ground-v1"
metadata <- cell_table$schema$metadata
for (table in list(point_table, cell_table, tree_table)) {
  stopifnot(identical(table$schema$metadata[[source_key]], source_id))
  stopifnot(identical(table$schema$metadata[[grid_key]], metadata[[grid_key]]))
  stopifnot(identical(table$schema$metadata[[status_key]], metadata[[status_key]]))
  stopifnot(identical(table$schema$metadata[[frame_key]], metadata[[frame_key]]))
}
grid <- jsonlite::fromJSON(metadata[[grid_key]])
status <- jsonlite::fromJSON(metadata[[status_key]])
frame <- jsonlite::fromJSON(metadata[[frame_key]])
origin <- c(-122.33976786609728, 47.595888866686835)
stopifnot(identical(as.numeric(frame$projectionOrigin), origin), frame$verticalDatum == "NAVD88 Geoid18")
stopifnot(status$metrics$complete == 1L, status$crowns$complete == 1L)
stopifnot(grid$rowDirection == "north", grid$cellSize == 2, grid$width == 96L, grid$height == 96L)
stopifnot(identical(as.numeric(grid$origin), c(-96, -96)))

points <- as.data.frame(point_table)
cells <- as.data.frame(cell_table)
trees <- as.data.frame(tree_table)
stopifnot(identical(as.integer(cells$cell), seq_len(grid$width * grid$height) - 1L))
f32 <- function(values) readBin(writeBin(as.double(values), raw(), size = 4L), double(), n = length(values), size = 4L)

# Pin the three published clip columns independently of the GPU capture. The IDs are zero-based
# rows of these specific files. The source elevations already store NAVD88 metres.
checksums <- c(
  "position.bin" = "50effd406a52bdab0576957b7de025f5ff839268078c51d564222885c38eaf3b",
  "elevation.bin" = "202dfe5206b1aac4bca2a44f75f4318202838727bbb53437de8d31053f71c94b",
  "classification.bin" = "ab20d3287279d734d61534623ec67c68eda880a94c5461a4d2fe66602b9000f4"
)
source_files <- setNames(file.path(args[4], names(checksums)), names(checksums))
for (name in names(checksums)) {
  stopifnot(identical(digest::digest(source_files[[name]], algo = "sha256", file = TRUE,
    serialize = FALSE), checksums[[name]]))
}
source_count <- 116213L
source_position <- matrix(readBin(source_files[["position.bin"]], double(), n = 2L * source_count,
  size = 8L, endian = "little"), ncol = 2L, byrow = TRUE)
source_elevation <- readBin(source_files[["elevation.bin"]], double(), n = source_count, size = 4L, endian = "little")
source_class <- readBin(source_files[["classification.bin"]], integer(), n = source_count, size = 4L, endian = "little")

# Invert the documented local Mercator metre offsets analytically from the shipped lon/lat.
# North uses the Mercator ordinate difference; East divides by the north-dependent scale.
# The showcase's finite correction and float32 packing allow a 0.02 mm comparison tolerance.
latitude_origin <- origin[2] * pi / 180
circumference <- 40030000
north <- circumference * cos(latitude_origin) / (2 * pi) *
  (asinh(tan(source_position[, 2] * pi / 180)) - asinh(tan(latitude_origin)))
east <- (source_position[, 1] - origin[1]) * (circumference * cos(latitude_origin) / 360) /
  (1 + 2 * pi * tan(latitude_origin) * north / circumference)
source_xy <- cbind(f32(east), f32(north))
size <- grid$cellSize
east_faces <- grid$origin[1] + seq.int(0, grid$width) * size
north_faces <- grid$origin[2] + seq.int(0, grid$height) * size
source_column <- findInterval(source_xy[, 1], east_faces) - 1L
source_row <- findInterval(source_xy[, 2], north_faces) - 1L
admitted_ids <- which(source_class %in% 1:6 & is.finite(source_elevation) &
  source_column >= 0 & source_column < grid$width & source_row >= 0 & source_row < grid$height) - 1L
stopifnot(length(admitted_ids) == 116186L, identical(sort(as.integer(points$sourceRow)), admitted_ids))
rows_match_source <- function(capture) {
  input_row <- as.integer(capture$sourceRow) + 1L
  isTRUE(all(capture$sourceClass == source_class[input_row] & capture$elevation == source_elevation[input_row] &
    abs(capture$east - source_xy[input_row, 1]) <= 2e-5 & abs(capture$north - source_xy[input_row, 2]) <= 2e-5))
}
stopifnot(rows_match_source(points))
# Negative controls for axis transposition and row ID permutation with unchanged measurements.
axis_row <- which.max(abs(points$east - points$north))
transposed <- points[axis_row, ]
transposed[c("east", "north")] <- transposed[c("north", "east")]
permuted <- points[c(which.min(points$east), which.max(points$east)), ]
permuted$sourceRow <- rev(permuted$sourceRow)
stopifnot(!rows_match_source(transposed), !rows_match_source(permuted))

input_row <- as.integer(points$sourceRow) + 1L
column <- source_column[input_row]
row <- source_row[input_row]
points$sourceClass <- source_class[input_row]
points$elevation <- source_elevation[input_row]
cell <- as.integer(1 + row * grid$width + column)
stopifnot(all(points$cell == cell - 1L))
point_groups <- split(seq_len(nrow(points)), cell)

# Match the radius-one morphology and its support over class-2 cell minima, keeping exact row IDs.
seed <- rep(NA_real_, nrow(cells))
for (group in point_groups) {
  ground <- group[points$sourceClass[group] == 2L]
  if (length(ground)) seed[cell[group[1]]] <- min(points$elevation[ground])
}
neighbours <- function(current) {
  current_column <- (current - 1L) %% grid$width
  current_row <- (current - 1L) %/% grid$width
  offsets <- expand.grid(column = -1:1, row = -1:1)
  columns <- current_column + offsets$column
  rows <- current_row + offsets$row
  valid <- columns >= 0 & columns < grid$width & rows >= 0 & rows < grid$height
  1L + rows[valid] * grid$width + columns[valid]
}
windows <- lapply(seq_along(seed), neighbours)
erosion <- vapply(windows, function(indices) {
  values <- seed[indices]
  if (all(is.na(values))) NA_real_ else min(values, na.rm = TRUE)
}, numeric(1L))
fully_eroded <- vapply(windows, function(indices) length(indices) == 9L && all(!is.na(seed[indices])), logical(1L))
opening <- vapply(windows, function(indices) {
  values <- erosion[indices[!is.na(seed[indices])]]
  if (length(values)) max(values) else NA_real_
}, numeric(1L))
fully_opened <- vapply(windows, function(indices) length(indices) == 9L && all(fully_eroded[indices]), logical(1L))
reference_ground_status <- ifelse(is.na(seed[cell]), 1L, ifelse(fully_opened[cell], 0L, 2L))
# Zhang et al. equation (7) gives dh0 for the 3×3 first window at any cell size.
ground <- reference_ground_status == 0L & f32(points$elevation - opening[cell]) <= f32(0.3)
stopifnot(all(points$groundStatus == reference_ground_status), all((points$groundClass == 2) == ground))

terrain <- canopy <- rep(NA_real_, nrow(cells))
for (group in point_groups) {
  ground_rows <- group[ground[group]]
  current <- cell[group[1]]
  if (length(ground_rows)) {
    terrain[current] <- min(points$elevation[ground_rows])
    canopy[current] <- f32(max(points$elevation[group]) - terrain[current])
  }
}
supported <- !is.na(terrain[cell])
height <- f32(points$elevation[supported] - terrain[cell[supported]])
stopifnot(any(supported), all((points$heightStatus == 0L) == supported))
stopifnot(all(points$metricCell[supported] == cell[supported] - 1L), all(points$metricCell[!supported] == 4294967295))
stopifnot(identical(as.numeric(points$height[supported]), height))
stopifnot(all(cells$canopy[!is.na(canopy)] == canopy[!is.na(canopy)]))

# Place each admitted Z at the centre of its independently computed cell. This preserves exact
# membership without a second rounding of the XY coordinates at lidR's LAS quantization boundary.
template <- terra::rast(ncols = grid$width, nrows = grid$height,
  xmin = grid$origin[1], ymin = grid$origin[2],
  xmax = grid$origin[1] + size * grid$width, ymax = grid$origin[2] + size * grid$height,
  crs = "")
las_rows <- data.frame(X = grid$origin[1] + (column[supported] + 0.5) * size,
  Y = grid$origin[2] + (row[supported] + 0.5) * size, Z = height)
cloud <- lidR::LAS(las_rows, lidR::LASheader(las_rows), check = FALSE)
measure <- function(elevation) list(pointCount = length(elevation), pointDensity = length(elevation) / size^2,
  canopyCover = mean(elevation > 2), median = unname(quantile(elevation, 0.5, type = 7)),
  percentile95 = unname(quantile(elevation, 0.95, type = 7)))
lidr_metrics <- lidR::template_metrics(cloud, ~measure(Z), template)
# Raster outputs list cells from north to south. The journey publishes south to north.
reverse_rows <- as.vector(matrix(seq_len(nrow(cells)), nrow = grid$width)[, grid$height:1L])
metric_values <- terra::values(lidr_metrics, mat = TRUE)[reverse_rows, , drop = FALSE]
stopifnot(all((cells$pointCount > 0L) == !is.na(metric_values[, "pointCount"])))
measured <- cells$pointCount > 0L
stopifnot(all(cells$pointCount[measured] == metric_values[measured, "pointCount"]))
metric_errors <- vapply(c("pointDensity", "canopyCover", "median", "percentile95"), function(name) {
  max(abs(cells[[name]][measured] - metric_values[measured, name]))
}, numeric(1L))
stopifnot(metric_errors["pointDensity"] <= 1e-6, metric_errors["canopyCover"] <= 1e-6,
          metric_errors["median"] <= 2e-5, metric_errors["percentile95"] <= 2e-5)

# Supply the same physical area, valid canopy domain, cross smoothing and search radius. The
# local maxima tie rules and Dalponte region growth differ from the showcase's FIFO watershed.
canopy[!is.na(canopy) & canopy < 2] <- NA_real_
chm <- terra::setValues(template, canopy[reverse_rows])
weights <- matrix(c(NA, 1, NA, 1, 1, 1, NA, 1, NA), 3L)
smoothed <- terra::mask(terra::focal(chm, w = weights, fun = "mean", na.rm = TRUE), chm)
treetops <- lidR::locate_trees(smoothed, lidR::lmf(2 * size, hmin = 2, shape = "circular"))
lidr_labels <- rep(NA_integer_, nrow(cells))
matches <- data.frame(gpuMarker = integer(), lidrMarker = integer(), distanceMetres = double(),
  gpuCells = integer(), lidrCells = integer(), intersectionOverUnion = double())
missing <- 4294967295
gpu_cells <- cells$crown != missing
gpu_cell_groups <- match(cells$crown[gpu_cells], trees$marker)
stopifnot(!anyNA(gpu_cell_groups), !anyDuplicated(trees$marker))
stopifnot(all(tabulate(gpu_cell_groups, nbins = nrow(trees)) == trees$cellCount))
stopifnot(all(cells$crown[trees$marker] == trees$marker))
expected_point_labels <- ifelse(supported & !ground & points$height >= 2, cells$crown[cell], missing)
stopifnot(all(points$crown == expected_point_labels))
point_groups <- match(points$crown[points$crown != missing], trees$marker)
stopifnot(!anyNA(point_groups), all(tabulate(point_groups, nbins = nrow(trees)) == trees$pointCount))

if (nrow(treetops) > 0L) {
  treetops$lidrMarker <- seq_len(nrow(treetops))
  coordinates <- sf::st_coordinates(treetops)
  segments <- lidR::dalponte2016(smoothed, treetops, th_tree = 2, ID = "lidrMarker")()
  lidr_labels <- terra::values(segments, mat = FALSE)[reverse_rows]
  # Nearest-first one-to-one pairing within one cell, with marker IDs as stable tie breakers.
  # Keep every unmatched marker visible rather than allowing two GPU crowns to share a match.
  candidates <- do.call(rbind, lapply(seq_len(nrow(trees)), function(tree) {
    distance <- sqrt((coordinates[, 1] - trees$east[tree])^2 + (coordinates[, 2] - trees$north[tree])^2)
    nearby <- which(distance <= size)
    data.frame(gpu = rep.int(tree, length(nearby)), lidr = nearby, distance = distance[nearby])
  }))
  if (!is.null(candidates) && nrow(candidates) > 0L) {
    candidates <- candidates[with(candidates, order(distance, trees$marker[gpu], lidr)), ]
    used_gpu <- rep(FALSE, nrow(trees))
    used_lidr <- rep(FALSE, nrow(treetops))
    for (candidate in seq_len(nrow(candidates))) {
      gpu <- candidates$gpu[candidate]
      lidr <- candidates$lidr[candidate]
      if (used_gpu[gpu] || used_lidr[lidr]) next
      used_gpu[gpu] <- used_lidr[lidr] <- TRUE
      gpu_mask <- cells$crown == trees$marker[gpu]
      lidr_mask <- !is.na(lidr_labels) & lidr_labels == lidr
      matches[nrow(matches) + 1L, ] <- list(trees$marker[gpu], lidr, candidates$distance[candidate],
        sum(gpu_mask), sum(lidr_mask), sum(gpu_mask & lidr_mask) / sum(gpu_mask | lidr_mask))
    }
  }
}
lidr_cells <- !is.na(lidr_labels) & lidr_labels > 0
union <- sum(gpu_cells | lidr_cells)

cat(jsonlite::toJSON(list(
  sourceId = source_id, lidR = as.character(utils::packageVersion("lidR")), admittedRows = nrow(points),
  supportedRows = sum(supported), measuredCells = sum(measured), metricMaximumAbsoluteError = as.list(metric_errors),
  gpuCrownsComplete = status$crowns$complete,
  gpuMarkers = nrow(trees), lidrMarkers = nrow(treetops), oneToOneMarkerMatches = matches,
  unmatchedGpuMarkers = setdiff(trees$marker, matches$gpuMarker),
  unmatchedLidrMarkers = setdiff(seq_len(nrow(treetops)), matches$lidrMarker),
  gpuCrownCells = sum(gpu_cells), lidrCrownCells = sum(lidr_cells),
  crownDomainIntersectionOverUnion = if (union > 0L) sum(gpu_cells & lidr_cells) / union else NA_real_
), pretty = TRUE, auto_unbox = TRUE), "\n")
