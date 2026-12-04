# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

# Central reference capture. Requires R with lidR, terra and sf.
# Run with one argument: the destination path for the versioned TSV.
arguments <- commandArgs(trailingOnly = TRUE)
if (length(arguments) != 1L) stop("Supply the destination path for the lidR reference TSV.")

probabilities <- c(0, 0.25, 0.5, 0.75, 1)
metrics <- function(heights, return_numbers) {
  point_count <- length(heights)
  as.list(c(
    point_count = point_count,
    canopy_cover = mean(heights > 2),
    setNames(
      quantile(heights, probabilities, names = FALSE, type = 7),
      paste0("height_percentile_", seq_along(probabilities) - 1L)
    ),
    setNames(
      tabulate(return_numbers, nbins = 15L) / point_count,
      paste0("return_ratio_", seq_len(15L))
    )
  ))
}

make_cloud <- function(horizontal, vertical, heights, return_numbers, mask) {
  keep <- is.finite(heights) & mask
  # UserData carries the fixture ordinal, including zero for missing. The standard
  # LAS return fields need not represent unknowns or the full 1–15 range for this fixture.
  return_numbers[is.na(return_numbers) | !return_numbers %in% 1:15] <- 0L
  lidR::LAS(data.frame(
    X = horizontal[keep], Y = vertical[keep], Z = heights[keep],
    UserData = as.integer(return_numbers[keep])
  ))
}

# Matches the TypeScript populations. Move boundary points toward the interior of
# their documented half-open bin and terminal-edge exclusions farther outside.
# Halve X so the terra template uses square pixels, as required by lidR.
cell_cloud <- make_cloud(
  c(10.125, 10.5, 11, 11.5, 12.125, 12.5, 10.5, 16.125, 11, 13, 14.5, 12.5) / 2,
  c(5.875, 5.5, 5.5, 5.5, 5.5, 5.5, 4.875, 5.5, 3.875, 5.5, 5.5, 4.25),
  c(-4, 2, 2, 10, 4, -3, 8, 90, 99, NaN, 31, 3),
  c(1L, 2L, NA_integer_, 15L, 2L, NA_integer_, 3L, 1L, 1L, 1L, 1L, 16L),
  seq_len(12L) != 11L
)
cell_template <- terra::rast(nrows = 2L, ncols = 3L, xmin = 5, xmax = 8, ymin = 4, ymax = 6, crs = "")
cell_areas <- c(2, 2, 2, 2, 0, 2)

# Boundary points shared with the GPU fixture move slightly toward the interior
# of both rectangles. The third polygon intentionally has no admitted points.
plot_cloud <- make_cloud(
  c(1, 3, 3.875, 5, 3, 3, 7, 2.125, 2.125),
  c(1, 1, 1, 1, 2, 3, 1, 3, 1),
  c(2, 2, 10, -2, NaN, 22, 8, 6, 0),
  c(1L, 2L, NA_integer_, 2L, 1L, 1L, 1L, 15L, NA_integer_),
  seq_len(9L) != 6L
)
rectangle <- function(west, south, east, north) {
  sf::st_polygon(list(rbind(
    c(west, south), c(east, south), c(east, north), c(west, north), c(west, south)
  )))
}
plot_areas <- c(16, 16, 1)
plot_polygons <- sf::st_sf(
  plot_row = 0:2,
  geometry = sf::st_sfc(rectangle(0, 0, 4, 4), rectangle(2, 0, 6, 4), rectangle(9, 9, 10, 10))
)

metric_formula <- ~metrics(Z, UserData)
cell_result <- lidR::pixel_metrics(cell_cloud, metric_formula, res = cell_template, pkg = "terra")
plot_result <- lidR::plot_metrics(plot_cloud, metric_formula, plot_polygons)

normalize_rows <- function(rows, areas, kind) {
  if (nrow(rows) != length(areas)) stop(paste("Unexpected group count for", kind))
  rows$point_count[is.na(rows$point_count)] <- 0
  rows$validity <- as.integer(rows$point_count > 0)
  rows$point_density <- NA_real_
  valid_area <- is.finite(areas) & areas > 0
  rows$point_density[valid_area] <- rows$point_count[valid_area] / areas[valid_area]
  data.frame(
    fixture_version = 1L,
    r_version = as.character(getRversion()),
    lidr_version = as.character(utils::packageVersion("lidR")),
    terra_version = as.character(utils::packageVersion("terra")),
    sf_version = as.character(utils::packageVersion("sf")),
    membership = kind,
    group_row = seq_along(areas) - 1L,
    area = areas,
    rows,
    check.names = FALSE
  )
}

cell_rows <- normalize_rows(as.data.frame(terra::values(cell_result, mat = TRUE)), cell_areas, "cells")
stopifnot(identical(as.integer(plot_result$plot_row), 0:2))
plot_table <- sf::st_drop_geometry(plot_result)
plot_table$plot_row <- NULL
plot_rows <- normalize_rows(plot_table, plot_areas, "polygons")

utils::write.table(
  rbind(cell_rows, plot_rows), arguments[[1]], sep = "\t",
  quote = FALSE, row.names = FALSE, na = "NA"
)

# Assert independent hand-calculated rows after writing the capture for diagnosis.
stopifnot(
  identical(as.integer(cell_rows$point_count), c(4L, 2L, 0L, 1L, 1L, 0L)),
  identical(as.integer(plot_rows$point_count), c(5L, 5L, 0L)),
  isTRUE(all.equal(cell_rows$point_density, c(2, 1, 0, 0.5, NA_real_, 0))),
  isTRUE(all.equal(plot_rows$point_density, c(5 / 16, 5 / 16, 0))),
  isTRUE(all.equal(cell_rows$height_percentile_1[1L], 0.5)),
  isTRUE(all.equal(cell_rows$canopy_cover[1L], 0.25)),
  isTRUE(all.equal(cell_rows$return_ratio_15[1L], 0.25)),
  isTRUE(all.equal(plot_rows$return_ratio_2, c(0.2, 0.4, NA_real_))),
  is.na(cell_rows$height_percentile_2[3L]),
  is.na(plot_rows$canopy_cover[3L])
)
