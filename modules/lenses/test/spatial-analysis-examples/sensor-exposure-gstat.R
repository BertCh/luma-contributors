# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

# Print the gstat prediction grid as CSV. Pass --fixture to generate the JSON used by Vitest.
# With two arguments, compare the comma-separated prediction and variance columns emitted
# by VITE_SENSOR_EXPOSURE_GSTAT_CAPTURE=1, in original cell order.
arguments <- commandArgs(trailingOnly = TRUE)
emit_fixture <- identical(arguments, "--fixture")
stopifnot(emit_fixture || length(arguments) %in% c(0L, 2L))

epoch <- 4294967294
as_fixture_time <- function(seconds) {
  as.POSIXct(epoch + seconds, origin = "1970-01-01", tz = "UTC")
}
# The four accepted original rows in time order. The masked row and unknown station are excluded.
observations <- data.frame(
  east = c(50, 450, 50, 450),
  north = c(50, 50, 50, 50),
  seconds = c(0, 1, 3, 4),
  exposure = c(14, 18, 22, 30)
)
grid <- as.matrix(expand.grid(east = seq(50, 750, 100), north = c(50, 150)))
positions <- as.matrix(observations[, c("east", "north")])
model <- gstat::vgmST(
  "separable",
  space = gstat::vgm(1, "Sph", 400, 0),
  time = gstat::vgm(1, "Sph", 4, 0),
  sill = 4,
  temporalUnit = "secs"
)
result <- data.frame(
  cell = seq_len(nrow(grid)) - 1L,
  prediction = rep(NaN, nrow(grid)),
  variance = rep(NaN, nrow(grid))
)
# Partition queries by the GPU's 250 m support rule, then use all those observations
# in a gstat simple-kriging call for each partition. An empty neighborhood stays missing.
inside <- sp::spDists(grid, positions) <= 250
membership <- apply(inside, 1L, paste0, collapse = "")
for (group in unique(membership)) {
  cells <- which(membership == group)
  rows <- inside[cells[1L], ]
  if (!any(rows)) next
  samples <- spacetime::STIDF(
    sp::SpatialPoints(positions[rows, , drop = FALSE]),
    as_fixture_time(observations$seconds[rows]),
    observations[rows, "exposure", drop = FALSE]
  )
  queries <- spacetime::STIDF(
    sp::SpatialPoints(grid[cells, , drop = FALSE]),
    as_fixture_time(rep(2, length(cells))),
    data.frame(cell = result$cell[cells])
  )
  reference <- gstat::krigeST(exposure ~ 1, samples, queries, model, beta = 10, computeVar = TRUE)
  stopifnot(isTRUE(all.equal(unname(sp::coordinates(reference@sp)), unname(grid[cells, ]))))
  result$prediction[cells] <- reference@data$var1.pred
  result$variance[cells] <- reference@data$var1.var
}

if (emit_fixture) {
  json_number <- function(value) {
    ifelse(is.finite(value), sprintf("%.17g", value), "null")
  }
  rows <- sprintf(
    '    {"prediction": %s, "variance": %s}',
    json_number(result$prediction),
    json_number(result$variance)
  )
  writeLines(c(
    '{',
    '  "license": "SPDX-License-Identifier: MIT",',
    '  "copyright": "SPDX-FileCopyrightText: Copyright (c) vis.gl contributors",',
    sprintf(
      '  "source": "gstat %s, R %s",',
      as.character(utils::packageVersion("gstat")),
      as.character(getRversion())
    ),
    '  "cells": [',
    paste(rows, collapse = ",\n"),
    '  ]',
    '}'
  ))
  quit(save = "no")
}

if (length(arguments) == 2L) {
  compare <- function(column, reference, tolerance) {
    actual <- as.numeric(strsplit(column, ",", fixed = TRUE)[[1L]])
    valid <- is.finite(reference)
    stopifnot(
      length(actual) == length(reference),
      all(is.nan(actual[!valid])),
      all(is.finite(actual[valid])),
      all(abs(actual[valid] - reference[valid]) < tolerance)
    )
  }
  compare(arguments[1L], result$prediction, 5e-5)
  compare(arguments[2L], result$variance, 1e-5)
}
write.csv(result, stdout(), row.names = FALSE, na = "NaN")
