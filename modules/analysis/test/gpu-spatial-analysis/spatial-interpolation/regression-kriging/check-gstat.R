# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

# Run from the repository root with Rscript, sp, gstat and jsonlite.
# This checks the predictions with a frozen variogram; gstat's fitter takes a different search path.

fixture_path <- file.path(
  "modules/analysis/test/gpu-spatial-analysis/spatial-interpolation/regression-kriging",
  "regression-kriging-gstat-fixture.json"
)
fixture <- jsonlite::fromJSON(fixture_path)

query_frame <- function(case) {
  data.frame(east = case$queryEast, north = case$queryNorth, drift = case$queryPredictors)
}

check_gstat <- function(samples, queries, covariance, expected, neighbors,
                        variance_scale = 1, tolerance = 1e-10) {
  fit <- lm(value ~ drift, data = samples)
  samples$residual <- residuals(fit)
  sample_coordinates <- as.matrix(samples[c("east", "north")])
  query_coordinates <- as.matrix(queries[c("east", "north")])
  for (row in seq_len(nrow(queries))) {
    delta <- sweep(sample_coordinates, 2, query_coordinates[row, ], "-")
    order_by_distance <- order(rowSums(delta * delta))
    stopifnot(all(sort(order_by_distance[1:2]) == sort(neighbors[row, ])))
  }
  sample_points <- sp::SpatialPointsDataFrame(sample_coordinates, samples)
  query_points <- sp::SpatialPointsDataFrame(query_coordinates, queries)
  variogram <- gstat::vgm(covariance$sill, "Sph", covariance$range, nugget = covariance$nugget)
  fixed_drift <- gstat::krige(value ~ drift, sample_points, query_points,
                             model = variogram, beta = unname(coef(fit)), nmax = 2,
                             debug.level = 0)
  residual_kriging <- gstat::krige(residual ~ 1, sample_points, query_points,
                                  model = variogram, beta = 0, nmax = 2,
                                  debug.level = 0)
  result <- cbind(predict(fit, queries) + residual_kriging$var1.pred,
                  residual_kriging$var1.var / variance_scale)
  direct <- cbind(fixed_drift$var1.pred, fixed_drift$var1.var / variance_scale)
  stopifnot(max(abs(result - as.matrix(expected))) < tolerance)
  stopifnot(max(abs(result - direct)) < tolerance)
}

ramp_case <- fixture$ramp
ramp <- data.frame(east = ramp_case$sampleEast, north = 0,
                   drift = ramp_case$samplePredictors, value = ramp_case$sampleResponse)
ramp_queries <- query_frame(ramp_case)
check_gstat(ramp, ramp_queries, ramp_case$model, ramp_case$expected, ramp_case$neighbors)

# For a small positive sill, compare variance / sill to the dimensionless kriging result.
pure_case <- ramp_case$pureTrend
pure_trend <- transform(ramp, value = pure_case$sampleResponse)
pure_model <- ramp_case$model
pure_model$sill <- pure_case$sill
check_gstat(pure_trend, ramp_queries, pure_model,
            cbind(pure_case$predictions, pure_case$varianceOverSill), ramp_case$neighbors,
            variance_scale = pure_case$sill)

# Existing showcase binaries from sp 2.2-4. Field data by Ruud van Rijn and
# Mathieu Rikken, compiled by Edzer Pebesma. See the showcase Meuse validation README.
meuse_path <- "examples/deck/spatial-analysis-showcase/public/data/meuse-validation"
read_column <- function(name, count) {
  readBin(file.path(meuse_path, name), numeric(), n = count, size = 4, endian = "little")
}
meuse_case <- fixture$meuse
sample_count <- meuse_case$sampleCount
positions <- matrix(read_column("samplePositionRD.bin", sample_count * 2), ncol = 2, byrow = TRUE)
meuse <- data.frame(east = positions[, 1] - meuse_case$origin[1],
                    north = positions[, 2] - meuse_case$origin[2],
                    drift = read_column("sampleDist.bin", sample_count),
                    value = read_column("logZinc.bin", sample_count))
check_gstat(meuse, query_frame(meuse_case), meuse_case$model, meuse_case$expected,
            meuse_case$neighbors)

message("Frozen regression kriging calculations matched gstat.")
