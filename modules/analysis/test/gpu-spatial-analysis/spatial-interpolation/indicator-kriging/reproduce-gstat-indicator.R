# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

# Run during central qualification and retain stdout with the GPU test results.
samples <- data.frame(x = c(0, 2), y = c(0, 0), value = c(0, 2))
queries <- sp::SpatialPoints(cbind(c(0.25, 1.75, 0), c(0, 0, 0)))
thresholds <- c(-1, 0, 1, 1, 2)
models <- list(
  gstat::vgm(1, "Sph", 0.2),
  gstat::vgm(1, "Sph", 1),
  gstat::vgm(1, "Nug", 0),
  gstat::vgm(1, "Sph", 0.5),
  gstat::vgm(1, "Sph", 0.2)
)

cat("gstat version: ", as.character(utils::packageVersion("gstat")), "\n", sep = "")
predictions <- vapply(seq_along(thresholds), function(lane) {
  samples$indicator <- as.numeric(samples$value <= thresholds[lane])
  gstat::krige(indicator ~ 1, ~ x + y, samples, queries,
               model = models[[lane]], nmax = 2, debug.level = 0)$var1.pred
}, numeric(3))

print(predictions, digits = 17)
expected <- rbind(
  c(0, 209 / 256, 1 / 2, 21 / 32, 1),
  c(0, 47 / 256, 1 / 2, 11 / 32, 1),
  c(0, 1, 1, 1, 1)
)
stopifnot(all(is.finite(predictions)), max(abs(predictions - expected)) < 1e-12)
