# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
#
# Generate the versioned external reference in place. Use an existing R-INLA installation:
# Rscript verify-bym2-inla.R bym2-inla-fixture.tsv
# The header and columns through neighbors are shared inputs read by the TypeScript specs.

record_fixture <- function(fixture_path) {
  fixture <- read.delim(
    fixture_path, comment.char = "#", check.names = FALSE, colClasses = "character"
  )
  area <- as.integer(fixture$area)
  observed <- as.integer(fixture$count)
  expected <- as.numeric(fixture$expectedCount)
  mixing <- unique(as.numeric(fixture$mixing))
  precision <- unique(as.numeric(fixture$precision))
  stopifnot(
    all(fixture$schemaVersion == "1"), identical(area, seq_len(nrow(fixture))),
    length(mixing) == 1L, mixing > 0, mixing < 1, mixing != 0.5,
    length(precision) == 1L, precision > 0
  )

  neighbors <- lapply(strsplit(fixture$neighbors, ",", fixed = TRUE), as.integer)
  adjacency <- matrix(0, length(area), length(area))
  for (row in area) {
    stopifnot(all(neighbors[[row]] %in% area), !(row %in% neighbors[[row]]),
              anyDuplicated(neighbors[[row]]) == 0L)
    adjacency[row, neighbors[[row]]] <- 1
  }
  stopifnot(isSymmetric(adjacency))
  graph_path <- tempfile(fileext = ".adj")
  output_path <- tempfile(tmpdir = dirname(fixture_path))
  on.exit(unlink(c(graph_path, output_path)))
  graph_rows <- vapply(area, function(row) {
    paste(c(row, length(neighbors[[row]]), neighbors[[row]]), collapse = " ")
  }, character(1))
  writeLines(c(as.character(length(area)), graph_rows), graph_path)

  f <- INLA::f
  result <- INLA::inla(
    observed ~ -1 + f(
      area, model = "bym2", graph = graph_path, constr = TRUE,
      scale.model = TRUE, adjust.for.con.comp = TRUE,
      hyper = list(
        prec = list(initial = log(precision), fixed = TRUE),
        phi = list(initial = qlogis(mixing), fixed = TRUE)
      )
    ),
    family = "poisson",
    E = expected,
    data = data.frame(observed = observed, area = area),
    control.inla = list(strategy = "gaussian", int.strategy = "eb"),
    control.compute = list(config = TRUE),
    control.predictor = list(compute = TRUE, precision = 1e10),
    num.threads = "1:1"
  )
  contents <- result$misc$configs$contents
  predictor <- which(contents$tag == "Predictor")
  stopifnot(length(predictor) == 1L, contents$length[predictor] == length(area))
  predictor_mode <- result$mode$x[contents$start[predictor] + area - 1L]
  stopifnot(all(is.finite(predictor_mode)))

  # The prior is jointly Gaussian. Conditional on the recorded additive sum, the
  # component modes are the corresponding prior conditional means.
  laplacian <- diag(rowSums(adjacency)) - adjacency
  constant_projection <- matrix(1 / length(area), length(area), length(area))
  covariance <- solve(laplacian + constant_projection) - constant_projection
  scale <- exp(mean(log(diag(covariance))))
  spatial_covariance <- mixing / (scale * precision) * covariance
  independent_covariance <- (1 - mixing) / precision * diag(length(area))
  score <- solve(spatial_covariance + independent_covariance, predictor_mode)
  fitted_counts <- expected * exp(predictor_mode)
  # Certify that the extracted values are the joint predictor mode for this input.
  stopifnot(max(abs(score - (observed - fitted_counts))) < 1e-4)

  fixture$inlaVersion <- as.character(utils::packageVersion("INLA"))
  fixture$structuredEffect <- drop(spatial_covariance %*% score)
  fixture$unstructuredEffect <- drop(independent_covariance %*% score)
  fixture$logRelativeRisk <- predictor_mode
  fixture$fittedCount <- fitted_counts
  writeLines(
    c("# SPDX-License-Identifier: MIT",
      "# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors",
      paste(names(fixture), collapse = "\t")),
    output_path
  )
  write.table(fixture, output_path, sep = "\t", row.names = FALSE, quote = FALSE, append = TRUE,
              col.names = FALSE)
  stopifnot(file.rename(output_path, fixture_path))
}

arguments <- commandArgs(trailingOnly = TRUE)
stopifnot(length(arguments) == 1L)
record_fixture(arguments[[1L]])
