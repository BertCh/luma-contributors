// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GraphDataView,
  GraphVectorView,
  GPUGridBinningBounds
} from '@luma.gl/graph/gpu-core' with {'resolution-mode': 'require'};
import type {GPUScalarRows} from '@luma.gl/graph/geospatial' with {'resolution-mode': 'require'};
import type {
  GPUNearestFeatureJoinOutput,
  GPUPointDensityBounds
} from '@luma-contributors/analysis/gpu-spatial-analysis' with {'resolution-mode': 'require'};

type Verify<Condition extends true> = Condition;
type PackedNearest = GPUNearestFeatureJoinOutput<GraphDataView<'uint32'>, GraphDataView<'float32'>>;
type ChunkedNearest = GPUNearestFeatureJoinOutput<
  GraphVectorView<'uint32'>,
  GraphVectorView<'float32'>
>;

export type PackedNearestIds = Verify<
  NonNullable<PackedNearest['nearestFeatureIds']> extends GraphDataView<'uint32'> ? true : false
>;
export type ChunkedNearestIds = Verify<
  NonNullable<ChunkedNearest['nearestFeatureIds']> extends GraphVectorView<'uint32'> ? true : false
>;
export type PackedNearestDistances = Verify<
  NonNullable<PackedNearest['nearestDistances']> extends GraphDataView<'float32'> ? true : false
>;
export type ChunkedNearestDistances = Verify<
  NonNullable<ChunkedNearest['nearestDistances']> extends GraphVectorView<'float32'> ? true : false
>;
export type UpstreamNearestDistances = GPUNearestFeatureJoinOutput<
  GraphDataView<'uint32'>,
  GPUScalarRows
>;
export type ResolvedDensityBounds = Verify<
  GPUGridBinningBounds extends GPUPointDensityBounds ? true : false
>;
export type ScalarDensityBounds = Verify<
  GraphDataView<'float32'> extends GPUPointDensityBounds ? true : false
>;
export type RejectIntegerDensityBounds = Verify<
  GraphDataView<'uint32'> extends GPUPointDensityBounds ? false : true
>;
