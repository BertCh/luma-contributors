// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUAnalysisLimit, GPUAnalysisTier} from '../spatial-analysis-ontology';

/** Audited tier, limits and role; omitted fields carry no inference about unaudited operators. */
export type OperatorAnnotation = {
  tier?: GPUAnalysisTier;
  limits?: readonly GPUAnalysisLimit[];
  limitation?: string;
  role?: 'operator' | 'helper';
};

const splatImageAxisLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS',
  maximum: 8192,
  reason: 'Bounds pixel addressing in float32.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-limits.ts'
};
const splatTileEdgeLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_TILE_SIZE',
  maximum: 64,
  reason: 'Bounds the square frame tile edge in pixels.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-limits.ts'
};
const splatTileWalkLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_TILE_SPLATS',
  maximum: 65536,
  reason: 'Bounds the serial candidate walk for each pixel or query.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-limits.ts'
};
const splatFrameRowLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT',
  maximum: 4194304,
  reason: 'Fits 32-byte frame records in a 128 MiB storage binding.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-frame-nodes.ts'
};
const splatVoxelAxisLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS',
  maximum: 8192,
  reason: 'Keeps voxel indices exactly representable in float32.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-voxel-grid.ts'
};
const splatVoxelCellLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_VOXEL_CELLS',
  maximum: 33554432,
  reason: 'Fits one four-byte voxel field in a 128 MiB storage binding.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-voxel-grid.ts'
};
const splatNeighborLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY',
  maximum: 64,
  reason: 'Bounds the per-row candidate walk and matches the point-cloud neighborhood capacity.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-neighbors-port.ts'
};
const splatTransformRowLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS',
  maximum: 8388608,
  reason: 'Fits the packed rotations in a 128 MiB storage binding.',
  source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-transform-validity.ts'
};
const splatSHDegreeLimit: GPUAnalysisLimit = {
  name: 'SPLAT_SH_MAXIMUM_DEGREE',
  maximum: 3,
  reason: 'Bounds the coefficient layout to 16 basis functions per Gaussian.',
  source: 'modules/analysis/src/splat-analysis/view-color/splat-sh-batch.ts'
};
const splatSHCoefficientBindingLimit: GPUAnalysisLimit = {
  name: 'GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE',
  maximum: 134217728,
  reason: 'Bounds the packed RGB coefficient column, with 12 bytes per basis function.',
  source: 'modules/analysis/src/analysis-core/kernels/gpu-contributor-utils.ts'
};
const splatCommandNodeLimit: GPUAnalysisLimit = {
  name: 'GPU_MAXIMUM_COMMAND_NODE_COUNT',
  maximum: 32768,
  reason: 'Bounds the number of command graph nodes declared by one contributor.',
  source: 'modules/analysis/src/analysis-core/kernels/gpu-contributor-utils.ts'
};
const splatRayCountLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_RAY_COUNT',
  maximum: 2097152,
  reason: 'Bounds ray dispatch and packed ray-result scratch.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-ray-walk-nodes.ts'
};
const splatRaySceneLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS',
  maximum: 2097152,
  reason: 'Bounds packed scene scratch for ray traversal.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-ray-walk-nodes.ts'
};
const splatRayWalkLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_RAY_CELLS',
  maximum: 24576,
  reason: 'Bounds the per-ray grid walk by the sum of the three maximum axes.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-ray-walk-nodes.ts'
};
const splatRayCellCandidateLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_CELL_SPLATS',
  maximum: 4096,
  reason: 'Bounds the serial candidate-list prefix inspected in each cell.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-ray-walk-nodes.ts'
};
const splatRayCellResponseLimit: GPUAnalysisLimit = {
  name: 'GPU_SPLAT_MAXIMUM_CELL_RESPONSES',
  maximum: 128,
  reason: 'Bounds per-invocation storage and ordering of ray responses.',
  source: 'modules/analysis/src/splat-analysis/operations/splat-ray-walk-nodes.ts'
};

/**
 * Source-confirmed limits and tiers. Each `source` locates the named bound or its enforcement.
 * A `reference` operator is a single-invocation, exhaustive or small-dense design with a hard
 * maximum size. An omitted tier indicates an unaudited operator.
 */
export const OPERATOR_ANNOTATIONS: Readonly<Record<string, OperatorAnnotation>> = {
  GPUNeuralKernelSet: {
    role: 'helper',
    tier: 'scale',
    limitation:
      'Shapes, view layout and optional bindings are fixed at construction. The selected kernel determines the limits.'
  },
  GPUNeuralActivation: {
    role: 'helper',
    tier: 'scale',
    limitation: 'Uses packed rows. Adds bias before activation and the residual afterward.'
  },
  GPUNeuralConvolution: {
    role: 'helper',
    tier: 'scale',
    limitation:
      'Weight groups divide both channel counts. Each padded input axis must fit signed 32-bit coordinates.'
  },
  GPUNeuralDeformableConvolution: {
    role: 'helper',
    tier: 'scale',
    limitation:
      'Offset groups divide input channels independently of weight groups. Nonfinite offsets invalidate the affected output.',
    limits: [
      {
        name: 'NEURAL_MAXIMUM_DEFORMABLE_AXIS',
        maximum: 8_388_608,
        reason: 'Bounds padded spatial extents in the bilinear sampler.',
        source: 'modules/analysis/src/analysis-core/neural-kernels/neural-convolution-parameters.ts'
      }
    ]
  },
  GPUNeuralDepthwiseConvolution: {
    role: 'helper',
    tier: 'scale',
    limitation: 'The output channel count is a multiple of the input channel count.'
  },
  GPUNeuralFlashAttention: {
    role: 'helper',
    tier: 'scale',
    limitation:
      'Supports additive masks and rotary tables. Long key sequences require device-bounded tile summary storage.'
  },
  GPUNeuralMatMul: {
    role: 'helper',
    tier: 'scale',
    limitation:
      'Quantized right operands require transposed layout. All routes accumulate in float32.'
  },
  GPUNeuralResidualLayerNorm: {
    role: 'helper',
    tier: 'scale',
    limitation:
      'Epsilon must be finite and at least the smallest normal float32. An unpublished residual sum needs graph scratch.'
  },
  GPUNeuralRotaryEmbedding: {
    role: 'helper',
    tier: 'scale',
    limitation:
      'The configured position interval must fit the sine and cosine tables on each replay.'
  },
  GPUCounterRandomStream: {
    tier: 'scale',
    limitation:
      'The normal and exponential samples use finite-support fixed-point approximations. Aligned views must fit the device storage-binding limit.',
    limits: [
      {
        name: 'MAXIMUM_COUNTER_RANDOM_STREAM_DRAW_COUNT',
        maximum: 8_388_608,
        reason: 'Fits packed uint32x4 key rows in the default 128 MiB WebGPU storage binding.',
        source:
          'modules/analysis/src/analysis-core/counter-random-stream/counter-random-stream-parameters.ts'
      },
      {
        name: 'MAXIMUM_COUNTER_RANDOM_STREAM_WORKGROUP_SIZE',
        maximum: 256,
        reason: 'Bounds invocations in a one-dimensional workgroup, subject to device limits.',
        source:
          'modules/analysis/src/analysis-core/counter-random-stream/counter-random-stream-parameters.ts'
      }
    ]
  },
  GPUDenseNetwork: {
    role: 'helper',
    tier: 'scale',
    limitation:
      'Uses caller-supplied float32 weights. Shapes and layer options are fixed per graph. Gradient reductions are repeatable on the same device and compiler.',
    limits: [
      {
        name: 'layers.length',
        maximum: 32,
        reason: 'Bounds command graph depth.',
        source: 'modules/analysis/src/analysis-core/dense-network/dense-network-parameters.ts'
      },
      {
        name: 'inputWidth and layer width',
        maximum: 1024,
        reason: 'Bounds per-row LayerNorm and loss loops.',
        source: 'modules/analysis/src/analysis-core/dense-network/dense-network-parameters.ts'
      },
      {
        name: 'rowCount',
        maximum: 16_777_216,
        reason: 'Keeps row counts exact in float32.',
        source: 'modules/analysis/src/analysis-core/kernels/fitting-utils.ts'
      },
      {
        name: 'parameterCount',
        maximum: 100_000,
        reason: 'Bounds the packed model and gradient size.',
        source: 'modules/analysis/src/analysis-core/kernels/fitting-utils.ts'
      },
      {
        name: 'multiplyAccumulateCount',
        maximum: 5_000_000_000,
        reason: 'Bounds the work in one evaluation.',
        source: 'modules/analysis/src/analysis-core/kernels/fitting-utils.ts'
      },
      {
        name: 'scratchByteLength',
        maximum: 268_435_456,
        reason: 'Bounds the sum of logical graph-owned transients before lifetime reuse.',
        source: 'modules/analysis/src/analysis-core/dense-network/gpu-dense-network.ts'
      },
      {
        name: 'GPU_FITTING_MAXIMUM_BINDING_BYTES',
        maximum: 134_217_728,
        reason: 'Bounds each binding, subject to the lower device limit.',
        source: 'modules/analysis/src/analysis-core/kernels/fitting-utils.ts'
      },
      {
        name: 'DENSE_NETWORK_MAXIMUM_SINE_PHASE',
        maximum: 128,
        reason: 'Bounds the absolute rounded float32 phase before range reduction.',
        source: 'modules/analysis/src/analysis-core/dense-network/dense-network-parameters.ts'
      }
    ]
  },
  GPUPolygonPrecisionReduction: {
    limitation:
      'Delegated polygonization publishes output.nodedSegments.status.requiredCount for noded edges and output.directedEdges.status.requiredCount for directed edges. Neither is an output feature requirement; geometry ring requirements remain under output.status.requiredRingCount.'
  },
  GPUSpatialWeightsTransform: {
    limitation:
      'outputWeights forwards capacity flags. A supplied input certificate enables outputWeights.status.complete, which accounts for both the certificate and capacity flags. Optional output.status.inputIncomplete reports a zero input certificate on the current submission.'
  },
  GPUSpatialWeightsAlgebra: {
    limitation:
      'candidateOverflow reports intermediate and inherited capacity loss. A supplied operand certificate enables outputWeights.status.complete. Optional output.status.inputIncomplete reports a zero operand certificate.'
  },
  GPUChunkedSpatialWeightsAlgebra: {
    limitation:
      'Matrix candidateOverflow aggregates capacity loss. A supplied root or chunk certificate enables matrix complete. Optional output.status.inputIncomplete reports a zero root or chunk operand certificate.'
  },
  GPUSpatialWeightsTranspose: {
    limitation:
      'outputWeights forwards input loss and omits count and requiredCount because a rectangular transpose can drop columns. A supplied input certificate enables outputWeights.status.complete, which accounts for both the certificate and capacity flags. Optional output.status.inputIncomplete reports a zero input certificate.'
  },
  GPUChunkedSpatialWeightsTransform: {
    limitation:
      'outputWeights preserves capacity flags at the root and in each chunk. If any root or chunk supplies a certificate, the matrix publishes complete accounting for every input certificate and capacity flag. Optional output.status.inputIncomplete reports a zero input certificate.'
  },
  GPUChunkedSpatialWeightsTranspose: {
    limitation:
      'For chunked output, outputWeights.chunks[i].weights.status publishes destination count and requiredCount. ' +
      'Matrix-level outputWeights.status.overflow aggregates destination overflow. ' +
      'Packed output without child overflow, candidateOverflow or complete views forwards the supplied root complete view by identity when there are no root capacity flags. ' +
      'Packed output with any of those child views and all chunked output aggregate inherited capacity loss in candidateOverflow. ' +
      'On both layouts, a supplied root or child certificate enables a derived complete word. ' +
      'The derived word is zero if any supplied certificate is zero or capacity loss occurred. ' +
      'Both layouts forward other supplied matrix-level diagnostics and omit input cardinalities. ' +
      'Read offsets[columnCount] for the packed retained count. ' +
      "A supplied input requiredCount needs the producer's final overflow flag. " +
      'Stopping and unresolved-work ports require a verified complete CSR without those views. ' +
      'Both layouts accept optional output.status.inputIncomplete, which reports a zero input certificate.'
  },
  GPUSpatialWeightsValidation: {
    limitation:
      'Validation computes invalidCount and preserves supplied input status views for the other kinds in outputWeights.status. The forwarded diagnostics are input evidence, not newly computed validation counters.'
  },
  GPUChunkedSpatialWeightsValidation: {
    limitation:
      'Validation computes invalidCount in outputWeights.status and preserves supplied outer diagnostics and each chunk status. Forwarded counts and loss diagnostics are input evidence, not newly computed validation counters.'
  },
  GPUCellRollup: {
    limitation:
      'Each output table publishes rowCount in the data and count, overflow and optional requiredCount in status; candidateOverflow preserves final or inherited loss from the source table.'
  },
  GPUCellPyramid: {
    limitation:
      'Each level publishes its own count, overflow and optional requiredCount; coarser levels report inherited source loss through candidateOverflow.'
  },
  GPUEmergingHotSpots: {
    limitation:
      'The optional scalar output.includedCount is the exact number of finite bins in included cells, not emitted output rows. Per-cell hot/cold slice counts are separate.'
  },
  addSpatialRegressionRecipe: {
    limitation:
      'The ordinary least squares and spatial diagnostics stages publish solver outcome in `stage.code` and excluded rows in `stage.status.invalidCount`. The optional geographically weighted regression stage publishes per-observation `rowCodes`.'
  },
  addSpaceTimeHotSpotsRecipe: {
    limitation:
      "With caller-supplied cell IDs, the weights stage preserves cells.weights.status. Its status kinds include forwarded input diagnostics as well as the other stages' computed counts and loss diagnostics."
  },

  GPUSphericalArcOverlay: {
    tier: 'reference',
    limits: [
      {
        name: 'left.positions.length + right.positions.length',
        maximum: 128,
        reason: 'Constructor enforces the total input bound of the serial reference arrangement.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/global-coordinates/gpu-spherical-arc-overlay.ts'
      },
      {
        name: 'output.positions.length',
        maximum: 1024,
        reason: 'Constructor bounds assembled geometry and serial output vertex clearing.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/global-coordinates/gpu-spherical-arc-overlay.ts'
      },
      {
        name: 'segmentCapacity',
        maximum: 16512,
        reason:
          'Derived from L+R<=128: L+R+4LR is maximized at L=R=64. Storage binding bytes are preflighted.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/global-coordinates/gpu-spherical-arc-overlay.ts'
      }
    ],
    limitation:
      'Bounded reference route with one arrangement invocation; parallel input-offset packing and output-offset padding. Scratch holds max(1,L+R+4LR)*7 float32 values plus packed ring offsets. Prefer CPUSphericalArcOverlayOperation when GPU graph composition is unnecessary.'
  },
  ...Object.fromEntries(
    [
      ['GPUSkaterRegions', 'gpu-skater-regions.ts'],
      ['GPUWardRegions', 'gpu-ward-regions.ts'],
      ['GPUAZPRegions', 'gpu-azp-regions.ts'],
      ['GPUMaxPRegions', 'gpu-max-p-regions.ts']
    ].map(([exportName, filename]) => [
      exportName,
      {
        limits: [
          {
            name: 'estimatedCommandNodeCount',
            maximum: 32768,
            reason:
              'GPU_MAXIMUM_COMMAND_NODE_COUNT: construction admission is checked by validateCommandNodeBudget for the selected rows, capacities and iteration/region budgets.',
            source: `modules/analysis/src/gpu-spatial-analysis/spatial-regionalization/${filename}`
          }
        ],
        limitation:
          exportName === 'GPUSkaterRegions'
            ? 'The construction estimate must be at most 32,768 command nodes. Compiles min(maximumRegionCount - 1, rows - 1) attainable cuts; optional cut logs retain maximumRegionCount - 1 entries with sentinel/zero padding.'
            : 'The construction estimate must be at most 32,768 command nodes; admission depends on rows and the requested iteration/region budgets, not a universal row ceiling.'
      }
    ])
  ),
  GPURasterTileReprojection: {
    limits: [
      {
        name: 'sources.length',
        maximum: 16382,
        reason:
          'Derived from 3 + 2 * sources.length <= GPU_MAXIMUM_COMMAND_NODE_COUNT (32768); the validated source plan is snapshotted at construction.',
        source: 'modules/analysis/src/raster-analysis/gpu-raster-tile-reprojection.ts'
      },
      {
        name: 'estimatedCommandNodeCount',
        maximum: 32768,
        reason:
          'GPU_MAXIMUM_COMMAND_NODE_COUNT: validateCommandNodeBudget enforces construction admission.',
        source: 'modules/analysis/src/raster-analysis/gpu-raster-tile-reprojection.ts'
      }
    ],
    limitation:
      'estimatedCommandNodeCount = 3 + 2 * sources.length must fit the 32,768-node construction budget; source tiles and bounded mosaic scratch also remain subject to device storage bindings.'
  },
  GPUTerrainDerivatives: {
    limitation:
      'Orthogonal pixel axes are required: the constructor and parameter packer reject shear (normalized axis dot product tolerance 1e-6). Rotated orthogonal grids are supported only with uniform cell sizes; latitude-dependent ground modes require axis-aligned grids.'
  },
  GPUTerrainAdaptiveMesh: {
    tier: 'scale',
    limitation:
      'Requires a square DEM with side 2^k + 1, identity band calibration and valid samples throughout. Each tile chooses boundary splits independently. Uncertified winding in rounded float32 coordinates refuses the tile.',
    limits: [
      {
        name: 'GPU_TERRAIN_ADAPTIVE_MESH_MAXIMUM_GRID_SIZE',
        maximum: 1025,
        reason: 'Bounds the triangle hierarchy to 20 split levels and each scan plane to 16 MiB.',
        source:
          'modules/analysis/src/gpu-terrain/terrain-adaptive-mesh/terrain-adaptive-mesh-parameters.ts'
      }
    ]
  },
  GPUTerrainNoisePropagation: {
    tier: 'scale',
    limitation:
      'Uses simplified ISO 9613-2:1996 ground and single-edge screening terms with isotropic sources and straight rays. Bounded profiles can miss narrow obstacles. The model omits reflections and meteorological correction. Non-silent slant paths longer than 1,000 m are extrapolations and can be flagged in the optional outOfRange receiver surface.',
    limits: [
      {
        name: 'GPU_TERRAIN_NOISE_MAXIMUM_SOURCE_COUNT',
        maximum: 256,
        reason: 'Bounds the number of point sources in the receiver reduction.',
        source: 'modules/analysis/src/gpu-terrain/noise-propagation/terrain-noise-parameters.ts'
      },
      {
        name: 'GPU_TERRAIN_NOISE_MAXIMUM_PAIR_COUNT',
        maximum: 1048576,
        reason: 'Bounds the receiver and source pair workload per declaration.',
        source: 'modules/analysis/src/gpu-terrain/noise-propagation/terrain-noise-parameters.ts'
      },
      {
        name: 'maximumProfileSamples',
        maximum: 256,
        reason: 'Bounds the number of interior DEM samples examined per ray.',
        source: 'modules/analysis/src/gpu-terrain/noise-propagation/terrain-noise-parameters.ts'
      }
    ]
  },
  GPUTerrainRadioCoverage: {
    tier: 'scale',
    limitation:
      'Uses isotropic reception and sampled knife-edge diffraction. Coarse profiles can miss narrow obstacles. The model omits buildings, clutter and atmospheric loss.',
    limits: [
      {
        name: 'GPU_TERRAIN_RADIO_MAXIMUM_TRANSMITTER_COUNT',
        maximum: 256,
        reason: 'Fits one receiver’s transmitter segment within one reduction workgroup.',
        source: 'modules/analysis/src/gpu-terrain/radio-coverage/terrain-radio-parameters.ts'
      },
      {
        name: 'GPU_TERRAIN_RADIO_MAXIMUM_PAIR_COUNT',
        maximum: 1048576,
        reason: 'Bounds the exhaustive receiver-transmitter workload and scratch storage.',
        source: 'modules/analysis/src/gpu-terrain/radio-coverage/terrain-radio-parameters.ts'
      },
      {
        name: 'maximumProfileSamples',
        maximum: 256,
        reason: 'Bounds the interior DEM samples inspected per ray.',
        source: 'modules/analysis/src/gpu-terrain/radio-coverage/terrain-radio-parameters.ts'
      },
      {
        name: 'GPU_TERRAIN_RADIO_MAXIMUM_DISTANCE_METERS',
        maximum: 500000,
        reason: 'Limits link slant distance for the local terrain profile model.',
        source: 'modules/analysis/src/gpu-terrain/radio-coverage/terrain-radio-parameters.ts'
      }
    ]
  },
  GPUSkyVisibilityDilution: {
    tier: 'scale',
    limitation:
      'Samples the nearest terrain horizon sector and uses one local sky frame, equal satellite weights and a shared receiver clock. Fewer than four visible satellites or ill-conditioned float32 geometry leave DOP unavailable. Producer-native horizons require an axis-aligned grid with east-increasing columns.',
    limits: [
      {
        name: 'GPU_SKY_VISIBILITY_DILUTION_MAXIMUM_SATELLITES',
        maximum: 128,
        reason: 'Bounds the per-cell satellite loop and the prepared direction table.',
        source: 'modules/analysis/src/gpu-terrain/sky-visibility/sky-visibility-dilution-kernels.ts'
      },
      {
        name: 'terrain.directionCount',
        maximum: 64,
        reason: 'The shared terrain horizon layout supports 4 to 64 sectors.',
        source: 'modules/analysis/src/gpu-terrain/terrain-illumination/gpu-terrain-horizon.ts'
      },
      {
        name: 'grid cell count times terrain.directionCount',
        maximum: 4294967232,
        reason:
          'Leaves room for storage alignment in uint32 indexing. Device binding limits also apply.',
        source: 'modules/analysis/src/gpu-terrain/sky-visibility/gpu-sky-visibility-dilution.ts'
      }
    ]
  },
  GPURasterZonalStatistics: {
    limitation:
      'Geographic cell weighting requires an axis-aligned grid. Parameter layout version 2 explicitly carries signed row placement; spare parameter capacity does not select that layout.'
  },
  GPUAnalysisContiguityStatistics: {
    tier: 'scale',
    limits: [
      {
        name: 'featureCount',
        maximum: 16777216,
        reason: 'Converted cardinalities and default column quantile ranks use float32 integers.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-weights/gpu-analysis-contiguity-statistics.ts'
      }
    ],
    limitation:
      'Exact for supplied float32 equality/snap topology; positive snapping requires coordinateExtent. Matching rook edges need identical endpoint segmentation. Median is rounded to float32. Both candidate and slot capacities must fit; validity is zero otherwise.'
  },
  GPUAnalysisSpacing: {
    tier: 'scale',
    limitation:
      'Full-population indexed f32 spacing; geographic distances use the mean Earth sphere in metres. Headless numerical and timing qualification pending.',
    limits: [
      {
        name: 'positions.length',
        maximum: 1000000,
        reason: 'Bounds resident scratch and keeps count arithmetic exact in float32.',
        source: 'modules/analysis/src/gpu-spatial-analysis/analysis-spacing/gpu-analysis-spacing.ts'
      },
      {
        name: 'neighborRank',
        maximum: 64,
        reason: 'Bounded per-row k-neighbour lists, shared with the CPU spacing reference.',
        source: 'modules/analysis/src/gpu-spatial-analysis/analysis-spacing/gpu-analysis-spacing.ts'
      },
      {
        name: 'neighborCapacity',
        maximum: 33554432,
        reason: '128 MiB guaranteed WebGPU storage binding size.',
        source: 'modules/analysis/src/gpu-spatial-analysis/analysis-spacing/gpu-analysis-spacing.ts'
      }
    ]
  },
  getHealpixCellBoundary: {
    role: 'helper',
    limitation:
      'Sampled spherical display geometry; longitudes can extend beyond +/-180. Not an ellipsoidal or OGC ZIRS boundary.',
    limits: [
      {
        name: 'order',
        maximum: 29,
        reason: 'The nested HEALPix 64-bit key layout.',
        source: 'modules/analysis/src/gpu-spatial-analysis/healpix-cells/healpix-cell-boundary.ts'
      },
      {
        name: 'edgeSegments',
        maximum: 64,
        reason: 'Bounds the display ring to 257 positions.',
        source: 'modules/analysis/src/gpu-spatial-analysis/healpix-cells/healpix-cell-boundary.ts'
      }
    ]
  },
  GPUQuantileLISA: {
    tier: 'scale',
    limits: [
      {
        name: 'values.length',
        maximum: 16777215,
        reason:
          'Quantile ranks and conditional permutation positions require exact float32 integers.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-quantile-lisa.ts'
      },
      {
        name: 'variable count',
        maximum: 64,
        reason: 'Bound compilation cost of two resident quantile passes per variable.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-quantile-lisa.ts'
      },
      {
        name: 'maximumNeighbors',
        maximum: 64,
        reason: 'Shared conditional permutation per-thread scratch capacity.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/permutation-inference/gpu-local-permutation-test.ts'
      },
      {
        name: 'maximumPermutations',
        maximum: 1048576,
        reason: 'Shared conditional permutation loop bound.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/permutation-inference/permutation-inference-kernels.ts'
      }
    ],
    limitation:
      'Per-variable type-5 membership intersection, with common-mask and per-variable missing-value omission. Empty intersections remain empty; no bivariate no-colocation fallback. Legacy directed p-values can be anti-conservative. The eight inference preparation columns use separate device storage bindings. The complete word certifies every eligible row in a nonempty, failure-free analysis. The ineligibleCount word counts analysis rows untested by design, including nonmembers and zero joins.'
  },
  GPUCoregionalizationFit: {
    tier: 'reference',
    limitation:
      'Complete lag matrices with shared pair weights; no range search. Goulard & Voltz (1992), doi:10.1007/BF00893750. Prefer CPUCoregionalizationFitOperation.',
    limits: [
      {
        name: 'variableCount',
        maximum: 4,
        reason: 'Local co-kriging square loading layout.',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/coregionalization-parameters.ts'
      },
      {
        name: 'structureCount',
        maximum: 4,
        reason: 'Local co-kriging structure layout.',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/coregionalization-parameters.ts'
      },
      {
        name: 'distances.length',
        maximum: 256,
        reason: 'Reference-tier serial sufficient statistics.',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/gpu-coregionalization-fit.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 1024,
        reason: 'Two command nodes per gated sweep.',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/coregionalization-parameters.ts'
      }
    ]
  },
  GPUTerrainSurfaceRunoff: {
    tier: 'scale',
    limitation:
      'The local-inertial scheme omits advective momentum and targets shallow, subcritical floodplain flow. Steep slopes, low friction and supercritical fronts reduce accuracy.',
    limits: [
      {
        name: 'GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_CELL_COUNT',
        maximum: 16777216,
        reason: 'Bounds scratch storage and preserves exact per-axis indices in float32.',
        source:
          'modules/analysis/src/gpu-terrain/surface-runoff/terrain-surface-runoff-parameters.ts'
      },
      {
        name: 'GPU_TERRAIN_SURFACE_RUNOFF_MAXIMUM_STEP_COUNT',
        maximum: 256,
        reason: 'Bounds unrolled time-stepping nodes in one graph encoding.',
        source:
          'modules/analysis/src/gpu-terrain/surface-runoff/terrain-surface-runoff-parameters.ts'
      }
    ]
  },
  GPURasterTracerTransport: {
    tier: 'scale',
    limitation:
      'Face discharge stays fixed over the interval. Continuity requires matching pre-step depths and accepted runoff discharges. Use a separate forcing for rainfall or infiltration.',
    limits: [
      {
        name: 'GPU_RASTER_TRACER_TRANSPORT_MAXIMUM_CELL_COUNT',
        maximum: 4194304,
        reason: 'Fits the eight-word per-cell ledger within a 128 MiB storage binding.',
        source:
          'modules/analysis/src/gpu-terrain/tracer-transport/raster-tracer-transport-parameters.ts'
      },
      {
        name: 'GPU_RASTER_TRACER_TRANSPORT_MAXIMUM_ITERATIONS',
        maximum: 256,
        reason: 'Bounds graph and encoding costs. Each declared substep adds two command nodes.',
        source:
          'modules/analysis/src/gpu-terrain/tracer-transport/raster-tracer-transport-parameters.ts'
      },
      {
        name: 'GPU_RASTER_TRACER_TRANSPORT_COURANT_LIMIT',
        maximum: 0.98,
        reason:
          'Leaves float32 rounding headroom in the combined advective and diffusive CFL test.',
        source:
          'modules/analysis/src/gpu-terrain/tracer-transport/raster-tracer-transport-parameters.ts'
      }
    ]
  },
  GPURasterInundationRecord: {
    tier: 'scale',
    limitation:
      'Arrival and duration have the resolution of the supplied post-step samples. Submit accepted steps in order with consistent thresholds and debris factor.',
    limits: [
      {
        name: 'GPU_RASTER_INUNDATION_RECORD_MAXIMUM_CELL_COUNT',
        maximum: 268435455,
        reason:
          'Leaves uint32 indexing headroom for six packed statistic planes. Device storage and dispatch limits can reduce capacity.',
        source: 'modules/analysis/src/gpu-terrain/inundation-record/inundation-record-parameters.ts'
      }
    ]
  },
  GPURasterInfiltration: {
    tier: 'scale',
    limitation:
      'Assumes constant rain within each interval and fixed soil parameters over an event. Green–Ampt assumes homogeneous soil and omits dry-gap recovery. Surface water and routing are separate computations.',
    limits: [
      {
        name: 'GPU_RASTER_INFILTRATION_MAXIMUM_CELL_COUNT',
        maximum: 1048576,
        reason: 'Bounds each four-word per-cell storage binding at 16 MiB.',
        source: 'modules/analysis/src/gpu-terrain/infiltration/raster-infiltration-parameters.ts'
      },
      {
        name: 'GPU_RASTER_INFILTRATION_MAXIMUM_ITERATIONS',
        maximum: 64,
        reason: 'Bounds local Green–Ampt bisection work per cell.',
        source: 'modules/analysis/src/gpu-terrain/infiltration/raster-infiltration-parameters.ts'
      }
    ]
  },
  GPUTerrainHydraulicErosion: {
    tier: 'scale',
    limitation:
      'Uses fixed time steps and clips sediment displacement to one cell per axis. Steep slopes and fast fronts can require shorter time steps.',
    limits: [
      {
        name: 'GPU_TERRAIN_HYDRAULIC_EROSION_MAXIMUM_CELL_COUNT',
        maximum: 4194304,
        reason:
          'Fits the 32-byte-per-cell hydraulic and thermal scratch buffers in core storage bindings.',
        source:
          'modules/analysis/src/gpu-terrain/hydraulic-erosion/terrain-hydraulic-erosion-parameters.ts'
      },
      {
        name: 'GPU_TERRAIN_HYDRAULIC_EROSION_MAXIMUM_STEP_COUNT',
        maximum: 128,
        reason: 'Bounds unrolled time-stepping nodes in one graph encoding.',
        source:
          'modules/analysis/src/gpu-terrain/hydraulic-erosion/terrain-hydraulic-erosion-parameters.ts'
      }
    ]
  },
  GPUTerrainStreamPowerErosion: {
    tier: 'scale',
    limitation:
      'D8 routing and contributing area stay fixed during each timestep. Each discovered drainage level scans the raster, and a level budget can leave some basins without incision. Thermal relaxation is a single closed-boundary sweep.',
    limits: [
      {
        name: 'GPU_TERRAIN_STREAM_POWER_EROSION_MAXIMUM_CELL_COUNT',
        maximum: 1048576,
        reason: 'Bounds the eight float32 thermal edge volumes per cell to a 32 MiB binding.',
        source:
          'modules/analysis/src/gpu-terrain/stream-power-erosion/terrain-stream-power-erosion-parameters.ts'
      },
      {
        name: 'GPU_TERRAIN_STREAM_POWER_EROSION_MAXIMUM_ITERATIONS',
        maximum: 512,
        reason: 'Bounds the number of graph-declared levels in each sweep.',
        source:
          'modules/analysis/src/gpu-terrain/stream-power-erosion/terrain-stream-power-erosion-parameters.ts'
      }
    ]
  },
  GPURasterBlockCodec: {
    tier: 'scale',
    limitation:
      'Accepts one identity-calibrated float32 buffer band. Its BC4-style stream uses a custom layout, needs the original grid dimensions to decode and has no integrity check.',
    limits: [
      {
        name: 'GPU_RASTER_BLOCK_CODEC_MAXIMUM_CELL_COUNT',
        maximum: 1073741823,
        reason: 'Keeps packed offsets and padded dispatch indices within uint32.',
        source: 'modules/analysis/src/raster-analysis/block-codec/block-codec-parameters.ts'
      }
    ]
  },
  GPURasterNeuralField: {
    tier: 'scale',
    limitation:
      'Fits packed float32 bands jointly on a planar grid. Decode shares the training CRS and normalized coordinate frame. Accuracy depends on the model and samples, especially when extrapolating.',
    limits: [
      {
        name: 'NEURAL_FIELD_MAXIMUM_CELL_COUNT',
        maximum: 1048576,
        reason: 'Bounds whole-grid storage and compaction.',
        source: 'modules/analysis/src/raster-analysis/neural-field/neural-field-parameters.ts'
      },
      {
        name: 'storedParameterCount',
        maximum: 100000,
        reason: 'Bounds the packed weights, biases and fixed Fourier coefficients together.',
        source: 'modules/analysis/src/raster-analysis/neural-field/neural-field-parameters.ts'
      },
      {
        name: 'NEURAL_FIELD_MAXIMUM_BATCH_SIZE',
        maximum: 4096,
        reason: 'Fits each minibatch in at most sixteen dense gradient tiles.',
        source: 'modules/analysis/src/raster-analysis/neural-field/neural-field-parameters.ts'
      },
      {
        name: 'NEURAL_FIELD_MAXIMUM_ITERATIONS',
        maximum: 512,
        reason:
          'Bounds unrolled training alongside the combined command, work and scratch budgets.',
        source: 'modules/analysis/src/raster-analysis/neural-field/neural-field-parameters.ts'
      }
    ]
  },
  GPURepresentationErrorReport: {
    tier: 'scale',
    limitation:
      'Requires two bands on one grid and reports measured error for paired cells. All data and scratch bindings must fit the device. The largest tile scratch binding uses 104 bytes per tile. Texture inputs require an 8 × 8 gather workgroup and a 2D dispatch.',
    limits: [
      {
        name: 'GPU_REPRESENTATION_ERROR_REPORT_MAXIMUM_TILE_SIZE',
        maximum: 64,
        reason: 'A 64-lane workgroup visits at most 64 cells per lane.',
        source:
          'modules/analysis/src/raster-analysis/representation-error/representation-error-parameters.ts'
      },
      {
        name: 'GPU_REPRESENTATION_ERROR_REPORT_MAXIMUM_TILE_COUNT',
        maximum: 67108863,
        reason: 'Keeps cooperative dispatch indices within uint32.',
        source:
          'modules/analysis/src/raster-analysis/representation-error/representation-error-parameters.ts'
      },
      {
        name: 'MAXIMUM_REPRESENTATION_ERROR_CELL_COUNT',
        maximum: 4294967232,
        reason: 'Keeps cell offsets and up to 63 words of binding alignment within uint32.',
        source:
          'modules/analysis/src/raster-analysis/representation-error/gpu-representation-error-report.ts'
      }
    ]
  },
  GPURasterDiffusion: {
    tier: 'scale',
    limitation:
      'Requires square planar cells. Each cell needs 16 bytes of face weights in one storage binding. The explicit route requires a Courant number of at most 0.25, and the bounded Jacobi route may commit an iterate above tolerance.',
    limits: [
      {
        name: 'GPU_RASTER_DIFFUSION_MAXIMUM_CELL_COUNT',
        maximum: 1073741823,
        reason: 'Keeps four packed face indices per cell within uint32, subject to device limits.',
        source:
          'modules/analysis/src/raster-analysis/raster-diffusion/raster-diffusion-parameters.ts'
      },
      {
        name: 'GPU_RASTER_DIFFUSION_MAXIMUM_STEP_COUNT',
        maximum: 1024,
        reason: 'Bounds the number of time steps declared in a single graph.',
        source:
          'modules/analysis/src/raster-analysis/raster-diffusion/raster-diffusion-parameters.ts'
      },
      {
        name: 'GPU_RASTER_DIFFUSION_MAXIMUM_ITERATIONS',
        maximum: 512,
        reason: 'Bounds Jacobi updates in each implicit time step.',
        source:
          'modules/analysis/src/raster-analysis/raster-diffusion/raster-diffusion-parameters.ts'
      }
    ]
  },
  GPUAcousticWaveField: {
    tier: 'scale',
    limitation:
      'Requires an orthogonal planar raster, constant density and a fixed time step. Both affine spacings enter the CFL bound, and the shortest declared wavelength spans at least 16 cells on each axis. Invalid initial input refuses the submission. A failed trial preserves the last accepted step.',
    limits: [
      {
        name: 'GPU_ACOUSTIC_WAVE_MAXIMUM_CELL_COUNT',
        maximum: 2 ** 24,
        reason: 'Fits two float32 face velocities per cell in one baseline WebGPU binding.',
        source: 'modules/analysis/src/raster-analysis/acoustic-wave/acoustic-wave-parameters.ts'
      },
      {
        name: 'GPU_ACOUSTIC_WAVE_MAXIMUM_STEP_COUNT',
        maximum: 1024,
        reason: 'Bounds the time-step command nodes declared per submission.',
        source: 'modules/analysis/src/raster-analysis/acoustic-wave/acoustic-wave-parameters.ts'
      },
      {
        name: 'GPU_ACOUSTIC_WAVE_MAXIMUM_ELAPSED_STEPS',
        maximum: 2 ** 24,
        reason: 'Bounds the persistent cursor and waveform indices.',
        source: 'modules/analysis/src/raster-analysis/acoustic-wave/acoustic-wave-parameters.ts'
      },
      {
        name: 'GPU_ACOUSTIC_WAVE_MAXIMUM_POINT_COUNT',
        maximum: 256,
        reason: 'Bounds each static source or receiver location table.',
        source: 'modules/analysis/src/raster-analysis/acoustic-wave/acoustic-wave-parameters.ts'
      },
      {
        name: 'GPU_ACOUSTIC_WAVE_MAXIMUM_WAVEFORM_VALUE_COUNT',
        maximum: 2 ** 25,
        reason: 'Fits the float32 source waveform table in one baseline WebGPU binding.',
        source: 'modules/analysis/src/raster-analysis/acoustic-wave/acoustic-wave-parameters.ts'
      },
      {
        name: 'GPU_ACOUSTIC_WAVE_MAXIMUM_PROPAGATION_WAVELENGTHS',
        maximum: 16,
        reason: 'Bounds cumulative dispersion over the highest modeled frequency.',
        source: 'modules/analysis/src/raster-analysis/acoustic-wave/acoustic-wave-parameters.ts'
      },
      {
        name: 'GPU_ACOUSTIC_WAVE_MAXIMUM_AMPLITUDE',
        maximum: 2 ** 100,
        reason: 'Leaves float32 headroom for the stencil and source increments.',
        source: 'modules/analysis/src/raster-analysis/acoustic-wave/acoustic-wave-parameters.ts'
      }
    ]
  },
  GPURasterSpectralPoisson: {
    tier: 'scale',
    limitation:
      'Requires a complete orthogonal planar grid. Unsupported forcing, invalid alpha or arithmetic range failures invalidate the whole result. Each FFT input supports at most 174 binary exponent steps among its nonzero components.',
    limits: [
      {
        name: 'MAXIMUM_RASTER_SPECTRAL_POISSON_PERIODIC_DIMENSION',
        maximum: 2048,
        reason: 'Fits the published FFT axis limit before device dispatch and storage checks.',
        source:
          'modules/analysis/src/raster-analysis/spectral-poisson/gpu-raster-spectral-poisson.ts'
      },
      {
        name: 'MAXIMUM_RASTER_SPECTRAL_POISSON_MIRRORED_DIMENSION',
        maximum: 1024,
        reason: 'Mirroring doubles both axes before the FFT.',
        source:
          'modules/analysis/src/raster-analysis/spectral-poisson/gpu-raster-spectral-poisson.ts'
      },
      {
        name: 'MAXIMUM_RASTER_SPECTRAL_POISSON_ALPHA',
        maximum: 2 ** 124,
        reason: 'Leaves float32 headroom for both affine axis terms and a normal reciprocal.',
        source:
          'modules/analysis/src/raster-analysis/spectral-poisson/spectral-poisson-parameters.ts'
      }
    ]
  },
  GPUViewFactorHits: {
    tier: 'scale',
    limitation:
      'Samples axis-aligned stepped rasters in native planar units. Missing cells, traversal exhaustion, omitted wall hits and payload truncation clear completeness. Complete factors still have Monte Carlo error.',
    limits: [
      {
        name: 'GPU_VIEW_FACTOR_MAXIMUM_ELEMENT_COUNT',
        maximum: 65534,
        reason:
          'Keeps source and target IDs and reserved ray outcomes in a packed uint32 sort key.',
        source:
          'modules/analysis/src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters.ts'
      },
      {
        name: 'GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT',
        maximum: 8192,
        reason: 'Bounds samples and distinct targets per source facet.',
        source:
          'modules/analysis/src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters.ts'
      },
      {
        name: 'GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT',
        maximum: 4194304,
        reason: 'Bounds the total rays and radix sort storage.',
        source:
          'modules/analysis/src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters.ts'
      },
      {
        name: 'GPU_VIEW_FACTOR_MAXIMUM_RAY_CELLS',
        maximum: 4096,
        reason: 'Bounds the raster traversal length of each ray.',
        source:
          'modules/analysis/src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters.ts'
      },
      {
        name: 'GPU_VIEW_FACTOR_MAXIMUM_VISIBILITY_BYTES',
        maximum: 33554432,
        reason: 'Bounds the retained target and weight payload at eight bytes per pair.',
        source:
          'modules/analysis/src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters.ts'
      }
    ]
  },
  GPURadiositySolve: {
    tier: 'scale',
    limitation:
      'Requires certified, contracting CSR with sorted unique targets and finite materials. Uses directional factors as supplied. Escaped rays contribute zero incoming radiosity.',
    limits: [
      {
        name: 'GPU_RADIOSITY_MAXIMUM_ITERATIONS',
        maximum: 128,
        reason: 'Bounds the number of declared Jacobi updates.',
        source:
          'modules/analysis/src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters.ts'
      },
      {
        name: 'GPU_VIEW_FACTOR_MAXIMUM_ELEMENT_COUNT',
        maximum: 65534,
        reason: 'Bounds the number of material and result rows.',
        source:
          'modules/analysis/src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters.ts'
      },
      {
        name: 'GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT',
        maximum: 4194304,
        reason: 'Bounds the number of paired CSR payload slots.',
        source:
          'modules/analysis/src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters.ts'
      },
      {
        name: 'GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT',
        maximum: 8192,
        reason: 'Bounds the validation and sparse multiply work per row.',
        source:
          'modules/analysis/src/raster-analysis/view-factor-radiosity/view-factor-radiosity-parameters.ts'
      }
    ]
  },
  GPUReactionDiffusion: {
    tier: 'scale',
    limitation:
      'Requires an orthogonal planar raster. The explicit diffusion bound applies to the two affine axis spacings. The nonlinear reaction can require a smaller step. A refused trial preserves the last accepted state.',
    limits: [
      {
        name: 'GPU_REACTION_DIFFUSION_MAXIMUM_CELL_COUNT',
        maximum: 16777216,
        reason: 'Each packed two-species state fits one core 128 MiB storage binding.',
        source:
          'modules/analysis/src/raster-analysis/reaction-diffusion/reaction-diffusion-parameters.ts'
      },
      {
        name: 'GPU_REACTION_DIFFUSION_MAXIMUM_STEP_COUNT',
        maximum: 2048,
        reason: 'Bounds the number of explicitly declared time-stepping nodes per submission.',
        source:
          'modules/analysis/src/raster-analysis/reaction-diffusion/reaction-diffusion-parameters.ts'
      }
    ]
  },
  GPURasterCellularAutomaton: {
    tier: 'scale',
    limitation:
      'Rules use pixel offsets and see only the neighbor sum or the count of one state. Active out-of-range states freeze and are excluded from the aggregate. Device storage limits also apply.',
    limits: [
      {
        name: 'MAXIMUM_CELLULAR_AUTOMATON_STATES',
        maximum: 16,
        reason: 'Each transition stores its next state in four bits.',
        source:
          'modules/analysis/src/raster-analysis/cellular-automaton/cellular-automaton-parameters.ts'
      },
      {
        name: 'MAXIMUM_CELLULAR_AUTOMATON_STEPS',
        maximum: 128,
        reason: 'Bounds the number of time-stepping dispatches declared in the graph.',
        source:
          'modules/analysis/src/raster-analysis/cellular-automaton/cellular-automaton-parameters.ts'
      },
      {
        name: 'width * height * max(1, maximumSteps)',
        maximum: 4294967295,
        reason: 'Keeps the total change count representable in uint32.',
        source:
          'modules/analysis/src/raster-analysis/cellular-automaton/gpu-raster-cellular-automaton.ts'
      }
    ]
  },
  GPUNeuralCellularAutomaton: {
    tier: 'scale',
    limitation:
      'Runs inference with caller-supplied weights and fixed zero-padded Sobel perception in pixel coordinates. Float32 differences near activation and liveness thresholds can change long trajectories.',
    limits: [
      {
        name: 'channelCount',
        maximum: 32,
        reason: 'Bounds the channel loop and keeps the dense perception width at most 96.',
        source:
          'modules/analysis/src/raster-analysis/neural-cellular-automaton/neural-cellular-automaton-parameters.ts'
      },
      {
        name: 'hiddenWidth',
        maximum: 256,
        reason: 'Keeps the two dense layers within the dense parameter limit.',
        source:
          'modules/analysis/src/raster-analysis/neural-cellular-automaton/neural-cellular-automaton-parameters.ts'
      },
      {
        name: 'maximumSteps',
        maximum: 64,
        reason: 'Bounds the number of simulation steps declared in the graph.',
        source:
          'modules/analysis/src/raster-analysis/neural-cellular-automaton/neural-cellular-automaton-parameters.ts'
      },
      {
        name: 'planned multiply-accumulate count',
        maximum: 5_000_000_000,
        reason: 'Bounds the dense products and stencil taps per submission.',
        source:
          'modules/analysis/src/raster-analysis/neural-cellular-automaton/gpu-neural-cellular-automaton.ts'
      },
      {
        name: 'scratchByteLength',
        maximum: 268_435_456,
        reason: 'Bounds logical transient storage before graph lifetime reuse.',
        source:
          'modules/analysis/src/raster-analysis/neural-cellular-automaton/gpu-neural-cellular-automaton.ts'
      }
    ]
  },
  GPUPhysarumNetwork: {
    tier: 'scale',
    limitation:
      'Uses native raster-cell distances on a planar grid. Floating-point sensing and trigonometry can change long trajectories across devices. Device dispatch and storage limits also apply.',
    limits: [
      {
        name: 'GPU_PHYSARUM_NETWORK_MAXIMUM_DIMENSION',
        maximum: 65535,
        reason: 'Preserves subcell precision in float32 agent positions.',
        source:
          'modules/analysis/src/raster-analysis/physarum-network/physarum-network-parameters.ts'
      },
      {
        name: 'GPU_PHYSARUM_NETWORK_MAXIMUM_CELL_COUNT',
        maximum: 33554432,
        reason: 'Fits each scalar raster scratch binding in the core 128 MiB storage limit.',
        source:
          'modules/analysis/src/raster-analysis/physarum-network/physarum-network-parameters.ts'
      },
      {
        name: 'GPU_PHYSARUM_NETWORK_MAXIMUM_AGENT_COUNT',
        maximum: 1000000,
        reason: 'Bounds atomic contention and keeps deposits within uint32 even at one cell.',
        source:
          'modules/analysis/src/raster-analysis/physarum-network/physarum-network-parameters.ts'
      },
      {
        name: 'GPU_PHYSARUM_NETWORK_MAXIMUM_STEP_COUNT',
        maximum: 64,
        reason: 'Bounds the number of time-stepping dispatches declared per submission.',
        source:
          'modules/analysis/src/raster-analysis/physarum-network/physarum-network-parameters.ts'
      }
    ]
  },
  GPURasterFireSpread: {
    tier: 'scale',
    limitation:
      'The discrete stencil approximates a continuous front. Off-stencil spread can be substantially slower at high ellipse ratios. A budget exit can leave tentative arrival times and unreached cells.',
    limits: [
      {
        name: 'GPU_RASTER_FIRE_SPREAD_MAXIMUM_ITERATIONS',
        maximum: 1024,
        reason: 'Bounds the number of gated relaxation rounds declared in the graph.',
        source: 'modules/analysis/src/raster-analysis/fire-spread/gpu-raster-fire-spread.ts'
      },
      {
        name: 'GPU_RASTER_FIRE_SPREAD_MAXIMUM_LENGTH_TO_BREADTH',
        maximum: 16,
        reason: 'Bounds the dynamic range of directional spread rates.',
        source: 'modules/analysis/src/raster-analysis/fire-spread/fire-spread-parameters.ts'
      },
      {
        name: 'MAXIMUM_CELL_COUNT',
        maximum: 1073741824,
        reason: 'Fits four physics words per cell in uint32 addressing before device limits.',
        source: 'modules/analysis/src/raster-analysis/fire-spread/gpu-raster-fire-spread.ts'
      }
    ]
  },
  GPURasterTravelTime: {
    tier: 'scale',
    limitation:
      'Uses first-order, float32 isotropic updates. A sweep budget exit can leave tentative times and unreached cells.',
    limits: [
      {
        name: 'GPU_RASTER_TRAVEL_TIME_MAXIMUM_ITERATIONS',
        maximum: 1024,
        reason: 'Bounds unrolled red-black sweep nodes and convergence reductions.',
        source: 'modules/analysis/src/raster-analysis/travel-time/gpu-raster-travel-time.ts'
      }
    ]
  },
  GPUScalarFieldPersistence: {
    tier: 'scale',
    limitation:
      'Uses calibrated float32 samples and four- or eight-neighbor raster adjacency. Contention in the merge tree can increase work.',
    limits: [
      {
        name: 'GPU_SCALAR_FIELD_PERSISTENCE_MAXIMUM_CELL_COUNT',
        maximum: 262144,
        reason: 'Bounds merge-tree scratch storage, splice rounds and pair capacity.',
        source:
          'modules/analysis/src/raster-analysis/scalar-field-persistence/scalar-field-persistence-parameters.ts'
      }
    ]
  },
  GPUSignedDistanceField: {
    tier: 'scale',
    limitation:
      'Uses float32 distances in a shared planar frame. Parity reduces complete rings in subtrees wholly to the right of the sample. Overlapping edge boxes can still force a nearly full distance traversal per sample.',
    limits: [
      {
        name: 'GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_CELL_COUNT',
        maximum: 4194304,
        reason: 'Keeps each dense output plane at or below 16 MiB.',
        source:
          'modules/analysis/src/raster-analysis/signed-distance-field/signed-distance-field-parameters.ts'
      },
      {
        name: 'GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_VERTEX_COUNT',
        maximum: 65536,
        reason: 'Bounds the complete binary edge hierarchy to 17 levels.',
        source:
          'modules/analysis/src/raster-analysis/signed-distance-field/signed-distance-field-parameters.ts'
      },
      {
        name: 'GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_COORDINATE',
        maximum: 2 ** 60,
        reason: 'Keeps coordinate differences and their products within float32 range.',
        source:
          'modules/analysis/src/raster-analysis/signed-distance-field/signed-distance-field-parameters.ts'
      }
    ]
  },
  GPUVolumeIsosurface: {
    tier: 'scale',
    limitation:
      'Resolves shared-face ambiguity and fills the resulting cube contours independently. Volume boundaries and missing samples can leave open edges.',
    limits: [
      {
        name: 'GPU_VOLUME_ISOSURFACE_MAXIMUM_SAMPLES',
        maximum: 8388608,
        reason: 'Bounds the vertex-slot scan storage and keeps required counts exact in uint32.',
        source:
          'modules/analysis/src/raster-analysis/volume-isosurface/volume-isosurface-parameters.ts'
      },
      {
        name: 'output.positions.length and output.triangles.length',
        maximum: 11184810,
        reason: 'Fits packed mesh rows of 12 bytes in the core 128 MiB storage binding.',
        source: 'modules/analysis/src/raster-analysis/volume-isosurface/gpu-volume-isosurface.ts'
      }
    ]
  },
  GPULabelSurfaceNets: {
    tier: 'scale',
    limitation:
      'Volume boundaries and missing samples can leave open edges. Label junctions and checkerboard faces can be non-manifold, and smoothing can collapse triangles.',
    limits: [
      {
        name: 'GPU_LABEL_SURFACE_NETS_MAXIMUM_AXIS_SAMPLES',
        maximum: 1024,
        reason: 'Bounds float32 position spacing in the sample lattice.',
        source:
          'modules/analysis/src/raster-analysis/label-surface-nets/label-surface-nets-parameters.ts'
      },
      {
        name: 'GPU_LABEL_SURFACE_NETS_MAXIMUM_SAMPLES',
        maximum: 2097152,
        reason: 'Bounds cell-sized scratch and keeps required counts exact in uint32.',
        source:
          'modules/analysis/src/raster-analysis/label-surface-nets/label-surface-nets-parameters.ts'
      },
      {
        name: 'GPU_LABEL_SURFACE_NETS_MAXIMUM_SMOOTHING_ITERATIONS',
        maximum: 32,
        reason: 'Each constrained smoothing sweep adds its own graph command nodes.',
        source:
          'modules/analysis/src/raster-analysis/label-surface-nets/label-surface-nets-parameters.ts'
      },
      {
        name: 'output.positions.length and output.triangles.length',
        maximum: 11184810,
        reason: 'Fits 12-byte mesh rows in the core 128 MiB storage binding.',
        source:
          'modules/analysis/src/raster-analysis/label-surface-nets/label-surface-nets-parameters.ts'
      }
    ]
  },
  GPUIsolines: {
    limits: [
      {
        name: 'domain samples',
        maximum: 2147483647,
        reason: 'Two raster-edge families must fit in uint32 edge identifiers.',
        source: 'modules/analysis/src/raster-analysis/isolines/isolines-tile.ts'
      },
      {
        name: 'owned cells * levels.length * 2',
        maximum: 4294967295,
        reason: 'Compact segment counts and scan offsets use uint32.',
        source: 'modules/analysis/src/raster-analysis/isolines/isolines-tile.ts'
      }
    ],
    limitation:
      'Tile ownership rectangles must partition domain cells; stitched polylines are tile-local fragments. Placement uses a shared extent with row zero at minY, not the grid affine.'
  },
  GPUHDBSCAN: {
    tier: 'scale',
    limits: [
      {
        name: 'positions.length',
        maximum: 4194304,
        reason:
          'Default BVH core distances; compact BVH and tree scratch are device-binding bound, up to 4,194,304 rows.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-clustering/gpu-hdbscan.ts'
      },
      {
        name: 'minimumSamples',
        maximum: 32,
        reason: 'Bounds the indexed per-query top-k list.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-clustering/gpu-hdbscan.ts'
      },
      {
        name: 'positions.length (coreDistanceSearch neighbor-search)',
        maximum: 1048576,
        reason: 'Explicit packed CSR reference; planar points without times only.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-clustering/gpu-hdbscan.ts'
      }
    ],
    limitation:
      'Planar HDBSCAN or scaled space-time HDBSCAN; scikit-learn Euclidean EOM defaults. Equal-distance MST ties use input row order. The spatial BVH lower bound does not prune by time.'
  },
  GPUGeodesicPairs: {
    limits: [
      {
        name: 'maximumIterations',
        maximum: 200,
        reason: 'Bounded per-pair float32 Vincenty work.',
        source: 'modules/analysis/src/gpu-spatial-analysis/geometry-measures/gpu-geodesic-pairs.ts'
      }
    ],
    limitation:
      'WGS84 inverse within 0.02 radians of an antipode uses a sphere fallback with converged=0 and approximation=1. Spherical midpoints within 1e-6 radians of an antipode are NaN. See docs/api/gpu-spatial-analysis/geodesic-precision.md for measured arithmetic envelopes and pending GPU certification. Aligned GraphVectorView origin, target and output rows support chunked pairs; iteration and precision limits remain per pair.'
  },
  GPUGeodesicDestination: {
    limits: [
      {
        name: 'maximumIterations',
        maximum: 200,
        reason: 'Bounded per-row float32 Vincenty work.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/geometry-measures/gpu-geodesic-destination.ts'
      }
    ],
    limitation:
      'Float32 coordinates and bounded Vincenty iteration; unconverged results are published with iterationLimitReached=1. Nonzero-distance arrivals with abs(cos(latitude)) <= 0.03 report approximation=1 because azimuth is ill-conditioned. WGS84 and sphere envelopes are documented in docs/api/gpu-spatial-analysis/geodesic-precision.md; arbitrary custom ellipsoids are outside those measurements. Aligned GraphVectorView origin, bearing, distance and output rows support chunked input; iteration and precision limits remain per row.'
  },
  ...Object.fromEntries(
    [
      'GPUGeographicallyTemporallyWeightedRegression',
      'GPUMultiscaleGeographicallyTemporallyWeightedRegression'
    ].map(exportName => [
      exportName,
      {
        tier:
          exportName === 'GPUGeographicallyTemporallyWeightedRegression'
            ? ('scale' as const)
            : ('reference' as const),
        limits: [
          ...(exportName === 'GPUGeographicallyTemporallyWeightedRegression'
            ? [
                {
                  name: 'rows (indexed finite-support)',
                  maximum: 16777216,
                  reason:
                    'Default grid for bisquare or explicit Gaussian cutoff without bandwidthSearch; device-binding bound.',
                  source:
                    'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-geographically-temporally-weighted-regression.ts'
                }
              ]
            : []),
          {
            name: 'rows (reference)',
            maximum: 32768,
            reason: 'Exhaustive local weighted least squares and serial bounded summaries.',
            source:
              'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-geographically-temporally-weighted-regression.ts'
          },
          {
            name: 'predictorCount',
            maximum: 11,
            reason: 'Private dense Cholesky systems.',
            source:
              'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-geographically-temporally-weighted-regression.ts'
          },
          {
            name: 'adaptive bandwidth',
            maximum: 128,
            reason: 'Private nearest-neighbour distance list, including self.',
            source:
              'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gtwr-bandwidth-search.ts'
          },
          {
            name: 'bandwidthSearch.maximumIterations',
            maximum: 32,
            reason:
              'Nested golden-section searches unroll into commands; the 32768-command budget additionally limits combinations.',
            source:
              'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gtwr-bandwidth-search.ts'
          }
        ],
        limitation:
          exportName === 'GPUGeographicallyTemporallyWeightedRegression'
            ? 'Planar native metric; default grid for finite support without bandwidthSearch, device-binding bound up to 16,777,216 rows. Explicit brute-force, untruncated Gaussian and bandwidth search retain the 32,768-row reference. Gaussian cutoff truncates support; output.status reports profile-search convergence and requires bandwidthSearch. Profile search assumes unimodality and adaptive ties can be nonsmooth.'
            : 'Planar native metric; multiscale initialization explicitly retains the 32,768-row reference. searchStructure and gaussianCutoff are unsupported. Golden-section profile search assumes unimodality, tests endpoints and reports interval convergence; adaptive neighbour ties can make the objective nonsmooth.'
      }
    ])
  ),
  GPUForestInference: {
    tier: 'scale',
    limitation:
      'Numerical splits and constant leaves only; caller-supplied models, float32 features and scores. Aligned GraphVectorView feature and output records support chunked batches; feature-major chunks contain all columns for their batch. No DART, categorical splits, multi-target trees or fitting.',
    limits: [
      ...[
        ['treeCount', 1024, 'Bounded traversal per row.'],
        ['maximumDepth', 64, 'Bounded sparse tree walk.'],
        ['nodeCount', 1048576, 'Sparse node storage is at most 24 MiB.'],
        ['featureCount', 256, 'Bounded feature index.'],
        ['outputCount', 32, 'Per-invocation score array.'],
        [
          'rowCount',
          4294967295,
          'Total rows use uint32; aligned GraphVectorView batches and reusable scratch must fit device bindings.'
        ],
        ['rasterStack.bands.length', 16, 'One preparation dispatch per band.'],
        [
          'worst-case work',
          5000000000,
          'Per-batch traversal and score accumulation work; split aligned row records into batches.'
        ]
      ].map(([name, maximum, reason]) => ({
        name: String(name),
        maximum: Number(maximum),
        reason: String(reason),
        source: 'modules/analysis/src/dataframe-analysis/forest-inference/gpu-forest-inference.ts'
      }))
    ]
  },
  GPUSpaceTimeKriging: {
    limitation:
      'Auto scans up to 4096 samples and uses the metric grid above that count. Aligned GraphVectorView queries, queryTimes and outputs support chunked query records; shared samples remain packed. Local solver and candidate-list caps remain.',
    tier: 'scale',
    limits: [
      {
        name: 'positions.length',
        maximum: 1073741808,
        reason:
          'Indexed samples are device-binding bound, up to 1,073,741,808; auto selects the exact metric grid above 4096 samples.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-space-time-kriging.ts'
      },
      {
        name: 'positions.length (sampleIndex brute-force)',
        maximum: 1048576,
        reason: 'Explicit exhaustive reference scans every sample per query.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-space-time-kriging.ts'
      }
    ]
  },
  GPURasterFalseDiscoveryRateMask: {
    limitation:
      'Exact integer ranks support at most 2,147,483,648 cells, subject to sort and device binding limits.',
    limits: [
      {
        name: 'cellCount',
        maximum: 2147483648,
        reason: 'Published sort ceiling and exact integer ranks.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/multiple-testing/gpu-multiple-testing-adjustment.ts'
      },
      {
        name: 'histogram bins',
        maximum: 65536,
        reason: 'The published histogram clears and bins in one bounded dispatch.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/multiple-testing/gpu-raster-false-discovery-rate-mask.ts'
      }
    ]
  },
  GPURasterOpticalFlow: {
    tier: 'scale',
    limitation:
      'Uses caller-supplied weights and co-registered images. One invalid sample rejects the pair. Axes below 128 pixels use singleton-axis sampling outside torchvision’s supported domain.',
    limits: [
      {
        name: 'MAXIMUM_RASTER_OPTICAL_FLOW_AXIS',
        maximum: 512,
        reason:
          'Each axis is a multiple of eight and has at least 64 pixels for the correlation pyramid.',
        source: 'modules/analysis/src/raster-analysis/optical-flow/optical-flow-parameters.ts'
      },
      {
        name: 'MAXIMUM_RASTER_OPTICAL_FLOW_PIXELS',
        maximum: 65536,
        reason: 'Caps quadratic all-pairs correlation storage at 1,024 × 1,024 float32 values.',
        source: 'modules/analysis/src/raster-analysis/optical-flow/optical-flow-parameters.ts'
      },
      {
        name: 'MAXIMUM_RASTER_OPTICAL_FLOW_ITERATIONS',
        maximum: 24,
        reason: 'Bounds refinement dispatches and optional full-resolution history.',
        source: 'modules/analysis/src/raster-analysis/optical-flow/optical-flow-parameters.ts'
      }
    ]
  },
  GPURasterMonocularDepth: {
    tier: 'scale',
    limitation:
      'Requires caller-supplied weights. Global attention scales quadratically in patch count, and one invalid RGB sample invalidates the entire image. Depth is relative within the image.',
    limits: [
      {
        name: 'MONOCULAR_DEPTH_MAXIMUM_INPUT_SIZE',
        maximum: 518,
        reason:
          'Default per-axis cap. An explicit multiple of 14 must fit the device and graph limits.',
        source: 'modules/analysis/src/raster-analysis/monocular-depth/monocular-depth-parameters.ts'
      }
    ]
  },
  GPUImageSegmentAnything: {
    tier: 'reference',
    limitation:
      'Requires caller-supplied weights and accepts sparse prompts for one image per decode. The full default encoder has declaration coverage. WebGPU specs use smaller canvases and offer an optional default-checkpoint window comparison.',
    limits: [
      {
        name: 'MOBILE_SAM_MAXIMUM_IMAGE_SIZE',
        maximum: 1024,
        reason: 'Bounds the input axes and the padded model canvas.',
        source: 'modules/analysis/src/raster-analysis/segment-anything/mobile-sam-parameters.ts'
      },
      {
        name: 'MOBILE_SAM_MAXIMUM_POINTS',
        maximum: 32,
        reason: 'Bounds the number of point tokens in sparse decoder attention.',
        source: 'modules/analysis/src/raster-analysis/segment-anything/mobile-sam-parameters.ts'
      }
    ]
  },
  GPUImageFeatureMatch: {
    tier: 'reference',
    limitation:
      'Requires caller-supplied weights. A single invalid pixel suppresses that image’s detections. Matching is exact among retained features and scales quadratically with their count. Affine fitting uses a fixed sample budget.',
    limits: [
      {
        name: 'MAXIMUM_XFEAT_IMAGE_AXIS',
        maximum: 512,
        reason: 'Bounds image activations. Each input axis starts at 32 pixels.',
        source:
          'modules/analysis/src/raster-analysis/image-feature-match/image-feature-match-parameters.ts'
      },
      {
        name: 'MAXIMUM_XFEAT_KEYPOINT_COUNT',
        maximum: 4096,
        reason: 'Bounds each ranked feature list and the exact mutual search.',
        source:
          'modules/analysis/src/raster-analysis/image-feature-match/image-feature-match-parameters.ts'
      },
      {
        name: 'MAXIMUM_XFEAT_AFFINE_HYPOTHESES',
        maximum: 256,
        reason: 'Bounds three-point affine sampling and consensus scoring.',
        source:
          'modules/analysis/src/raster-analysis/image-feature-match/image-feature-match-parameters.ts'
      }
    ]
  },
  GPUImageGeometryEstimate: {
    tier: 'scale',
    limitation:
      'Requires caller-supplied weights. Global attention scales quadratically in patch count, and any invalid RGB sample invalidates the image. Camera recovery uses a bounded search on a fixed 64 × 64 sample.',
    limits: [
      {
        name: 'IMAGE_GEOMETRY_MAXIMUM_INPUT_SIZE',
        maximum: 1024,
        reason: 'Bounds each input image axis and the antialias filter support.',
        source: 'modules/analysis/src/raster-analysis/image-geometry/image-geometry-parameters.ts'
      },
      {
        name: 'IMAGE_GEOMETRY_MAXIMUM_TOKENS',
        maximum: 3600,
        reason:
          'Bounds the requested patch budget. Rectangular rounding is separately capped at 4096 patches.',
        source: 'modules/analysis/src/raster-analysis/image-geometry/image-geometry-parameters.ts'
      },
      {
        name: 'IMAGE_GEOMETRY_MAXIMUM_ITERATIONS',
        maximum: 64,
        reason: 'Bounds refinements after the fixed coarse camera probes.',
        source: 'modules/analysis/src/raster-analysis/image-geometry/image-geometry-camera.ts'
      }
    ]
  },
  GPUImageDenseFeatures: {
    tier: 'scale',
    limitation:
      'Requires caller-supplied weights and patch-divisible image axes. Exact attention scales quadratically with token count, and invalid RGB or nonfinite output invalidates the image.',
    limits: [
      {
        name: 'IMAGE_DENSE_FEATURES_MAXIMUM_INPUT_SIZE',
        maximum: 512,
        reason: 'Default maximum of either image axis in pixels, subject to device limits.',
        source:
          'modules/analysis/src/raster-analysis/image-dense-features/image-dense-features-parameters.ts'
      },
      {
        name: 'IMAGE_DENSE_FEATURES_DEFAULT_WEIGHT_BUFFER_BYTES',
        maximum: 32 * 1024 * 1024,
        reason: 'Default byte ceiling for each packed weight shard.',
        source:
          'modules/analysis/src/raster-analysis/image-dense-features/image-dense-features-parameters.ts'
      }
    ]
  },
  GPUImageSkyline: {
    tier: 'unknown',
    limitation:
      'Any invalid input pixel invalidates the image. Prefix quantization can affect near-tied paths. Wider images require more graph commands.',
    limits: [
      {
        name: 'MAXIMUM_IMAGE_SKYLINE_HEIGHT',
        maximum: 8388607,
        reason: 'Keeps interior half-pixel rows representable in float32.',
        source: 'modules/analysis/src/raster-analysis/image-skyline/image-skyline-parameters.ts'
      },
      {
        name: 'GPU_MAXIMUM_COMMAND_NODE_COUNT',
        maximum: 32768,
        reason: 'Bounds column transitions, backtracking and the two robust fits.',
        source: 'modules/analysis/src/analysis-core/kernels/gpu-contributor-utils.ts'
      }
    ]
  },
  GPUImageSkySegmentation: {
    tier: 'scale',
    limitation:
      'Requires a caller-supplied checkpoint. Each weight binding and activation must fit device limits. One invalid RGB sample invalidates the image. A column can lack a falling crossing even when complete is one.'
  },
  GPURasterGuidedFilter: {
    tier: 'scale',
    limitation:
      'Requires co-registered, identity-calibrated bands and guides normalized to [0, 1]. Missing center cells remain missing. Moment planes and dispatches must fit device limits.',
    limits: [
      {
        name: 'epsilon',
        maximum: 1e6,
        reason: 'Bounds covariance regularization for normalized guide data. The minimum is 1e-6.',
        source: 'modules/analysis/src/raster-analysis/sky-segmentation/guided-filter-parameters.ts'
      }
    ]
  },
  GPUTesseraNanoEncoder: {
    tier: 'scale',
    limitation:
      'Caller supplies the Nano weights and packed observations. Submit larger rasters in batches. Reductions use a fixed order with float32 tolerance across backends.',
    limits: [
      {
        name: 'TESSERA_NANO_MAXIMUM_PIXEL_COUNT',
        maximum: 64,
        reason: 'Bounds per-batch transformer scratch storage.',
        source: 'modules/analysis/src/raster-analysis/tessera-encoder/tessera-nano-parameters.ts'
      },
      {
        name: 'TESSERA_NANO_MAXIMUM_OBSERVATIONS',
        maximum: 512,
        reason: 'Bounds raw slots per pixel for optical and for the two merged radar streams.',
        source: 'modules/analysis/src/raster-analysis/tessera-encoder/tessera-nano-parameters.ts'
      },
      {
        name: 'TESSERA_NANO_MAXIMUM_SEQUENCE_LENGTH',
        maximum: 256,
        reason: 'Caps the padded sequence for each modality before quadratic attention.',
        source: 'modules/analysis/src/raster-analysis/tessera-encoder/tessera-nano-parameters.ts'
      }
    ]
  },
  GPURasterEmbeddingDequantize: {
    limitation:
      'Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding records stay together. Reference covariance-family dimensions remain 128.',
    limits: [
      {
        name: 'dimensions',
        maximum: 1024,
        reason:
          'Streaming bounded component traversal; all records and outputs must fit device bindings.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-dequantize.ts'
      }
    ]
  },
  GPURasterEmbeddingQuantize: {
    limitation:
      'Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding records stay together. Reference covariance-family dimensions remain 128.',
    limits: [
      {
        name: 'dimensions',
        maximum: 1024,
        reason:
          'Streaming bounded component traversal; all records and outputs must fit device bindings.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-quantize.ts'
      }
    ]
  },
  GPURasterEmbeddingSimilarity: {
    limitation:
      'Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding records stay together. Reference covariance-family dimensions remain 128.',
    limits: [
      {
        name: 'dimensions',
        maximum: 1024,
        reason:
          'Streaming bounded component traversal; all records and outputs must fit device bindings.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-similarity.ts'
      },
      {
        name: 'queryCount',
        maximum: 64,
        reason: 'Each pixel thread loops over every query.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-similarity.ts'
      }
    ]
  },
  GPURasterEmbeddingNearestPixels: {
    limits: [
      {
        name: 'queryCount',
        maximum: 64,
        reason: 'The published exact search keeps a top-k per query invocation.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-nearest-pixels.ts'
      }
    ]
  },
  GPURasterEmbeddingChange: {
    limitation:
      'Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding records stay together. Reference covariance-family dimensions remain 128.',
    limits: [
      {
        name: 'dimensions',
        maximum: 1024,
        reason:
          'Streaming bounded component traversal; all records and outputs must fit device bindings.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-change.ts'
      }
    ]
  },
  GPURasterEmbeddingKMeans: {
    limits: [
      {
        name: 'maximumIterations',
        maximum: 64,
        reason: 'Every Lloyd iteration adds assignment and reduction passes to the graph.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-kmeans.ts'
      }
    ]
  },
  GPURasterEmbeddingKNearestClassifier: {
    limitation:
      'Default searchStructure tiled performs exact exhaustive training in 256-row tiles. Brute-force retains 4,096 training rows. Training count times dimensions must fit uint32 addressing, device bindings and the command budget; aligned whole-pixel chunks support 1–1,024 dimensions.',
    limits: [
      {
        name: 'trainingCount (brute-force)',
        maximum: 4096,
        reason: 'Private reference training traversal.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-knn-classifier.ts'
      },
      {
        name: 'dimensions',
        maximum: 1024,
        reason:
          'Streaming bounded component traversal; all records and outputs must fit device bindings.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-knn-classifier.ts'
      },
      {
        name: 'trainingCount',
        maximum: 4294967295,
        reason:
          'Uint32 addressing; actual device storage bindings and backing allocations impose lower limits.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-knn-classifier.ts'
      },
      {
        name: 'neighborCount',
        maximum: 16,
        reason: 'Nearest neighbours are kept in private memory.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-knn-classifier.ts'
      },
      {
        name: 'classCount',
        maximum: 32,
        reason: 'Votes are counted in private memory.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-knn-classifier.ts'
      }
    ]
  },
  GPURasterEmbeddingLinearProbe: {
    limitation:
      'Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding records stay together. Reference covariance-family dimensions remain 128.',
    limits: [
      {
        name: 'dimensions',
        maximum: 1024,
        reason:
          'Streaming bounded component traversal; all records and outputs must fit device bindings.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-linear-probe.ts'
      },
      {
        name: 'classCount',
        maximum: 64,
        reason: 'Logits are held per pixel in private memory.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-linear-probe.ts'
      }
    ]
  },
  GPURasterEmbeddingCovariance: {
    limits: [
      {
        name: 'dimensions',
        maximum: 128,
        reason: 'One pixel thread keeps its whole vector in private memory.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-covariance.ts'
      },
      {
        name: 'rangeCount',
        maximum: 256,
        reason: 'Partial covariance holds rangeCount times dimensions squared floats.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-covariance.ts'
      }
    ]
  },
  GPURasterEmbeddingProjection: {
    limitation:
      'Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding records stay together. Reference covariance-family dimensions remain 128.',
    limits: [
      {
        name: 'dimensions',
        maximum: 1024,
        reason:
          'Streaming bounded component traversal; all records and outputs must fit device bindings.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-projection.ts'
      },
      {
        name: 'componentCount',
        maximum: 16,
        reason: 'Scores are computed per pixel in one invocation.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-projection.ts'
      }
    ]
  },
  GPURasterEmbeddingZoneMean: {
    limits: [
      {
        name: 'zoneCount',
        maximum: 65536,
        reason: 'The fixed-point accumulator of 128 bands fits one 128 MiB storage binding.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-zone-mean.ts'
      }
    ]
  },
  GPURasterEmbeddingPyramidLevel: {
    limitation:
      'Exactly one of vectors, quantized or aggregation is supplied. Chain aggregation.vectorSums and aggregation.validCount from output.vectorSums and output.validCount to preserve original-pixel support, including cancelling children. Vector validity requires nonempty, nonzero direction; sums/counts remain usable when direction is invalid. Caller-supplied aggregation counts must total at most 2^32 - 1 per output footprint (uint32); scale and dimensions also constrain each pass.',
    limits: [
      {
        name: 'scale',
        maximum: 16,
        reason: 'Each overview pixel thread loops over its footprint and the vector.',
        source:
          'modules/analysis/src/raster-analysis/raster-embeddings/gpu-raster-embedding-pyramid-level.ts'
      }
    ]
  },
  GPURasterStreamingAccumulator: {
    limitation:
      'At most 256 slices per submission. Declared stream-wide encoding headroom maximumStreamSliceCount defaults to 16,777,216 (2^24); it is independent of submission size. Counts per cell and calendar slot saturate at 4,294,967,295 (2^32 - 1), preserving prior statistics on overflow. Optional uint32 state.status has one word per cell/slot: 0 complete, 1 observation-count overflow; loss remains sticky across submissions until reset. Legacy counts alone cannot certify completeness. Keep the encoding plan, magnitude and stream headroom fixed between resets.',
    limits: [
      {
        name: 'chunkSliceCount',
        maximum: 256,
        reason: 'At most 256 slices in one dispatch; independent of stream-wide encoding headroom.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-streaming-accumulator.ts'
      },
      {
        name: 'slotCount',
        maximum: 366,
        reason: 'Calendar slots per cell; each adds a loop step per chunk.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-streaming-accumulator.ts'
      }
    ]
  },
  GPURasterRollingMean: {
    limits: [
      {
        name: 'windowLength',
        maximum: 128,
        reason: 'Each output sample rescans the window on the thread.',
        source: 'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-rolling-mean.ts'
      }
    ]
  },
  GPURasterWhittakerSmoother: {
    limits: [
      {
        name: 'sliceCount',
        maximum: 256,
        reason: 'One invocation per cell runs a banded Cholesky over private arrays of this size.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-whittaker-smoother.ts'
      },
      {
        name: 'reweightPassCount',
        maximum: 8,
        reason: 'Passes are unrolled into the per-cell loop.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-whittaker-smoother.ts'
      }
    ]
  },
  GPURasterHANTS: {
    limits: [
      {
        name: 'sliceCount',
        maximum: 256,
        reason:
          'Per-thread QR working memory; total floats bounded at 2048 with sliceCount times coefficients.',
        source: 'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-hants.ts'
      },
      {
        name: 'rejectionPassCount',
        maximum: 16,
        reason: 'Reject-and-refit passes are unrolled into the per-cell loop.',
        source: 'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-hants.ts'
      }
    ]
  },
  GPURasterHarmonicRegression: {
    limitation:
      'Default storage-backed QR supports 4,096 slices with bounded scratch batches; mode reference retains 256 slices. Aligned cell chunks retain complete time-series records.',
    limits: [
      {
        name: 'sliceCount (reference)',
        maximum: 256,
        reason: 'Private reference QR arrays.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-harmonic-regression.ts'
      },
      {
        name: 'sliceCount',
        maximum: 4096,
        reason: 'Storage-backed QR with bounded scratch batches.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-harmonic-regression.ts'
      }
    ]
  },
  GPURasterCOLDMonitor: {
    limits: [
      {
        name: 'sliceCount',
        maximum: 256,
        reason:
          'Per-thread working memory; 8 coefficients allow 167 slices at 5 bands, 4 coefficients allow 256.',
        source: 'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-cold-monitor.ts'
      },
      {
        name: 'bandCount',
        maximum: 8,
        reason: 'Per-thread coefficient and residual arrays grow with the band count.',
        source: 'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-cold-monitor.ts'
      },
      {
        name: 'maximumSegmentCount',
        maximum: 32,
        reason: 'The per-cell output record is maximumSegmentCount long.',
        source: 'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-cold-monitor.ts'
      },
      {
        name: 'sliceCount * coefficientCount^2 * 2 * bandCount * maximumFitCount',
        maximum: 16777216,
        reason: 'Refits of one cell run inside one invocation.',
        source: 'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-cold-monitor.ts'
      }
    ]
  },
  GPURasterBFASTMonitor: {
    limits: [
      {
        name: 'sliceCount',
        maximum: 256,
        reason: 'Per-thread QR working memory; the history design is bounded at 2048 floats.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-bfast-monitor.ts'
      }
    ]
  },
  GPURasterSnapshotCovariance: {
    limits: [
      {
        name: 'sliceCount',
        maximum: 256,
        reason: 'The dense temporal matrix grows with the square of the slice count.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-snapshot-covariance.ts'
      }
    ]
  },
  GPURasterEOFProjection: {
    limits: [
      {
        name: 'modeCount',
        maximum: 32,
        reason: 'Each mode adds a pass over the slices per cell.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-eof-projection.ts'
      }
    ]
  },
  GPURasterLaggedCorrelation: {
    limits: [
      {
        name: 'lags',
        maximum: 64,
        reason: 'Each lag adds a pass over the slices per cell.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-lagged-correlation.ts'
      }
    ]
  },
  GPURasterTemporalResample: {
    limits: [
      {
        name: 'gridCount',
        maximum: 4096,
        reason: 'A per-cell merge scans the grid in order.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-temporal-resample.ts'
      }
    ]
  },
  GPURasterMedoidComposite: {
    limits: [
      {
        name: 'sliceCount',
        maximum: 64,
        reason:
          'One invocation compares every pair of valid observations and holds their validity in two 32-bit words.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-medoid-composite.ts'
      },
      {
        name: 'bandCount',
        maximum: 16,
        reason: 'The distance loop over bands runs inside the pair loop.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-medoid-composite.ts'
      }
    ]
  },
  GPURasterGeometricMedianComposite: {
    limits: [
      {
        name: 'iterationCount',
        maximum: 64,
        reason: 'Weiszfeld iterations are unrolled into the per-cell loop.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-geometric-median-composite.ts'
      },
      {
        name: 'sliceCount',
        maximum: 256,
        reason: 'Each iteration is one serial pass over the slices of the cell.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-geometric-median-composite.ts'
      }
    ]
  },
  GPURasterBestAvailablePixel: {
    limits: [
      {
        name: 'sliceCount',
        maximum: 256,
        reason: 'One invocation scores every slice in turn.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-best-available-pixel.ts'
      }
    ]
  },
  GPURasterPhenologyMetrics: {
    limits: [
      {
        name: 'sliceCount',
        maximum: 256,
        reason: 'The curve times live in a private array and every season scans the curve.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-phenology-metrics.ts'
      },
      {
        name: 'maximumSeasonCount',
        maximum: 2,
        reason: 'The season loop is unrolled and each season has private metric slots.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-phenology-metrics.ts'
      }
    ]
  },
  GPUNetworkStronglyConnectedComponents: {
    tier: 'scale',
    limitation:
      'O(V) scratch. Deep graphs and chains of SCCs may exhaust the step budget; all labels then become 0xffffffff. CSR and scratch must fit device storage bindings. CPU reference: computeNetworkStructureOnCPU (Tarjan).',
    limits: [
      {
        name: 'maximumIterations',
        maximum: 4096,
        reason: 'Six command nodes per state-machine step fit the shared command node budget.',
        source:
          'modules/analysis/src/gpu-network/network-structure/gpu-network-strongly-connected-components.ts'
      },
      {
        name: 'nodeCount/edgeCount',
        maximum: 4294967294,
        reason:
          'uint32 indexing reserves 0xffffffff for invalid labels; device storage bindings impose a lower runtime limit.',
        source:
          'modules/analysis/src/gpu-network/network-structure/gpu-network-strongly-connected-components.ts'
      }
    ]
  },
  GPUNetworkStructure: {
    limitation:
      'Default auto selects exact SCC through 1024 nodes and 65,536 CSR slots, parallel SCC above them; parallel resilience uses an auxiliary forest. Explicit exact retains the reference caps. SCC budget exhaustion is reported separately from completed resilience outputs; all bindings and auxiliary counts must fit.',
    tier: 'scale',
    limits: [
      {
        name: 'nodeCount',
        maximum: 2147483646,
        reason:
          'Parallel uint32 node addressing; device bindings and resilience auxiliary counts impose lower limits.',
        source: 'modules/analysis/src/gpu-network/network-structure/gpu-network-structure.ts'
      },
      {
        name: 'edgeCount',
        maximum: 2147483646,
        reason:
          'Parallel CSR slots are device-binding bound; resilience auxiliary counts impose an additional limit.',
        source: 'modules/analysis/src/gpu-network/network-structure/gpu-network-structure.ts'
      },
      {
        name: 'nodeCount (exact)',
        maximum: 1024,
        reason: 'Explicit bounded reference route.',
        source: 'modules/analysis/src/gpu-network/network-structure/gpu-network-structure.ts'
      },
      {
        name: 'edgeCount (exact)',
        maximum: 65536,
        reason: 'Explicit bounded reference route.',
        source: 'modules/analysis/src/gpu-network/network-structure/gpu-network-structure.ts'
      }
    ]
  },
  GPUKShortestPaths: {
    tier: 'scale',
    limitation:
      'Yen (1971); lane-expanded CSR scratch scales with queries times path length. A shortest-search or path-length limit retains previously certified routes and sets iterationLimitReached; candidate exhaustion sets candidateOverflow. Equal-cost membership uses the reachability predecessor policy.',
    limits: [
      {
        name: 'routeCount',
        maximum: 32,
        reason: 'Bounds accepted-root comparisons and Yen rounds.',
        source: 'modules/analysis/src/gpu-network/k-shortest-paths/gpu-k-shortest-paths.ts'
      },
      {
        name: 'maximumPathLength',
        maximum: 1024,
        reason:
          'Bounds spur lanes, root comparisons and path reconstruction independently of CSR vertex count.',
        source: 'modules/analysis/src/gpu-network/k-shortest-paths/gpu-k-shortest-paths.ts'
      },
      {
        name: 'candidateCapacity',
        maximum: 4096,
        reason: 'Bounds the persistent candidate merge per query.',
        source: 'modules/analysis/src/gpu-network/k-shortest-paths/gpu-k-shortest-paths.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 1024,
        reason:
          'Matches the GPU shortest-path frontier and tie-phase limits; the shared 32768 command-node budget also applies.',
        source: 'modules/analysis/src/gpu-network/k-shortest-paths/gpu-k-shortest-paths.ts'
      }
    ]
  },
  GPUAlternativeRoutes: {
    tier: 'reference',
    limits: [
      {
        name: 'nodeCount',
        maximum: 256,
        reason:
          'One invocation per query explores simple path prefixes in a storage-buffer min heap and stops after routeCount destinations or when the heap or a budget is exhausted.',
        source: 'modules/analysis/src/gpu-network/alternative-routes/gpu-alternative-routes.ts'
      },
      {
        name: 'routeCount',
        maximum: 32,
        reason: 'Bounds the retained routes written per query.',
        source: 'modules/analysis/src/gpu-network/alternative-routes/gpu-alternative-routes.ts'
      }
    ]
  },
  GPUNetworkInhomogeneousK: {
    tier: 'reference',
    limits: [
      {
        name: 'eventCount',
        maximum: 1024,
        reason:
          'MAXIMUM_EVENT_COUNT: exhaustive all-pairs of events; applies to every correction mode.',
        source: 'modules/analysis/src/gpu-network/gpu-network-inhomogeneous-k.ts'
      },
      {
        name: 'radiusCount',
        maximum: 256,
        reason: 'MAXIMUM_RADIUS_COUNT: per-radius accumulators; applies to every correction mode.',
        source: 'modules/analysis/src/gpu-network/gpu-network-inhomogeneous-k.ts'
      },
      {
        name: 'pairCount',
        maximum: 1048576,
        reason:
          'MAXIMUM_PAIR_COUNT: eventCount squared must also fit the caller maximumPairCount budget in every correction mode.',
        source: 'modules/analysis/src/gpu-network/gpu-network-inhomogeneous-k.ts'
      },
      {
        name: 'nodeCount',
        maximum: 65536,
        reason:
          'MAXIMUM_NODE_COUNT: bounds node-distance storage and shell scans in every correction mode.',
        source: 'modules/analysis/src/gpu-network/gpu-network-inhomogeneous-k.ts'
      },
      {
        name: 'edgeCount',
        maximum: 65536,
        reason:
          'MAXIMUM_EDGE_COUNT: bounds edgeLengths rows and shell scans in every correction mode.',
        source: 'modules/analysis/src/gpu-network/gpu-network-inhomogeneous-k.ts'
      },
      {
        name: 'eventCount * nodeCount',
        maximum: 16777216,
        reason: 'MAXIMUM_DISTANCE_COUNT: bounds nodeDistances rows in every correction mode.',
        source: 'modules/analysis/src/gpu-network/gpu-network-inhomogeneous-k.ts'
      }
    ]
  },
  GPUNetworkSnapping: {
    limits: [
      {
        name: 'positionsTimesEdgesWithoutCandidateCapacity',
        maximum: 134217728,
        reason: 'Without candidateCapacity every point tests every edge.',
        source: 'modules/analysis/src/gpu-network/network-accessibility/gpu-network-snapping.ts'
      }
    ]
  },
  GPUNetworkFlow: {
    limitation:
      'Legacy solver selection and successive-shortest-path defaults remain. Opt-in mode primal-dual uses three phases by default, with bounded relaxation/phase budgets; incomplete feasible flows require completion and cut-certification status checks. Device bindings and command budgets constrain all routes.',
    tier: 'scale',
    limits: [
      {
        name: 'nodeCount',
        maximum: 30000000,
        reason:
          'Parallel solver is device-binding bound, up to 30,000,000 nodes; command budgets also apply.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-flow.ts'
      },
      {
        name: 'edgeCount',
        maximum: 30000000,
        reason:
          'Parallel solver is device-binding bound, up to 30,000,000 edges; command budgets also apply.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-flow.ts'
      },
      {
        name: 'nodeCount (reference)',
        maximum: 128,
        reason: 'Explicit bounded reference route.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-flow.ts'
      },
      {
        name: 'edgeCount (reference)',
        maximum: 1024,
        reason: 'Explicit bounded reference route.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-flow.ts'
      }
    ]
  },
  GPUNetworkTravelTimePercentiles: {
    tier: 'reference',
    limits: [
      {
        name: 'departureCount',
        maximum: 60,
        reason:
          'The per-vertex sort is a private array and each departure is one routing dispatch.',
        source:
          'modules/analysis/src/gpu-network/network-time-geography/gpu-network-travel-time-percentiles.ts'
      },
      {
        name: 'stateCount',
        maximum: 256,
        reason: 'Each earliest-arrival solve runs in one invocation over all states.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-time-routing.ts'
      },
      {
        name: 'transitionCount',
        maximum: 4096,
        reason: 'Each relaxation round of the single invocation scans every transition.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-time-routing.ts'
      }
    ]
  },
  GPUNetworkTimeRouting: {
    tier: 'reference',
    limits: [
      {
        name: 'stateCount',
        maximum: 256,
        reason: 'The earliest-arrival solve runs in one invocation over all states.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-time-routing.ts'
      },
      {
        name: 'transitionCount',
        maximum: 4096,
        reason: 'Transitions are scanned by the single solving invocation.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-time-routing.ts'
      }
    ]
  },
  GPUNetworkRationalAccess: {
    tier: 'reference',
    limits: [
      {
        name: 'demandCount',
        maximum: 64,
        reason:
          'Cooperative allocation cycles fit one 64-lane workgroup; initialization remains ordered.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/gpu-network-rational-access.ts'
      },
      {
        name: 'supplyCount',
        maximum: 32,
        reason:
          'Cooperative allocation cycles fit one 64-lane workgroup; initialization remains ordered.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/gpu-network-rational-access.ts'
      }
    ]
  },
  GPUNetworkLouvain: {
    tier: 'scale',
    limitation:
      'Supply topology for sparse parallel multilevel moving, device-binding bound up to 1,073,741,823 nodes and CSR slots, with a 65,536-command budget. The largest scratch binding needs 16 bytes per node or slot (8,388,608 at 128 MiB). Legacy dense weights retain the 32-node reference route.',
    limits: [
      {
        name: 'nodeCount',
        maximum: 32,
        reason: 'The vertex-moving passes run in one invocation over a dense weight matrix.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-louvain.ts'
      },
      {
        name: 'nodeCount (CSR)',
        maximum: 1073741823,
        reason:
          'Four strength words per node use uint32 addressing; device storage bindings further constrain capacity.',
        source: 'modules/analysis/src/gpu-network/network-optimization/network-louvain-sparse.ts'
      },
      {
        name: 'CSR edge capacity',
        maximum: 1073741823,
        reason:
          'Two two-word weak-neighbor records per CSR slot use uint32 addressing; device bindings further constrain capacity.',
        source: 'modules/analysis/src/gpu-network/network-optimization/network-louvain-sparse.ts'
      },
      {
        name: 'estimatedCommandNodeCount (CSR)',
        maximum: 65536,
        reason: 'Construction estimates the unrolled local-moving and aggregation schedule.',
        source: 'modules/analysis/src/gpu-network/network-optimization/network-louvain-sparse.ts'
      }
    ]
  },
  GPUNetworkFacilityOptimization: {
    tier: 'reference',
    limits: [
      {
        name: 'facilityCount',
        maximum: 16,
        reason: 'Exhaustive subset enumeration, 2 to the facility count.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/gpu-network-facility-optimization.ts'
      },
      {
        name: 'demandCount',
        maximum: 64,
        reason: 'Per-candidate demand arrays are sized for this maximum.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/gpu-network-facility-optimization.ts'
      },
      {
        name: 'candidateCount',
        maximum: 1048576,
        reason:
          'Candidates are evaluated exhaustively: 2 to the facility count, or facilities to the power of demand rows for capacitated p-median.',
        source:
          'modules/analysis/src/gpu-network/network-optimization/gpu-network-facility-optimization.ts'
      }
    ]
  },
  GPUNetworkPointRouting: {
    limitation:
      'Default mode scalable uses CSR frontier relaxation; explicit reference retains private per-query arrays. Predecessors require queries times edges storage. Scalable default maximumRelaxations is 64 (up to 1024); inspect iterationLimitReached before using incomplete routes.',
    tier: 'scale',
    limits: [
      {
        name: 'edgeCount',
        maximum: 4294967294,
        reason:
          'Default scalable CSR route is device-binding bound; edge IDs reserve the invalid uint32 sentinel.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-point-routing.ts'
      },
      {
        name: 'turnCount',
        maximum: 4294967295,
        reason: 'Default scalable CSR turn slots are device-binding bound and uint32 indexed.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-point-routing.ts'
      },
      {
        name: 'edgeCount (reference)',
        maximum: 128,
        reason: 'Explicit bounded reference route.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-point-routing.ts'
      },
      {
        name: 'turnCount (reference)',
        maximum: 4096,
        reason: 'Explicit bounded reference route.',
        source: 'modules/analysis/src/gpu-network/network-optimization/gpu-network-point-routing.ts'
      }
    ]
  },
  GPUMarkedPointStatistics: {
    tier: 'reference',
    limits: [
      {
        name: 'rowCount',
        maximum: 16384,
        reason:
          'Only with searchStructure brute-force: dense reference traversal of all pairs, O(rows squared times radii).',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/gpu-marked-point-statistics.ts'
      },
      {
        name: 'rowCount x radiusCount x 3',
        maximum: 16777216,
        reason:
          'Grid search (the default): three float32 partials per row and radius; device binding limits also apply.',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/gpu-marked-point-statistics.ts'
      },
      {
        name: 'radiusCount',
        maximum: 128,
        reason: 'Per-radius accumulators are sized for this maximum.',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/gpu-marked-point-statistics.ts'
      }
    ]
  },
  GPUCrossVariogram: {
    tier: 'reference',
    limits: [
      {
        name: 'rowCount',
        maximum: 16777215,
        reason:
          'Row IDs and counts must remain exact in float32; device binding limits also apply.',
        source: 'modules/analysis/src/dataframe-analysis/pair-statistics/gpu-cross-variogram.ts'
      },
      {
        name: 'rowCount x binCount',
        maximum: 16777216,
        reason:
          'Default and explicit lattices share this partial-table budget; pairs come from a cell index.',
        source: 'modules/analysis/src/dataframe-analysis/pair-statistics/gpu-cross-variogram.ts'
      },
      {
        name: 'binCount',
        maximum: 128,
        reason: 'Lag bins times time bins are accumulated in per-invocation arrays.',
        source: 'modules/analysis/src/dataframe-analysis/pair-statistics/gpu-cross-variogram.ts'
      }
    ]
  },
  GPUInequality: {
    tier: 'scale',
    limitation:
      'Parallel reductions are the default; mode reference retains the serial per-zone oracle. Lorenz knots and output bindings retain their existing limits.',
    limits: [
      {
        name: 'rows',
        maximum: 2147483648,
        reason: 'Published sort ceiling applies to parallel and reference routes.',
        source: 'modules/analysis/src/dataframe-analysis/composite-indicators/gpu-inequality.ts'
      },
      {
        name: 'lorenzKnotCount',
        maximum: 1025,
        reason: 'Lorenz curve knots are held in per-zone arrays.',
        source: 'modules/analysis/src/dataframe-analysis/composite-indicators/gpu-inequality.ts'
      }
    ]
  },
  GPUPoissonDiskSample: {
    tier: 'scale',
    limitation:
      'Uses one fixed radius in planar native units. Probe coverage is bounded by 1.0703125 times radius when complete. Raster masks use axis-aligned area pixels.',
    limits: [
      {
        name: 'POISSON_MAXIMUM_CELL_COUNT',
        maximum: 1048576,
        reason: 'Bounds sampling-grid scratch and compact output capacity.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/poisson-disk-sample/poisson-disk-sample-parameters.ts'
      },
      {
        name: 'POISSON_MAXIMUM_ATTEMPTS_PER_ROUND',
        maximum: 32,
        reason: 'Bounds random attempts and neighbor checks in each phase.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/poisson-disk-sample/poisson-disk-sample-parameters.ts'
      },
      {
        name: 'POISSON_MAXIMUM_ROUNDS',
        maximum: 16,
        reason:
          'Bounds the graph to sixteen rounds and allows fallback to visit all 64 probe centers.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/poisson-disk-sample/poisson-disk-sample-parameters.ts'
      }
    ]
  },
  GPUSpatialBalancedSample: {
    tier: 'reference',
    limits: [
      {
        name: 'rows',
        maximum: 4096,
        reason: 'The per-stratum selection pass is serial.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/point-process/gpu-spatial-balanced-sample.ts'
      },
      {
        name: 'strata',
        maximum: 256,
        reason: 'The per-stratum selection pass is serial.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/point-process/gpu-spatial-balanced-sample.ts'
      }
    ]
  },
  GPUInhomogeneousPointPattern: {
    tier: 'reference',
    limits: [
      {
        name: 'events',
        maximum: 4096,
        reason: 'The intensity and pair kernels are all-pairs, O(n squared).',
        source:
          'modules/analysis/src/gpu-spatial-analysis/point-process/gpu-inhomogeneous-point-pattern.ts'
      },
      {
        name: 'radii',
        maximum: 256,
        reason: 'Radii are evaluated in a single resident curve.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/point-process/gpu-inhomogeneous-point-pattern.ts'
      },
      {
        name: 'overlapEdgePairs',
        maximum: 1048576,
        reason: 'Bounds the per-pair triangle-intersection loop of the overlap term.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/point-process/gpu-inhomogeneous-point-pattern.ts'
      }
    ]
  },
  GPUSpatialCrossValidation: {
    tier: 'reference',
    limits: [
      {
        name: 'rows',
        maximum: 65536,
        reason:
          'Each buffer-mask invocation scans all rows, so work grows as folds times rows squared.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-validation/gpu-spatial-cross-validation.ts'
      },
      {
        name: 'foldCount',
        maximum: 64,
        reason: 'Masks are fold-major, rows times folds entries each.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-validation/gpu-spatial-cross-validation.ts'
      },
      {
        name: 'designRows',
        maximum: 256,
        reason: 'Fold designs run as one serial invocation each (64 rows for NNDM).',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-validation/spatial-validation-design.ts'
      }
    ]
  },
  GPUS2CapCovering: {
    tier: 'reference',
    limitation:
      "The default 'uniform' enumeration tests every cell at the level in one invocation per cap, so the level is at most 8. The option refinement: 'level-synchronous' prunes by level in parallel and reaches level 15 with the same cells.",
    limits: [
      {
        name: 'uniformLevel',
        maximum: 8,
        reason:
          "Each cap's invocation tests every cell at the level (default uniform enumeration).",
        source: 'modules/analysis/src/gpu-spatial-analysis/cell-topology/gpu-s2-cap-covering.ts'
      }
    ]
  },
  GPUS2PolygonCovering: {
    tier: 'reference',
    limitation:
      "Both refinements use parallel segmented ring preparation and bounded cell predicates. The default 'serial' route recovers the ordered depth-first prefix with subtree sizes and ranks; maximumVisitedCells bounds that published prefix while up to that many candidate cells can be classified per configured level. The 'level-synchronous' route suppresses the whole cover on frontier exhaustion. Each work invocation processes at most 4,096 input edges or edge pairs; larger rings use integer winding partials.",
    limits: [
      {
        name: 'maximumVisitedCells',
        maximum: 1048576,
        reason:
          'Bounds the serial published DFS prefix and per-level candidate slots; level-synchronous exhaustion suppresses the whole cover.',
        source: 'modules/analysis/src/gpu-spatial-analysis/cell-topology/gpu-s2-polygon-covering.ts'
      }
    ]
  },
  GPURasterSpectralFilter: {
    limits: [
      {
        name: 'grid dimension',
        maximum: 2048,
        reason:
          'Published GPUFFT2D radix-two limit; each complex field must fit a device storage binding.',
        source: 'modules/analysis/src/raster-analysis/spectral-filter/gpu-raster-spectral-filter.ts'
      }
    ],
    limitation:
      'Complete periodic resident grid; any missing input invalidates the entire filtered field. Frequencies are cycles per pixel.'
  },
  GPURasterRegistration: {
    limits: [
      {
        name: 'periodicDimension',
        maximum: 2048,
        reason: 'Three complex scratch fields of side squared must fit one 128 MiB binding.',
        source: 'modules/analysis/src/raster-analysis/remote-sensing/gpu-raster-registration.ts'
      },
      {
        name: 'maskedDimension',
        maximum: 512,
        reason:
          'Six padded correlation fields (about twice the side, rounded to a power of two) plus FFT scratch must fit device storage; the masked statistics and refinement sums are serial per cell.',
        source: 'modules/analysis/src/raster-analysis/remote-sensing/raster-masked-registration.ts'
      }
    ]
  },
  GPURasterRegionGraph: {
    limitation:
      'Auto selects fixed Boruvka for larger fixed-count requests, supporting 65,535 regions subject to device bindings. Dense and adaptive routes retain 256 regions.',
    tier: 'scale',
    limits: [
      {
        name: 'regionCount (dense/adaptive)',
        maximum: 256,
        reason: 'Dense or adaptive reference envelope.',
        source: 'modules/analysis/src/raster-analysis/remote-sensing/gpu-raster-region-graph.ts'
      },
      {
        name: 'regionCount',
        maximum: 65535,
        reason: 'Fixed-count Boruvka route; device bindings also apply.',
        source: 'modules/analysis/src/raster-analysis/remote-sensing/gpu-raster-region-graph.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 256,
        reason: 'Merge rounds are unrolled into the command graph.',
        source: 'modules/analysis/src/raster-analysis/remote-sensing/gpu-raster-region-graph.ts'
      }
    ]
  },
  GPURasterFractionalCoverage: {
    limitation:
      'Default searchStructure bounds indexes zone pixel bounds and tiles candidate scratch; brute-force retains its dense pair cap. Candidate-budget exhaustion publishes saturated requiredCount and invalidates unvisited support; inspect candidateOverflow and output overflow. Identity transforms are preserved; nonidentity snapping is capped at 1e-5 pixel per axis (four float32 steps at most).',
    limits: [
      {
        name: 'zoneCountTimesCellCount (searchStructure brute-force)',
        maximum: 4194304,
        reason: 'Explicit dense reference coverage bounds zone by cell scratch.',
        source: 'modules/analysis/src/raster-analysis/gpu-raster-fractional-coverage.ts'
      },
      {
        name: 'candidateCapacity (bounds)',
        maximum: 4294967294,
        reason:
          'uint32 candidate offsets reserve a saturated sentinel; bindings and tiled command budgets apply.',
        source: 'modules/analysis/src/raster-analysis/gpu-raster-fractional-coverage.ts'
      }
    ]
  },
  GPURasterFractionalZonalStatistics: {
    limits: [
      {
        name: 'zoneCount',
        maximum: 4294967295,
        reason:
          'uint32 zone count; the 16-byte per-zone summary and all coverage, raster and output views must fit device bindings.',
        source: 'modules/analysis/src/raster-analysis/gpu-raster-fractional-coverage.ts'
      }
    ],
    limitation:
      'Consumes precomputed coverage with no inherited zone-times-cell cap. Uniform area uses planar coordinate units squared; geographic/web-mercator modes use ground square meters and require an axis-aligned grid. Explicit positive finite cellAreas require uniform cellSizeMode and exactly grid.width * grid.height rows, and cannot be combined with ground modes. Invalid support or unrepresentable aggregates suppress affected zones with NaNs and validity zero. Coverage construction defaults to bounds-indexed tiled candidates; only explicit brute-force coverage has the 4,194,304 pair ceiling. The 16-byte zone summary permits at most 8,388,608 zones at a 128 MiB binding limit.'
  },
  GPUTerrainBreach: {
    limitation:
      'Scratch and caller bindings are validated before graph declarations. elevationDecrement must round to a finite float32 value.',
    tier: 'reference',
    limits: [
      {
        name: 'scratchWords',
        maximum: 4294967295,
        reason:
          'Search scratch is pits times (steps + 1) times the search window, two words per cell, and must be addressable with 32 bits and fit the device storage binding.',
        source: 'modules/analysis/src/gpu-terrain/terrain-processing/gpu-terrain-breach.ts'
      }
    ]
  },
  GPUTerrainDepressionHierarchy: {
    tier: 'reference',
    limitation:
      'The merge-tree build is serial: one GPU invocation walks the sorted cells with union-find, so time grows linearly with the cell count and very large grids can approach GPU watchdog limits.'
  },
  GPUTerrainDEMCoregistration: {
    tier: 'reference',
    limits: [
      {
        name: 'grid cell count with correlationLength > 0',
        maximum: 92672,
        reason:
          'Two covariance partial planes each hold cells x ceil(cells / 256) float32 values. The next cell exceeds the core 128 MiB storage-binding limit; this cap also bounds uint32 partial indices. Independent errors are not subject to this cap.',
        source:
          'modules/analysis/src/gpu-terrain/terrain-processing/gpu-terrain-dem-coregistration.ts'
      }
    ],
    limitation:
      'Nonzero correlation evaluates the full quadratic covariance model in bounded 256-cell tiles with fixed-order segmented reductions. Correlated grids are capped at 92,672 cells at construction; independent errors keep linear work and scratch.'
  },
  GPUSplatAttributeRaster: {
    tier: 'scale',
    limitation:
      'An opacity cutoff of one is unreachable for a finite walk, including when stored transmittance underflows.',
    limits: [
      splatImageAxisLimit,
      splatTileEdgeLimit,
      splatTileWalkLimit,
      splatCommandNodeLimit,
      {
        name: 'MAXIMUM_ATTRIBUTE_COMPONENTS',
        maximum: 4,
        reason: 'Bounds the packed vector width of a float32 attribute.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-attribute-raster.ts'
      }
    ]
  },
  GPUSplatChangeDetection: {
    tier: 'scale',
    limitation:
      'Depth comparisons require camera-z values. Typed depth descriptors must supply status.candidateOverflow and status.precisionCullCount and agree on the statistic. Typed elevation variance requires an explicit splatDepth mode. Supply varianceRaster only when the descriptor has a variance view.',
    limits: [
      splatImageAxisLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_CHANGE_DETECTION_MAXIMUM_PIXELS',
        maximum: 4194304,
        reason: 'Bounds raster scratch and RGBA bindings and provides fixed-point headroom.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-change-detection.ts'
      },
      {
        name: 'GPU_SPLAT_CHANGE_DETECTION_MAXIMUM_SIGNIFICANCE',
        maximum: 1000000,
        reason:
          'Clamps the absolute standardized change including nonzero change at zero detection level.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-change-detection.ts'
      }
    ]
  },
  GPUSplatClustering: {
    tier: 'scale',
    limitation:
      'Overlap classification needs enough float32 precision in the center difference to preserve thin-axis separation. Unresolved overlap on an otherwise eligible edge sets candidateOverflow. A NaN coefficient still qualifies at a zero overlap cutoff.',
    limits: [
      splatNeighborLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_CLUSTERING_MAXIMUM_ROWS',
        maximum: 524288,
        reason: 'Fits a 64-slot neighbor or edge scratch column in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-clustering.ts'
      },
      {
        name: 'GPU_SPLAT_CLUSTERING_MAXIMUM_ITERATIONS',
        maximum: 64,
        reason: 'Bounds the number of unrolled graph rounds.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-clustering.ts'
      }
    ]
  },
  GPUSplatCollisionQuery: {
    tier: 'scale',
    limitation:
      'Tests every eligible pair. A pair is unresolved when its shape or score exceeds the supported numerical range or the centre-rounding guard crosses the contact threshold.',
    limits: [
      {
        name: 'GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS',
        maximum: 262144,
        reason: 'Bounds each prepared geometry table to 16 MiB.',
        source:
          'modules/analysis/src/splat-analysis/collision-query/splat-collision-query-parameters.ts'
      },
      {
        name: 'GPU_SPLAT_COLLISION_QUERY_MAXIMUM_PAIRS',
        maximum: 1048576,
        reason: 'Bounds each of the three pair scratch columns to 4 MiB.',
        source: 'modules/analysis/src/splat-analysis/collision-query/gpu-splat-collision-query.ts'
      },
      {
        name: 'GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ITERATIONS',
        maximum: 32,
        reason: 'Bounds the golden-section search within each pair invocation.',
        source:
          'modules/analysis/src/splat-analysis/collision-query/splat-collision-query-parameters.ts'
      }
    ]
  },
  GPUSplatContribution: {
    tier: 'scale',
    limitation:
      'The minimumAlpha cutoff compares rounded float32 responses. Very small off-center falloff can round to the center response.',
    limits: [
      splatImageAxisLimit,
      splatTileEdgeLimit,
      splatTileWalkLimit,
      splatFrameRowLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_CONTRIBUTION_MAXIMUM_FRAME_COUNT',
        maximum: 64,
        reason: 'Bounds the number of frame walks declared per graph.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-contribution.ts'
      },
      {
        name: 'GPU_SPLAT_CONTRIBUTION_MAXIMUM_PIXEL_COUNT',
        maximum: 4294967295,
        reason: 'Bounds the fixed-point term count and the uint32 visit count per splat.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-contribution.ts'
      }
    ]
  },
  GPUSplatCoverage: {
    tier: 'scale',
    limitation:
      'The minimumAlpha cutoff compares rounded float32 responses. Very small off-center falloff can round to the center response.',
    limits: [splatImageAxisLimit, splatTileEdgeLimit, splatTileWalkLimit, splatCommandNodeLimit]
  },
  GPUSplatCrossSection: {
    tier: 'scale',
    limits: [splatImageAxisLimit, splatTileEdgeLimit, splatTileWalkLimit, splatCommandNodeLimit]
  },
  GPUSplatDensity: {
    tier: 'scale',
    limits: [
      splatNeighborLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_DENSITY_MAXIMUM_ROWS',
        maximum: 524288,
        reason: 'Fits a 64-slot neighborhood column in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-density.ts'
      }
    ]
  },
  GPUSplatDepth: {
    tier: 'scale',
    limitation:
      'Every depth product uses the final minimumOpacity gate. Ray-maximum depth can fall back to center depth when the float32 ray metric is unusable. In orthographic views, adding the camera translation can erase small displacements before the pixel offset is subtracted.',
    limits: [splatImageAxisLimit, splatTileEdgeLimit, splatTileWalkLimit, splatCommandNodeLimit]
  },
  GPUSplatDepthToPointCloud: {
    tier: 'scale',
    limitation:
      'Camera coordinates and the inverse calculation must fit finite float32. Large camera translations can erase small offsets before rotation. Use a local origin near the camera. Typed depthRaster.status requires candidateOverflow and precisionCullCount and accepts optional overflow and complete. Nonzero capacity or precision loss, or zero complete, sets output.status.candidateOverflow.',
    limits: [splatImageAxisLimit, splatCommandNodeLimit]
  },
  GPUSplatDepthVariance: {
    tier: 'scale',
    limitation:
      'Orthographic camera translation can erase small displacements before the pixel offset is subtracted. An unusable ray-maximum metric marks a sample numerically unresolved. With three or more nonmonotonic ray-maximum samples, changing the center-depth visit order can change the layer count.',
    limits: [splatImageAxisLimit, splatTileEdgeLimit, splatTileWalkLimit, splatCommandNodeLimit]
  },
  GPUSplatElevationProfile: {
    tier: 'scale',
    limitation:
      'Ray-maximum correction accepts a subnormal float32 scale only when the original quaternion proves the axis is perpendicular to the ray. An unsupported scale or unrepresentable correction produces NUMERICAL_FAILURE when the station otherwise has a surface.',
    limits: [
      splatImageAxisLimit,
      splatTileEdgeLimit,
      splatTileWalkLimit,
      splatFrameRowLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_ELEVATION_PROFILE_MAXIMUM_STATION_COUNT',
        maximum: 1048576,
        reason: 'Bounds the largest per-station scratch binding to 16 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-elevation-profile.ts'
      }
    ]
  },
  GPUSplatFrame: {
    tier: 'scale',
    limitation:
      'Rounding projected factors can change tile membership for a tilted circular splat on an integer support boundary. Unblurred square-pixel orthographic views with coordinate-aligned camera axes handle the circular tie.',
    limits: [
      splatImageAxisLimit,
      splatTileEdgeLimit,
      splatFrameRowLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_FRAME_MAXIMUM_TILE_COUNT',
        maximum: 33554431,
        reason: 'Fits uint32 tile offsets and the terminal offset in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/splat-frame-nodes.ts'
      },
      {
        name: 'GPU_SPLAT_FRAME_MAXIMUM_PAIR_COUNT',
        maximum: 33554432,
        reason: 'Fits each packed tile-pair sort column in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/splat-frame-nodes.ts'
      }
    ]
  },
  GPUSplatNormals: {
    tier: 'scale',
    limitation:
      'The depth route accepts camera-z rasters. Typed depth descriptors require status.candidateOverflow and status.precisionCullCount. An oblique perspective view can reverse a nearly tangent covariance normal when its tangent plane lies within the rounding error of the reconstructed camera eye.',
    limits: [splatImageAxisLimit, splatTileEdgeLimit, splatTileWalkLimit, splatCommandNodeLimit]
  },
  GPUSplatOrthomosaic: {
    tier: 'scale',
    limitation:
      'Georeferencing requires a nadir camera made from the same grid as the affine. Supply the nadir orientation and use getRasterGridAffineFromSplatGrid for the affine.',
    limits: [splatImageAxisLimit, splatTileEdgeLimit, splatTileWalkLimit, splatCommandNodeLimit]
  },
  GPUSplatOutlierDetection: {
    tier: 'scale',
    limits: [
      splatNeighborLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS',
        maximum: 524288,
        reason: 'Fits a 64-slot neighborhood column in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-outlier-detection.ts'
      }
    ]
  },
  GPUSplatOverlap: {
    tier: 'scale',
    limitation:
      'Float32 center differences can lose thin-axis separation. A scaled determinant below the smallest normal float32 makes the pair and the row maximum unavailable and sets candidateOverflow. With opacity weighting, a pair with either opacity zero resolves to zero overlap before the determinant is evaluated.',
    limits: [
      splatNeighborLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_OVERLAP_MAXIMUM_ROWS',
        maximum: 524288,
        reason: 'Fits a 64-slot neighborhood or coefficient column in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-overlap.ts'
      }
    ]
  },
  GPUSplatPrincipalAxes: {
    tier: 'scale',
    limits: [
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS',
        maximum: 5592405,
        reason: 'Fits six covariance words per row in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-principal-axes.ts'
      },
      {
        name: 'GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_RATIO',
        maximum: 1000000,
        reason: 'Bounds reported anisotropy ratios and keeps divisors away from zero.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-principal-axes.ts'
      }
    ]
  },
  GPUSplatRayGrid: {
    tier: 'scale',
    limitation:
      'Call validateSplatRayGridQueryCompatibility before building for raycast, LiDAR, sky view or solar exposure. Those queries enforce GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS for packed scene scratch.',
    limits: [
      splatVoxelAxisLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_RAY_GRID_MAXIMUM_CELL_COUNT',
        maximum: 33554431,
        reason: 'Fits uint32 CSR offsets and the terminal offset in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-ray-grid.ts'
      },
      {
        name: 'GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_COUNT',
        maximum: 8388608,
        reason: 'Fits packed quaternion rows in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-ray-grid.ts'
      },
      {
        name: 'GPU_SPLAT_RAY_GRID_MAXIMUM_PAIR_COUNT',
        maximum: 33554432,
        reason: 'Fits each pair and radix-sort column in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-ray-grid.ts'
      },
      {
        name: 'GPU_SPLAT_RAY_GRID_MAXIMUM_ROW_CELLS',
        maximum: 65536,
        reason: 'Bounds the number of cells generated for each splat support box.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-ray-grid.ts'
      }
    ]
  },
  GPUSplatRaycast: {
    tier: 'scale',
    limitation:
      'General projected peaks within a relative 2^-43 can tie at segment endpoints or when ordering hits. Projection uncertainty near an outer face can misclassify an oblique hit when the walk cannot resolve its side from the center. Rounding can hide small offsets, falloff or density tails. Normalized direction components with magnitude below 2^-126 are treated as parallel, and recovered ordered weights below 2^-103 can round to zero.',
    limits: [
      splatVoxelAxisLimit,
      splatVoxelCellLimit,
      splatRayCountLimit,
      splatRaySceneLimit,
      splatRayWalkLimit,
      splatRayCellCandidateLimit,
      splatRayCellResponseLimit,
      splatCommandNodeLimit
    ]
  },
  GPUSplatSelection: {
    tier: 'scale',
    limits: [
      splatTransformRowLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_SELECTION_MAXIMUM_CLASSES',
        maximum: 32,
        reason: 'Bounds the class filter walk per row.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-selection.ts'
      }
    ]
  },
  GPUSplatShapeStatistics: {
    tier: 'scale',
    limits: [
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_SHAPE_STATISTICS_MAXIMUM_ROWS',
        maximum: 8388608,
        reason: 'Fits the packed rotations in a 128 MiB storage binding.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-shape-statistics.ts'
      }
    ]
  },
  GPUSplatSHRotation: {
    tier: 'scale',
    limitation:
      'Supports degrees 0–3 and proper rotations. Band projection and coefficient accumulation run in float32. A result outside the finite float32 range invalidates the row.',
    limits: [splatSHDegreeLimit, splatSHCoefficientBindingLimit, splatCommandNodeLimit]
  },
  GPUSplatSimplify: {
    tier: 'scale',
    limitation:
      'Re-encoding a fitted quaternion in float32 can shift a very thin axis even for identical source shapes. The compact tail has masked NaN positions.',
    limits: [
      splatVoxelAxisLimit,
      splatVoxelCellLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_SIMPLIFY_MAXIMUM_SCENE_ROWS',
        maximum: 1048576,
        reason: 'Bounds sorting, scanning and fit state.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-simplify.ts'
      },
      {
        name: 'GPU_SPLAT_SIMPLIFY_MAXIMUM_OUTPUT_CAPACITY',
        maximum: 1048576,
        reason: 'Bounds packed output columns to 16 MiB each.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-simplify.ts'
      },
      {
        name: 'GPU_SPLAT_SIMPLIFY_MAXIMUM_ROWS_PER_GROUP',
        maximum: 4096,
        reason: 'Bounds serial moments and color accumulation per group.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-simplify.ts'
      },
      {
        name: 'GPU_SPLAT_SIMPLIFY_MAXIMUM_COLOR_LEVELS',
        maximum: 256,
        reason: 'Allocates at most eight key bits per color channel.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-simplify.ts'
      },
      {
        name: 'GPU_SPLAT_SIMPLIFY_MAXIMUM_NORMAL_LEVELS',
        maximum: 256,
        reason: 'Allocates at most eight key bits per projected cube-face coordinate.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-simplify.ts'
      },
      {
        name: 'GPU_SPLAT_SIMPLIFY_MAXIMUM_KEY_BITS',
        maximum: 62,
        reason: 'Fits a composite key in two words with two reserved row-classification bits.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-simplify.ts'
      }
    ]
  },
  GPUSplatSimulateLiDAR: {
    tier: 'scale',
    limitation:
      'Ranges and layer gaps use rounded distances. An inconclusive gap can set candidateOverflow. Normalization can move an oblique generated beam hit past either inclusive range bound. Only a single-distance gate flags that uncertainty through candidateOverflow.',
    limits: [
      splatVoxelAxisLimit,
      splatVoxelCellLimit,
      splatRayCountLimit,
      splatRaySceneLimit,
      splatRayWalkLimit,
      splatRayCellCandidateLimit,
      splatRayCellResponseLimit,
      splatCommandNodeLimit,
      {
        name: 'SPLAT_LIDAR_MAXIMUM_RETURN_COUNT',
        maximum: 255,
        reason: 'Saturates the reported per-beam layer count.',
        source: 'modules/analysis/src/splat-analysis/operations/splat-lidar-wgsl.ts'
      },
      {
        name: 'MAXIMUM_SEED',
        maximum: 4294967295,
        reason: 'Fits the Philox seed in one unsigned word.',
        source: 'modules/analysis/src/splat-analysis/operations/splat-lidar-parameters.ts'
      }
    ]
  },
  GPUSplatSkyViewFactor: {
    tier: 'scale',
    limits: [
      splatVoxelAxisLimit,
      splatVoxelCellLimit,
      splatRayCountLimit,
      splatRaySceneLimit,
      splatRayWalkLimit,
      splatRayCellCandidateLimit,
      {
        name: 'GPU_SPLAT_SKY_VIEW_MAXIMUM_DIRECTION_COUNT',
        maximum: 8192,
        reason: 'Bounds the fixed-order fold per target.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-sky-view-factor.ts'
      },
      {
        name: 'GPU_SPLAT_SKY_VIEW_MAXIMUM_SECTOR_COUNT',
        maximum: 32,
        reason: 'Bounds private azimuth-sector arrays in one invocation.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-sky-view-factor.ts'
      }
    ]
  },
  GPUSplatSolarExposure: {
    tier: 'scale',
    limits: [
      splatVoxelAxisLimit,
      splatVoxelCellLimit,
      splatRayCountLimit,
      splatRaySceneLimit,
      splatRayWalkLimit,
      splatRayCellCandidateLimit,
      {
        name: 'GPU_SPLAT_SOLAR_EXPOSURE_MAXIMUM_DIRECTIONS',
        maximum: 8192,
        reason: 'Bounds the fixed-order fold over the sun schedule at each target.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-solar-exposure.ts'
      }
    ]
  },
  GPUSplatTSDFFusion: {
    tier: 'scale',
    limitation:
      'Accepts camera-z depth. Invalid live fusion settings set invalidParameters and preserve the voxel fields. The complete flag certifies only the current integration submission.',
    limits: [splatImageAxisLimit, splatVoxelAxisLimit, splatVoxelCellLimit, splatCommandNodeLimit]
  },
  GPUSplatToDSM: {
    tier: 'scale',
    limitation:
      'For ray-maximum correction, a scale below 2^-126 scene units requires quaternion words that prove the axis is horizontal. If that condition fails, or a slope or correction is unrepresentable, the raster uses center depth.',
    limits: [splatImageAxisLimit, splatTileEdgeLimit, splatTileWalkLimit, splatCommandNodeLimit]
  },
  GPUSplatToMesh: {
    tier: 'scale',
    limitation:
      'Classic Marching Cubes can leave holes at ambiguous faces and emits unshared triangle vertices. Upstream field loss can create or erase crossings.',
    limits: [
      splatVoxelAxisLimit,
      splatVoxelCellLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_TO_MESH_MAXIMUM_TRIANGLES',
        maximum: 3728270,
        reason:
          'Fits a packed positions or normals binding at 36 bytes per output triangle in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-to-mesh.ts'
      }
    ]
  },
  GPUSplatToPointCloud: {
    tier: 'scale',
    limits: [
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SAMPLES_PER_SPLAT',
        maximum: 4096,
        reason: 'Bounds work per input Gaussian.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-to-point-cloud.ts'
      },
      {
        name: 'GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_POINTS',
        maximum: 8388608,
        reason: 'Fits packed RGBA and quaternion bindings in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-to-point-cloud.ts'
      },
      {
        name: 'GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SIGMA',
        maximum: 8,
        reason: 'Bounds the support used for truncated Gaussian sampling.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-to-point-cloud.ts'
      },
      {
        name: 'GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SEED',
        maximum: 4294967295,
        reason: 'Fits the Philox key in one unsigned word.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-to-point-cloud.ts'
      },
      {
        name: 'MAXIMUM_SAMPLE_ATTEMPTS',
        maximum: 128,
        reason: 'Bounds the rejection loop for each candidate sample.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-to-point-cloud-nodes.ts'
      }
    ]
  },
  GPUSplatToVoxelGrid: {
    tier: 'scale',
    limitation:
      'Footprint reach can report loss conservatively for rotated splats. Rotated splats use compensated displacement and rotation when displacement exceeds 4096 times the narrowest scale and the intermediate products fit the compensated path. Invalid live parameters set candidateOverflow.',
    limits: [
      splatVoxelAxisLimit,
      splatVoxelCellLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_MAXIMUM_VOXEL_SCENE_ROWS',
        maximum: 8388608,
        reason: 'Fits rotations in 128 MiB and bounds the fixed-point term count.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-to-voxel-grid.ts'
      },
      {
        name: 'GPU_SPLAT_MAXIMUM_VOXEL_REACH_CELLS',
        maximum: 8,
        reason: 'Bounds the per-row footprint to 17 candidate cells along each axis.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-to-voxel-grid.ts'
      }
    ]
  },
  GPUSplatTransform: {
    tier: 'scale',
    limitation:
      'Normalizing an orientation into float32 can shift the axis of a very thin Gaussian, including under an identity transform.',
    limits: [splatTransformRowLimit, splatCommandNodeLimit]
  },
  GPUSplatViewColor: {
    tier: 'scale',
    limitation:
      'Evaluates one direction per Gaussian. Directional degrees require camera and center positions that remain distinct in float32.',
    limits: [splatSHDegreeLimit, splatSHCoefficientBindingLimit, splatCommandNodeLimit]
  },
  GPUSplatViewshed: {
    tier: 'scale',
    limits: [
      splatImageAxisLimit,
      splatTileEdgeLimit,
      splatTileWalkLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_VIEWSHED_MAXIMUM_TARGET_COUNT',
        maximum: 8388608,
        reason: 'Fits four scratch words per target in 128 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-viewshed.ts'
      }
    ]
  },
  GPUSplatVoxelMerge: {
    tier: 'scale',
    limitation:
      'Re-encoding a fitted quaternion in float32 can shift a very thin axis even for identical source shapes. The compact tail has masked NaN positions.',
    limits: [
      splatVoxelAxisLimit,
      splatVoxelCellLimit,
      splatCommandNodeLimit,
      {
        name: 'GPU_SPLAT_VOXEL_MERGE_MAXIMUM_SCENE_ROWS',
        maximum: 1048576,
        reason: 'Bounds sort and scan workspace.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-voxel-merge.ts'
      },
      {
        name: 'GPU_SPLAT_VOXEL_MERGE_MAXIMUM_OUTPUT_CAPACITY',
        maximum: 1048576,
        reason: 'Bounds packed quaternion output to 16 MiB.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-voxel-merge.ts'
      },
      {
        name: 'GPU_SPLAT_VOXEL_MERGE_MAXIMUM_ROWS_PER_VOXEL',
        maximum: 4096,
        reason: 'Bounds the serial moment walk per occupied voxel.',
        source: 'modules/analysis/src/splat-analysis/operations/gpu-splat-voxel-merge.ts'
      }
    ]
  },
  GPULidarNoiseModel: {
    tier: 'scale',
    limitation:
      'Uses one clean hit per sub-ray in a finite, equally weighted beam footprint and a simplified sensor response. Mixed edges require clean samples on both sides of the edge.',
    limits: [
      {
        name: 'GPU_LIDAR_NOISE_MAXIMUM_SUB_RAYS',
        maximum: 32,
        reason: 'Bounds the per-pulse sort and footprint grouping.',
        source: 'modules/analysis/src/pointcloud-analysis/lidar-noise/lidar-noise-parameters.ts'
      },
      {
        name: 'GPU_LIDAR_NOISE_MAXIMUM_RETURNS',
        maximum: 8,
        reason: 'Bounds scratch slots and writes per pulse, also limited by subRayCount.',
        source: 'modules/analysis/src/pointcloud-analysis/lidar-noise/lidar-noise-parameters.ts'
      },
      {
        name: 'GPU_LIDAR_NOISE_MAXIMUM_PULSE_COUNT',
        maximum: 1048576,
        reason: 'Bounds the packed pulse scan and scratch.',
        source: 'modules/analysis/src/pointcloud-analysis/lidar-noise/lidar-noise-parameters.ts'
      },
      {
        name: 'GPU_LIDAR_NOISE_MAXIMUM_SAMPLE_COUNT',
        maximum: 11184810,
        reason: 'Fits 12-byte sample attributes in a 128 MiB binding before any alignment prefix.',
        source: 'modules/analysis/src/pointcloud-analysis/lidar-noise/lidar-noise-parameters.ts'
      },
      {
        name: 'GPU_LIDAR_NOISE_MAXIMUM_OUTPUT_CAPACITY',
        maximum: 8388608,
        reason: 'Bounds packed outputs and keeps counts and offsets within uint32.',
        source: 'modules/analysis/src/pointcloud-analysis/lidar-noise/lidar-noise-parameters.ts'
      }
    ]
  },
  GPUPointCloudNeighborhoods: {
    limits: [
      {
        name: 'capacity',
        maximum: 64,
        reason: 'Neighbor lists are held in per-query arrays.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      },
      {
        name: 'queriesTimesPositionsWithoutGrid',
        maximum: 134217728,
        reason: 'Without a grid every query tests every point.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      }
    ]
  },
  GPUPointCloudNormalScale: {
    limitation:
      'Minimum population plane roughness over supplied radii, excluding the query itself. Each scale uses four compute stages plus parameter uploads, with at most 32 scales. Truncated scales are rejected; grid coverage must include intended support.',
    limits: [
      {
        name: 'radii.length',
        maximum: 32,
        reason: 'Three graph kernels per scale.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      },
      {
        name: 'capacity',
        maximum: 64,
        reason: 'Per-query neighbor arrays.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      },
      {
        name: 'queriesTimesPositionsWithoutGrid',
        maximum: 134217728,
        reason: 'Exhaustive search without a grid.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      }
    ]
  },
  GPUPointCloudChange: {
    limits: [
      {
        name: 'samplingCovariancePoints',
        maximum: 32768,
        reason: 'One thread visits every pair of in-cylinder points, quadratic per core.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      },
      {
        name: 'coresTimesPointsWithoutGrid',
        maximum: 134217728,
        reason: 'Without a grid every core scans both clouds.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      }
    ]
  },
  GPUPointCloudICP: {
    limits: [
      {
        name: 'maximumIterations',
        maximum: 100,
        reason: 'Iterations are unrolled into the command graph.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      },
      {
        name: 'sourceTimesTargetWithoutGrid',
        maximum: 134217728,
        reason: 'Without a target grid every source point tests every target point.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      }
    ]
  },
  GPUPointCloudSMRF: {
    limits: [
      {
        name: 'windowCells',
        maximum: 64,
        reason: 'Morphology window radius in cells; cost grows with the window.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      },
      {
        name: 'cutCells',
        maximum: 32,
        reason: 'Cut radius in cells.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      }
    ]
  },
  GPUPointCloudGround: {
    limits: [
      {
        name: 'radiusCells',
        maximum: 32,
        reason: 'Largest morphology radius in cells.',
        source: 'modules/analysis/src/pointcloud-analysis/operations/pointcloud-limits.ts'
      }
    ]
  },
  GPUFuzzyContiguity: {
    limitation:
      'BVH candidates and stable lexicographic pair ordering; required pair totals and packed word counts remain uint32-bounded. Device storage bindings constrain features, geometry and candidate output below numeric ceilings.',
    tier: 'scale',
    limits: [
      {
        name: 'features',
        maximum: 4294967294,
        reason:
          'Stable two-column pair ordering removes the packed 16-bit key cap; terminal feature offsets and device bindings constrain rows.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-weights/gpu-fuzzy-contiguity.ts'
      },
      {
        name: 'vertices',
        maximum: 2147483647,
        reason:
          'Two scalar position words per vertex use uint32 addressing; geometry and bounds must fit device bindings.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-weights/gpu-fuzzy-contiguity.ts'
      }
    ]
  },
  GPUInstrumentalVariablesCovariance: {
    limits: [
      {
        name: 'coefficientCount',
        maximum: 15,
        reason:
          'The covariance PSD certificate factors at most 16 coefficients including the implicit intercept.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-instrumental-variables-covariance.ts'
      },
      {
        name: 'instrumentCount',
        maximum: 16,
        reason: 'Centered projection uses a bounded small dense factorization.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-instrumental-variables-covariance.ts'
      },
      {
        name: 'clusterCount',
        maximum: 16777216,
        reason:
          'Dense cluster-key capacity cannot exceed rows; occupied groups alone enter CR1. Device score binding limits also apply.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-instrumental-variables-covariance.ts'
      },
      {
        name: 'rows',
        maximum: 16777216,
        reason:
          'Rows are tiled across workgroups; counts are float32 and exact only to 2 to the 24th.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-instrumental-variables-covariance.ts'
      }
    ]
  },
  GPUSpatialPanelLagMaximumLikelihood: {
    limitation:
      'Auto selects tiled unit effects when entity eigenvalues are supplied. Tiled fits support 1,024 entities and 16,777,216 total rows, subject to device bindings; reference fits retain 32 entities and 32 periods.',
    tier: 'reference',
    limits: [
      {
        name: 'rows (tiled)',
        maximum: 16777216,
        reason: 'Exact float32 count envelope.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-spatial-panel-lag-maximum-likelihood.ts'
      },
      {
        name: 'entities (tiled)',
        maximum: 1024,
        reason: 'Supplied entity spectrum.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-spatial-panel-lag-maximum-likelihood.ts'
      },
      {
        name: 'entities (reference)',
        maximum: 32,
        reason: 'A dense entity by entity determinant is formed per evaluation.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-spatial-panel-lag-maximum-likelihood.ts'
      },
      {
        name: 'periodCount (reference)',
        maximum: 32,
        reason: 'Panel periods are unrolled into the kernel.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-spatial-panel-lag-maximum-likelihood.ts'
      }
    ]
  },
  GPUProbitRegression: {
    limits: [
      {
        name: 'rows',
        maximum: 16777216,
        reason:
          'Rows are tiled across workgroups; counts are float32 and exact only to 2 to the 24th.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-probit-regression.ts'
      }
    ]
  },
  GPUSpatialRegimeRegression: {
    limits: [
      {
        name: 'rows',
        maximum: 16777216,
        reason:
          'Rows are tiled across workgroups; counts are float32 and exact only to 2 to the 24th.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-spatial-regime-regression.ts'
      },
      {
        name: 'regimeCount',
        maximum: 4096,
        reason: 'Regime moments are packed per regime in one bounded layout.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-spatial-regime-regression.ts'
      }
    ]
  },
  GPURestrictedRegimeRegression: {
    limitation:
      'Optional robust inference requires robust and output.robust together. For score allocation, rows is response.length, including masked rows. Its whole score binding needs rows * (restrictedCoefficientCount + 1) * 4 bytes <= device.maxStorageBufferBindingSize, in addition to the predictor binding and 16,777,216-row count limit. restrictedCoefficientCount is the sum of 1 for each common column and regimeCount for each varying column, including the intercept; the extra word marks complete cases. White HC0/HC1 uses HC0 by default and HC1 when smallSample is true. White and spatial HAC publish separate covariance and Wald chi-square results; classical output.chow remains the nested-model Chow F. HAC requires square sorted-unique original-row CSR, symmetric finite nonnegative unstandardized kernel weights and unit diagonal including masked rows. Host-knowable malformed declared shapes or metadata can throw at construction. Robust status 1 takes precedence when the restricted fit fails or has no residual degrees of freedom. Invalid kernel contents or incomplete loss evidence yield robust status 2 once the restricted fit and residual degrees are usable, suppressing robust float results; supplied kernel status ports have exactly one word. No masked-neighbor renormalization is applied.',
    limits: [
      {
        name: 'rows',
        maximum: 16777216,
        reason:
          'Rows are tiled across workgroups; counts are float32 and exact only to 2 to the 24th.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-restricted-regime-regression.ts'
      },
      {
        name: 'regimeCount',
        maximum: 8,
        reason: 'Regime blocks are dense and held per invocation.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-restricted-regime-regression.ts'
      }
    ]
  },
  GPUGeneralizedGeographicallyWeightedRegression: {
    tier: 'scale',
    limitation:
      'Planar finite-support kernels index automatically above 65,536 rows unless disabled; bisquare or explicit Gaussian cutoff supports the larger indexed envelope. Dense and AICc selection remain reference work. Unpenalized GLM; separation is a sufficient float32 recession-direction certificate, not an exhaustive LP test. AICc needs a positive small-sample denominator.',
    limits: [
      {
        name: 'response rows (dense)',
        maximum: 65536,
        reason: 'Dense local IRLS scans a bounded training neighborhood per invocation.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-generalized-geographically-weighted-regression.ts'
      },
      {
        name: 'response rows (indexed finite-support)',
        maximum: 16777216,
        reason:
          'Finite-support indexed local fits are device-binding bound, up to 16,777,216 rows; exact unbounded Gaussian retains the legacy indexed ceiling.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-generalized-geographically-weighted-regression.ts'
      },
      {
        name: 'bandwidthSelection AICc rows',
        maximum: 4096,
        reason: 'Repeated dense IRLS and AICc selection are bounded reference work.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-generalized-geographically-weighted-regression.ts'
      },
      {
        name: 'maximumNeighborCount',
        maximum: 128,
        reason: 'Adaptive distance order statistics occupy a per-invocation list.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-generalized-geographically-weighted-regression.ts'
      },
      {
        name: 'predictorCount',
        maximum: 24,
        reason: 'Per-invocation dense information matrices and solves.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-generalized-geographically-weighted-regression.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 128,
        reason: 'Bounded local Newton/IRLS steps.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-generalized-geographically-weighted-regression.ts'
      },
      {
        name: 'bandwidthSelection.maximumIterations',
        maximum: 64,
        reason: 'Golden-section rounds expand into gated command nodes.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-generalized-geographically-weighted-regression.ts'
      },
      {
        name: 'response rows (indexed unbounded Gaussian)',
        maximum: 1048576,
        reason:
          'Legacy dense Gaussian scan with an explicit index; finite-support routes use the larger ceiling.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-generalized-geographically-weighted-regression.ts'
      }
    ]
  },
  GPUMultiscaleGeographicallyWeightedRegression: {
    limits: [
      {
        name: 'denseRows (indexGridSize false, untruncated Gaussian or great-circle)',
        maximum: 65536,
        reason:
          'Dense local fits scan all included rows; planar finite-support kernels index automatically from 1024 rows.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-multiscale-geographically-weighted-regression.ts'
      },
      {
        name: 'indexedRows',
        maximum: 1048576,
        reason:
          'Planar finite-support fits visit indexed cells; selection scratch must also fit one storage binding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-multiscale-geographically-weighted-regression.ts'
      },
      {
        name: 'maximumSearchIterations',
        maximum: 64,
        reason:
          'Per-component golden-section search unrolls command nodes; the shared 32768-node budget also applies.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/mgwr-bandwidth-selection.ts'
      },
      {
        name: 'inferenceRows',
        maximum: 128,
        reason:
          'Only with full inference: the dense hat-matrix backfit costs rows cubed times predictors times iterations.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-multiscale-geographically-weighted-regression.ts'
      }
    ]
  },
  GPUOPTICS: {
    tier: 'scale',
    limits: [
      {
        name: "rows (neighborIndex 'brute-force')",
        maximum: 4096,
        reason: 'Every visit scans every row in the sequential exhaustive reference.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-clustering/gpu-optics.ts'
      },
      {
        name: "rows (neighborIndex 'grid', the default above 4096)",
        maximum: 1048576,
        reason:
          'Grid DBSCAN is device-binding bound, up to 1,048,576 rows; default sequential frontier batches 256 visits. Explicit parallel ordering has a separate command budget.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-clustering/gpu-optics.ts'
      },
      {
        name: 'rows (xi extraction)',
        maximum: 65536,
        reason: 'Separate xi reference cap; extraction batches 64 ranks.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-clustering/gpu-optics.ts'
      }
    ]
  },
  GPUGaussianRandomField: {
    tier: 'scale',
    limitation:
      'Planar isotropic fields. FFT clips negative eigenvalues and reports variance mass. Finite modes and indexed local residual conditioning are approximations. Spherical covariance requires FFT. Conditioning sites are rows of the output domain.',
    limits: [
      {
        name: 'FFT field side',
        maximum: 1024,
        reason: 'Doubled power-of-two embedding fits published GPUFFT2D at 2048 per side.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-gaussian-random-field.ts'
      },
      {
        name: 'modeCount',
        maximum: 4096,
        reason: 'Bounded per-point spectral sum; total mode-point work is capped at 2^30.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-gaussian-random-field.ts'
      },
      {
        name: 'rowCount',
        maximum: 2 ** 24,
        reason:
          'Packed float32x2 coordinates fit 128 MiB; scratch and candidate bindings are also device-checked.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-gaussian-random-field.ts'
      }
    ]
  },
  GPULocalKriging: {
    limitation:
      'Aligned GraphVectorView query support, drift, value, status and weight records support chunked queries; complete support groups stay together and shared samples remain packed. One sample grid is reused across query chunks.',
    limits: [
      {
        name: 'neighborCount',
        maximum: 32,
        reason: 'The neighbor list and the dense local system are held per query invocation.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-local-kriging.ts'
      },
      {
        name: 'positions.length (default exhaustive scan)',
        maximum: 4096,
        reason:
          "sampleIndex 'auto' scans every sample up to this count and takes candidates from a GPUNeighborSearch grid above it.",
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-local-kriging.ts'
      },
      {
        name: "samples * queries (any exhaustive scan, explicit or chosen by sampleIndex 'auto')",
        maximum: 2 ** 32,
        reason:
          "Each query invocation scans every sample; the exhaustive-scan work ceiling. 'auto' takes the grid above it.",
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-local-kriging.ts'
      }
    ]
  },
  GPUConditionalGaussianSimulation: {
    tier: 'reference',
    limits: [
      {
        name: 'observationsPlusQueries',
        maximum: 4096,
        reason: 'Dense Cholesky factor of the joint covariance, 64 MiB at the maximum.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-conditional-gaussian-simulation.ts'
      }
    ]
  },
  GPUBrownianBridgeUtilization: {
    tier: 'reference',
    limits: [
      {
        name: 'fix count',
        maximum: 16384,
        reason:
          'Every grid cell loops over all fixes (work is cell count times fix count); no segment index is built.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/trajectory-home-range/gpu-brownian-bridge-utilization.ts'
      },
      {
        name: 'subStepCount',
        maximum: 256,
        reason: 'Time steps per segment are a bounded per-thread loop.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/trajectory-home-range/gpu-brownian-bridge-utilization.ts'
      }
    ]
  },
  GPUUtilizationVolumeIsopleths: {
    limits: [
      {
        name: 'cellCount',
        maximum: 2147483648,
        reason:
          'Recursive 256-row prefix tree; uint32 sort addressing allows up to 2,147,483,648 cells, further constrained by device bindings.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/trajectory-home-range/gpu-utilization-volume-isopleths.ts'
      }
    ]
  },
  GPUTrajectoryRecursions: {
    tier: 'reference',
    limits: [
      {
        name: 'maximumTrackSegments',
        maximum: 65536,
        reason:
          'Each fix and radius loops over the segments of its track (quadratic in track length).',
        source:
          'modules/analysis/src/gpu-spatial-analysis/trajectory-recursion/gpu-trajectory-recursions.ts'
      },
      {
        name: 'radius count',
        maximum: 32,
        reason: 'One output column per radius in the same pass.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/trajectory-recursion/gpu-trajectory-recursions.ts'
      }
    ]
  },
  GPUScalarFieldRidges: {
    limits: [
      {
        name: 'grid axis length',
        maximum: 65535,
        reason:
          'Bounds row-major uint32 addressing; the full grid must also fit a storage binding.',
        source:
          'modules/analysis/src/raster-analysis/lagrangian-diagnostics/gpu-scalar-field-ridges.ts'
      }
    ]
  },
  GPUTensorFieldEigen: {
    tier: 'scale',
    limitation:
      'One bounded local Jacobi solve per tensor. Eigenvector directions become sensitive to rounding as eigengaps close. Gradient smoothing uses a clipped square window in grid cells.',
    limits: [
      {
        name: 'GPU_TENSOR_FIELD_EIGEN_MAXIMUM_TENSOR_COUNT',
        maximum: 477218581,
        reason:
          'Keeps nine components per tensor addressable by uint32 with an aligned binding prefix. Device binding limits also apply.',
        source: 'modules/analysis/src/raster-analysis/tensor-field/tensor-field-eigen-parameters.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 10,
        reason: 'Bounds the local cyclic Jacobi solve per tensor.',
        source: 'modules/analysis/src/raster-analysis/tensor-field/tensor-field-eigen-parameters.ts'
      },
      {
        name: 'gradient.smoothingRadius',
        maximum: 4,
        reason: 'Bounds each gradient smoothing walk to 81 neighboring cells.',
        source: 'modules/analysis/src/raster-analysis/tensor-field/tensor-field-eigen-parameters.ts'
      }
    ]
  },
  GPUVectorFieldTopology: {
    tier: 'scale',
    limitation:
      'Instantaneous diagnostics depend on the velocity frame. Singular or numerically ambiguous bilinear roots leave their interpolation cells unresolved.',
    limits: [
      {
        name: 'GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_GRID_AXIS',
        maximum: 65535,
        reason: 'Bounds centre-index addressing and preserves float32 subpixel precision.',
        source:
          'modules/analysis/src/raster-analysis/vector-field-topology/vector-field-topology-parameters.ts'
      },
      {
        name: 'GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_CELL_COUNT',
        maximum: 8388608,
        reason: 'Fits 16 bytes of candidate positions per interpolation cell in a core binding.',
        source:
          'modules/analysis/src/raster-analysis/vector-field-topology/vector-field-topology-parameters.ts'
      },
      {
        name: 'GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_CRITICAL_POINT_COUNT',
        maximum: 16777216,
        reason: 'Fits 8 bytes per compact position in a core binding.',
        source:
          'modules/analysis/src/raster-analysis/vector-field-topology/vector-field-topology-parameters.ts'
      },
      {
        name: 'GPU_VECTOR_FIELD_TOPOLOGY_MAXIMUM_DEGENERACY_TOLERANCE',
        maximum: 0.01,
        reason: 'Constrains the normalized Jacobian guard used to distinguish point classes.',
        source:
          'modules/analysis/src/raster-analysis/vector-field-topology/vector-field-topology-parameters.ts'
      }
    ]
  },
  GPULagrangianFlowMap: {
    limits: [
      {
        name: 'stepCount',
        maximum: 8192,
        reason: 'Each particle takes all of its steps inside one invocation (a bounded loop).',
        source:
          'modules/analysis/src/raster-analysis/lagrangian-diagnostics/gpu-lagrangian-flow-map.ts'
      }
    ]
  },
  GPULagrangianVortexBoundaries: {
    tier: 'scale',
    limitation:
      'Uses a planar affine raster and regular forward-time snapshots. A coarse midpoint step can miss changes in sign, and averaged vorticity depends on coverage of the fluid domain. Centre candidates are strict interior maxima of a completed window.',
    limits: [
      {
        name: 'grid.width and grid.height',
        maximum: 65535,
        reason: 'Keeps local float32 raster sampling precise on each axis.',
        source:
          'modules/analysis/src/raster-analysis/lagrangian-vortex/lagrangian-vortex-parameters.ts'
      },
      {
        name: 'GPU_LAGRANGIAN_VORTEX_MAXIMUM_SLICE_COUNT',
        maximum: 256,
        reason: 'Bounds the number of per-snapshot preprocessing and reduction nodes.',
        source:
          'modules/analysis/src/raster-analysis/lagrangian-vortex/lagrangian-vortex-parameters.ts'
      },
      {
        name: 'GPU_LAGRANGIAN_VORTEX_MAXIMUM_STACKED_CELL_COUNT',
        maximum: 8388608,
        reason: 'Fits velocity and vorticity at 16 bytes per stacked cell in one core binding.',
        source:
          'modules/analysis/src/raster-analysis/lagrangian-vortex/lagrangian-vortex-parameters.ts'
      },
      {
        name: 'GPU_LAGRANGIAN_VORTEX_MAXIMUM_ITERATIONS',
        maximum: 8192,
        reason: 'Bounds midpoint advances in each seed invocation.',
        source:
          'modules/analysis/src/raster-analysis/lagrangian-vortex/lagrangian-vortex-parameters.ts'
      },
      {
        name: 'output.centres.ids.length',
        maximum: 4194304,
        reason: 'At most one candidate per grid cell. Two or more slices share the stack limit.',
        source:
          'modules/analysis/src/raster-analysis/lagrangian-vortex/gpu-lagrangian-vortex-boundaries.ts'
      }
    ]
  },
  GPUFiniteSizeLyapunovExponent: {
    tier: 'reference',
    limitation:
      'Uses forward midpoint trajectories in a local float32 planar frame. A full bilinear footprint must be usable in every bound snapshot. Unresolved event order or exhausted search work returns a numerical failure code.',
    limits: [
      {
        name: 'GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_FIELD_AXIS',
        maximum: 65535,
        reason: 'Bounds each axis of the packed velocity grid.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/finite-size-lyapunov/finite-size-lyapunov-parameters.ts'
      },
      {
        name: 'GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_ROWS',
        maximum: 16777216,
        reason: 'Fits each packed float32x2 seed or velocity view in a core 128 MiB binding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/finite-size-lyapunov/finite-size-lyapunov-parameters.ts'
      },
      {
        name: 'GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_STEPS',
        maximum: 2048,
        reason: 'Bounds the number of nominal time steps per seed.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/finite-size-lyapunov/finite-size-lyapunov-parameters.ts'
      }
    ]
  },
  GPUResidenceTime: {
    tier: 'scale',
    limitation:
      'Requires a valid full bilinear stencil in each contributing velocity slice. Boundary timings use a cubic approximation to the RK4 path. Field exit ends observation, and an unresolved crossing or exhausted traversal budget preserves only the measured prefix.',
    limits: [
      {
        name: 'maximumIterations',
        maximum: 2048,
        reason: 'Bounds RK4 advances per particle, including advances split at slice times.',
        source: 'modules/analysis/src/raster-analysis/residence-time/residence-time-parameters.ts'
      },
      {
        name: 'GPU_RESIDENCE_TIME_MAXIMUM_CELL_VISITS_PER_ITERATION',
        maximum: 128,
        reason: 'Bounds positive-duration cell visits per RK4 advance.',
        source: 'modules/analysis/src/raster-analysis/residence-time/residence-time-parameters.ts'
      },
      {
        name: 'GPU_RESIDENCE_TIME_MAXIMUM_GRID_AXIS',
        maximum: 65535,
        reason: 'Bounds each axis of the row-major grid.',
        source: 'modules/analysis/src/raster-analysis/residence-time/residence-time-parameters.ts'
      },
      {
        name: 'GPU_RESIDENCE_TIME_MAXIMUM_CELL_COUNT',
        maximum: 1073741823,
        reason: 'Keeps four-word scratch indexing within uint32. Binding limits also apply.',
        source: 'modules/analysis/src/raster-analysis/residence-time/residence-time-parameters.ts'
      }
    ]
  },
  GPURadiationFlowModel: {
    tier: 'reference',
    limits: [
      {
        name: 'zoneCount',
        maximum: 1024,
        reason:
          'Each origin-destination pair sums the populations of all nearer zones (cubic in zone count); the scalable form needs a float segmented scan.',
        source: 'modules/analysis/src/gpu-network/flow-aggregation/gpu-radiation-flow-model.ts'
      }
    ]
  },
  GPUKernelFlowSmoothing: {
    tier: 'reference',
    limits: [
      {
        name: 'zoneCount',
        maximum: 1024,
        reason:
          'Neighbourhood radii and both smoothing passes sum over all zones for each flow (cubic in zone count).',
        source: 'modules/analysis/src/gpu-network/flow-aggregation/gpu-kernel-flow-smoothing.ts'
      }
    ]
  },
  GPURankMarkov: {
    limitation:
      'Sorted ranks above 64 rows support up to 65,535 logical states, subject to dense transition-output bindings. Explicit pairwise ranking and transition diagnostics retain 64.',
    tier: 'scale',
    limits: [
      {
        name: 'rowCount',
        maximum: 65535,
        reason: 'Sorted rank route; the dense state matrix must also fit device bindings.',
        source: 'modules/analysis/src/gpu-spatial-analysis/distribution-dynamics/gpu-rank-markov.ts'
      }
    ]
  },
  GPUJacquezTest: {
    limits: [
      {
        name: 'neighborCount',
        maximum: 256,
        reason:
          'The k temporal nearest neighbors of an event are held in per-invocation registers.',
        source: 'modules/analysis/src/gpu-spatial-analysis/space-time-tests/gpu-jacquez-test.ts'
      }
    ]
  },
  GPUSpaceTimeKFunction: {
    limits: [
      {
        name: 'positions length',
        maximum: 8388608,
        reason: 'The row table holds four float32 per row in one 128 MiB storage binding.',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/space-time-k-function-nodes.ts'
      },
      {
        name: 'distanceClassCount',
        maximum: 64,
        reason:
          'Distance classes share the 2048 two-word accumulators of the workgroup pair histogram with the time classes.',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/gpu-space-time-k-function.ts'
      }
    ]
  },
  GPUSpaceTimeDiggleTest: {
    limits: [
      {
        name: 'permutationCount',
        maximum: 999,
        reason:
          'The statistics kernels loop over the permutations inside one invocation per class.',
        source:
          'modules/analysis/src/dataframe-analysis/pair-statistics/gpu-space-time-diggle-test.ts'
      }
    ]
  },
  GPUSpaceTimeCrossCorrelation: {
    limitation:
      'periodCount is at most 2,147,483,647; cube and correlation address products must fit uint32.',
    limits: [
      {
        name: 'periodCount',
        maximum: 2147483647,
        reason: 'Signed lag and uint32 flattened address arithmetic.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/space-time-statistics/gpu-space-time-cross-correlation.ts'
      },
      {
        name: 'lags',
        maximum: 64,
        reason: 'Every lag keeps its own correlation sums in the invocation of a cell.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/space-time-statistics/gpu-space-time-cross-correlation.ts'
      }
    ]
  },
  GPUMobilityIndicators: {
    limits: [
      {
        name: 'maximumEntropySequenceRows',
        maximum: 16384,
        reason:
          'The real-entropy estimator is cubic in the usable location keys of a track in the worst case.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/trajectory-mobility/gpu-mobility-indicators.ts'
      }
    ]
  },
  GPUTrajectoryLocations: {
    limits: [
      {
        name: 'maximumIterations',
        maximum: 256,
        reason: 'Component labels are hooked in a bounded number of gated rounds.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/trajectory-staypoints/gpu-trajectory-locations.ts'
      }
    ]
  },
  GPUNestedInterpolationValidation: {
    limitation:
      'Default mode tiled supports 4,096 rows; mode reference retains 256 rows and 32 neighbors. Both retain fold, candidate and device limits.',
    tier: 'scale',
    limits: [
      {
        name: 'rows (reference)',
        maximum: 256,
        reason: 'Reference fold traversal.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-validation/gpu-nested-interpolation-validation.ts'
      },
      {
        name: 'rows',
        maximum: 4096,
        reason: 'Tiled folds and metrics.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-validation/gpu-nested-interpolation-validation.ts'
      },
      {
        name: 'foldCount',
        maximum: 16,
        reason: 'Outer folds are unrolled into separate command nodes.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-validation/gpu-nested-interpolation-validation.ts'
      },
      {
        name: 'innerFoldCount',
        maximum: 8,
        reason: 'Inner folds are unrolled per candidate inside each outer fold.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-validation/gpu-nested-interpolation-validation.ts'
      },
      {
        name: 'candidates',
        maximum: 16,
        reason: 'The hyperparameter ladder is searched exhaustively.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-validation/gpu-nested-interpolation-validation.ts'
      },
      {
        name: 'neighborCount',
        maximum: 32,
        reason: 'Each local system is a bounded dense solve.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-validation/gpu-nested-interpolation-validation.ts'
      }
    ]
  },
  addResistanceConnectivityRecipe: {
    tier: 'reference',
    limits: [
      {
        name: 'vertexCount',
        maximum: 256,
        reason: 'One solver thread keeps five private arrays of one value per vertex.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/landscape-ecology/resistance-connectivity.ts'
      },
      {
        name: 'edges.length',
        maximum: 65536,
        reason: 'The single solver thread sweeps every edge in every conjugate gradient iteration.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/landscape-ecology/resistance-connectivity.ts'
      }
    ]
  },
  addSparseResistanceConnectivityRecipe: {
    limits: [
      {
        name: 'vertexCount',
        maximum: 1048576,
        reason: 'The vertex-wide reduction trees and label arrays stay within one binding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/landscape-ecology/sparse-resistance-connectivity.ts'
      },
      {
        name: 'edges.length',
        maximum: 2097152,
        reason: 'Twice as many half-edge entries stay within one 128 MiB binding of uint32 pairs.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/landscape-ecology/sparse-resistance-connectivity.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 4096,
        reason: 'Conjugate gradient iterations are unrolled, five command nodes each.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/landscape-ecology/sparse-resistance-connectivity.ts'
      }
    ]
  },
  addRasterResistanceConnectivityRecipe: {
    limits: [
      {
        name: 'grid cells (width * height)',
        maximum: 1048576,
        reason: 'Every cell is a vertex of the sparse resistance solve.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/landscape-ecology/raster-resistance-connectivity.ts'
      },
      {
        name: 'edge slots (grid cells * 2 for neighborhood 4, * 4 for neighborhood 8)',
        maximum: 2097152,
        reason: 'Every edge slot is an edge row of the sparse resistance solve.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/landscape-ecology/raster-resistance-connectivity.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 4096,
        reason: 'Conjugate gradient iterations are unrolled, five command nodes each.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/landscape-ecology/raster-resistance-connectivity.ts'
      }
    ]
  },
  GPUParameterBuffer: {
    role: 'helper'
  },
  GPURasterContrastEqualization: {
    tier: 'scale',
    limitation:
      'Cell and histogram populations are uint32, subject to device bindings/backing allocations and combined matching/reflected population. Quantized distributions and explicit input/reference domains remain; CLAHE omits the global output rescale.',
    limits: [
      {
        name: 'grid cell count (including reflected tile padding)',
        maximum: 4294967295,
        reason:
          'Uint32 addressing; actual device storage bindings and backing allocations impose lower limits.',
        source:
          'modules/analysis/src/raster-analysis/raster-contrast-equalization/gpu-raster-contrast-equalization.ts'
      },
      {
        name: 'histogramLength',
        maximum: 4294967295,
        reason:
          'Uint32 addressing; actual device storage bindings and backing allocations impose lower limits.',
        source:
          'modules/analysis/src/raster-analysis/raster-contrast-equalization/gpu-raster-contrast-equalization.ts'
      },
      {
        name: 'binCount',
        maximum: 256,
        reason: 'Bounded serial redistribution per tile.',
        source:
          'modules/analysis/src/raster-analysis/raster-contrast-equalization/gpu-raster-contrast-equalization.ts'
      },
      {
        name: 'tileWidth/tileHeight',
        maximum: 256,
        reason: 'At most 65,536 virtual pixels per tile.',
        source:
          'modules/analysis/src/raster-analysis/raster-contrast-equalization/gpu-raster-contrast-equalization.ts'
      }
    ]
  },
  GPUFlowCartogram: {
    tier: 'scale',
    limitation:
      'Uses non-overlapping planar coverage and a padded, axis-aligned raster. Area accuracy depends on raster support and boundary sampling. The published polyline is checked for proper crossings. A budget exit can publish partial geometry.',
    limits: [
      {
        name: 'grid.width and grid.height',
        maximum: 1024,
        reason: 'Even reflection doubles each axis of the FFT grid.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/flow-cartogram/flow-cartogram-parameters.ts'
      },
      {
        name: 'positions.length',
        maximum: 1048576,
        reason: 'Bounds input positions and combined vertex and cell-center scratch storage.',
        source: 'modules/analysis/src/gpu-spatial-analysis/flow-cartogram/gpu-flow-cartogram.ts'
      },
      {
        name: 'edgeSubdivisionCount',
        maximum: 4,
        reason:
          'Each input edge supplies 1, 2 or 4 samples, including its start. This bounds moved geometry and BVH storage.',
        source: 'modules/analysis/src/gpu-spatial-analysis/flow-cartogram/gpu-flow-cartogram.ts'
      },
      {
        name: 'crossingCapacity',
        maximum: 1048576,
        reason: 'Bounds scanline crossing and radix-sort scratch storage.',
        source: 'modules/analysis/src/gpu-spatial-analysis/flow-cartogram/gpu-flow-cartogram.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 512,
        reason: 'Bounds adaptive time-step attempts and the graph plan per flow.',
        source: 'modules/analysis/src/gpu-spatial-analysis/flow-cartogram/gpu-flow-cartogram.ts'
      },
      {
        name: 'maximumCorrections',
        maximum: 5,
        reason: 'Bounds serial polygon rerasterizations and their additional flow plans.',
        source: 'modules/analysis/src/gpu-spatial-analysis/flow-cartogram/gpu-flow-cartogram.ts'
      }
    ]
  },
  GPUCartogramQualityReport: {
    tier: 'scale',
    limitation:
      'Uses corresponding planar regions. Shape scores sample cell centers, and crowded midpoint-grid cells can approach quadratic crossing work. The crossing pass excludes tangencies, collinear shared borders and containment.',
    limits: [
      {
        name: 'regions',
        maximum: 256,
        reason: 'Bounds regional reductions and raster planes.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/cartogram-quality/cartogram-quality-parameters.ts'
      },
      {
        name: 'vertices per geometry',
        maximum: 8192,
        reason: 'Bounds crossing bitset storage and keeps the pair count in uint32.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/cartogram-quality/cartogram-quality-parameters.ts'
      },
      {
        name: 'vertices per region',
        maximum: 1024,
        reason: 'Bounds moment and point-in-polygon walks.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/cartogram-quality/cartogram-quality-parameters.ts'
      },
      {
        name: 'shapeGridSize',
        maximum: 128,
        reason: 'Bounds cell-center sampling and packs two occupancy counts into one uint32.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/cartogram-quality/cartogram-quality-parameters.ts'
      },
      {
        name: 'shapeGridSize squared times total input vertices',
        maximum: 16777216,
        reason: 'Bounds point-in-polygon edge work.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/cartogram-quality/cartogram-quality-parameters.ts'
      },
      {
        name: 'topologyGridSize',
        maximum: 128,
        reason: 'Bounds cell offsets and uniform grid index scratch.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/cartogram-quality/cartogram-quality-parameters.ts'
      },
      {
        name: 'maximumCrossingPairs',
        maximum: 65536,
        reason: 'Bounds the retained crossing list while preserving the certified count.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/cartogram-quality/cartogram-quality-parameters.ts'
      },
      {
        name: 'maximumShapeShiftCells',
        maximum: 32,
        reason:
          'Bounds each axis of the optional integer shift search. The grid side minus one can impose a lower limit.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/cartogram-quality/cartogram-quality-parameters.ts'
      },
      {
        name: 'regionCount times shapeGridSize squared times shift window area',
        maximum: 16777216,
        reason: 'Bounds shifted-overlap work and scratch.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/cartogram-quality/cartogram-quality-parameters.ts'
      },
      {
        name: 'deformationGradients.length',
        maximum: 65536,
        reason: 'Bounds Tissot sample and reduction scratch.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/cartogram-quality/cartogram-quality-parameters.ts'
      }
    ]
  },
  GPUDorlingCartogram: {
    limitation:
      'Default neighborGrid auto selects the indexed route from 32,768 rows; device-binding bound, up to 1,073,741,822 rows. The largest plane is 16 times (rows + 1) bytes (8,388,607 rows at 128 MiB). Explicit neighborGrid false retains all-pairs. Heuristic relaxation does not guarantee overlap removal.',
    limits: [
      {
        name: 'rows (indexed)',
        maximum: 1073741822,
        reason: 'uint32 four-word addressing, further constrained by device storage bindings.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/dorling-cartogram/gpu-dorling-cartogram.ts'
      },
      {
        name: 'rows (all-pairs)',
        maximum: 65536,
        reason: 'Explicit exhaustive reference route.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/dorling-cartogram/gpu-dorling-cartogram.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 256,
        reason: 'Bounded unrolled relaxation schedule.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/dorling-cartogram/gpu-dorling-cartogram.ts'
      }
    ]
  },
  GPUIslandAttachment: {
    limitation:
      'Automatic scan/grid crossover is 4,096 rows; forced scan supports at most 65,535 rows. Grid requires rows * 16 <= 4,294,967,295 candidate slots and an admissible command schedule and device bindings. The arithmetic ceiling of 268,435,455 rows already fails scheduling; it is not an admitted grid maximum. Offer grid only when its plan fits.',
    limits: [
      {
        name: 'candidate slots (grid rows * 16)',
        maximum: 4294967295,
        reason:
          'Necessary uint32 candidate-addressing bound; command scheduling and device bindings must also fit.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-weights/gpu-island-attachment.ts'
      },
      {
        name: 'positions.length (scan)',
        maximum: 65535,
        reason: 'Explicit exhaustive scan reference.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-weights/gpu-island-attachment.ts'
      }
    ]
  },
  GPUFlowAggregation: {
    limitation:
      'Stable two-column pair ordering above 65,535 zones; device bindings constrain zones and pair capacity. Chunked GraphVectorView origins, destinations and aligned weights are supported; shared zone geometry remains resident.',
    limits: [
      {
        name: 'zoneCount',
        maximum: 4294967294,
        reason:
          'uint32 zone IDs reserve the invalid sentinel; terminal offsets and device bindings apply.',
        source: 'modules/analysis/src/gpu-network/flow-aggregation/flow-aggregation-pairs.ts'
      }
    ]
  },
  GPUNetworkCoarsening: {
    limitation:
      'Dense group outputs and scratch are device-binding bound; lexicographic superedge sorting removes the former packed group-key ceiling.',
    limits: [
      {
        name: 'groupCapacity',
        maximum: 429496729,
        reason:
          'Ten scratch words per group use uint32 addressing; device bindings impose lower limits.',
        source: 'modules/analysis/src/gpu-network/network-coarsening/gpu-network-coarsening.ts'
      }
    ]
  },
  GPUGeographicallyWeightedRegression: {
    limitation:
      'Indexed finite-support fits are device-binding bound up to 16,777,216 rows. Gaussian defaults remain exact through 1,048,576 rows; above that count auto uses cutoff 8 and publishes approximation. Explicit gaussianMode exact retains the dense indexed cap; planar compact support indexes automatically.',
    limits: [
      {
        name: 'indexedRows',
        maximum: 16777216,
        reason: 'Indexed row IDs, selection scratch and complete bindings must fit the device.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/geographically-weighted-regression-parameters.ts'
      },
      {
        name: 'denseIndexedRows',
        maximum: 1048576,
        reason:
          'Exact untruncated Gaussian and unindexed nonstationarity fits retain the historical dense envelope.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/geographically-weighted-regression-parameters.ts'
      },
      {
        name: 'denseRows',
        maximum: 65536,
        reason: 'GWR without a grid retains the exhaustive reference ceiling.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/geographically-weighted-regression-parameters.ts'
      }
    ]
  },
  GPUGeographicallyWeightedRegressionNonstationarityTest: {
    limitation:
      'Indexed finite-support fits are device-binding bound up to 16,777,216 rows. Gaussian defaults remain exact through 1,048,576 rows; above that count auto uses cutoff 8 and publishes approximation. Explicit gaussianMode exact retains the dense indexed cap; planar compact support indexes automatically.',
    limits: [
      {
        name: 'indexedRows',
        maximum: 16777216,
        reason: 'Indexed row IDs, selection scratch and complete bindings must fit the device.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/geographically-weighted-regression-parameters.ts'
      },
      {
        name: 'denseIndexedRows',
        maximum: 1048576,
        reason:
          'Exact untruncated Gaussian and unindexed nonstationarity fits retain the historical dense envelope.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/geographically-weighted-regression-parameters.ts'
      }
    ]
  },
  GPUInverseDistanceWeighting: {
    limitation:
      'Capacities through 64 use private top-k; larger maximumNeighborCount uses storage-backed selection in device-sized output-cell batches. Zero (default) selects radius-only interpolation. All sample, cell and scratch bindings must fit the device.',
    limits: [
      {
        name: 'maximumNeighborCount',
        maximum: 16777216,
        reason: 'Exact float32 k parameter; storage-backed top-k removes the private 64-slot cap.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-interpolation/gpu-inverse-distance-weighting.ts'
      }
    ]
  },
  GPUNearestFeatureJoin: {
    limitation:
      'Private top-k through 64 slots, storage-backed top-k above 64; total slots remain uint32-bounded and device storage bindings impose lower limits. Nearest-feature point queries and aligned outputs accept chunked GraphVectorView input; neighbors mode retains its own packed geometry and slot layout. Optional neighborRows are original feature rows before sourceIds remapping; they require disjoint neighborIds output. Wire neighborRows into GPUPairGather.neighbors.rows; neighborIds may contain caller identities.',
    limits: [
      {
        name: 'neighborCount/neighborCapacity',
        maximum: 2147483646,
        reason:
          'Signed-compatible storage-backed top-k slots; rows times slots and device bindings also constrain capacity.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-join/nearest-types.ts'
      }
    ]
  },
  GPUNearestFeatureWeights: {
    limitation:
      'Private top-k through 64 slots, storage-backed top-k above 64; total slots remain uint32-bounded and device storage bindings impose lower limits. Input neighborRows are feature row indices, never application-valued neighborIds.',
    limits: [
      {
        name: 'slotCapacity',
        maximum: 2147483646,
        reason:
          'Signed-compatible storage-backed top-k slots; rows times slots and device bindings also constrain capacity.',
        source: 'modules/analysis/src/gpu-spatial-analysis/spatial-join/nearest-types.ts'
      }
    ]
  },
  GPUPairGather: {
    limitation:
      'Dense neighbor input is neighbors.rows (original feature row indices), not neighbors.ids or application IDs. candidateOverflow reports inherited candidate-stage loss separately from final-capacity overflow. status.count is clamped to output capacity; optional status.matchedCount counts matched input rows. Supplied candidate loss requires an output candidateOverflow destination.'
  },
  GPURasterFractionalCategoricalStatistics: {
    limitation:
      'Default tiled sort merges category support before normalization; tuple tiles retain at most 1,048,576 rows each. Explicit mode exact retains the original full-sort reduction and caps. Device bindings and command budgets constrain all routes.',
    limits: [
      {
        name: 'tuples (tiled)',
        maximum: 4294967294,
        reason: 'uint32 tuple indices reserve a saturated count sentinel.',
        source:
          'modules/analysis/src/raster-analysis/gpu-raster-fractional-categorical-statistics.ts'
      },
      {
        name: 'zoneCount * (categoryCapacity + 1) (tiled)',
        maximum: 4294967294,
        reason:
          'zoneCount * (categoryCapacity + 1) includes the missing-category slot; uint32 group keys reserve the inactive sentinel. Dense outputs must also fit device bindings and the independent schedule budget.',
        source:
          'modules/analysis/src/raster-analysis/gpu-raster-fractional-categorical-statistics.ts'
      },
      {
        name: 'tuples (exact)',
        maximum: 1048576,
        reason: 'Explicit full-sort reference.',
        source:
          'modules/analysis/src/raster-analysis/gpu-raster-fractional-categorical-statistics.ts'
      },
      {
        name: 'zoneCount * (categoryCapacity + 1) (exact)',
        maximum: 65535,
        reason:
          'zoneCount * (categoryCapacity + 1) includes the missing-category slot in the explicit dense group reference; independent binding and schedule limits also apply.',
        source:
          'modules/analysis/src/raster-analysis/gpu-raster-fractional-categorical-statistics.ts'
      },
      {
        name: 'categoryCapacity',
        maximum: 65534,
        reason: 'Dense category scratch and per-zone winner scan.',
        source:
          'modules/analysis/src/raster-analysis/gpu-raster-fractional-categorical-statistics.ts'
      }
    ]
  },
  addBuildingTessellationRecipe: {
    tier: 'reference',
    limitation:
      'Local mode uses an adaptive candidate index and publishes fixed-stride convex polygon pieces of variable vertex count for bounded simple nonconvex or holed enclosures (at most 32 rings). Reference mode retains dissolved rings, 64 buildings and 128 samples. Device bindings and certification/overflow status still apply. Local mode publishes result.status.{count,requiredCount,overflow,candidateOverflow,invalidCount}. The default reference layout publishes result.outputs[i].status.{count,overflow,candidateOverflow,requiredRingCount} per building overlay. A caller-owned overlay may omit requiredRingCount and supply ringCount, uncertainCount and nodedSegmentRequiredCount. result.outputs[i].boundary.status.requiredCount is the selected boundary-edge requirement, not a geometry ring or feature requirement. Reference also publishes packed result.status.sampling and per-building result.status.complete.',
    limits: [
      {
        name: 'buildingCount (local)',
        maximum: 1000000,
        reason:
          'Indexed local cell representation; sample, candidate, vertex and device binding limits also apply.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/urban-morphology/building-tessellation-local.ts'
      },
      {
        name: 'buildingCount (reference)',
        maximum: 64,
        reason: 'Explicit global reference tessellation.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/urban-morphology/building-tessellation.ts'
      },
      {
        name: 'sampleCapacity (reference)',
        maximum: 128,
        reason: 'Reference private clipping support.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/urban-morphology/building-tessellation.ts'
      }
    ]
  },
  '@luma-contributors/analysis/gpu-network:addVisibilityGraphRecipe': {
    tier: 'reference',
    limitation:
      'CSR metrics use budgeted exact all-source calculations or deterministic sampled estimates. When pivotCount and pivotNodes are omitted, auto searches smaller feasible whole batches when all-source work fails lane divisibility, allocation or binding bytes, or the total recipe command budget of 32,768. Explicit pivotCount or pivotNodes is preserved and rejects infeasible work; explicit exact rejects when all-source work cannot fit. Use addVisibilityGraphRecipe.executionPlanner for the network-qualified recipe; the spatial recipe supplies adjacency only. Sampled maximum depth is a lower bound.'
  },
  '@luma-contributors/analysis/gpu-spatial-analysis:addVisibilityGraphRecipe': {
    tier: 'reference',
    limitation:
      'CSR mode provides visibility adjacency and degree only. Dense reference mode provides all-pairs metrics through 256 viewpoints. Network metrics for CSR are supplied by the separate gpu-network recipe.'
  },
  GPUFittingCoordinateEncoder: {
    limitation:
      'Aligned GraphVectorView coordinate, mask and encoded feature records support chunked rows; encoder parameters and frequencies remain shared.'
  },
  GPUCalendarBuckets: {
    limitation:
      'Aligned GraphVectorView timestamps, offsets, masks and calendar outputs support chunked rows; time-zone tables and parameters remain shared. Local day magnitude is at most 1,000,000,000; UTC offsets are within +/-1440 minutes or +/-86400 table seconds. Int64 offset addition must not overflow; invalid rows publish sentinels.'
  },
  GPUTimeWordsRelative: {
    limitation:
      'Aligned GraphVectorView timestamp and output rows support chunked input with a shared epoch and temporal context.'
  },
  GPUPeriodIndex: {
    limitation:
      'Aligned GraphVectorView timestamp or calendar columns, masks and period outputs support chunked rows; invalid counts merge across chunks.'
  },
  GPUCellPeriodKeys: {
    limitation:
      'Aligned GraphVectorView cell, period, mask and output key rows support chunked input.'
  },
  GPUClassAssignment: {
    limitation:
      'Aligned GraphVectorView observation, mask and output rows support chunked input; break tables remain shared.'
  },
  GPUAffineTransform: {
    limitation:
      'GraphVectorView vertices and aligned output support chunked input only without computed origins (origins: []); centroid and center origins retain the packed route.'
  },
  GPUDatumGridTransform: {
    limitation:
      'Aligned GraphVectorView positions, optional low parts and output rows support chunked input; the correction grid and sample mask remain packed and resident.'
  },
  GPUPointBuffer: {
    limitation:
      'GraphVectorView points and output offsets support chunked input; each fixed-size ring record stays whole.'
  },
  GPUCellGeometry: {
    limitation:
      'GraphVectorView cell rows and aligned output chunks are supported; complete fixed-stride geometry records stay within one chunk.'
  },
  GPUCellMeasures: {
    limitation:
      'GraphVectorView cell rows and aligned measure outputs support chunked input; complete edge-length records stay within one chunk.'
  },
  GPUCellGridPath: {
    limitation:
      'Supports H3, Quadbin and S2 paths, with exact integer S2 edge distance through level 30. Aligned chunked input retains complete fixed-stride output paths.',
    limits: [
      {
        name: 'S2 radius',
        maximum: 4294967294,
        reason: 'Reserves the undefined-distance sentinel.',
        source: 'modules/analysis/src/gpu-spatial-analysis/cell-topology/gpu-cell-grid-path.ts'
      }
    ]
  },
  GPUCellTopology: {
    limitation:
      'GraphVectorView cell rows, masks and aligned outputs support chunked input; complete fixed-stride topology records stay within one chunk.'
  },
  GPUH3CellIdentities: {
    limitation:
      'GraphVectorView cell rows and aligned identity output chunks are supported; all six directed-edge slots for a cell stay together.'
  },
  GPUS2CellHierarchy: {
    limitation:
      'GraphVectorView cell rows and aligned hierarchy outputs support chunked input; complete fixed-stride child records stay within one chunk.'
  },
  GPUS2CellMeasures: {
    limitation:
      'GraphVectorView cell rows and aligned measure and status outputs support chunked input.'
  },
  GPUHealpixPointToCell: {
    limitation:
      'Aligned GraphVectorView position, mask, cell and validity rows support chunked input.'
  },
  GPUGaussianPredictiveScores: {
    limitation:
      'Aligned GraphVectorView mean, variance, observation and score rows support chunked input.'
  },
  GPULineLocate: {
    limitation:
      'GraphVectorView event rows and aligned outputs support chunked queries; global line geometry, offsets and the shared line-prefix stage remain resident.'
  },
  GPULinearReferencing: {
    limitation:
      'GraphVectorView query rows and aligned output chunks are supported; global line geometry, offsets and the shared prefix/index stage remain resident.'
  },
  GPULocalRBF: {
    limitation:
      'GraphVectorView queries and aligned value/status outputs support chunked queries; shared samples and supplied candidate lists remain packed.'
  },
  GPUNaturalNeighbor: {
    limitation:
      'GraphVectorView queries, optional triangle seeds and aligned outputs support chunked queries; shared triangulation and observations remain packed.'
  },
  GPUSphericalConvexContains: {
    limitation:
      'Aligned GraphVectorView queries, polygon selectors and output rows support chunked queries; polygon geometry remains packed and shared.'
  },
  GPUSphericalPolygonContains: {
    limitation:
      'Aligned GraphVectorView queries, polygon selectors and output rows support chunked queries; polygon geometry remains packed and shared.'
  },
  GPUPointToCell: {
    limitation:
      'GraphVectorView positions, aligned masks and output rows support chunked input; cell parameters remain shared.'
  },
  GPUPointInPolygonJoin: {
    limitation:
      'Chunked queries keep global source order and shared polygon geometry. candidateTileCapacity bounds paged candidate scratch independently of the unchanged global candidateCapacity; global overflow/status semantics remain.'
  },
  GPUBufferSelection: {
    limitation:
      'GraphVectorView points, source IDs, masks and aligned distances support chunked queries; shared feature geometry remains resident and compact output retains global source-row order. output.nearestFeatureRows always contains original feature rows, independent of feature sourceIds. The matches compact port exposes candidateOverflow separately from final-capacity overflow; top-level diagnostics retain their documented meanings.'
  },
  GPURegionMask: {
    limitation:
      'GraphVectorView positions and aligned mask output support chunked point queries; region geometry remains shared.'
  },
  GPURegionStatistics: {
    limitation:
      'GraphVectorView point positions and value rows support chunked input; shared region geometry and compact global summaries remain resident.'
  },
  GPUPointDensity: {
    limitation:
      'Chunked positions and weights use fixed tile scratch for packed hexagon/masked routes, controlled by scratchTileSize. Shared grid outputs remain packed; fixed-point scale and counts span all chunks.'
  },
  GPUKernelDensity: {
    limitation:
      'Explicit method binned accepts aligned chunked positions and weights. Corrected-weight scalar scratch splits when a global binding cannot fit; split totals use fixed-point accumulation. Exact and auto retain packed indexed inputs, and shared grid outputs must fit.'
  },
  GPUBoundsFilter: {
    limitation:
      'Chunked feature bounds use chunk-local bit masks and global block-count scratch. Compact IDs retain global source-row order; output bindings and global block counts must fit the device.'
  },
  GPUZonalStatistics: {
    limitation:
      'GraphVectorView positions, values and weights support chunked input; sorted sums require packed views, so chunked inputs default to atomic sums. Global zone tables and shared geometry remain resident. The pointCount port counts assignments, while validCount counts assigned points with finite inputs.'
  },
  GPUCellAggregation: {
    limitation:
      'Aligned chunked inputs use fixed tile sorting scratch controlled by scratchTileSize. Aggregate padded tile rows are at most 4,294,967,295; packed global aggregate outputs remain device-binding bounded.',
    limits: [
      {
        name: 'aggregate padded tile rows',
        maximum: 4294967295,
        reason: 'Uint32 tile-union addressing.',
        source: 'modules/analysis/src/gpu-spatial-analysis/cell-aggregation/gpu-cell-aggregation.ts'
      }
    ]
  },
  GPUGroupStatistics: {
    limitation:
      'Reducible statistics use tiled scratch controlled by scratchTileSize. Compact tiled padded rows are at most 4,294,967,295; packed output and exact order-statistic scratch remain device-binding bounded.',
    limits: [
      {
        name: 'compact aggregate padded tile rows',
        maximum: 4294967295,
        reason: 'Uint32 tile-union addressing.',
        source: 'modules/analysis/src/dataframe-analysis/group-statistics/gpu-group-statistics.ts'
      }
    ]
  },
  GPUEnsembleFold: {
    tier: 'scale',
    limitation:
      'Requires aligned packed scenarios and ordered submissions on one queue. Fixed-point moment and histogram coverage independently control which results are available. State buffers must fit device storage bindings.',
    limits: [
      {
        name: 'maximumIterations',
        maximum: 65535,
        reason: 'Bounds accepted scenarios and keeps fixed-point accumulation exact.',
        source: 'modules/analysis/src/dataframe-analysis/ensemble-fold/ensemble-fold-parameters.ts'
      },
      {
        name: 'binCount',
        maximum: 64,
        reason: 'Bounds per-cell histogram storage and percentile scan work.',
        source: 'modules/analysis/src/dataframe-analysis/ensemble-fold/ensemble-fold-parameters.ts'
      },
      {
        name: 'thresholdCount',
        maximum: 16,
        reason: 'Bounds per-cell exceedance storage and comparisons.',
        source: 'modules/analysis/src/dataframe-analysis/ensemble-fold/ensemble-fold-parameters.ts'
      },
      {
        name: 'percentileParameters.length',
        maximum: 16,
        reason: 'Bounds per-cell percentile maps and finalization work.',
        source: 'modules/analysis/src/dataframe-analysis/ensemble-fold/ensemble-fold-parameters.ts'
      }
    ]
  },
  GPUEnsembleReliability: {
    tier: 'scale',
    limitation:
      'Packed member-major forecasts and observations must fit device storage bindings. Empirical CRPS work grows quadratically with memberCount. The rank test assumes independent cells and at least five expected observations per rank.',
    limits: [
      {
        name: 'memberCount',
        maximum: 128,
        reason: 'Bounds member-pair work in empirical CRPS.',
        source:
          'modules/analysis/src/dataframe-analysis/ensemble-reliability/ensemble-reliability-parameters.ts'
      },
      {
        name: 'cellCount',
        maximum: 1048576,
        reason: 'Bounds packed scratch storage and keeps count conversions exact.',
        source:
          'modules/analysis/src/dataframe-analysis/ensemble-reliability/ensemble-reliability-parameters.ts'
      },
      {
        name: 'spreadBinCount and probabilityBinCount',
        maximum: 64,
        reason: 'Bounds diagram size and the significant bits sorted for bin reductions.',
        source:
          'modules/analysis/src/dataframe-analysis/ensemble-reliability/ensemble-reliability-parameters.ts'
      },
      {
        name: 'absolute forecast or observation value',
        maximum: 1125899906842624,
        reason: 'Bounds signed accumulation and keeps member differences within float32.',
        source:
          'modules/analysis/src/dataframe-analysis/ensemble-reliability/ensemble-reliability-parameters.ts'
      }
    ]
  },
  GPUColumnQuantiles: {
    limitation:
      'GraphVectorView values and aligned masks support chunked input; histogram ranks merge across chunks. Rational probabilities without filter outputs allow up to 2,147,483,647 logical rows; float32 filter/rank routes retain 16,777,216.'
  },
  GPUClassBreaks: {
    limitation:
      'GraphVectorView values and aligned masks support chunked classification for compiled methods excluding maximum-breaks. Exact and monotone natural-breaks remain packed-only. Inclusive source-row bounds when natural-breaks is compiled: exact materialized 1,024, exact recompute 8,192, monotone 262,144; masked/missing rows count. Storage/mode compatibility is validated separately. Global reductions, moment scratch, device bindings and command budgets also apply.',
    limits: [
      {
        name: 'source rows (natural-breaks exact materialized)',
        maximum: 1024,
        reason:
          'Inclusive source-row bound when natural-breaks is compiled with exact materialized storage.',
        source:
          'modules/analysis/src/dataframe-analysis/column-classification/natural-breaks-limits.ts'
      },
      {
        name: 'source rows (natural-breaks exact recompute)',
        maximum: 8192,
        reason:
          'Inclusive source-row bound when natural-breaks is compiled with exact recomputed storage.',
        source:
          'modules/analysis/src/dataframe-analysis/column-classification/natural-breaks-limits.ts'
      },
      {
        name: 'source rows (natural-breaks monotone)',
        maximum: 262144,
        reason: 'Inclusive source-row bound when natural-breaks is compiled in monotone mode.',
        source:
          'modules/analysis/src/dataframe-analysis/column-classification/natural-breaks-limits.ts'
      }
    ]
  },
  GPUTransitionMatrix: {
    limitation:
      'Up to 65,535 classes subject to dense matrix and device binding limits; transition diagnostics retain 64 classes.',
    limits: [
      {
        name: 'classCount',
        maximum: 65535,
        reason: 'Dense matrix addressing and device bindings bound the class count.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/distribution-dynamics/gpu-transition-matrix.ts'
      }
    ]
  },
  GPUSpatialInteraction: {
    limitation:
      'Dense routes retain 4,096 pairs and 128 groups. Sparse doubly constrained balancing accepts explicit pair tables, subject to device bindings and the command-node budget; incomplete balancing is reported.'
  },
  GPUColumnProfile: {
    limitation:
      'Chunked GraphVectorView columns support up to 4,294,967,295 logical rows, subject to device bindings. Counts are uint32; float32 statistical fields remain rounded.',
    limits: [
      {
        name: 'rows',
        maximum: 4294967295,
        reason:
          'Uint32 addressing; actual device storage bindings and backing allocations impose lower limits.',
        source: 'modules/analysis/src/dataframe-analysis/column-profile/gpu-column-profile.ts'
      }
    ]
  },
  GPUVariableStandardization: {
    limitation:
      'Chunked GraphVectorView columns support up to 4,294,967,295 logical rows, subject to device bindings. Counts are uint32; float32 statistical fields remain rounded.',
    limits: [
      {
        name: 'rows',
        maximum: 4294967295,
        reason:
          'Uint32 addressing; actual device storage bindings and backing allocations impose lower limits.',
        source:
          'modules/analysis/src/dataframe-analysis/variable-standardization/gpu-variable-standardization.ts'
      }
    ]
  },
  GPUCellCompaction: {
    limitation:
      'Supports H3, Quadbin and S2. S2 levels are 0–30; compaction expansion depth is at most 15. S2 covering uses level-15 center containment, rather than exact polygon intersection.',
    limits: [
      {
        name: 'S2 expansion depth',
        maximum: 15,
        reason: 'Bounds descendant expansion.',
        source: 'modules/analysis/src/gpu-spatial-analysis/cell-topology/gpu-cell-compaction.ts'
      },
      {
        name: 'S2 level',
        maximum: 30,
        reason: 'S2 uint64 cell layout.',
        source: 'modules/analysis/src/gpu-spatial-analysis/cell-topology/gpu-cell-compaction.ts'
      }
    ]
  },
  GPUCellCover: {
    limitation:
      'Supports H3, Quadbin and S2. S2 center containment refines only through level 15; it is not exact spherical polygon intersection.',
    limits: [
      {
        name: 'S2 feature count',
        maximum: 715827882,
        reason: 'Six initial faces per feature.',
        source: 'modules/analysis/src/gpu-spatial-analysis/cell-cover/gpu-cell-cover.ts'
      },
      {
        name: 'S2 frontier count',
        maximum: 1073741823,
        reason: 'Four-word frontier records.',
        source: 'modules/analysis/src/gpu-spatial-analysis/cell-cover/gpu-cell-cover.ts'
      },
      {
        name: 'S2 level',
        maximum: 15,
        reason: 'Bounded center-containment refinement.',
        source: 'modules/analysis/src/gpu-spatial-analysis/cell-cover/gpu-cell-cover.ts'
      }
    ]
  },
  GPUCellSetOutline: {
    limitation:
      'Supports H3, Quadbin and S2 outlines; S2 levels are 0–30. Fine-level geometry remains float32 and device/uint32 output bounds apply.'
  },
  GPUMapMatching: {
    limitation:
      'Map-matching row capacity is min(floor(bindingBytes / 12), 16,777,215). Optional status ports report validity, candidate overflow and iteration limits separately.',
    limits: [
      {
        name: 'rows',
        maximum: 16777215,
        reason: 'Float32 row identities and the three-word binding envelope.',
        source: 'modules/analysis/src/gpu-network/map-matching/gpu-map-matching.ts'
      }
    ]
  },
  GPURasterStandardizedIndex: {
    limitation:
      'Evaluation sliceCount and chunkSliceCount support 16,777,216; per-cell fitting limits and device bindings still apply. Complete cell time-series records may be chunked.',
    limits: [
      {
        name: 'chunkSliceCount',
        maximum: 16777216,
        reason: 'Exact float32 slice ranks; actual device bindings also apply.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-standardized-index.ts'
      },
      {
        name: 'sliceCount',
        maximum: 16777216,
        reason: 'Exact float32 slice ranks; actual device bindings also apply.',
        source:
          'modules/analysis/src/raster-analysis/raster-time-series/gpu-raster-standardized-index.ts'
      }
    ]
  },
  GPUSeeminglyUnrelatedRegression: {
    limitation:
      'Tiled moments and reductions support 16,777,216 total rows, subject to device bindings. Panel period count is bounded by the total row count.',
    limits: [
      {
        name: 'rows',
        maximum: 16777216,
        reason: 'Tiled reductions; float32 count envelope.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-seemingly-unrelated-regression.ts'
      }
    ]
  },
  GPUSpatialPanelErrorMaximumLikelihood: {
    limitation:
      'Tiled moments and reductions support 16,777,216 total rows, subject to device bindings. Panel period count is bounded by the total row count.',
    limits: [
      {
        name: 'periodCount',
        maximum: 16777216,
        reason: 'Total rows must also be at most 16,777,216.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-spatial-panel-error-maximum-likelihood.ts'
      },
      {
        name: 'rows',
        maximum: 16777216,
        reason: 'Tiled reductions; float32 count envelope.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-regression/gpu-spatial-panel-error-maximum-likelihood.ts'
      }
    ]
  },
  GPUEnsembleScores: {
    limitation:
      'Variogram pair count is at most 2,147,483,647 to prevent flattened-index overflow; all score inputs and outputs remain device-binding bounded.',
    limits: [
      {
        name: 'variogramPairCount',
        maximum: 2147483647,
        reason: 'Flattened pair addressing.',
        source: 'modules/analysis/src/gpu-spatial-analysis/scoring-rules/gpu-ensemble-scores.ts'
      }
    ]
  },
  GPUTerrainTiledFlow: {
    tier: 'scale',
    limitation:
      'execution auto selects resident or bounded D8 tile/boundary reconciliation; explicit tiled requires D8 and resident retains the reference route. Tiled D8 keeps maximum-tile scratch plus a coarse boundary forest; caller inputs/outputs remain resident. Resident domains contain at most 536,870,911 cells; tiled D8 domains at most 4,294,967,295 cells. Each owned tile and the total coarse boundary contain at most 536,870,911 cells; each axis is at most 2,147,483,646. Owned rectangles must be disjoint and cover the domain. Scratch and caller views must fit device bindings; no host paging or branching reconciliation.',
    limits: [
      {
        name: 'estimatedCommandNodeCount',
        maximum: 32768,
        reason: 'Bounded graph expansion.',
        source: 'modules/analysis/src/gpu-terrain/terrain-processing/gpu-terrain-tiled-flow.ts'
      },
      {
        name: 'grid cell count (resident)',
        maximum: 536870911,
        reason: 'Eight fraction words per cell require uint32 addressing.',
        source: 'modules/analysis/src/gpu-terrain/terrain-processing/gpu-terrain-tiled-flow.ts'
      },
      {
        name: 'grid cell count (tiled D8)',
        maximum: 4294967295,
        reason:
          'Uint32 global cell addressing; tile, boundary, command and device limits also apply.',
        source: 'modules/analysis/src/gpu-terrain/terrain-processing/gpu-terrain-tiled-flow.ts'
      },
      {
        name: 'owned cells per tile and total coarse boundary cells (tiled D8)',
        maximum: 536870911,
        reason:
          'Eight uint32 tour-sum words per forest cell; device bindings can impose lower bounds.',
        source: 'modules/analysis/src/gpu-terrain/terrain-processing/terrain-tiled-plan.ts'
      }
    ]
  },
  GPUTerrainBranchingFlow: {
    limitation:
      'Branching flow remains resident and is bounded by 32,768 command nodes and actual device bindings.',
    limits: [
      {
        name: 'estimatedCommandNodeCount',
        maximum: 32768,
        reason: 'Bounded graph expansion.',
        source: 'modules/analysis/src/gpu-terrain/terrain-processing/gpu-terrain-branching-flow.ts'
      }
    ]
  },
  GPUTrajectoryEncounters: {
    limitation:
      'Candidate capacities reserve a strictly higher saturated-count sentinel; device bindings usually impose much lower limits.',
    limits: [
      {
        name: 'hitCapacity',
        maximum: 4294967294,
        reason: 'Reserves 0xffffffff as the saturated overflow sentinel.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/trajectory-encounters/gpu-trajectory-encounters.ts'
      }
    ]
  },
  GPUTrajectoryClosestApproach: {
    limitation:
      'Candidate capacities reserve a strictly higher saturated-count sentinel; device bindings usually impose much lower limits.',
    limits: [
      {
        name: 'hitCapacity',
        maximum: 4294967294,
        reason: 'Reserves 0xffffffff as the saturated overflow sentinel.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/trajectory-encounters/gpu-trajectory-closest-approach.ts'
      },
      {
        name: 'entryCapacity',
        maximum: 4294967294,
        reason: 'Reserves 0xffffffff as the saturated overflow sentinel.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/trajectory-encounters/gpu-trajectory-closest-approach.ts'
      }
    ]
  },
  GPUZoneEvents: {
    limitation:
      'Candidate capacities reserve a strictly higher saturated-count sentinel; device bindings usually impose much lower limits.',
    limits: [
      {
        name: 'candidateCapacity',
        maximum: 4294967294,
        reason: 'Reserves 0xffffffff as the saturated overflow sentinel.',
        source: 'modules/analysis/src/gpu-spatial-analysis/trajectory-zones/gpu-zone-events.ts'
      }
    ]
  },
  GPUTrackSimilarity: {
    limitation:
      'invalidPair also reports invalid track ranges and densification overflow; an invalid pair must not be interpreted as a valid similarity.'
  },
  GPUSpaceTimeHawkes: {
    limitation:
      'On GPU, squared initialSpatialStandardDeviation must be finite normal float32 and at least 2^-126. The CPU reference retains its wider variance domain.'
  },
  GPURoseStatistic: {
    limitation:
      'Supports radians/degrees and positive-x counterclockwise or positive-y clockwise conventions. Rows and group validation retain uint32; groupCount times summary stride and binCount must each fit uint32 and device bindings.',
    limits: [
      {
        name: 'output elements',
        maximum: 4294967295,
        reason: 'Uint32 output addressing.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/geographic-distribution/gpu-rose-statistic.ts'
      },
      {
        name: 'groupCount',
        maximum: 4294967295,
        reason: 'Also bounded by groupCount times summary stride and circular.binCount.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/geographic-distribution/gpu-rose-statistic.ts'
      },
      {
        name: 'rows',
        maximum: 4294967295,
        reason: 'Uint32 input indexing.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/geographic-distribution/gpu-rose-statistic.ts'
      }
    ]
  },
  GPUArealInterpolation: {
    limitation:
      'targetZoneCount times categories.categoryCount is at most 4,294,967,294, reserving the final scan sentinel; device bindings impose lower limits.',
    limits: [
      {
        name: 'targetZoneCount * categories.categoryCount',
        maximum: 4294967294,
        reason: 'Reserves the final category-share scan sentinel.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/areal-interpolation/gpu-areal-interpolation.ts'
      }
    ]
  },
  GPUPointCloudHeight: {
    limitation:
      'Height queries and aligned outputs accept chunked GraphVectorView input. Height sampling settings are runtime inputs; grid axes and float32 support bounds are validated at construction.'
  },
  GPUSpatialPredicateJoin: {
    limitation:
      'candidateTileCapacity bounds paged candidate scratch independently of the unchanged global candidateCapacity. Final pairs and weights remain globally capacity bounded; inspect candidate and output overflow separately.'
  },
  GPUDotDensity: {
    limits: [
      {
        name: 'normalized feature count',
        maximum: 16777215,
        reason: 'Bounds the 256-invocation per-feature normalization dispatch.',
        source: 'modules/analysis/src/gpu-spatial-analysis/dot-density/gpu-dot-density.ts'
      }
    ]
  },
  GPUConstrainedDelaunayTriangulation: {
    limits: [
      {
        name: 'triangleCount (parallel)',
        maximum: 1431655765,
        reason: 'Three-word half-edge records.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/polygon-triangulation/gpu-constrained-delaunay-triangulation.ts'
      },
      {
        name: 'polygonCount (parallel)',
        maximum: 536870911,
        reason: 'Eight-word records.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/polygon-triangulation/gpu-constrained-delaunay-triangulation.ts'
      },
      {
        name: 'maximumFlips (serial)',
        maximum: 4294967294,
        reason: 'Reserves a final verification increment.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/polygon-triangulation/gpu-constrained-delaunay-triangulation.ts'
      }
    ]
  },
  GPUDelaunayTessellation: {
    limits: [
      {
        name: 'output triangle count',
        maximum: 1431655765,
        reason: 'Three-word output records.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/delaunay-tessellation/gpu-delaunay-tessellation.ts'
      },
      {
        name: 'scratch triangle count',
        maximum: 1073741823,
        reason: 'Four-word scratch records.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/delaunay-tessellation/gpu-delaunay-tessellation.ts'
      }
    ]
  },
  GPUConcaveHull: {
    limits: [
      {
        name: 'triangle reservation',
        maximum: 715827882,
        reason: 'Six boundary words per triangle.',
        source: 'modules/analysis/src/gpu-spatial-analysis/concave-hull/gpu-concave-hull.ts'
      }
    ]
  },
  GPUGroupConcaveHull: {
    limits: [
      {
        name: 'triangle reservation',
        maximum: 715827882,
        reason: 'Six boundary words per triangle; total reservation must also fit device bindings.',
        source: 'modules/analysis/src/gpu-spatial-analysis/concave-hull/gpu-concave-hull.ts'
      }
    ],
    limitation:
      'For n input positions, T=max(0,2*n-5). Fixed layout reserves groupCount*T triangles and three edges per triangle; packed layout reserves T triangles total and three edges per triangle, with separate compact lists and groupCount triangle/edge offset/count rows. Both layouts require groupCount convergence rows and suppress nonconverged groups. Packed count/requiredCount count boundary edges; overflow is zero with the required full reservation.'
  },
  GPUVoronoiDiagram: {
    limits: [
      {
        name: 'segmentCount',
        maximum: 1073741823,
        reason: 'Four endpoint words per segment.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/delaunay-tessellation/gpu-voronoi-diagram.ts'
      },
      {
        name: 'triangleCount',
        maximum: 357913941,
        reason: 'Twelve candidate endpoint words per triangle.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/delaunay-tessellation/gpu-voronoi-diagram.ts'
      }
    ]
  },
  GPULabelPoint: {
    limits: [
      {
        name: 'gridSize',
        maximum: 65535,
        reason: 'Squared uint32 cell indices.',
        source: 'modules/analysis/src/gpu-spatial-analysis/label-point/gpu-label-point.ts'
      },
      {
        name: 'featureCount',
        maximum: 67108863,
        reason: '64-lane feature dispatch.',
        source: 'modules/analysis/src/gpu-spatial-analysis/label-point/gpu-label-point.ts'
      }
    ]
  },
  GPUWindingNumber: {
    tier: 'reference',
    limitation:
      'Exhaustively sums processed primitives in fixed order. Winding and threshold comparisons use float32, and a short tile budget publishes a provisional result.',
    limits: [
      {
        name: 'GPU_WINDING_NUMBER_MAXIMUM_QUERY_COUNT',
        maximum: 65536,
        reason: 'Bounds accumulation storage and independent query threads per dispatch.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/winding-number/winding-number-parameters.ts'
      },
      {
        name: 'GPU_WINDING_NUMBER_MAXIMUM_PRIMITIVE_COUNT',
        maximum: 16384,
        reason: 'Bounds the exhaustive triangle or ring edge traversal.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/winding-number/winding-number-parameters.ts'
      },
      {
        name: 'GPU_WINDING_NUMBER_MAXIMUM_MESH_POSITION_COUNT',
        maximum: 1048576,
        reason: 'Caps the indexed mesh position storage binding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/winding-number/winding-number-parameters.ts'
      },
      {
        name: 'GPU_WINDING_NUMBER_MAXIMUM_TILE_BUDGET',
        maximum: 256,
        reason: 'Bounds the number of ordered dispatches.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/winding-number/winding-number-parameters.ts'
      }
    ]
  },
  GPUCapacityConstrainedAllocation: {
    tier: 'scale',
    limitation:
      'Assigns each demand row as an indivisible mass. A target tolerance can be infeasible, and the update budget can expire before the last diagram reaches it.',
    limits: [
      {
        name: 'GPU_CAPACITY_ALLOCATION_MAXIMUM_POINT_COUNT',
        maximum: 262144,
        reason: 'Bounds per-diagram scoring and grouped mass reduction storage.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/capacity-allocation/capacity-allocation-parameters.ts'
      },
      {
        name: 'GPU_CAPACITY_ALLOCATION_MAXIMUM_FACILITY_COUNT',
        maximum: 64,
        reason: 'Bounds the exhaustive site walk per demand point and the dense status pass.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/capacity-allocation/capacity-allocation-parameters.ts'
      },
      {
        name: 'GPU_CAPACITY_ALLOCATION_MAXIMUM_ITERATIONS',
        maximum: 128,
        reason: 'Bounds the number of unrolled dual updates.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/capacity-allocation/capacity-allocation-parameters.ts'
      }
    ]
  },
  GPULabelConflictGraph: {
    tier: 'scale',
    limitation:
      'Indexes up to four cells per box axis inside the signed cell range. Valid boxes outside safe hash coverage use exact pair comparisons. Dense cells and fallback rows can require quadratic work.',
    limits: [
      {
        name: 'GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_CANDIDATE_COUNT',
        maximum: 16384,
        reason: 'Keeps the worst-case indexed pair traversal within uint32.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/label-conflict-graph/label-conflict-graph-parameters.ts'
      },
      {
        name: 'GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_PAIRS',
        maximum: 1048576,
        reason: 'Bounds directed-edge sort scratch and retained pair storage.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/label-conflict-graph/label-conflict-graph-parameters.ts'
      }
    ]
  },
  GPUPointLabelPlacement: {
    tier: 'scale',
    limitation:
      'Uses caller-measured axis-aligned boxes in one planar frame. Box extents must fit one grid cell. Capacity, iteration or precision limits can prevent an exact greedy result.',
    limits: [
      {
        name: 'anchors.length',
        maximum: 131072,
        reason: 'Bounds storage for up to eight float32x4 candidates per anchor.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/label-placement/label-placement-limits.ts'
      },
      {
        name: 'obstacleBoxes.length',
        maximum: 131072,
        reason: 'Obstacle boxes share candidate and index bindings.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/label-placement/label-placement-limits.ts'
      },
      {
        name: 'candidatePositions.length',
        maximum: 8,
        reason: 'Uses an ordered subset of eight fixed compass positions.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/label-placement/gpu-point-label-placement.ts'
      },
      {
        name: 'gridSize',
        maximum: 256,
        reason: 'Bounds indexed cell offsets on each axis of the square grid.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/label-placement/label-placement-limits.ts'
      },
      {
        name: 'maximumCellOccupancy',
        maximum: 256,
        reason: 'Bounds each local walk over candidate and obstacle boxes.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/label-placement/label-placement-limits.ts'
      },
      {
        name: 'maximumRounds',
        maximum: 256,
        reason: 'Each priority round adds a fixed sequence of graph passes.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/label-placement/label-placement-limits.ts'
      }
    ]
  },
  GPUFeatureDisplacement: {
    tier: 'scale',
    limitation:
      'Uses a native planar metric and linearizes the initial conflicts. Caps and regularization can leave conflicts unresolved. Candidate overflow or a proposal that creates or worsens a conflict retains the original layout.',
    limits: [
      {
        name: 'MAXIMUM_GPU_FEATURE_DISPLACEMENT_ROWS',
        maximum: 1048576,
        reason:
          'Bounds the row dispatches and candidate scratch. Device binding limits also apply.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/feature-displacement/gpu-feature-displacement.ts'
      },
      {
        name: 'candidateCapacity',
        maximum: 256,
        reason: 'Bounds each nine-bucket neighborhood and the per-row candidate storage.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/feature-displacement/gpu-feature-displacement.ts'
      },
      {
        name: 'gridSide',
        maximum: 512,
        reason: 'Bounds the square periodic bucket grid allocation.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/feature-displacement/gpu-feature-displacement.ts'
      },
      {
        name: 'maximumIterations',
        maximum: 256,
        reason: 'Bounds the number of ordered Jacobi dispatches.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/feature-displacement/gpu-feature-displacement.ts'
      }
    ]
  },
  GPUShapeDescriptors: {
    limits: [
      {
        name: 'moment tile count',
        maximum: 4294967295,
        reason: 'Uint32 tile offsets.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/shape-descriptors/gpu-shape-descriptors.ts'
      }
    ]
  },
  GPUSegmentSnap: {
    limitation:
      'Default grid search reuses candidate scratch in batches of at most 256 lines, with candidateCapacity default 1,024. Overflow uses bounded exhaustive fallback or reports incomplete geometry; candidateOverflowPolicy incomplete disables fallback. Explicit brute-force and fallback work are bounded by 16,777,216.',
    limits: [
      {
        name: 'exhaustive work',
        maximum: 16777216,
        reason: 'Bounds (positions + lines) times (references + 1)^3.',
        source: 'modules/analysis/src/gpu-spatial-analysis/geometry-refinement/gpu-segment-snap.ts'
      },
      {
        name: 'candidateCapacity',
        maximum: 4294967290,
        reason: 'Reserves batch headers.',
        source: 'modules/analysis/src/gpu-spatial-analysis/geometry-refinement/gpu-segment-snap.ts'
      }
    ]
  },
  GPUPolygonOverlay: {
    limitation:
      'Optional featureSources publishes representative retained-boundary source row, operand and mixed flag; it does not enumerate all input contributors. Tolerance is at most 2^127 and positive shader values must survive float32 conversion.',
    limits: [
      {
        name: 'tolerance',
        maximum: 2 ** 127,
        reason: 'Bounds float32 tolerance arithmetic.',
        source: 'modules/analysis/src/gpu-spatial-analysis/polygon-overlay/gpu-polygon-overlay.ts'
      }
    ]
  },
  GPUBufferSurface: {
    limitation:
      'Optional featureSources publishes representative retained-boundary source row, operand and mixed flag; it does not enumerate all input contributors. Tolerance is at most 2^127 and positive shader values must survive float32 conversion.',
    limits: [
      {
        name: 'tolerance',
        maximum: 2 ** 127,
        reason: 'Bounds float32 tolerance arithmetic.',
        source: 'modules/analysis/src/gpu-spatial-analysis/polygon-buffer/gpu-buffer-surface.ts'
      }
    ]
  },
  GPUSegmentRingAssembly: {
    limitation:
      "Optional polygons.shellGroups holds each polygon's shell input group. vertexTolerance must round to positive finite float32 (at least 2^-149); caller and scratch bindings are checked before graph declarations."
  },
  GPUOutlineGeometry: {
    limitation:
      'Compact output layouts are opt-in; offsets and counts describe only emitted geometry. Position addressing is at most 2,147,483,647 and candidate/fragment word counts must fit uint32.',
    limits: [
      {
        name: 'position address count',
        maximum: 2147483647,
        reason: 'Two-component uint32 position addressing.',
        source: 'modules/analysis/src/gpu-spatial-analysis/outline-geometry/gpu-outline-geometry.ts'
      }
    ]
  },
  GPUOffsetCurve: {
    limitation:
      "Compact output layouts are opt-in; offsets and counts describe only emitted geometry. The status port (count, overflow, vertex counts) exists only with `output.layout: 'compact'`; the default fixed-stride layout has none. Position addressing is at most 2,147,483,647 and candidate/fragment word counts must fit uint32.",
    limits: [
      {
        name: 'position address count',
        maximum: 2147483647,
        reason: 'Two-component uint32 position addressing.',
        source: 'modules/analysis/src/gpu-spatial-analysis/outline-geometry/gpu-offset-curve.ts'
      }
    ]
  },
  GPULineSmooth: {
    limitation:
      'Optional source-row and source-chainage metadata follows the emitted vertices. Metadata rows are at most 1,073,741,823 and position addresses at most 2,147,483,647.',
    limits: [
      {
        name: 'position address count',
        maximum: 2147483647,
        reason: 'Two-component uint32 position addressing.',
        source: 'modules/analysis/src/gpu-spatial-analysis/line-segmentize/gpu-line-smooth.ts'
      },
      {
        name: 'metadata rows',
        maximum: 1073741823,
        reason: 'Four-word metadata addressing.',
        source: 'modules/analysis/src/gpu-spatial-analysis/line-segmentize/gpu-line-smooth.ts'
      }
    ]
  },
  GPULocalMoran: {
    limitation:
      'Rows are uint32/binding bounded up to 4,294,963,199. Fixed moment counts use extended exact uint32 encoding through 4,294,967,295; float32 statistics remain rounded.',
    limits: [
      {
        name: 'fixedCount',
        maximum: 4294967295,
        reason: 'Extended integer count-word encoding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-local-moran.ts'
      },
      {
        name: 'rows (scalable)',
        maximum: 4294963199,
        reason: 'Uint32 count/index arithmetic reserves 4,096 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-local-moran.ts'
      }
    ]
  },
  GPULocalGeary: {
    limitation:
      'Scalable rows are bounded by 4,294,963,199 and device bindings. Integer count outputs preserve exact populations; float32 statistics remain rounded. Global statistics and descriptive multivariate Geary default to tiled reductions, with explicit mode reference retaining its prior limits.',
    limits: [
      {
        name: 'rows (scalable)',
        maximum: 4294963199,
        reason: 'Uint32 count/index arithmetic reserves 4,096 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-additional-spatial-statistics.ts'
      }
    ]
  },
  GPUHotSpotAnalysis: {
    limitation:
      'Scalable rows are bounded by 4,294,963,199 and device bindings. Integer count outputs preserve exact populations; float32 statistics remain rounded. Global statistics and descriptive multivariate Geary default to tiled reductions, with explicit mode reference retaining its prior limits.',
    limits: [
      {
        name: 'rows (scalable)',
        maximum: 4294963199,
        reason: 'Uint32 count/index arithmetic reserves 4,096 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-hot-spot-analysis.ts'
      }
    ]
  },
  GPUSpatialPearson: {
    limitation:
      'Scalable rows are bounded by 4,294,963,199 and device bindings. Integer count outputs preserve exact populations; float32 statistics remain rounded. Global statistics and descriptive multivariate Geary default to tiled reductions, with explicit mode reference retaining its prior limits.',
    limits: [
      {
        name: 'rows (scalable)',
        maximum: 4294963199,
        reason: 'Uint32 count/index arithmetic reserves 4,096 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-additional-spatial-statistics.ts'
      }
    ]
  },
  GPUGammaStatistic: {
    limitation:
      'Scalable rows are bounded by 4,294,963,199 and device bindings. Integer count outputs preserve exact populations; float32 statistics remain rounded. Global statistics and descriptive multivariate Geary default to tiled reductions, with explicit mode reference retaining its prior limits.',
    limits: [
      {
        name: 'rows (scalable)',
        maximum: 4294963199,
        reason: 'Uint32 count/index arithmetic reserves 4,096 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-additional-spatial-statistics.ts'
      }
    ]
  },
  GPUGlobalPermutationTest: {
    limitation:
      'Scalable rows are bounded by 4,294,963,199 and device bindings. Integer count outputs preserve exact populations; float32 statistics remain rounded. Global statistics and descriptive multivariate Geary default to tiled reductions, with explicit mode reference retaining its prior limits.',
    limits: [
      {
        name: 'rows (scalable)',
        maximum: 4294963199,
        reason: 'Uint32 count/index arithmetic reserves 4,096 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/permutation-inference/gpu-global-permutation-test.ts'
      }
    ]
  },
  GPULocalPermutationTest: {
    limitation:
      'Scalable rows are bounded by 4,294,963,199 and device bindings. Integer count outputs preserve exact populations; float32 statistics remain rounded. Global statistics and descriptive multivariate Geary default to tiled reductions, with explicit mode reference retaining its prior limits. The complete word certifies every eligible row in a nonempty, failure-free analysis. The ineligibleCount word counts analysis rows untested by design.',
    limits: [
      {
        name: 'rows (scalable)',
        maximum: 4294963199,
        reason: 'Uint32 count/index arithmetic reserves 4,096 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/permutation-inference/gpu-local-permutation-test.ts'
      }
    ]
  },
  GPUGlobalSpatialStatistics: {
    limitation:
      "Default tiled reductions support analytic Moran, Geary, General G, bivariate Moran and join counts. Exact uint32 population, island and black counts accompany float32 statistics. Reference mode retains its prior limits; all bindings must fit. A supplied requiredCount needs the producer's final overflow flag. Stopping and unresolved-work ports require a verified complete CSR without those views. Bind root overflow and candidateOverflow as one-row uint32 views.",
    limits: [
      {
        name: 'aggregate slots',
        maximum: 2147483647,
        reason: 'Bounds doubled binary symmetry counts.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/global-spatial-statistics/gpu-global-spatial-statistics.ts'
      },
      {
        name: 'rows (scalable)',
        maximum: 4294963199,
        reason: 'Uint32 count/index arithmetic reserves 4,096 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/global-spatial-statistics/gpu-global-spatial-statistics.ts'
      }
    ]
  },
  GPULocalSpatialHeteroscedasticity: {
    limitation:
      'Scalable rows are bounded by 4,294,963,199 and device bindings. Integer count outputs preserve exact populations; float32 statistics remain rounded. Global statistics and descriptive multivariate Geary default to tiled reductions, with explicit mode reference retaining its prior limits.',
    limits: [
      {
        name: 'rows (scalable)',
        maximum: 4294963199,
        reason: 'Uint32 count/index arithmetic reserves 4,096 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-local-variability.ts'
      }
    ]
  },
  GPUMultivariateLocalGeary: {
    limitation:
      'Scalable rows are bounded by 4,294,963,199 and device bindings. Integer count outputs preserve exact populations; float32 statistics remain rounded. Global statistics and descriptive multivariate Geary default to tiled reductions, with explicit mode reference retaining its prior limits.',
    limits: [
      {
        name: 'rows (scalable)',
        maximum: 4294963199,
        reason: 'Uint32 count/index arithmetic reserves 4,096 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/spatial-autocorrelation/gpu-local-variability.ts'
      }
    ]
  },
  GPUMultipleTestingAdjustment: {
    limitation:
      'Exact integer ranks support at most 2,147,483,648 rows, subject to published sort and device bindings.',
    limits: [
      {
        name: 'rows',
        maximum: 2147483648,
        reason: 'Published sort ceiling; exclusive implementation bound is 2^31 + 1.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/multiple-testing/gpu-multiple-testing-adjustment.ts'
      }
    ]
  },
  GPUNetworkCentralityScheduleStep: {
    limitation:
      'Reusable fixed-lane pivot batches accumulate GPU-resident node/edge totals. First submission requires reset nonzero; pad the last batch with 0xffffffff. Keep the original sample-count scale and retain per-pivot outputs before the next submission. Each batch still must converge within its round budget.'
  },
  GPUKeyLookup: {
    limitation:
      'Lookup supports exact finite-value count-distinct. Right rows are at most 2,147,483,648, subject to published sort and device binding limits.',
    limits: [
      {
        name: 'right rows',
        maximum: 2147483648,
        reason: 'Published sort ceiling.',
        source: 'modules/analysis/src/dataframe-analysis/key-join/gpu-key-lookup.ts'
      }
    ]
  },
  GPUEmpiricalBayesRates: {
    limitation:
      'Integer population counts support up to 4,294,967,039 rows, subject to device bindings and dispatch padding.',
    limits: [
      {
        name: 'rows',
        maximum: 4294967039,
        reason: 'Uint32 counts reserve 256 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/rate-smoothing/gpu-empirical-bayes-rates.ts'
      }
    ]
  },
  GPUSpatialEmpiricalBayesRates: {
    limitation:
      'Integer population counts support up to 4,294,967,039 rows, subject to device bindings and dispatch padding.',
    limits: [
      {
        name: 'rows',
        maximum: 4294967039,
        reason: 'Uint32 counts reserve 256 rows for padding.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/rate-smoothing/gpu-spatial-empirical-bayes-rates.ts'
      }
    ]
  },
  GPUSpatialScanStatistic: {
    limitation:
      'Accepted count totals are at most 4,294,967,294; 0xffffffff is reserved for overflow. Invalid simulations are disabled and an optional diagnostic exposes count overflow.',
    limits: [
      {
        name: 'count total',
        maximum: 4294967294,
        reason: 'Reserves the saturation sentinel.',
        source:
          'modules/analysis/src/gpu-spatial-analysis/scan-statistics/gpu-spatial-scan-statistic.ts'
      }
    ]
  }
};

/** Internal contributors have no public catalog identity and are audited separately. */
export const INTERNAL_OPERATOR_ANNOTATIONS: Readonly<Record<string, OperatorAnnotation>> = {
  GPUSnapRoundedNoding: {
    limitation:
      'Planar only. lines.positions rows, and 4 x (rows + intersectionCapacity), are at most the device segment-intersection vertex limit (getGPUSegmentIntersectionMaximumVertexCount); leafCapacity must be a power of two. Incomplete output sets candidateOverflow or overflow.'
  }
};
