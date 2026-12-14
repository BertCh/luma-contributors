// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUFFT2D, GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {IS_FINITE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getRasterBufferBandNodes} from '../raster-band-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding as binding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {createRasterCountNodes, RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import type {GPURasterSimilarityRegistrationProps} from './gpu-raster-similarity-registration';
import {
  ALIGN_GLOBAL_BODY,
  NORMALIZE_WGSL,
  SAMPLE_MOVING_WGSL,
  SELECT_SIMILARITY_BODY,
  VALIDATE_PARAMETERS_WGSL,
  getCandidateWarpBody,
  getDecodePolarBody,
  getLogPolarWGSL,
  getPublishGlobalBody,
  getRasterGeometryWGSL,
  getWindowedPackBody
} from './similarity-registration-kernels';
import {
  SIMILARITY_ANGULAR_BINS,
  SIMILARITY_RADIAL_BINS,
  SIMILARITY_REGISTRATION_OPERATION,
  getGPURasterSimilarityRegistrationParameterValues
} from './similarity-registration-parameters';
import {createSimilarityTileNodes} from './similarity-registration-tiles';
import {buildPhaseRegistration} from './similarity-phase';
import {
  createRegistrationPyramidLevel,
  type RegistrationPyramidLevel
} from './registration-pyramid-nodes';
import {
  createSimilarityRefinementStatusNode,
  refineSimilarityPyramidLevel
} from './similarity-pyramid-refinement-nodes';
import {SIMILARITY_CONTRAST_NORMALIZATION_WGSL} from './similarity-pyramid-refinement-kernels';
import {resolvePeriodicSimilarityShift} from './similarity-shift-resolution';

const OPERATION = SIMILARITY_REGISTRATION_OPERATION;

export function createSimilarityRegistrationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPURasterSimilarityRegistrationProps
): GPUCommandNode<Parameters>[] {
  const {grid, output} = props;
  const {width, height} = grid;
  const count = width * height;
  const geometry = getRasterGeometryWGSL(width, height);
  const nodes: GPUCommandNode<Parameters>[] = [];
  const {parameters, nodes: parameterNodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-parameters`,
    props.parameters ?? getGPURasterSimilarityRegistrationParameterValues()
  );
  const {parameters: referenceAffine, nodes: affineNodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-reference-affine`,
    new Float32Array(grid.affine)
  );
  nodes.push(...parameterNodes, ...affineNodes);

  const reference = getRasterBufferBandNodes(graph, `${id}-reference`, props.reference, grid, true);
  const moving = getRasterBufferBandNodes(graph, `${id}-moving`, props.moving, grid, true);
  nodes.push(...reference.nodes, ...moving.nodes);
  // Canonicalization yields calibrated float32 samples and NaNs for rejected pixels.
  const referenceCleaned = reference.band.storage.values as GraphDataView<'float32'>;
  const movingCleaned = moving.band.storage.values as GraphDataView<'float32'>;
  const inputs = {
    reference: referenceCleaned,
    moving: movingCleaned,
    referenceValidity: reference.band.validity,
    movingValidity: moving.band.validity
  };
  const levelCount = props.maximumPyramidLevels ?? 1;
  const pyramid =
    levelCount > 1
      ? buildGaussianRegistration(graph, nodes, id, grid, parameters, inputs, levelCount)
      : undefined;
  const selected =
    pyramid?.selected ?? buildLegacyRegistration(graph, nodes, id, grid, parameters, inputs);

  const alignedMoving = createTransientView(graph, `${id}-aligned-moving`, 'float32', count);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-align-global`,
      operation: OPERATION,
      invocationCount: count,
      bindings: [
        binding('selected', selected),
        binding('moving', movingCleaned),
        binding('alignedMoving', alignedMoving, 'read_write')
      ],
      declarations: RASTER_FINITE_WGSL + geometry + SAMPLE_MOVING_WGSL,
      body: ALIGN_GLOBAL_BODY
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-global`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        binding('selected', selected),
        binding('referenceAffine', referenceAffine),
        binding('parameters', parameters),
        binding('transform', output.transform, 'read_write'),
        binding('affine', output.affine, 'read_write'),
        binding('confidence', output.confidence, 'read_write'),
        binding('validity', output.validity, 'read_write')
      ],
      declarations:
        RASTER_FINITE_WGSL +
        geometry +
        VALIDATE_PARAMETERS_WGSL +
        EXACT_ORIENTATION_WGSL.replace(IS_FINITE_BITS_WGSL, ''),
      body: getPublishGlobalBody(grid.pixelInterpretation === 'area' ? 0.5 : 0)
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-approximation`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        binding('validity', output.validity),
        binding('approximation', output.status.approximation, 'read_write')
      ],
      body: 'approximation[approximationOffset] = validity[validityOffset];'
    })
  );

  const {converged, iterationLimitReached} = output.status;
  if (pyramid && converged && iterationLimitReached) {
    nodes.push(
      createSimilarityRefinementStatusNode(graph, `${id}-publish-refinement-status`, {
        fit: pyramid.fit,
        validity: output.validity,
        converged,
        iterationLimitReached
      })
    );
  }

  for (const [row, tile] of props.tiles.entries()) {
    nodes.push(
      ...createSimilarityTileNodes(graph, {
        id: `${id}-tile-${row}`,
        grid,
        tile,
        row,
        alignedMoving,
        referenceCalibrated: referenceCleaned,
        movingCalibrated: movingCleaned,
        selected,
        parameters,
        globalValidity: output.validity,
        output: output.tiles
      })
    );
  }
  nodes.push(
    ...createRasterCountNodes(graph, {
      id: `${id}-unresolved`,
      operation: OPERATION,
      values: output.tiles.validity,
      count: props.tiles.length,
      condition: 'value == 0u',
      output: output.status.unresolvedCount
    })
  );
  return nodes;
}

type SearchInputs = {
  reference: GraphDataView<'float32'>;
  moving: GraphDataView<'float32'>;
  referenceValidity?: GraphDataView<'uint32'>;
  movingValidity?: GraphDataView<'uint32'>;
};

function buildSimilaritySearch<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  grid: GPURasterMetadata,
  parameters: GraphDataView<'float32'>,
  inputs: SearchInputs
) {
  const {width, height} = grid;
  const count = width * height;
  const geometry = getRasterGeometryWGSL(width, height);
  const linearReference = createTransientView(graph, `${id}-linear-reference`, 'float32', count);
  const reference = buildLogPolarBand(
    graph,
    nodes,
    `${id}-reference`,
    grid,
    inputs.reference,
    inputs.referenceValidity,
    linearReference
  );
  const moving = buildLogPolarBand(
    graph,
    nodes,
    `${id}-moving`,
    grid,
    inputs.moving,
    inputs.movingValidity
  );
  const polarPhase = buildPhaseRegistration(
    graph,
    nodes,
    `${id}-polar-phase`,
    makePhaseGrid(SIMILARITY_RADIAL_BINS, SIMILARITY_ANGULAR_BINS),
    reference.logPolar,
    moving.logPolar
  );
  const polar = createTransientView(graph, `${id}-polar-transform`, 'float32', 2);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-decode-polar`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [binding('polarShift', polarPhase.shift), binding('polar', polar, 'read_write')],
      declarations: RASTER_FINITE_WGSL,
      body: getDecodePolarBody(width, height)
    })
  );

  const [first, second] = [false, true].map(halfTurn =>
    buildSpatialCandidate(
      graph,
      nodes,
      `${id}-candidate-${Number(halfTurn)}`,
      grid,
      parameters,
      reference.normalized,
      linearReference,
      moving.normalized,
      polar,
      halfTurn
    )
  );
  // Scale, rotation, column and row shifts, phase peak, nonwrapped support.
  const selected = createTransientView(graph, `${id}-selected`, 'float32', 6);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-select-orientation`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        binding('polar', polar),
        binding('firstCandidate', first),
        binding('secondCandidate', second),
        binding('selected', selected, 'read_write')
      ],
      declarations: RASTER_FINITE_WGSL + geometry,
      body: SELECT_SIMILARITY_BODY
    })
  );

  return {selected, reference: reference.normalized, moving: moving.normalized};
}

function buildSpatialCandidate<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  grid: GPURasterMetadata,
  parameters: GraphDataView<'float32'>,
  reference: GraphDataView<'float32'>,
  linearReference: GraphDataView<'float32'>,
  moving: GraphDataView<'float32'>,
  polar: GraphDataView<'float32'>,
  halfTurn: boolean,
  seedMultiplier: 0 | 1 | 2 = 0
): GraphDataView<'float32'> {
  const {width, height} = grid;
  const count = width * height;
  const geometry = getRasterGeometryWGSL(width, height);
  const warped = createTransientView(graph, `${id}-warped`, 'float32', count);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-warp`,
      operation: OPERATION,
      invocationCount: count,
      bindings: [
        binding('moving', moving),
        binding('polar', polar),
        binding('warped', warped, 'read_write')
      ],
      declarations: RASTER_FINITE_WGSL + geometry + NORMALIZE_WGSL + SAMPLE_MOVING_WGSL,
      body: getCandidateWarpBody(halfTurn, seedMultiplier)
    })
  );
  const phase = buildPhaseRegistration(graph, nodes, `${id}-phase`, grid, linearReference, warped);
  return resolvePeriodicSimilarityShift(graph, nodes, {
    id: `${id}-resolve`,
    width,
    height,
    reference,
    moving,
    phase,
    parameters,
    polar,
    halfTurn,
    seedMultiplier
  });
}

function buildLegacyRegistration<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  grid: GPURasterMetadata,
  parameters: GraphDataView<'float32'>,
  inputs: SearchInputs
): GraphDataView<'float32'> {
  const direct = buildSimilaritySearch(graph, nodes, id, grid, parameters, inputs);
  return buildCoarseRefinement(
    graph,
    nodes,
    id,
    grid,
    parameters,
    inputs.reference,
    inputs.moving,
    direct.selected
  );
}

function buildGaussianRegistration<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  grid: GPURasterMetadata,
  parameters: GraphDataView<'float32'>,
  inputs: SearchInputs,
  levelCount: number
): {selected: GraphDataView<'float32'>; fit: GraphDataView<'float32'>} {
  const {width, height} = grid;
  const cellCount = width * height;
  const linearReference = createTransientView(
    graph,
    `${id}-pyramid-linear-reference`,
    'float32',
    cellCount
  );
  const finest = {
    width,
    height,
    cellCount,
    reference: normalize('reference', inputs.reference, inputs.referenceValidity),
    moving: normalize('moving', inputs.moving, inputs.movingValidity)
  };
  const pyramid: RegistrationPyramidLevel[] = [finest];
  // With the center-aligned 2:1 sampler, a level coordinate relative to its center
  // is exactly a full-resolution relative coordinate divided by 2^level.
  for (let levelIndex = 1; levelIndex < levelCount; levelIndex++) {
    const spacing = 2 ** levelIndex;
    const coarseWidth = width / spacing;
    const coarseHeight = height / spacing;
    const coarse = createRegistrationPyramidLevel(
      graph,
      `${id}-pyramid-${levelIndex}`,
      OPERATION,
      pyramid[levelIndex - 1],
      {width: coarseWidth, height: coarseHeight, cellCount: coarseWidth * coarseHeight}
    );
    pyramid.push(coarse.level);
    nodes.push(...coarse.nodes);
  }

  // Published FFT passes have static dispatches. Emit each level's seed search so the
  // GPU can choose a fresh seed on replay only when the previous level was unusable.
  const refine = (levelIndex: number, priorFit?: GraphDataView<'float32'>) => {
    const level = pyramid[levelIndex];
    const seed = buildSimilaritySearch(
      graph,
      nodes,
      `${id}-pyramid-seed-${levelIndex}`,
      makePhaseGrid(level.width, level.height),
      parameters,
      {reference: level.reference.storage.values, moving: level.moving.storage.values}
    );
    return refineSimilarityPyramidLevel(
      graph,
      nodes,
      `${id}-pyramid-fit-${levelIndex}`,
      level,
      2 ** levelIndex,
      seed.selected,
      parameters,
      priorFit
    );
  };

  let fit = refine(levelCount - 1);
  for (let levelIndex = levelCount - 2; levelIndex >= 0; levelIndex--) {
    fit = refine(levelIndex, fit);
  }

  const refined = buildSpatialCandidate(
    graph,
    nodes,
    `${id}-pyramid-final`,
    grid,
    parameters,
    finest.reference.storage.values,
    linearReference,
    finest.moving.storage.values,
    fit,
    false,
    1
  );
  const selected = createTransientView(graph, `${id}-pyramid-selected`, 'float32', 6);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-pyramid-publish-fit`,
      operation: OPERATION,
      invocationCount: selected.length,
      bindings: [
        binding('fit', fit),
        binding('refined', refined),
        binding('selected', selected, 'read_write')
      ],
      body: `
if (index < 2u) {
  selected[selectedOffset + index] = fit[fitOffset + index];
} else {
  selected[selectedOffset + index] = refined[refinedOffset + index - 2u];
}
`
    })
  );
  return {selected, fit};

  function normalize(
    name: 'reference' | 'moving',
    input: GraphDataView<'float32'>,
    validity?: GraphDataView<'uint32'>
  ): GPURasterBufferBand<'float32'> {
    const bandId = `${id}-pyramid-${name}`;
    const extent = createTransientView(graph, `${bandId}-extent`, 'float32', 2);
    const values = createTransientView(graph, `${bandId}-normalized`, 'float32', cellCount);
    // Normalize before smoothing so large calibrated float32 values cannot overflow
    // the Gaussian tap sums. The local fit estimates gain and bias between the bands.
    // For the final phase pass, move the lower contrast endpoint to zero in both packed
    // images. Zero padding then extends the lower endpoint across the warped image border,
    // while rejected pixels stay at the contrast midpoint (1.0) so a validity mask adds no
    // spectral structure of its own.
    nodes.push(
      ...new GPUReduction({
        id: `${bandId}-reduce-extent`,
        input,
        mask: validity,
        output: extent,
        operation: 'extent'
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${bandId}-normalize`,
        operation: OPERATION,
        invocationCount: cellCount,
        bindings: [
          binding('inputValues', input),
          binding('extent', extent),
          binding('values', values, 'read_write'),
          ...(name === 'reference'
            ? [binding('linearReference', linearReference, 'read_write')]
            : [])
        ],
        declarations: RASTER_FINITE_WGSL + NORMALIZE_WGSL + SIMILARITY_CONTRAST_NORMALIZATION_WGSL,
        body: `
let value = contrastNormalized(inputValues[inputValuesOffset + index], extent[extentOffset], extent[extentOffset + 1u]);
values[valuesOffset + index] = value;
${name === 'reference' ? 'linearReference[linearReferenceOffset + index] = select(1.0, value + 1.0, finite(value));' : ''}
`
      })
    );
    return {id: bandId, format: 'float32', storage: {kind: 'buffer', values}};
  }
}

function buildCoarseRefinement<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  grid: GPURasterMetadata,
  parameters: GraphDataView<'float32'>,
  reference: GraphDataView<'float32'>,
  moving: GraphDataView<'float32'>,
  direct: GraphDataView<'float32'>
): GraphDataView<'float32'> {
  const {width, height} = grid;
  const count = width * height;
  const coarseGrid = makePhaseGrid(width / 2, height / 2);
  const coarseCount = count / 4;
  const coarseReference = createTransientView(
    graph,
    `${id}-coarse-reference-cells`,
    'float32',
    coarseCount
  );
  const coarseMoving = createTransientView(
    graph,
    `${id}-coarse-moving-cells`,
    'float32',
    coarseCount
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-downsample`,
      operation: OPERATION,
      invocationCount: coarseCount,
      bindings: [
        binding('reference', reference),
        binding('moving', moving),
        binding('coarseReference', coarseReference, 'read_write'),
        binding('coarseMoving', coarseMoving, 'read_write')
      ],
      declarations:
        RASTER_FINITE_WGSL +
        `
fn boxMean(values: vec4<f32>) -> f32 {
  if (!finite(values.x) || !finite(values.y) || !finite(values.z) || !finite(values.w)) { return missing(); }
  return dot(values, vec4<f32>(0.25));
}
`,
      body: `
let cell = 2u * ((index / ${coarseGrid.width}u) * ${width}u + index % ${coarseGrid.width}u);
let first = referenceOffset + cell;
let second = movingOffset + cell;
coarseReference[coarseReferenceOffset + index] = boxMean(vec4<f32>(reference[first], reference[first + 1u],
  reference[first + ${width}u], reference[first + ${width + 1}u]));
coarseMoving[coarseMovingOffset + index] = boxMean(vec4<f32>(moving[second], moving[second + 1u],
  moving[second + ${width}u], moving[second + ${width + 1}u]));
`
    })
  );
  const coarse = buildSimilaritySearch(graph, nodes, `${id}-coarse`, coarseGrid, parameters, {
    reference: coarseReference,
    moving: coarseMoving
  });

  // Reconstruct the low-pass bands on the original pixel centers so the residual phase
  // refines translation in full-resolution units without reintroducing the rejected frequencies.
  const linearReference = createTransientView(
    graph,
    `${id}-refine-linear-reference`,
    'float32',
    count
  );
  const [filteredReference, filteredMoving] = [coarse.reference, coarse.moving].map(
    (band, index) => {
      const filtered = createTransientView(
        graph,
        `${id}-refine-filtered-${index}`,
        'float32',
        count
      );
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-refine-reconstruct-${index}`,
          operation: OPERATION,
          invocationCount: count,
          bindings: [
            binding('moving', band),
            binding('filtered', filtered, 'read_write'),
            ...(index === 0 ? [binding('linearReference', linearReference, 'read_write')] : [])
          ],
          declarations:
            RASTER_FINITE_WGSL +
            getRasterGeometryWGSL(coarseGrid.width, coarseGrid.height) +
            SAMPLE_MOVING_WGSL +
            NORMALIZE_WGSL,
          body: `
let position = vec2<f32>(f32(index % ${width}u), f32(index / ${width}u));
let source = clamp((position - 0.5) * 0.5, vec2<f32>(0.0), GRID_SIZE - 1.0);
let value = sampleMoving(source, 1.0);
filtered[filteredOffset + index] = value;
${index === 0 ? 'linearReference[linearReferenceOffset + index] = zeroIfMissing(value);' : ''}
`
        })
      );
      return filtered;
    }
  );
  const refined = buildSpatialCandidate(
    graph,
    nodes,
    `${id}-refine`,
    grid,
    parameters,
    filteredReference,
    linearReference,
    filteredMoving,
    coarse.selected,
    false,
    2
  );
  const selected = createTransientView(graph, `${id}-final-selection`, 'float32', 6);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-select-resolution`,
      operation: OPERATION,
      invocationCount: selected.length,
      bindings: [
        binding('direct', direct),
        binding('coarse', coarse.selected),
        binding('refined', refined),
        binding('parameters', parameters),
        binding('selected', selected, 'read_write')
      ],
      declarations: RASTER_FINITE_WGSL,
      body: `
let peak = direct[directOffset + 4u];
var value = direct[directOffset + index];
let coarsePeak = coarse[coarseOffset + 4u];
let refinedPeak = refined[refinedOffset + 2u];
let confidenceFloor = parameters[parametersOffset];
if ((!finite(peak) || peak < confidenceFloor)
  && finite(coarsePeak) && coarsePeak >= confidenceFloor
  && finite(refinedPeak) && refinedPeak >= confidenceFloor) {
  if (index < 2u) { value = coarse[coarseOffset + index]; }
  else { value = refined[refinedOffset + index - 2u]; }
}
selected[selectedOffset + index] = value;
`
    })
  );
  return selected;
}

function buildLogPolarBand<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  grid: GPURasterMetadata,
  cleaned: GraphDataView<'float32'>,
  validity?: GraphDataView<'uint32'>,
  linearReference?: GraphDataView<'float32'>
) {
  const {width, height} = grid;
  const count = width * height;
  const extent = createTransientView(graph, `${id}-extent`, 'float32', 2);
  const normalized = createTransientView(graph, `${id}-normalized`, 'float32', count);
  const complex = createTransientView(graph, `${id}-complex`, 'float32x2', count);
  const spectrum = createTransientView(graph, `${id}-spectrum`, 'float32x2', count);
  const logPolar = createTransientView(
    graph,
    `${id}-log-polar`,
    'float32',
    SIMILARITY_RADIAL_BINS * SIMILARITY_ANGULAR_BINS
  );
  nodes.push(
    ...new GPUReduction({
      id: `${id}-reduce-extent`,
      input: cleaned,
      mask: validity,
      output: extent,
      operation: 'extent'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-pack-windowed`,
      operation: OPERATION,
      invocationCount: count,
      bindings: [
        binding('cleaned', cleaned),
        binding('extentValues', extent),
        binding('normalized', normalized, 'read_write'),
        binding('complexField', complex, 'read_write'),
        ...(linearReference ? [binding('linearReference', linearReference, 'read_write')] : [])
      ],
      declarations: RASTER_FINITE_WGSL + getRasterGeometryWGSL(width, height) + NORMALIZE_WGSL,
      body: getWindowedPackBody(Boolean(linearReference))
    }),
    ...new GPUFFT2D({
      id: `${id}-fft`,
      input: complex,
      output: spectrum,
      width,
      height
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-resample-log-polar`,
      operation: OPERATION,
      invocationCount: logPolar.length,
      bindings: [binding('spectrum', spectrum), binding('logPolar', logPolar, 'read_write')],
      ...getLogPolarWGSL(width, height)
    })
  );
  return {normalized, logPolar};
}

function makePhaseGrid(width: number, height: number): GPURasterMetadata {
  return {width, height, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'point'};
}
