// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding as binding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import type {
  GPURasterSimilarityRegistrationOutput,
  GPURasterSimilarityRegistrationTile
} from './gpu-raster-similarity-registration';
import {buildPhaseRegistration} from './similarity-phase';
import {resolvePeriodicSimilarityShift} from './similarity-shift-resolution';
import {
  NORMALIZE_WGSL,
  SAMPLE_MOVING_AMPLITUDE_WGSL,
  SAMPLE_MOVING_WGSL,
  getRasterGeometryWGSL
} from './similarity-registration-kernels';
import {SIMILARITY_REGISTRATION_OPERATION} from './similarity-registration-parameters';

type TileStageProps = {
  id: string;
  grid: GPURasterMetadata;
  tile: GPURasterSimilarityRegistrationTile;
  row: number;
  alignedMoving: GraphDataView<'float32'>;
  referenceCalibrated: GraphDataView<'float32'>;
  movingCalibrated: GraphDataView<'float32'>;
  selected: GraphDataView<'float32'>;
  parameters: GraphDataView<'float32'>;
  globalValidity: GraphDataView<'uint32'>;
  output: GPURasterSimilarityRegistrationOutput['tiles'];
};

const OPERATION = SIMILARITY_REGISTRATION_OPERATION;

export function createSimilarityTileNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: TileStageProps
): GPUCommandNode<Parameters>[] {
  const {id, grid, tile, row, output} = props;
  const count = tile.width * tile.height;
  const geometry = getRasterGeometryWGSL(grid.width, grid.height) + getTileGeometryWGSL(tile);
  const referenceTile = createTransientView(graph, `${id}-reference-crop`, 'float32', count);
  const movingTile = createTransientView(graph, `${id}-moving-crop`, 'float32', count);
  const referenceExtent = createTransientView(graph, `${id}-reference-extent`, 'float32', 2);
  const movingExtent = createTransientView(graph, `${id}-moving-extent`, 'float32', 2);
  const referencePhase = createTransientView(graph, `${id}-reference-phase`, 'float32', count);
  const movingPhase = createTransientView(graph, `${id}-moving-phase`, 'float32', count);
  const referenceNormalized = createTransientView(
    graph,
    `${id}-reference-normalized`,
    'float32',
    count
  );
  const movingNormalized = createTransientView(graph, `${id}-moving-normalized`, 'float32', count);

  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-crop`,
      operation: OPERATION,
      invocationCount: count,
      bindings: [
        binding('reference', props.referenceCalibrated),
        binding('alignedMoving', props.alignedMoving),
        binding('globalValidity', props.globalValidity),
        binding('referenceTile', referenceTile, 'read_write'),
        binding('movingTile', movingTile, 'read_write')
      ],
      declarations: RASTER_FINITE_WGSL + geometry,
      body: `
let sourceIndex = gridIndex(index);
let valid = globalValidity[globalValidityOffset] != 0u;
referenceTile[referenceTileOffset + index] = select(missing(), reference[referenceOffset + sourceIndex], valid);
movingTile[movingTileOffset + index] = select(missing(), alignedMoving[alignedMovingOffset + sourceIndex], valid);
`
    }),
    ...new GPUReduction({
      id: `${id}-reference-reduce`,
      input: referenceTile,
      output: referenceExtent,
      operation: 'extent'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-moving-reduce`,
      input: movingTile,
      output: movingExtent,
      operation: 'extent'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-phase`,
      operation: OPERATION,
      invocationCount: count,
      bindings: [
        binding('referenceTile', referenceTile),
        binding('movingTile', movingTile),
        binding('referenceExtent', referenceExtent),
        binding('movingExtent', movingExtent),
        binding('referencePhase', referencePhase, 'read_write'),
        binding('movingPhase', movingPhase, 'read_write'),
        binding('referenceNormalized', referenceNormalized, 'read_write'),
        binding('movingNormalized', movingNormalized, 'read_write')
      ],
      declarations: RASTER_FINITE_WGSL + NORMALIZE_WGSL,
      body: `
let referenceValue = midpointNormalized(referenceTile[referenceTileOffset + index], referenceExtent[referenceExtentOffset], referenceExtent[referenceExtentOffset + 1u]);
let movingValue = midpointNormalized(movingTile[movingTileOffset + index], movingExtent[movingExtentOffset], movingExtent[movingExtentOffset + 1u]);
referenceNormalized[referenceNormalizedOffset + index] = referenceValue;
movingNormalized[movingNormalizedOffset + index] = movingValue;
referencePhase[referencePhaseOffset + index] = zeroIfMissing(referenceValue);
movingPhase[movingPhaseOffset + index] = zeroIfMissing(movingValue);
`
    })
  ];
  const phase = buildPhaseRegistration(
    graph,
    nodes,
    `${id}-phase`,
    {...grid, width: tile.width, height: tile.height},
    referencePhase,
    movingPhase
  );
  const resolved = resolvePeriodicSimilarityShift(graph, nodes, {
    id: `${id}-resolve`,
    width: tile.width,
    height: tile.height,
    reference: referenceNormalized,
    moving: movingNormalized,
    phase,
    parameters: props.parameters
  });
  const amplitude = createTransientView(graph, `${id}-residual-amplitude`, 'float32', count);
  const maximumAmplitude = createTransientView(
    graph,
    `${id}-maximum-residual-amplitude`,
    'float32',
    1
  );
  const pairMask = createTransientView(graph, `${id}-pair-mask`, 'uint32', count);
  const difference = createTransientView(graph, `${id}-difference`, 'float32', count);
  const energy = createTransientView(graph, `${id}-energy`, 'float32', count);
  const overlap = createTransientView(graph, `${id}-paired-cell-count`, 'uint32', 1);
  const differenceSum = createTransientView(graph, `${id}-difference-sum`, 'float32', 1);
  const energySum = createTransientView(graph, `${id}-energy-sum`, 'float32', 1);
  const residualInputs = [
    binding('selected', props.selected),
    binding('resolved', resolved),
    binding('reference', props.referenceCalibrated),
    binding('moving', props.movingCalibrated)
  ];
  const residualCoordinates = `
let scale = selected[selectedOffset];
let rotation = selected[selectedOffset + 1u];
let globalShift = vec2<f32>(selected[selectedOffset + 2u], selected[selectedOffset + 3u]);
let localShift = vec2<f32>(resolved[resolvedOffset], resolved[resolvedOffset + 1u]);
let localSource = cellPosition(gridIndex(index)) - localShift;
`;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-measure-residual-amplitude`,
      operation: OPERATION,
      invocationCount: count,
      bindings: [...residualInputs, binding('amplitude', amplitude, 'read_write')],
      declarations: RASTER_FINITE_WGSL + geometry + SAMPLE_MOVING_AMPLITUDE_WGSL,
      body:
        residualCoordinates +
        `
var pairedAmplitude = 0.0;
if (finite(scale) && finite(localShift.x) && finite(localShift.y) && inTile(localSource)) {
  let referenceValue = reference[referenceOffset + gridIndex(index)];
  let movingAmplitude = sampleMoving(inverseSimilarity(localSource - globalShift, scale, rotation), 1.0);
  if (finite(referenceValue) && finite(movingAmplitude)) {
    pairedAmplitude = max(abs(referenceValue), movingAmplitude);
  }
}
amplitude[amplitudeOffset + index] = pairedAmplitude;
`
    }),
    ...new GPUReduction({
      id: `${id}-reduce-residual-amplitude`,
      input: amplitude,
      output: maximumAmplitude,
      operation: 'max'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-measure-residual`,
      operation: OPERATION,
      invocationCount: count,
      bindings: [
        ...residualInputs,
        binding('maximumAmplitude', maximumAmplitude),
        binding('pairMask', pairMask, 'read_write'),
        binding('difference', difference, 'read_write'),
        binding('energy', energy, 'read_write')
      ],
      declarations: RASTER_FINITE_WGSL + geometry + SAMPLE_MOVING_WGSL,
      body:
        residualCoordinates +
        `
let amplitude = maximumAmplitude[maximumAmplitudeOffset];
var count = 0u;
var differenceValue = 0.0;
var energyValue = 0.0;
// Compare only nonwrapped support within the named tile. Compose the transforms before
// resampling, so the diagnostic sees calibrated values interpolated once.
if (finite(scale) && finite(localShift.x) && finite(localShift.y) && inTile(localSource)) {
  let divisor = select(1.0, amplitude, amplitude > 0.0);
  let sourceValue = reference[referenceOffset + gridIndex(index)] / divisor;
  let movedValue = sampleMoving(inverseSimilarity(localSource - globalShift, scale, rotation), divisor);
  if (finite(sourceValue) && finite(movedValue)) {
    count = 1u;
    differenceValue = abs(sourceValue - movedValue);
    energyValue = abs(sourceValue) + abs(movedValue);
  }
}
pairMask[pairMaskOffset + index] = count;
difference[differenceOffset + index] = differenceValue;
energy[energyOffset + index] = energyValue;
`
    }),
    ...new GPUReduction({
      id: `${id}-sum-overlap`,
      input: pairMask,
      output: overlap,
      operation: 'sum'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-sum-difference`,
      input: difference,
      output: differenceSum,
      operation: 'sum'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-sum-energy`,
      input: energy,
      output: energySum,
      operation: 'sum'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-tile-fit`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        binding('resolved', resolved),
        binding('overlap', overlap),
        binding('energySum', energySum),
        binding('parameters', props.parameters),
        binding('displacement', output.displacement, 'read_write'),
        binding('confidence', output.confidence, 'read_write'),
        binding('validity', output.validity, 'read_write'),
        binding('pairedCellCount', output.overlap, 'read_write')
      ],
      declarations: RASTER_FINITE_WGSL,
      body: `
let phasePeak = resolved[resolvedOffset + 2u];
let support = overlap[overlapOffset];
let valid = finite(phasePeak) && phasePeak >= parameters[parametersOffset + 1u] && energySum[energySumOffset] > 0.0
  && f32(support) / ${count}.0 >= parameters[parametersOffset + 2u];
displacement[displacementOffset + ${row * 2}u] = select(missing(), resolved[resolvedOffset], valid);
displacement[displacementOffset + ${row * 2 + 1}u] = select(missing(), resolved[resolvedOffset + 1u], valid);
confidence[confidenceOffset + ${row}u] = select(missing(), clamp(phasePeak, 0.0, 1.0), valid);
validity[validityOffset + ${row}u] = u32(valid);
pairedCellCount[pairedCellCountOffset + ${row}u] = support;
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-residual-error`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        binding('differenceSum', differenceSum),
        binding('energySum', energySum),
        binding('validity', output.validity),
        binding('residualError', output.residualError, 'read_write')
      ],
      declarations: RASTER_FINITE_WGSL,
      body: `
let valid = validity[validityOffset + ${row}u] != 0u;
let total = energySum[energySumOffset];
var error = missing();
if (valid) {
  error = clamp(differenceSum[differenceSumOffset] / total, 0.0, 1.0);
}
residualError[residualErrorOffset + ${row}u] = error;
`
    })
  );
  return nodes;
}

function getTileGeometryWGSL(tile: GPURasterSimilarityRegistrationTile): string {
  return `
fn gridIndex(index: u32) -> u32 {
  let column = ${tile.column}u + index % ${tile.width}u;
  let row = ${tile.row}u + index / ${tile.width}u;
  return row * GRID_WIDTH + column;
}
fn inTile(position: vec2<f32>) -> bool {
  return all(position >= vec2<f32>(${tile.column}.0, ${tile.row}.0)) &&
    all(position <= vec2<f32>(${tile.column + tile.width - 1}.0, ${tile.row + tile.height - 1}.0));
}
`;
}
