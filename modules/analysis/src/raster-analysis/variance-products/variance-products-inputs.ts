// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  GPUApproximationStatusPort,
  GPUCandidateStatusPort,
  GPUCompletenessStatusPort,
  GPUOverflowStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import type {GPURasterBufferBandWithDatum} from '../../analysis-core/contracts/raster-band';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {validateRasterGrid} from '../../analysis-core/graph-support/raster-grid-metadata';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_PREDICTION_STATUS} from '../../analysis-core/kernels/gpu-prediction-utils';
import {
  getWGSLFloatLiteral,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSplatDepthRasterPort} from '../../splat-analysis/operations/gpu-splat-depth';
import type {GPUSplatDepthVariancePort} from '../../splat-analysis/operations/gpu-splat-depth-variance';
import {GPU_SPLAT_CAMERA_PARAMETER_LENGTH} from '../../splat-analysis/operations/splat-limits';
import {
  GPU_VARIANCE_BAND_CALIBRATION_PARAMETER_LENGTH,
  GPU_VARIANCE_PRODUCTS_MAXIMUM_CELL_COUNT,
  packVarianceBandCalibration
} from './variance-products-parameters';

type FloatView = GraphDataView<'float32'>;
type UintView = GraphDataView<'uint32'>;

/** Resident estimates in one grid's row-major order, with variance in squared mean units. */
export type GPUVarianceProductInput =
  | {
      kind: 'bands';
      mean: GPURasterBufferBandWithDatum<'float32'>;
      variance: GPURasterBufferBand<'float32'>;
      /** Optional live calibration, six float32 words for mean then variance. Overrides metadata. */
      calibration?: FloatView;
      /** A supplied complete word must be one and overflow flags must be zero. */
      status?: GPUCompletenessStatusPort & GPUCandidateStatusPort & Partial<GPUOverflowStatusPort>;
    }
  | {
      kind: 'local-kriging';
      /** Live GPULocalKriging query count, or the live count of a borrowed tile. Must match the grid. */
      queryCount: number;
      /** GPULocalKriging output, with one packed row of each view per cell. */
      output: {
        values: GraphDataView<'float32x4'>;
        status: UintView;
      };
    }
  | {
      kind: 'splat-depth';
      /** Expected depth from the same camera and sampled population as variance. */
      mean: GPUSplatDepthRasterPort<'expected'>;
      variance: GPUSplatDepthVariancePort;
    };

/** Caller-owned status scalars, each exactly one packed uint32. */
export type GPUVarianceProductStatus = Required<GPUApproximationStatusPort> & {
  /** One when supplied whole-input loss evidence suppresses the result, otherwise zero. */
  inputIncomplete: GPUStatusScalar;
};

type ViewFormat = 'float32' | 'float32x4' | 'uint32';
type ViewMap = Readonly<Record<string, GraphDataView | undefined>>;

export type VarianceInputLoss = {view: UintView; incomplete: 'not-complete' | 'nonzero'};

type BandPlan = {
  values: FloatView;
  validity: UintView | undefined;
  noDataValue: number;
  scale: number;
  offset: number;
  verticalDatum?: string;
};

type SplatSampling = Pick<
  GPUSplatDepthVariancePort,
  'cameraParameters' | 'depthKind' | 'cameraKind' | 'splatDepth'
>;

export type VarianceInputPlan = {
  views: ViewMap;
  losses: readonly VarianceInputLoss[];
  sampling?: SplatSampling;
  calibration?: FloatView;
} & (
  | {bands: {mean: BandPlan; variance: BandPlan}}
  | {kriging: {values: GraphDataView<'float32x4'>; status: UintView}}
);

export function captureVarianceProductGrid(id: string, source: GPURasterMetadata) {
  validateRequirement(id, source != null, 'grid must be given');
  const fields = captureConstructionFields(source, [
    'width',
    'height',
    'pixelInterpretation',
    'affine'
  ]);
  validateRequirement(
    id,
    Array.isArray(fields.affine) && fields.affine.length === 6,
    'grid affine must be six finite values'
  );
  const grid = {...fields, affine: [...fields.affine] as typeof fields.affine};
  const cellCount = validateRasterGrid(id, grid);
  validateMaximumCount(id, 'grid cellCount', cellCount, GPU_VARIANCE_PRODUCTS_MAXIMUM_CELL_COUNT);
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    "grid.pixelInterpretation must be 'area' or 'point'"
  );
  return {grid, cellCount};
}

export function validateVarianceProductView(
  id: string,
  path: string,
  view: GraphDataView,
  format: ViewFormat,
  minimumLength: number,
  maximumLength = Number.MAX_SAFE_INTEGER
): void {
  validateSinglePackedView(view, [format], {id, contributor: id}, path);
  validateCapacity(id, `${path}.length`, view.length, minimumLength, maximumLength);
}

export function planVarianceBand(
  id: string,
  path: string,
  band: GPURasterBufferBandWithDatum<'float32'>,
  cellCount: number
): BandPlan {
  validateRequirement(id, band != null, `${path} must be a float32 buffer band`);
  const fields = captureConstructionFields(band, [
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset',
    'verticalDatum'
  ]);
  const storage = fields.storage && captureConstructionFields(fields.storage, ['kind', 'values']);
  validateRequirement(
    id,
    fields.format === 'float32' && storage?.kind === 'buffer',
    `${path} must be a float32 buffer band`
  );
  validateVarianceProductView(id, `${path}.storage.values`, storage.values, 'float32', cellCount);
  if (fields.validity !== undefined) {
    validateVarianceProductView(id, `${path}.validity`, fields.validity, 'uint32', cellCount);
  }
  const [scale, offset, noDataValue] = packVarianceBandCalibration(id, path, fields);
  validateRequirement(
    id,
    fields.verticalDatum === undefined || typeof fields.verticalDatum === 'string',
    `${path}.verticalDatum must be a string when supplied`
  );
  return {
    values: storage.values,
    validity: fields.validity,
    scale,
    offset,
    noDataValue,
    verticalDatum: fields.verticalDatum
  };
}

export function validateVarianceBandCalibrationView(
  id: string,
  path: string,
  view: FloatView,
  bandCount: number
): void {
  const length = bandCount * GPU_VARIANCE_BAND_CALIBRATION_PARAMETER_LENGTH;
  validateVarianceProductView(id, path, view, 'float32', length, length);
}

function planLossFlag(
  id: string,
  path: string,
  view: UintView,
  incomplete: VarianceInputLoss['incomplete']
): VarianceInputLoss {
  validateVarianceProductView(id, path, view, 'uint32', 1, 1);
  return {view, incomplete};
}

export function planVarianceInput(
  id: string,
  path: string,
  input: GPUVarianceProductInput,
  grid: GPURasterMetadata,
  cellCount: number
): VarianceInputPlan {
  validateRequirement(id, input != null, `${path} must describe a variance estimate`);
  const kind = input.kind;
  if (kind === 'local-kriging') {
    const {output, queryCount} = captureConstructionFields(input, ['output', 'queryCount']);
    validateCapacity(id, `${path}.queryCount`, queryCount, cellCount, cellCount, 'grid cellCount');
    validateRequirement(id, output != null, `${path}.output must contain values and status`);
    const kriging = captureConstructionFields(output, ['values', 'status']);
    validateVarianceProductView(
      id,
      `${path}.output.values`,
      kriging.values,
      'float32x4',
      cellCount
    );
    validateVarianceProductView(id, `${path}.output.status`, kriging.status, 'uint32', cellCount);
    return {
      kriging,
      losses: [],
      views: {
        [`${path}.output.values`]: kriging.values,
        [`${path}.output.status`]: kriging.status
      }
    };
  }
  if (kind === 'bands') {
    const fields = captureConstructionFields(input, ['mean', 'variance', 'status', 'calibration']);
    const mean = planVarianceBand(id, `${path}.mean`, fields.mean, cellCount);
    const variance = planVarianceBand(id, `${path}.variance`, fields.variance, cellCount);
    if (fields.calibration !== undefined) {
      validateVarianceBandCalibrationView(id, `${path}.calibration`, fields.calibration, 2);
    }
    const status =
      fields.status &&
      captureConstructionFields(fields.status, ['complete', 'candidateOverflow', 'overflow']);
    const losses = [];
    if (status?.complete !== undefined) {
      losses.push(planLossFlag(id, `${path}.status.complete`, status.complete, 'not-complete'));
    }
    if (status?.candidateOverflow !== undefined) {
      losses.push(
        planLossFlag(id, `${path}.status.candidateOverflow`, status.candidateOverflow, 'nonzero')
      );
    }
    if (status?.overflow !== undefined) {
      losses.push(planLossFlag(id, `${path}.status.overflow`, status.overflow, 'nonzero'));
    }
    return {
      bands: {mean, variance},
      losses,
      calibration: fields.calibration,
      views: {
        [`${path}.mean.storage.values`]: mean.values,
        [`${path}.mean.validity`]: mean.validity,
        [`${path}.variance.storage.values`]: variance.values,
        [`${path}.variance.validity`]: variance.validity,
        [`${path}.status.complete`]: status?.complete,
        [`${path}.status.candidateOverflow`]: status?.candidateOverflow,
        [`${path}.status.overflow`]: status?.overflow,
        [`${path}.calibration`]: fields.calibration
      }
    };
  }

  validateRequirement(
    id,
    kind === 'splat-depth',
    `${path}.kind must be 'bands', 'local-kriging' or 'splat-depth'`
  );
  const fields = captureConstructionFields(input, ['mean', 'variance']);
  validateRequirement(id, fields.mean != null, `${path}.mean must be an expected depth port`);
  validateRequirement(
    id,
    fields.variance != null,
    `${path}.variance must be a depth variance port`
  );
  const samplingFields = ['cameraParameters', 'cameraKind', 'depthKind', 'splatDepth'] as const;
  const meanPort = captureConstructionFields(fields.mean, [
    ...samplingFields,
    'depth',
    'validity',
    'status',
    'width',
    'height',
    'statistic'
  ]);
  const variancePort = captureConstructionFields(fields.variance, [
    ...samplingFields,
    'variance',
    'validity',
    'status',
    'width',
    'height'
  ]);
  validateRequirement(
    id,
    meanPort.statistic === 'expected',
    `${path}.mean.statistic must be expected`
  );
  validateRequirement(
    id,
    meanPort.width === grid.width &&
      meanPort.height === grid.height &&
      variancePort.width === grid.width &&
      variancePort.height === grid.height,
    `${path}.mean and ${path}.variance dimensions must match grid.width and grid.height`
  );
  validateRequirement(
    id,
    samplingFields.every(field => meanPort[field] === variancePort[field]),
    `${path}.mean and ${path}.variance must match cameraParameters, cameraKind, depthKind and splatDepth`
  );
  const sampling = captureConstructionFields(meanPort, samplingFields);
  validateVarianceProductView(
    id,
    `${path}.mean.cameraParameters`,
    sampling.cameraParameters,
    'float32',
    GPU_SPLAT_CAMERA_PARAMETER_LENGTH
  );
  validateVarianceProductView(id, `${path}.mean.depth`, meanPort.depth, 'float32', cellCount);
  validateVarianceProductView(id, `${path}.mean.validity`, meanPort.validity, 'uint32', cellCount);
  validateVarianceProductView(
    id,
    `${path}.variance.variance`,
    variancePort.variance,
    'float32',
    cellCount
  );
  validateVarianceProductView(
    id,
    `${path}.variance.validity`,
    variancePort.validity,
    'uint32',
    cellCount
  );
  validateRequirement(id, meanPort.status != null, `${path}.mean.status must be given`);
  validateRequirement(id, variancePort.status != null, `${path}.variance.status must be given`);
  const meanCandidateOverflow = meanPort.status.candidateOverflow;
  const meanPrecisionCullCount = meanPort.status.precisionCullCount;
  const varianceCandidateOverflow = variancePort.status.candidateOverflow;
  const losses = [
    planLossFlag(id, `${path}.mean.status.candidateOverflow`, meanCandidateOverflow, 'nonzero'),
    planLossFlag(id, `${path}.mean.status.precisionCullCount`, meanPrecisionCullCount, 'nonzero'),
    planLossFlag(
      id,
      `${path}.variance.status.candidateOverflow`,
      varianceCandidateOverflow,
      'nonzero'
    )
  ];
  return {
    bands: {
      mean: {
        values: meanPort.depth,
        validity: meanPort.validity,
        scale: 1,
        offset: 0,
        noDataValue: NaN
      },
      variance: {
        values: variancePort.variance,
        validity: variancePort.validity,
        scale: 1,
        offset: 0,
        noDataValue: NaN
      }
    },
    sampling,
    losses,
    views: {
      [`${path}.mean.depth`]: meanPort.depth,
      [`${path}.mean.validity`]: meanPort.validity,
      [`${path}.mean.status.candidateOverflow`]: meanCandidateOverflow,
      [`${path}.mean.status.precisionCullCount`]: meanPrecisionCullCount,
      [`${path}.variance.variance`]: variancePort.variance,
      [`${path}.variance.validity`]: variancePort.validity,
      [`${path}.variance.status.candidateOverflow`]: varianceCandidateOverflow
    }
  };
}

export function snapshotVarianceProductStatus(
  id: string,
  status: GPUVarianceProductStatus
): Readonly<GPUVarianceProductStatus> {
  validateRequirement(id, status != null, 'output.status must be given');
  const snapshot = captureWritableStatusFields(id, status, ['approximation', 'inputIncomplete']);
  validateVarianceProductView(
    id,
    'output.status.approximation',
    snapshot.approximation,
    'uint32',
    1,
    1
  );
  validateVarianceProductView(
    id,
    'output.status.inputIncomplete',
    snapshot.inputIncomplete,
    'uint32',
    1,
    1
  );
  return snapshot;
}

export function validateVarianceProductPorts(
  id: string,
  inputs: ViewMap,
  outputs: ViewMap,
  cameras: ViewMap
): void {
  validateGraphOutputsDisjointFromInputs(id, outputs, {...inputs, ...cameras});
  const owners = new Map<object, string>();
  const graph = outputs['output.validity']?.buffer.graph;
  for (const [path, view] of Object.entries({...inputs, ...cameras, ...outputs})) {
    if (view) {
      validateRequirement(
        id,
        view.buffer.graph === graph,
        `${path} must use the graph of output.validity`
      );
    }
  }
  for (const [path, view] of Object.entries(outputs)) {
    if (!view) continue;
    const buffer = getGraphViewBufferIdentity(view);
    validateRequirement(
      id,
      !owners.has(buffer),
      `${path} must have a separate writable buffer from ${owners.get(buffer)}`
    );
    owners.set(buffer, path);
  }
}

export function preflightVarianceProduct<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  views: ViewMap,
  scratchBindingLength: number,
  scratchAllocationLength: number,
  maximumBindingCount: number
): void {
  validateGraphChunkBindingRanges(graph, id, views);
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'packed estimate scratch',
    scratchBindingLength * Float32Array.BYTES_PER_ELEMENT,
    'reduce grid cellCount'
  );
  validateMaximumCount(
    id,
    'packed estimate scratch bytes',
    scratchAllocationLength * Float32Array.BYTES_PER_ELEMENT,
    graph.device.limits.maxBufferSize,
    'maxBufferSize'
  );
  validateMaximumCount(
    id,
    'storage binding count',
    maximumBindingCount,
    graph.device.limits.maxStorageBuffersPerShaderStage,
    'maxStorageBuffersPerShaderStage'
  );
}

export function getVarianceBandShader(
  name: string,
  band: BandPlan,
  calibrationStart?: number,
  rejectSubnormal = false
) {
  const validityName = `${name}Validity`;
  const bindings: WGSLKernelBinding[] = [
    {name, view: band.values, access: 'read', type: rejectSubnormal ? 'u32' : 'f32'}
  ];
  if (band.validity) {
    bindings.push({name: validityName, view: band.validity, access: 'read', type: 'u32'});
  }
  const conditions = [
    '!isFiniteValue(rawValue)',
    ...(band.validity ? [`${validityName}[${validityName}Offset + row] == 0u`] : []),
    ...(calibrationStart !== undefined || Number.isNaN(band.noDataValue)
      ? []
      : [`rawValue == ${getWGSLFloatLiteral(band.noDataValue)}`])
  ];
  const calibrated =
    band.scale === 1 && band.offset === 0
      ? 'rawValue'
      : `rawValue * ${getWGSLFloatLiteral(band.scale)} + ${getWGSLFloatLiteral(band.offset)}`;
  return {
    bindings,
    declarations: /* wgsl */ `
fn read_${name}(row: u32) -> f32 {
  ${
    rejectSubnormal
      ? `let rawBits = ${name}[${name}Offset + row];
  if (isSubnormalVarianceWord(rawBits)) { return getNaN(); }
  let rawValue = bitcast<f32>(rawBits);`
      : `let rawValue = ${name}[${name}Offset + row];`
  }
  if (${conditions.join(' || ')}) { return getNaN(); }
  ${
    calibrationStart === undefined
      ? `return ${calibrated};`
      : `
  let calibrationOffset = bandCalibrationOffset + ${calibrationStart}u;
  let scale = bandCalibration[calibrationOffset];
  let offset = bandCalibration[calibrationOffset + 1u];
  let noDataValue = bandCalibration[calibrationOffset + 2u];
  if (!isFiniteValue(scale) || !isFiniteValue(offset) ||
      (bitcast<u32>(noDataValue) & 0x7fffffffu) == 0x7f800000u) { return getNaN(); }
  if (isFiniteValue(noDataValue) && rawValue == noDataValue) { return getNaN(); }
  if (scale == 1.0 && offset == 0.0) { return rawValue; }
  return rawValue * scale + offset;`
  }
}`
  };
}

export function getVarianceLossShader(losses: readonly VarianceInputLoss[]) {
  const bindings: WGSLKernelBinding[] = losses.map(({view}, index) => ({
    name: `sourceLoss${index}`,
    view,
    access: 'read',
    type: 'u32'
  }));
  const tests = losses.map(({incomplete}, index) => {
    const name = bindings[index].name;
    return `${name}[${name}Offset] != ${incomplete === 'not-complete' ? 1 : 0}u`;
  });
  return {bindings, incomplete: tests.join(' || ') || 'false'};
}

export function getVarianceInputShader(plan: VarianceInputPlan) {
  if ('kriging' in plan) {
    const {values, status} = plan.kriging;
    const bindings: WGSLKernelBinding[] = [
      {name: 'predictions', view: values, access: 'read', type: 'u32'},
      {name: 'predictionStatus', view: status, access: 'read', type: 'u32'}
    ];
    return {
      bindings,
      declarations: '',
      incomplete: `predictionStatus[predictionStatusOffset + index] != ${GPU_PREDICTION_STATUS.success}u ||
  isSubnormalVarianceWord(predictions[predictionsOffset + index * 4u + 1u])`,
      mean: 'bitcast<f32>(predictions[predictionsOffset + index * 4u])',
      variance: 'bitcast<f32>(predictions[predictionsOffset + index * 4u + 1u])'
    };
  }
  const mean = getVarianceBandShader(
    'meanValues',
    plan.bands.mean,
    plan.calibration ? 0 : undefined
  );
  const variance = getVarianceBandShader(
    'varianceValues',
    plan.bands.variance,
    plan.calibration ? GPU_VARIANCE_BAND_CALIBRATION_PARAMETER_LENGTH : undefined,
    true
  );
  const bindings = [...mean.bindings, ...variance.bindings];
  if (plan.calibration) {
    bindings.push({name: 'bandCalibration', view: plan.calibration, access: 'read', type: 'f32'});
  }
  return {
    bindings,
    declarations: mean.declarations + variance.declarations,
    incomplete: 'false',
    mean: 'read_meanValues(index)',
    variance: 'read_varianceValues(index)'
  };
}
