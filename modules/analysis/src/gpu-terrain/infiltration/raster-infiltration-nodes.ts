// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {validateMaximumCount} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  preflightWGSLKernelNode
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getRasterBufferBandNodes} from '../../raster-analysis/raster-band-utils';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import type {GPURasterInfiltrationProps} from './gpu-raster-infiltration';
import {
  getInfiltrationStepBody,
  INFILTRATION_GREEN_AMPT_WGSL,
  INFILTRATION_PUBLISH_RASTERS_WGSL,
  INFILTRATION_PUBLISH_STATUS_WGSL,
  INFILTRATION_RANGE_WGSL,
  INFILTRATION_SCS_WGSL,
  INFILTRATION_STEP_WGSL
} from './raster-infiltration-kernels';
import {
  GPU_RASTER_INFILTRATION_DEFAULT_MAXIMUM_ITERATIONS,
  INFILTRATION_MAXIMUM_RATE,
  INFILTRATION_MAXIMUM_SUCTION_HEAD,
  INFILTRATION_PARAMETER_WORDS
} from './raster-infiltration-parameters';

const OPERATION = 'GPURasterInfiltration';
const REDUCTION_WORKGROUP_SIZE = 256;
// Both published raster band conversions dispatch an 8 × 8 tile.
const RASTER_CONVERSION_WORKGROUP_DIMENSION = 8;

function getInfiltrationReductionShapes(cellCount: number): number[] {
  const shapes = [];
  do {
    shapes.push(cellCount);
    cellCount = Math.ceil(cellCount / REDUCTION_WORKGROUP_SIZE);
  } while (cellCount > 1);
  return shapes;
}

/** Published GPUReduction has one command per 256-row level and one finalizer. */
export function getInfiltrationReductionNodeCount(cellCount: number): number {
  return getInfiltrationReductionShapes(cellCount).length + 1;
}

function getSoilFields(model: GPURasterInfiltrationProps['model']) {
  return model.method === 'green-ampt'
    ? ([
        ['hydraulicConductivity', model.hydraulicConductivity, 0, INFILTRATION_MAXIMUM_RATE],
        [
          'wettingFrontSuctionHead',
          model.wettingFrontSuctionHead,
          0,
          INFILTRATION_MAXIMUM_SUCTION_HEAD
        ],
        ['moistureDeficit', model.moistureDeficit, 0, 1]
      ] as const)
    : ([
        ['curveNumber', model.curveNumber, 1, 100],
        ['initialAbstractionRatio', undefined, 0, 1]
      ] as const);
}

export function getInfiltrationCommandNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPURasterInfiltrationProps,
  cellCount: number,
  views: Readonly<Record<string, GraphDataView>>
): GPUCommandNode<Parameters>[] {
  const {grid, model, rainfall, output, state, parameters} = props;
  const greenAmpt = model.method === 'green-ampt';
  const sourceSoilFields = getSoilFields(model);
  // Preparation writes the soil buffer, reads one value and mask per canonical band,
  // and reads settings only for scalar fields. Advance always needs seven bindings.
  const soilBandCount = sourceSoilFields.filter(([, band]) => band !== undefined).length;
  const readsSoilSettings = soilBandCount < sourceSoilFields.length;
  const bindingCount = Math.max(7, 1 + 2 * soilBandCount + Number(readsSoilSettings));
  validateMaximumCount(
    id,
    'infiltration storage bindings per shader stage',
    bindingCount,
    graph.device.limits.maxStorageBuffersPerShaderStage,
    'maxStorageBuffersPerShaderStage'
  );
  const needsSampledTexture =
    rainfall.storage.kind === 'texture' ||
    sourceSoilFields.some(([, band]) => band?.storage.kind === 'texture');
  if (needsSampledTexture) {
    validateMaximumCount(
      id,
      'raster conversion sampled textures per shader stage',
      1,
      graph.device.limits.maxSampledTexturesPerShaderStage,
      'maxSampledTexturesPerShaderStage'
    );
  }
  const {maxComputeWorkgroupsPerDimension, maxComputeWorkgroupSizeY} = graph.device.limits;
  validateMaximumCount(
    id,
    'raster conversion workgroup size Y',
    RASTER_CONVERSION_WORKGROUP_DIMENSION,
    maxComputeWorkgroupSizeY,
    'maxComputeWorkgroupSizeY'
  );
  for (const [dimension, extent] of [
    ['width', grid.width],
    ['height', grid.height]
  ] as const) {
    validateMaximumCount(
      id,
      `grid.${dimension} raster conversion workgroup count`,
      Math.ceil(extent / RASTER_CONVERSION_WORKGROUP_DIMENSION),
      maxComputeWorkgroupsPerDimension,
      'maxComputeWorkgroupsPerDimension'
    );
  }
  preflightWGSLKernelNode(graph, {
    id,
    operation: OPERATION,
    bindings: [],
    invocationCount: cellCount
  });
  for (const invocationCount of getInfiltrationReductionShapes(cellCount)) {
    preflightWGSLKernelNode(graph, {
      id,
      operation: OPERATION,
      bindings: [],
      invocationCount,
      workgroupSize: REDUCTION_WORKGROUP_SIZE
    });
  }
  validateTerrainBindings(graph, id, views, {
    'prepared soil': 4 * Float32Array.BYTES_PER_ELEMENT * cellCount,
    'step results': 4 * Float32Array.BYTES_PER_ELEMENT * cellCount,
    'cell iteration status': Uint32Array.BYTES_PER_ELEMENT * cellCount
  });

  const rainfallSource = getRasterBufferBandNodes(graph, `${id}-rainfall`, rainfall, grid, true);
  const soilSources = sourceSoilFields.map(
    ([name, band, minimum, maximum]) =>
      [
        name,
        band ? getRasterBufferBandNodes(graph, `${id}-${name}`, band, grid, true) : undefined,
        minimum,
        maximum
      ] as const
  );
  const soilFields = soilSources.map(
    ([name, source, minimum, maximum]) => [name, source?.band, minimum, maximum] as const
  );
  const rasterNodes = [
    ...rainfallSource.nodes,
    ...soilSources.flatMap(([, source]) => source?.nodes ?? [])
  ];

  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');
  const soil = createTransientView(graph, `${id}-soil`, 'float32x4', cellCount);
  const result = createTransientView(graph, `${id}-result`, 'float32x4', cellCount);
  const cellIterations = createTransientView(graph, `${id}-cell-iterations`, 'uint32', cellCount);
  const maximumStatus = createTransientView(graph, `${id}-maximum-status`, 'uint32', 1);
  const settings = read('settings', parameters);
  const prepareSoil = createWGSLKernelNode(graph, {
    id: `${id}-prepare-soil`,
    operation: OPERATION,
    invocationCount: cellCount,
    bindings: [
      ...(readsSoilSettings ? [settings] : []),
      ...soilFields.flatMap(([name, band]) => [
        ...(band ? [read(name, band.storage.values)] : []),
        ...(band?.validity ? [read(`${name}Validity`, band.validity)] : [])
      ]),
      write('soil', soil)
    ],
    declarations: INFILTRATION_RANGE_WGSL,
    body: /* wgsl */ `
  ${soilFields.map(([name, band]) => `let ${name}Value = ${band ? `${name}[${name}Offset + index]` : `settings[settingsOffset + ${INFILTRATION_PARAMETER_WORDS[name]}u]`};`).join('\n  ')}
  let usable = ${soilFields
    .map(
      ([name, band, minimum, maximum]) =>
        `${band?.validity ? `${name}Validity[${name}ValidityOffset + index] != 0u && ` : ''}inInfiltrationRange(${name}Value, ${minimum}.0, ${maximum}.0)`
    )
    .join(' &&\n    ')};
  let row = soilOffset + 4u * index;
  ${
    greenAmpt
      ? `
  soil[row] = hydraulicConductivityValue;
  soil[row + 1u] = wettingFrontSuctionHeadValue * moistureDeficitValue;`
      : `
  soil[row] = curveNumberValue;
  soil[row + 1u] = initialAbstractionRatioValue;`
  }
  soil[row + 3u] = select(0.0, 1.0, usable);`
  });
  const advance = createWGSLKernelNode(graph, {
    id: `${id}-advance`,
    operation: OPERATION,
    invocationCount: cellCount,
    bindings: [
      read('soil', soil),
      read('rain', rainfallSource.band.storage.values),
      ...(rainfallSource.band.validity ? [read('rainValidity', rainfallSource.band.validity)] : []),
      settings,
      write('eventDepths', state.eventDepths),
      write('result', result),
      write('cellIterations', cellIterations)
    ],
    declarations:
      INFILTRATION_STEP_WGSL + (greenAmpt ? INFILTRATION_GREEN_AMPT_WGSL : INFILTRATION_SCS_WGSL),
    ...(greenAmpt
      ? {
          constants: {
            MAXIMUM_ITERATIONS:
              props.maximumIterations ?? GPU_RASTER_INFILTRATION_DEFAULT_MAXIMUM_ITERATIONS
          }
        }
      : {}),
    body: getInfiltrationStepBody(Boolean(rainfallSource.band.validity), greenAmpt)
  });
  const publishRasters = createWGSLKernelNode(graph, {
    id: `${id}-publish-rasters`,
    operation: OPERATION,
    invocationCount: cellCount,
    bindings: [
      read('result', result),
      write('infiltrationRate', output.infiltrationRate),
      write('cumulativeInfiltration', output.cumulativeInfiltration),
      write('rainfallExcessRate', output.rainfallExcessRate),
      write('validity', output.validity)
    ],
    body: INFILTRATION_PUBLISH_RASTERS_WGSL
  });
  const reduction = new GPUReduction({
    id: `${id}-reduce-iterations`,
    input: cellIterations,
    output: maximumStatus,
    operation: 'max'
  }).getCommandNodes(graph);
  const publishStatus = createWGSLKernelNode(graph, {
    id: `${id}-publish-status`,
    operation: OPERATION,
    invocationCount: 1,
    bindings: [
      read('maximumStatus', maximumStatus),
      write('iterationCount', output.status.iterationCount),
      write('iterationLimitReached', output.status.iterationLimitReached),
      write('converged', output.status.converged)
    ],
    body: INFILTRATION_PUBLISH_STATUS_WGSL
  });
  return [...rasterNodes, prepareSoil, advance, publishRasters, ...reduction, publishStatus];
}
