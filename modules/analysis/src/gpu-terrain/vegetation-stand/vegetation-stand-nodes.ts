// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateMaximumCount} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getAutomaticWGSLKernelWorkgroupSize,
  getWGSLKernelBinding,
  preflightWGSLKernelNode,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getRasterBufferBandNodes} from '../../raster-analysis/raster-band-utils';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import type {GPUVegetationStandModelProps} from './gpu-vegetation-stand-model';
import {
  STAND_ADVANCE_BODY,
  STAND_ADVANCE_WGSL,
  STAND_CHECK_PARAMETERS_BODY,
  STAND_CHECK_PARAMETERS_WGSL,
  STAND_CONTROL_WGSL,
  STAND_INITIALIZE_BODY,
  STAND_INITIALIZE_WGSL,
  STAND_LAYOUT_WGSL,
  STAND_PROPOSE_BODY,
  STAND_PROPOSE_WGSL,
  STAND_SPECIES_WGSL
} from './vegetation-stand-kernels';

const OPERATION = 'GPUVegetationStandModel';
// Published raster canonicalization dispatches one 8 × 8 workgroup per tile.
const RASTER_WORKGROUP_DIMENSION = 8;
const CONTROL_WORD_COUNT = 4;
const INPUT_BAND_NAMES = ['elevation', 'insolation', 'moisture'] as const;

export function getVegetationStandNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUVegetationStandModelProps & {maximumIterations: number},
  cellCount: number,
  views: Readonly<Record<string, GraphDataView>>
): GPUCommandNode<Parameters>[] {
  const {grid, parameters, speciesParameters, maximumIterations, output} = props;
  const speciesCount = output.species.length;
  const inputBands = INPUT_BAND_NAMES.map(name => props[name]);
  const {limits} = graph.device;
  validateMaximumCount(
    id,
    'storage bindings per shader stage',
    7,
    limits.maxStorageBuffersPerShaderStage,
    'maxStorageBuffersPerShaderStage'
  );
  if (inputBands.some(band => band.storage.kind === 'texture')) {
    validateMaximumCount(
      id,
      'sampled raster textures per shader stage',
      1,
      limits.maxSampledTexturesPerShaderStage,
      'maxSampledTexturesPerShaderStage'
    );
  }
  const needsConversion = inputBands.some(
    band =>
      band.storage.kind === 'texture' ||
      band.format !== 'float32' ||
      !band.validity ||
      band.scale !== undefined ||
      band.offset !== undefined ||
      band.noDataValue !== undefined
  );
  if (needsConversion) {
    for (const [name, size, limit, source] of [
      [
        'raster conversion workgroup size X',
        RASTER_WORKGROUP_DIMENSION,
        limits.maxComputeWorkgroupSizeX,
        'maxComputeWorkgroupSizeX'
      ],
      [
        'raster conversion workgroup size Y',
        RASTER_WORKGROUP_DIMENSION,
        limits.maxComputeWorkgroupSizeY,
        'maxComputeWorkgroupSizeY'
      ],
      [
        'raster conversion invocations per workgroup',
        RASTER_WORKGROUP_DIMENSION ** 2,
        limits.maxComputeInvocationsPerWorkgroup,
        'maxComputeInvocationsPerWorkgroup'
      ],
      [
        'grid.width raster conversion workgroups',
        Math.ceil(grid.width / RASTER_WORKGROUP_DIMENSION),
        limits.maxComputeWorkgroupsPerDimension,
        'maxComputeWorkgroupsPerDimension'
      ],
      [
        'grid.height raster conversion workgroups',
        Math.ceil(grid.height / RASTER_WORKGROUP_DIMENSION),
        limits.maxComputeWorkgroupsPerDimension,
        'maxComputeWorkgroupsPerDimension'
      ]
    ] as const) {
      validateMaximumCount(id, name, size, limit, source);
    }
  }
  const workgroupSize = getAutomaticWGSLKernelWorkgroupSize(cellCount);
  preflightWGSLKernelNode(graph, {
    id,
    operation: OPERATION,
    bindings: [],
    invocationCount: cellCount,
    workgroupSize
  });
  const wordBytes = Float32Array.BYTES_PER_ELEMENT;
  const stateLength = (speciesCount + 1) * cellCount;
  validateTerrainBindings(graph, id, views, {
    'conditioned environment': 4 * wordBytes * cellCount,
    'species suitability': speciesCount * wordBytes * cellCount,
    'stand cover state': stateLength * wordBytes,
    'recruitment proposals': maximumIterations === 0 ? 0 : 2 * wordBytes * cellCount,
    'simulation control': CONTROL_WORD_COUNT * wordBytes,
    'annual dispatch': maximumIterations === 0 ? 0 : 3 * wordBytes
  });

  const nodes: GPUCommandNode<Parameters>[] = [];
  const sources = INPUT_BAND_NAMES.map((name, index) => {
    const source = getRasterBufferBandNodes(
      graph,
      `${id}-${name}`,
      inputBands[index],
      grid,
      'reuse-canonical'
    );
    nodes.push(...source.nodes);
    return {name, band: source.band};
  });
  const scratch = <Format extends 'float32' | 'float32x4' | 'uint32' | 'uint32x2'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${id}-${name}`, format, length);
  const control = scratch('control', 'uint32', CONTROL_WORD_COUNT);
  const environment = scratch('environment', 'float32x4', cellCount);
  const suitability = scratch('suitability', 'float32', speciesCount * cellCount);
  const evenCover = scratch('even-cover', 'float32', stateLength);
  const append = (name: string, kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) => {
    nodes.push(createWGSLKernelNode(graph, {id: `${id}-${name}`, operation: OPERATION, ...kernel}));
  };
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');
  const settings = read('settings', parameters);
  const speciesSettings = read('speciesParameters', speciesParameters);
  const controlRead = read('control', control);
  const cellValidity = read('cellValidity', output.validity);
  const suitabilityRead = read('suitabilityValues', suitability);
  const rasterShape = {invocationCount: cellCount, workgroupSize};
  const cellConstants = {CELL_COUNT: cellCount, SPECIES_COUNT: speciesCount};

  // contract-allow: single-invocation species settings only, GPU_VEGETATION_STAND_MAXIMUM_SPECIES_COUNT = 8
  append('check-parameters', {
    invocationCount: 1,
    bindings: [settings, speciesSettings, write('control', control)],
    declarations: STAND_CHECK_PARAMETERS_WGSL,
    constants: {SPECIES_COUNT: speciesCount, MAXIMUM_ITERATIONS: maximumIterations},
    body: STAND_CHECK_PARAMETERS_BODY
  });
  append('condition-environment', {
    ...rasterShape,
    bindings: [
      ...sources.flatMap(({name, band}) => [
        read(`${name}Values`, band.storage.values),
        ...(band.validity ? [read(`${name}Validity`, band.validity)] : [])
      ]),
      write('environment', environment)
    ],
    declarations: IS_FINITE_VALUE_WGSL,
    body: /* wgsl */ `
  ${sources.map(({name}) => `let ${name} = ${name}Values[${name}ValuesOffset + index];`).join('\n  ')}
  let usable = insolation >= 0.0 && ${sources
    .map(
      ({name, band}) =>
        `isFiniteValue(${name})${band.validity ? ` && ${name}Validity[${name}ValidityOffset + index] != 0u` : ''}`
    )
    .join(' &&\n    ')};
  let start = environmentOffset + 4u * index;
  environment[start] = elevation;
  environment[start + 1u] = insolation;
  environment[start + 2u] = moisture;
  environment[start + 3u] = select(0.0, 1.0, usable);`
  });
  append('initialize-cover', {
    ...rasterShape,
    bindings: [
      read('environment', environment),
      controlRead,
      speciesSettings,
      write('cellValidity', output.validity),
      write('standCover', evenCover),
      write('suitabilityValues', suitability)
    ],
    declarations: STAND_INITIALIZE_WGSL,
    constants: cellConstants,
    body: STAND_INITIALIZE_BODY
  });

  const oddCover = maximumIterations > 0 ? scratch('odd-cover', 'float32', stateLength) : undefined;
  if (oddCover) {
    const proposals = scratch('proposals', 'uint32x2', cellCount);
    const gate = createWGSLDispatchGate(graph, {
      id: `${id}-annual-dispatch`,
      operation: OPERATION,
      shapes: [[cellCount, workgroupSize]]
    });
    const dispatch = gate.getGate(0);
    const gridConstants = {...cellConstants, GRID_WIDTH: grid.width, GRID_HEIGHT: grid.height};
    for (let yearIndex = 0; yearIndex < maximumIterations; yearIndex++) {
      const previous = yearIndex % 2 === 0 ? evenCover : oddCover;
      const destination = yearIndex % 2 === 0 ? oddCover : evenCover;
      const annualReads = [
        read('previousCover', previous),
        suitabilityRead,
        cellValidity,
        speciesSettings
      ];
      append(`year-${yearIndex}-gate`, {
        invocationCount: 1,
        bindings: [controlRead, gate.binding],
        declarations: `${STAND_CONTROL_WGSL}\noverride YEAR_INDEX: u32;`,
        constants: {YEAR_INDEX: yearIndex},
        body: /* wgsl */ `
  ${gate.armWGSL}
  if (YEAR_INDEX >= control[controlOffset + EXECUTED_YEARS]) {
    ${gate.disarmWGSL}
  }`
      });
      append(`year-${yearIndex}-propose`, {
        ...rasterShape,
        ...dispatch,
        variant: 'stand-propose-recruitment',
        bindings: [...annualReads, settings, write('proposals', proposals)],
        declarations: STAND_PROPOSE_WGSL,
        constants: {...gridConstants, YEAR_INDEX: yearIndex},
        body: STAND_PROPOSE_BODY
      });
      append(`year-${yearIndex}-advance`, {
        ...rasterShape,
        ...dispatch,
        variant: 'stand-advance-cover',
        bindings: [...annualReads, read('proposals', proposals), write('nextCover', destination)],
        declarations: STAND_ADVANCE_WGSL,
        constants: gridConstants,
        body: STAND_ADVANCE_BODY
      });
    }
  }

  for (const [speciesIndex, species] of output.species.entries()) {
    append(`publish-species-${speciesIndex}`, {
      ...rasterShape,
      bindings: [
        ...(oddCover ? [controlRead, read('oddCover', oddCover)] : []),
        read('evenCover', evenCover),
        cellValidity,
        speciesSettings,
        write('biomass', species.biomass),
        write('cover', species.cover)
      ],
      declarations: `${GET_NAN_WGSL}${STAND_LAYOUT_WGSL}${STAND_CONTROL_WGSL}${STAND_SPECIES_WGSL}
override SPECIES_INDEX: u32;`,
      constants: {CELL_COUNT: cellCount, SPECIES_INDEX: speciesIndex},
      body: /* wgsl */ `
  var resultCover = getNaN();
  var resultBiomass = resultCover;
  if (cellValidity[cellValidityOffset + index] != 0u) {
    let coverIndex = getCoverIndex(index, SPECIES_INDEX);
    resultCover = evenCover[evenCoverOffset + coverIndex];
    ${
      oddCover
        ? /* wgsl */ `if ((control[controlOffset + EXECUTED_YEARS] & 1u) != 0u) {
      resultCover = oddCover[oddCoverOffset + coverIndex];
    }`
        : ''
    }
    resultBiomass = resultCover * getSpeciesParameter(SPECIES_INDEX, MAXIMUM_BIOMASS);
  }
  cover[coverOffset + index] = resultCover;
  biomass[biomassOffset + index] = resultBiomass;`
    });
  }
  const status = output.status;
  append('publish-status', {
    invocationCount: 1,
    bindings: [
      controlRead,
      write('validity', status.validity),
      write('iterationCount', status.iterationCount),
      write('converged', status.converged),
      write('iterationLimitReached', status.iterationLimitReached)
    ],
    declarations: STAND_CONTROL_WGSL,
    body: /* wgsl */ `
  validity[validityOffset] = control[controlOffset + SPECIES_PARAMETERS_VALID];
  iterationCount[iterationCountOffset] = control[controlOffset + EXECUTED_YEARS];
  converged[convergedOffset] = control[controlOffset + HORIZON_REACHED];
  iterationLimitReached[iterationLimitReachedOffset] = control[controlOffset + YEAR_LIMIT_REACHED];`
  });
  return nodes;
}
