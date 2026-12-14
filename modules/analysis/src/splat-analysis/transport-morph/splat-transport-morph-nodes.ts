// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateMaximumCount
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getSegmentSumDispatchShape} from '../../analysis-core/kernels/sorted-segment-sums';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSplatScene} from '../operations/splat-scene';
import {
  MORPH_BLOCK_MASS_WGSL,
  MORPH_GLOBAL_DESTINATION_COUNT,
  MORPH_GLOBAL_SOURCE_COUNT
} from './blocked/splat-blocked-transport-morph-kernels';
import type {GPUSplatTransportMorphOutput} from './gpu-splat-transport-morph';
import {
  MORPH_LAYOUT_WGSL,
  MORPH_MASS_WGSL,
  MORPH_PAIR_GEOMETRY_WGSL,
  MORPH_PAIR_WORDS,
  MORPH_PARAMETERS_WGSL,
  MORPH_REDUCTION_WGSL,
  MORPH_RESIDUAL_WGSL,
  MORPH_ROW_VALIDITY_WGSL,
  MORPH_ROW_WORDS,
  MORPH_STATE,
  MORPH_STATE_WORDS
} from './splat-transport-morph-kernels';
import {MORPH_PAIR_TILE_SIDE} from './splat-transport-morph-parameters';

// Attribute publication binds five inputs and three outputs in one dispatch.
const MAXIMUM_STORAGE_BINDINGS = 8;
const stateSlot = (word: keyof typeof MORPH_STATE) => `stateOffset + ${MORPH_STATE[word]}u`;

export type SplatTransportPairOutput = Omit<
  GPUSplatTransportMorphOutput,
  'maximumMarginalError' | 'status'
>;

type SplatTransportBlock = {
  sourceRowBase: number;
  destinationRowBase: number;
  state: GraphDataView<'uint32'>;
  globalPopulation: GraphDataView<'uint32'>;
  /** A sole block within the dense limits uses the original dense dispatch. */
  tiled: boolean;
};

export function validateSplatTransportDeviceLimits<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  sourceCount: number,
  destinationCount: number,
  tiled = false,
  oneSidedMask = false
) {
  const pairCount = sourceCount * destinationCount;
  const marginalCount = sourceCount + destinationCount;
  const [, workgroupSize] = getSegmentSumDispatchShape(sourceCount);
  const limits = graph.device.limits;
  validateMaximumCount(
    id,
    'storage bindings',
    pairCount > 0 ? MAXIMUM_STORAGE_BINDINGS : oneSidedMask ? 7 : 6,
    limits.maxStorageBuffersPerShaderStage
  );
  validateMaximumCount(id, 'workgroupSize (X)', workgroupSize, limits.maxComputeWorkgroupSizeX);
  validateMaximumCount(
    id,
    'workgroupSize (invocations)',
    workgroupSize,
    limits.maxComputeInvocationsPerWorkgroup
  );
  validateMaximumCount(
    id,
    'workgroup storage byteLength',
    workgroupSize * Float32Array.BYTES_PER_ELEMENT,
    limits.maxComputeWorkgroupStorageSize
  );
  const tileCount =
    Math.ceil(sourceCount / MORPH_PAIR_TILE_SIDE) *
    Math.ceil(destinationCount / MORPH_PAIR_TILE_SIDE);
  // A direct pair dispatch uses at least 32 lanes per group, so under the legacy row caps
  // it never needs more groups than there are marginal rows. Tiles can exceed that bound.
  validateCapacity(id, 'maxComputeWorkgroupsPerDimension', limits.maxComputeWorkgroupsPerDimension);
  validateMaximumCount(
    id,
    'dispatch workgroups',
    pairCount === 0 ? 1 : Math.max(marginalCount, tiled ? tileCount : 0),
    limits.maxComputeWorkgroupsPerDimension ** 3
  );
  const tableSizes =
    pairCount === 0
      ? ([['one-sided rows', marginalCount * MORPH_ROW_WORDS]] as const)
      : ([
          ['sourceRows', sourceCount * MORPH_ROW_WORDS],
          ['destinationRows', destinationCount * MORPH_ROW_WORDS],
          ['pairs', pairCount * MORPH_PAIR_WORDS],
          ['potentials', marginalCount],
          ['state', MORPH_STATE_WORDS],
          ['dispatch', 12]
        ] as const);
  for (const [name, words] of tableSizes) {
    const byteLength = words * Uint32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      byteLength,
      'requires storage for the exhaustive splat transport tables'
    );
    validateMaximumCount(
      id,
      `${name} buffer byteLength`,
      byteLength,
      limits.maxBufferSize,
      'maxBufferSize'
    );
  }
}

export function createSplatTransportRowNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  name: string,
  scene: GPUSplatScene,
  rows: GraphDataView<'float32'>
) {
  const bind = getWGSLKernelBinding;
  const color = scene.colors!;
  const colorBinding =
    color.format === 'unorm8x4'
      ? {name: 'colors', view: color, type: 'u32' as const, access: 'read' as const}
      : bind('colors', color);
  return createWGSLKernelNode(graph, {
    id: `${id}-prepare-${name}`,
    operation: id,
    invocationCount: scene.positions.length,
    bindings: [
      bind('positions', scene.positions),
      bind('scales', scene.scales),
      bind('rotations', scene.rotations),
      bind('opacities', scene.opacities),
      colorBinding,
      ...(scene.mask ? [bind('mask', scene.mask)] : []),
      bind('prepared', rows, 'read_write')
    ],
    declarations: MORPH_LAYOUT_WGSL + MORPH_ROW_VALIDITY_WGSL,
    body: /* wgsl */ `
      let rowBase = preparedOffset + index * ROW_WORDS;
      prepared[rowBase + ROW_ELIGIBILITY] = 0.0;
      ${scene.mask ? 'if (mask[maskOffset + index] == 0u) { return; }' : ''}
      let positionBase = positionsOffset + 3u * index;
      let scaleBase = scalesOffset + 3u * index;
      let rotationBase = rotationsOffset + 4u * index;
      let position = vec3f(positions[positionBase], positions[positionBase + 1u], positions[positionBase + 2u]);
      let scale = vec3f(scales[scaleBase], scales[scaleBase + 1u], scales[scaleBase + 2u]);
      let rotation = vec4f(rotations[rotationBase], rotations[rotationBase + 1u],
        rotations[rotationBase + 2u], rotations[rotationBase + 3u]);
      let opacity = opacities[opacitiesOffset + index];
      ${
        color.format === 'unorm8x4'
          ? 'let color = unpack4x8unorm(colors[colorsOffset + index]);'
          : `let colorBase = colorsOffset + 4u * index;
             let color = vec4f(colors[colorBase], colors[colorBase + 1u], colors[colorBase + 2u], colors[colorBase + 3u]);`
      }
      if (!morphRowValid(position, scale, rotation, opacity, color)) {
        prepared[rowBase + ROW_ELIGIBILITY] = -1.0;
        return;
      }
      prepared[rowBase + ROW_ELIGIBILITY] = 1.0;
      prepared[rowBase + ROW_OPACITY] = opacity;
      for (var axis = 0u; axis < 3u; axis++) {
        prepared[rowBase + axis] = position[axis];
        prepared[rowBase + ROW_SCALE + axis] = scale[axis];
      }
      for (var component = 0u; component < 4u; component++) {
        prepared[rowBase + ROW_ROTATION + component] = rotation[component];
        prepared[rowBase + ROW_COLOR + component] = color[component];
      }
    `
  });
}

export function createSplatTransportSolve<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  source: GPUSplatScene,
  destination: GPUSplatScene,
  parameters: GraphDataView<'float32'>,
  maximumIterations: number,
  output: SplatTransportPairOutput,
  block?: SplatTransportBlock
) {
  const sourceCount = source.positions.length;
  const destinationCount = destination.positions.length;
  const pairCount = sourceCount * destinationCount;
  const marginalCount = sourceCount + destinationCount;
  const [sourceInvocations, workgroupSize] = getSegmentSumDispatchShape(sourceCount);
  const [destinationInvocations] = getSegmentSumDispatchShape(destinationCount);
  const [residualInvocations] = getSegmentSumDispatchShape(marginalCount);
  const tileColumns = Math.ceil(destinationCount / MORPH_PAIR_TILE_SIDE);
  const tileRows = Math.ceil(sourceCount / MORPH_PAIR_TILE_SIDE);
  const tileSize = MORPH_PAIR_TILE_SIDE ** 2;
  const tiled = block?.tiled ?? false;

  const storage = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const sourceRows = storage('source-rows', sourceCount * MORPH_ROW_WORDS);
  const destinationRows = storage('destination-rows', destinationCount * MORPH_ROW_WORDS);
  const pairs = storage('pairs', pairCount * MORPH_PAIR_WORDS);
  const potentials = storage('potentials', marginalCount);
  const state =
    block?.state ?? createTransientView(graph, `${id}-state`, 'uint32', MORPH_STATE_WORDS);
  const dispatch = createWGSLDispatchGate(graph, {
    id: `${id}-round-dispatch`,
    operation: id,
    shapes: [
      [sourceInvocations, workgroupSize],
      [destinationInvocations, workgroupSize],
      [residualInvocations, workgroupSize],
      [pairCount]
    ]
  });

  const shapeOverrides = `override SOURCE_COUNT: u32; override DESTINATION_COUNT: u32;`;
  const shapeConstants = {SOURCE_COUNT: sourceCount, DESTINATION_COUNT: destinationCount};
  const cooperative = {guardIndex: false, workgroupSize} as const;
  // A packed 3D dispatch may round up its last row of workgroups. This guard is uniform.
  const guardWorkgroup = `if (workgroupIndex >= INVOCATION_COUNT / ${workgroupSize}u) { return; }`;
  const bind = getWGSLKernelBinding;
  const parameterBinding = bind('parameters', parameters);
  const preparedBindings = [
    bind('sourceRows', sourceRows),
    bind('destinationRows', destinationRows)
  ];
  const stateRead = bind('state', state);
  const stateWrite = bind('state', state, 'read_write');
  const stateAtomic = bind('state', state, 'atomic');
  const pairsRead = bind('pairs', pairs);
  const massRead = bind('transportMass', output.transportMass);
  const declare = (
    name: string,
    properties: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ) => createWGSLKernelNode(graph, {id: `${id}-${name}`, operation: id, ...properties});

  const nodes = [
    createSplatTransportRowNode(graph, id, 'source', source, sourceRows),
    createSplatTransportRowNode(graph, id, 'destination', destination, destinationRows),
    declare('initialize', {
      ...cooperative,
      invocationCount: workgroupSize,
      bindings: [...preparedBindings, stateWrite, bind('potentials', potentials, 'read_write')],
      declarations: shapeOverrides + MORPH_LAYOUT_WGSL + MORPH_REDUCTION_WGSL,
      constants: shapeConstants,
      body: /* wgsl */ `
        var sourceFlag = 0.0;
        var destinationFlag = 0.0;
        if (index < SOURCE_COUNT) {
          sourceFlag = sourceRows[sourceRowsOffset + index * ROW_WORDS + ROW_ELIGIBILITY];
          potentials[potentialsOffset + index] = 0.0;
        }
        if (index < DESTINATION_COUNT) {
          destinationFlag = destinationRows[destinationRowsOffset + index * ROW_WORDS + ROW_ELIGIBILITY];
          potentials[potentialsOffset + SOURCE_COUNT + index] = 0.0;
        }
        let validSource = morphSum(max(0.0, sourceFlag), localInvocationIndex);
        let validDestination = morphSum(max(0.0, destinationFlag), localInvocationIndex);
        let invalid = morphSum(max(0.0, -sourceFlag) + max(0.0, -destinationFlag), localInvocationIndex);
        if (localInvocationIndex == 0u) {
          state[${stateSlot('sourceCount')}] = u32(validSource);
          state[${stateSlot('destinationCount')}] = u32(validDestination);
          state[${stateSlot('invalidCount')}] = u32(invalid);
          state[${stateSlot('unresolvedCount')}] = 0u;
          state[${stateSlot('canSolve')}] = 0u;
          state[${stateSlot('iterationCount')}] = 0u;
          state[${stateSlot('converged')}] = 0u;
          state[${stateSlot('error')}] = bitcast<u32>(morphMissing());
        }
      `
    }),
    declare('prepare-pairs', {
      invocationCount: tiled ? tileRows * tileColumns * tileSize : pairCount,
      workgroupSize: tiled ? tileSize : undefined,
      bindings: [
        ...preparedBindings,
        parameterBinding,
        bind('pairs', pairs, 'read_write'),
        stateAtomic
      ],
      declarations:
        (tiled
          ? shapeOverrides + 'override TILE_COLUMNS: u32;'
          : 'override DESTINATION_COUNT: u32;') +
        MORPH_LAYOUT_WGSL +
        MORPH_PAIR_GEOMETRY_WGSL +
        MORPH_PARAMETERS_WGSL,
      constants: tiled
        ? {...shapeConstants, TILE_COLUMNS: tileColumns}
        : {DESTINATION_COUNT: destinationCount},
      body: /* wgsl */ `
        ${
          tiled
            ? /* wgsl */ `
          let sourceIndex = (workgroupIndex / TILE_COLUMNS) * ${MORPH_PAIR_TILE_SIDE}u +
            localInvocationIndex / ${MORPH_PAIR_TILE_SIDE}u;
          let destinationIndex = (workgroupIndex % TILE_COLUMNS) * ${MORPH_PAIR_TILE_SIDE}u +
            localInvocationIndex % ${MORPH_PAIR_TILE_SIDE}u;
          if (sourceIndex >= SOURCE_COUNT || destinationIndex >= DESTINATION_COUNT) { return; }
          let sourceBase = sourceRowsOffset + ROW_WORDS * sourceIndex;
          let destinationBase = destinationRowsOffset + ROW_WORDS * destinationIndex;
          let pairBase = pairsOffset + (sourceIndex * DESTINATION_COUNT + destinationIndex) * PAIR_WORDS;
        `
            : /* wgsl */ `
          let sourceBase = sourceRowsOffset + ROW_WORDS * (index / DESTINATION_COUNT);
          let destinationBase = destinationRowsOffset + ROW_WORDS * (index % DESTINATION_COUNT);
          let pairBase = pairsOffset + index * PAIR_WORDS;
        `
        }
        pairs[pairBase] = NO_PAIR;
        if (sourceRows[sourceBase + ROW_ELIGIBILITY] <= 0.0 ||
            destinationRows[destinationBase + ROW_ELIGIBILITY] <= 0.0 ||
            !morphParametersValid()) { return; }
        let sourcePosition = vec3f(sourceRows[sourceBase], sourceRows[sourceBase + 1u],
          sourceRows[sourceBase + 2u]);
        let destinationPosition = vec3f(destinationRows[destinationBase], destinationRows[destinationBase + 1u],
          destinationRows[destinationBase + 2u]);
        let sourceScaleBase = sourceBase + ROW_SCALE;
        let destinationScaleBase = destinationBase + ROW_SCALE;
        let sourceRotationBase = sourceBase + ROW_ROTATION;
        let destinationRotationBase = destinationBase + ROW_ROTATION;
        let pair = getMorphPair(
          destinationPosition - sourcePosition,
          vec3f(sourceRows[sourceScaleBase], sourceRows[sourceScaleBase + 1u], sourceRows[sourceScaleBase + 2u]),
          vec4f(sourceRows[sourceRotationBase], sourceRows[sourceRotationBase + 1u],
            sourceRows[sourceRotationBase + 2u], sourceRows[sourceRotationBase + 3u]),
          vec3f(destinationRows[destinationScaleBase], destinationRows[destinationScaleBase + 1u],
            destinationRows[destinationScaleBase + 2u]),
          vec4f(destinationRows[destinationRotationBase], destinationRows[destinationRotationBase + 1u],
            destinationRows[destinationRotationBase + 2u], destinationRows[destinationRotationBase + 3u]),
          parameters[parametersOffset], parameters[parametersOffset + 1u]
        );
        if (pair.logKernel == NO_PAIR) {
          atomicAdd(&state[${stateSlot('unresolvedCount')}], 1u);
          return;
        }
        pairs[pairBase] = pair.logKernel;
        for (var axis = 0u; axis < 3u; axis++) {
          pairs[pairBase + PAIR_SCALES + axis] = pair.scale[axis];
        }
        for (var component = 0u; component < 4u; component++) {
          pairs[pairBase + PAIR_ROTATION + component] = pair.rotation[component];
        }
      `
    }),
    declare('center-log-kernel', {
      ...cooperative,
      invocationCount: sourceInvocations,
      bindings: [bind('pairs', pairs, 'read_write')],
      declarations: 'override DESTINATION_COUNT: u32;' + MORPH_LAYOUT_WGSL + MORPH_REDUCTION_WGSL,
      constants: {DESTINATION_COUNT: destinationCount},
      body: /* wgsl */ `
        ${guardWorkgroup}
        let lane = localInvocationIndex;
        let pairBase = pairsOffset + PAIR_WORDS * (workgroupIndex * DESTINATION_COUNT + lane);
        var logKernel = NO_PAIR;
        if (lane < DESTINATION_COUNT) { logKernel = pairs[pairBase]; }
        let rowMaximum = morphMax(logKernel, lane);
        if (logKernel != NO_PAIR) {
          // A constant per row is absorbed by its dual and leaves the balanced plan unchanged.
          pairs[pairBase] = logKernel - rowMaximum;
        }
      `
    }),
    declare('arm-sinkhorn', {
      invocationCount: 1,
      bindings: [stateWrite, parameterBinding, dispatch.binding],
      declarations: IS_FINITE_VALUE_WGSL + MORPH_PARAMETERS_WGSL,
      body: /* wgsl */ `
        if (morphParametersValid() && state[${stateSlot('sourceCount')}] != 0u &&
            state[${stateSlot('destinationCount')}] != 0u && state[${stateSlot('unresolvedCount')}] == 0u) {
          state[${stateSlot('canSolve')}] = 1u;
          ${dispatch.armWGSL}
        } else {
          ${dispatch.disarmWGSL}
        }
      `
    })
  ];

  const update = (side: 'source' | 'destination', iteration: number) => {
    const isSource = side === 'source';
    const pairIndex = isSource
      ? 'row * DESTINATION_COUNT + lane'
      : 'lane * DESTINATION_COUNT + row';
    const otherIndex = isSource ? 'SOURCE_COUNT + lane' : 'lane';
    const writtenIndex = isSource ? 'row' : 'SOURCE_COUNT + row';
    const population = stateSlot(isSource ? 'sourceCount' : 'destinationCount');
    return declare(`update-${side}-${iteration}`, {
      ...cooperative,
      ...dispatch.getGate(isSource ? 0 : 1),
      invocationCount: isSource ? sourceInvocations : destinationInvocations,
      bindings: [pairsRead, bind('potentials', potentials, 'read_write'), stateRead],
      declarations: shapeOverrides + MORPH_LAYOUT_WGSL + MORPH_REDUCTION_WGSL,
      constants: shapeConstants,
      body: /* wgsl */ `
        ${guardWorkgroup}
        let row = workgroupIndex;
        let lane = localInvocationIndex;
        var logTerm = NO_PAIR;
        if (lane < ${isSource ? 'DESTINATION_COUNT' : 'SOURCE_COUNT'}) {
          let logKernel = pairs[pairsOffset + PAIR_WORDS * (${pairIndex})];
          if (logKernel != NO_PAIR) {
            logTerm = logKernel + potentials[potentialsOffset + ${otherIndex}];
          }
        }
        let maximum = morphMax(logTerm, lane);
        let normalizer = morphSum(select(0.0, exp(logTerm - maximum), logTerm != NO_PAIR), lane);
        if (lane == 0u && normalizer > 0.0) {
          potentials[potentialsOffset + ${writtenIndex}] =
            -(maximum + log(normalizer)) - log(f32(state[${population}]));
        }
      `
    });
  };

  const publishPlan = (iteration?: number) => {
    const independent = iteration === undefined;
    return declare(independent ? 'publish-initial-plan' : `publish-plan-${iteration}`, {
      ...(independent ? {} : dispatch.getGate(3)),
      invocationCount: pairCount,
      bindings: [
        pairsRead,
        ...(independent ? [] : [bind('potentials', potentials)]),
        stateWrite,
        bind('transportMass', output.transportMass, 'read_write')
      ],
      declarations: independent
        ? MORPH_LAYOUT_WGSL
        : shapeOverrides + MORPH_LAYOUT_WGSL + MORPH_MASS_WGSL,
      constants: independent ? undefined : shapeConstants,
      body: /* wgsl */ `
        let logKernel = pairs[pairsOffset + index * PAIR_WORDS];
        let canSolve = state[${stateSlot('canSolve')}] != 0u;
        if (index == 0u && canSolve) { state[${stateSlot('error')}] = 0u; }
        var mass = 0.0;
        if (canSolve && logKernel != NO_PAIR) {
          ${
            independent
              ? `mass = 1.0 / f32(state[${stateSlot('sourceCount')}] * state[${stateSlot('destinationCount')}]);`
              : `mass = getMorphMass(logKernel, potentials[potentialsOffset + index / DESTINATION_COUNT],
                  potentials[potentialsOffset + SOURCE_COUNT + index % DESTINATION_COUNT]);`
          }
        }
        transportMass[transportMassOffset + index] = mass;
      `
    });
  };

  const measureMarginals = (iteration?: number) =>
    declare(
      iteration === undefined ? 'measure-published-marginals' : `measure-marginals-${iteration}`,
      {
        ...cooperative,
        ...(iteration === undefined ? {} : dispatch.getGate(2)),
        invocationCount: residualInvocations,
        bindings: [...preparedBindings, massRead, stateAtomic],
        declarations:
          shapeOverrides + MORPH_LAYOUT_WGSL + MORPH_REDUCTION_WGSL + MORPH_RESIDUAL_WGSL,
        constants: shapeConstants,
        body: /* wgsl */ `
        ${guardWorkgroup}
        let marginalRow = workgroupIndex;
        let lane = localInvocationIndex;
        let canSolve = atomicLoad(&state[${stateSlot('canSolve')}]) != 0u;
        var pairMass = 0.0;
        var population = 0u;
        if (canSolve) {
          if (marginalRow < SOURCE_COUNT) {
            if (sourceRows[sourceRowsOffset + marginalRow * ROW_WORDS + ROW_ELIGIBILITY] > 0.0) {
              population = atomicLoad(&state[${stateSlot('sourceCount')}]);
              if (lane < DESTINATION_COUNT) {
                pairMass = transportMass[transportMassOffset + marginalRow * DESTINATION_COUNT + lane];
              }
            }
          } else {
            let destinationRow = marginalRow - SOURCE_COUNT;
            if (destinationRows[destinationRowsOffset + destinationRow * ROW_WORDS + ROW_ELIGIBILITY] > 0.0) {
              population = atomicLoad(&state[${stateSlot('destinationCount')}]);
              if (lane < SOURCE_COUNT) {
                pairMass = transportMass[transportMassOffset + lane * DESTINATION_COUNT + destinationRow];
              }
            }
          }
        }
        let error = getMorphMarginalError(pairMass, population, lane);
        if (lane == 0u && canSolve) {
          // Nonnegative float32 words have unsigned order.
          atomicMax(&state[${stateSlot('error')}], bitcast<u32>(error));
        }
      `
      }
    );

  nodes.push(publishPlan(), measureMarginals());
  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    nodes.push(
      update('source', iteration),
      update('destination', iteration),
      publishPlan(iteration),
      measureMarginals(iteration),
      declare(`check-convergence-${iteration}`, {
        invocationCount: 1,
        bindings: [stateWrite, parameterBinding, dispatch.binding],
        body: /* wgsl */ `
          // This node owns the indirect arguments; it cannot itself bind them for dispatch.
          if (state[${stateSlot('canSolve')}] != 0u && state[${stateSlot('converged')}] == 0u) {
            state[${stateSlot('iterationCount')}] += 1u;
            let maximum = bitcast<f32>(state[${stateSlot('error')}]);
            if (maximum <= parameters[parametersOffset + 2u]) {
              state[${stateSlot('converged')}] = 1u;
              ${dispatch.disarmWGSL}
            }
          }
        `
      })
    );
  }

  // Publication may be delayed until every block's eligible population is available.
  const populationRead = tiled ? bind('globalPopulation', block!.globalPopulation) : stateRead;
  const sourcePopulation = tiled
    ? `globalPopulation[globalPopulationOffset + ${MORPH_GLOBAL_SOURCE_COUNT}u]`
    : `state[${stateSlot('sourceCount')}]`;
  const destinationPopulation = tiled
    ? `globalPopulation[globalPopulationOffset + ${MORPH_GLOBAL_DESTINATION_COUNT}u]`
    : `state[${stateSlot('destinationCount')}]`;
  const publication = [
    ...(tiled
      ? [
          declare('weight-block-mass', {
            invocationCount: pairCount,
            bindings: [
              stateRead,
              populationRead,
              bind('transportMass', output.transportMass, 'read_write')
            ],
            declarations: MORPH_BLOCK_MASS_WGSL,
            body: /* wgsl */ `
          let weight = min(
            morphBlockShare(state[${stateSlot('sourceCount')}], ${sourcePopulation}),
            morphBlockShare(state[${stateSlot('destinationCount')}], ${destinationPopulation})
          );
          let massIndex = transportMassOffset + index;
          let weightedMass = transportMass[massIndex] * weight;
          // Multiplying a normal local probability by the block share can make it subnormal.
          transportMass[massIndex] = select(0.0, weightedMass, bitcast<u32>(weightedMass) >= 0x00800000u);
        `
          })
        ]
      : []),
    declare('publish-shape', {
      invocationCount: pairCount,
      bindings: [
        pairsRead,
        massRead,
        bind('scales', output.scales, 'read_write'),
        bind('rotations', output.rotations, 'read_write'),
        bind('validity', output.validity, 'read_write'),
        bind('sourceIndices', output.sourceRows, 'read_write'),
        bind('destinationIndices', output.destinationRows, 'read_write')
      ],
      declarations:
        'override DESTINATION_COUNT: u32;' +
        MORPH_LAYOUT_WGSL +
        (tiled ? 'override SOURCE_ROW_BASE: u32; override DESTINATION_ROW_BASE: u32;' : ''),
      constants: tiled
        ? {
            DESTINATION_COUNT: destinationCount,
            SOURCE_ROW_BASE: block!.sourceRowBase,
            DESTINATION_ROW_BASE: block!.destinationRowBase
          }
        : {DESTINATION_COUNT: destinationCount},
      body: /* wgsl */ `
        let pairBase = pairsOffset + index * PAIR_WORDS;
        var scale = vec3f(0.0);
        var rotation = vec4f(1.0, 0.0, 0.0, 0.0);
        let valid = transportMass[transportMassOffset + index] > 0.0;
        if (valid) {
          let scaleBase = pairBase + PAIR_SCALES;
          let rotationBase = pairBase + PAIR_ROTATION;
          scale = vec3f(pairs[scaleBase], pairs[scaleBase + 1u], pairs[scaleBase + 2u]);
          rotation = vec4f(pairs[rotationBase], pairs[rotationBase + 1u],
            pairs[rotationBase + 2u], pairs[rotationBase + 3u]);
        }
        for (var axis = 0u; axis < 3u; axis++) {
          scales[scalesOffset + 3u * index + axis] = scale[axis];
        }
        for (var component = 0u; component < 4u; component++) {
          rotations[rotationsOffset + 4u * index + component] = rotation[component];
        }
        validity[validityOffset + index] = select(0u, 1u, valid);
        sourceIndices[sourceIndicesOffset + index] = select(0xffffffffu, ${tiled ? 'SOURCE_ROW_BASE + ' : ''}index / DESTINATION_COUNT, valid);
        destinationIndices[destinationIndicesOffset + index] = select(0xffffffffu, ${tiled ? 'DESTINATION_ROW_BASE + ' : ''}index % DESTINATION_COUNT, valid);
      `
    }),
    declare('publish-attributes', {
      invocationCount: pairCount,
      bindings: [
        ...preparedBindings,
        parameterBinding,
        populationRead,
        massRead,
        bind('positions', output.positions, 'read_write'),
        bind('colors', output.colors, 'read_write'),
        bind('opacities', output.opacities, 'read_write')
      ],
      declarations: 'override DESTINATION_COUNT: u32;' + MORPH_LAYOUT_WGSL,
      constants: {DESTINATION_COUNT: destinationCount},
      body: /* wgsl */ `
        let mass = transportMass[transportMassOffset + index];
        let fraction = parameters[parametersOffset];
        let sourceBase = sourceRowsOffset + (index / DESTINATION_COUNT) * ROW_WORDS;
        let destinationBase = destinationRowsOffset + (index % DESTINATION_COUNT) * ROW_WORDS;
        var opacity = 0.0;
        if (mass > 0.0) {
          let sourceOpacity = sourceRows[sourceBase + ROW_OPACITY] * f32(${sourcePopulation});
          let destinationOpacity = destinationRows[destinationBase + ROW_OPACITY] * f32(${destinationPopulation});
          opacity = clamp(mass * mix(sourceOpacity, destinationOpacity, fraction), 0.0, 1.0);
        }
        opacities[opacitiesOffset + index] = opacity;
        for (var axis = 0u; axis < 3u; axis++) {
          var position = 0.0;
          if (mass > 0.0) {
            position = mix(sourceRows[sourceBase + axis], destinationRows[destinationBase + axis], fraction);
          }
          positions[positionsOffset + 3u * index + axis] = position;
        }
        for (var component = 0u; component < 4u; component++) {
          var color = 0.0;
          if (mass > 0.0) {
            color = mix(sourceRows[sourceBase + ROW_COLOR + component],
              destinationRows[destinationBase + ROW_COLOR + component], fraction);
          }
          colors[colorsOffset + 4u * index + component] = color;
        }
      `
    }),
    declare('publish-map', {
      ...cooperative,
      invocationCount: sourceInvocations,
      bindings: [
        bind('destinationRows', destinationRows),
        massRead,
        bind('barycentricPositions', output.barycentricPositions, 'read_write')
      ],
      declarations: 'override DESTINATION_COUNT: u32;' + MORPH_LAYOUT_WGSL + MORPH_REDUCTION_WGSL,
      constants: {DESTINATION_COUNT: destinationCount},
      body: /* wgsl */ `
        ${guardWorkgroup}
        let row = workgroupIndex;
        let lane = localInvocationIndex;
        var mass = 0.0;
        var moment = vec3f(0.0);
        if (lane < DESTINATION_COUNT) {
          mass = transportMass[transportMassOffset + row * DESTINATION_COUNT + lane];
          if (mass > 0.0) {
            let destinationBase = destinationRowsOffset + lane * ROW_WORDS;
            moment = mass * vec3f(destinationRows[destinationBase],
              destinationRows[destinationBase + 1u], destinationRows[destinationBase + 2u]);
          }
        }
        let total = morphSum(mass, lane);
        let first = morphSum(moment.x, lane);
        let second = morphSum(moment.y, lane);
        let third = morphSum(moment.z, lane);
        if (lane == 0u) {
          var position = vec3f(morphMissing());
          if (total > 0.0) { position = vec3f(first, second, third) / total; }
          let rowBase = barycentricPositionsOffset + 3u * row;
          barycentricPositions[rowBase] = position.x;
          barycentricPositions[rowBase + 1u] = position.y;
          barycentricPositions[rowBase + 2u] = position.z;
        }
      `
    })
  ];
  return {nodes, publication, state};
}

export function createSplatTransportMorphNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  source: GPUSplatScene,
  destination: GPUSplatScene,
  parameters: GraphDataView<'float32'>,
  maximumIterations: number,
  output: GPUSplatTransportMorphOutput
) {
  validateSplatTransportDeviceLimits(
    graph,
    id,
    source.positions.length,
    destination.positions.length
  );
  const {nodes, publication, state} = createSplatTransportSolve(
    graph,
    id,
    source,
    destination,
    parameters,
    maximumIterations,
    output
  );
  nodes.push(...publication);
  const bind = getWGSLKernelBinding;
  const stateRead = bind('state', state);
  const status = output.status;
  const stateCount = (word: keyof typeof MORPH_STATE) => `state[${stateSlot(word)}]`;
  const canSolve = stateCount('canSolve');
  const converged = stateCount('converged');
  const invalidCount = stateCount('invalidCount');
  const unresolvedCount = stateCount('unresolvedCount');
  const publications = [
    ['iterationCount', status.iterationCount, stateCount('iterationCount')],
    ['converged', status.converged, converged],
    ['iterationLimitReached', status.iterationLimitReached, `${canSolve} * (1u - ${converged})`],
    ['invalidCount', status.invalidCount, invalidCount],
    ['unresolvedCount', status.unresolvedCount, unresolvedCount],
    [
      'complete',
      status.complete,
      `select(0u, ${converged}, ${invalidCount} == 0u && ${unresolvedCount} == 0u)`
    ],
    ['approximation', status.approximation, canSolve],
    ['maximumMarginalError', output.maximumMarginalError, `bitcast<f32>(${stateCount('error')})`]
  ] as const;
  for (const [name, view, value] of publications) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-${name}`,
        operation: id,
        invocationCount: 1,
        bindings: [stateRead, bind('scalarOut', view, 'read_write')],
        body: `scalarOut[scalarOutOffset] = ${value};`
      })
    );
  }
  return nodes;
}
