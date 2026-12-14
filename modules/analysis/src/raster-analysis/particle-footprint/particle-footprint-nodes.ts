// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUCompaction} from '@luma.gl/graph/gpu-primitives';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUParticleFootprintProps} from './gpu-particle-footprint';
import {getParticleFootprintCompositionRowCount} from './particle-footprint-composition';
import {COMPOSE_PARTICLE_FOOTPRINT_WGSL} from './particle-footprint-composition-kernels';
import {
  createParticleFootprintCompositionPublishNode,
  createParticleFootprintShortMapNode
} from './particle-footprint-composition-nodes';
import {
  getParticleFootprintIntegrationBody,
  getParticleFootprintIntegrationWGSL
} from './particle-footprint-kernels';
import {
  createParticleFootprintOriginNodes,
  PARTICLE_FOOTPRINT_ENDPOINT_CODES_WGSL
} from './particle-footprint-origin-nodes';
import {
  PARTICLE_FOOTPRINT_COMPOSITION_FALLBACK_COUNTER,
  PARTICLE_FOOTPRINT_COMPOSITION_ROWS_PER_PARTICLE,
  PARTICLE_FOOTPRINT_OPERATION,
  PARTICLE_FOOTPRINT_TIME_QUANTA
} from './particle-footprint-parameters';

/** @internal */
export function createParticleFootprintNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUParticleFootprintProps>,
  particleCount: number
): readonly GPUCommandNode<Parameters>[] {
  const {grid, velocitySlices, parameters, output, release, maximumSteps, originAttribution} =
    props;
  const operation = PARTICLE_FOOTPRINT_OPERATION;
  const cellCount = grid.width * grid.height;
  const hasFirstArrival = output.firstArrivalTime !== undefined;
  const binWidth = hasFirstArrival ? 4 : 3;
  const compositionState = output.composition
    ? createTransientView(
        graph,
        `${id}-composition-state`,
        'float32x2',
        getParticleFootprintCompositionRowCount(particleCount, cellCount * maximumSteps)
      )
    : undefined;
  const integrationConstants = {
    MAXIMUM_STEPS: maximumSteps,
    SLICE_COUNT: velocitySlices.length,
    HAS_FIRST_ARRIVAL: Number(hasFirstArrival)
  };
  const compositionConstants = {
    SHORT_MAP_WORD_OFFSET: 2 * PARTICLE_FOOTPRINT_COMPOSITION_ROWS_PER_PARTICLE * particleCount
  };
  const accumulators = createTransientView(
    graph,
    `${id}-accumulators`,
    hasFirstArrival ? 'uint32x4' : 'uint32x3',
    cellCount
  );
  const counters = createTransientView(
    graph,
    `${id}-counters`,
    'uint32',
    PARTICLE_FOOTPRINT_COMPOSITION_FALLBACK_COUNTER + Number(Boolean(compositionState))
  );
  const velocities = createTransientView(
    graph,
    `${id}-velocity-slices`,
    'float32x2',
    cellCount * velocitySlices.length
  );
  const endpoints = originAttribution
    ? createTransientView(graph, `${id}-endpoints`, 'uint32', particleCount)
    : undefined;
  const nodes = [
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-initialize`,
      operation,
      invocationCount: cellCount,
      bindings: [
        {name: 'accumulators', view: accumulators, type: 'u32', access: 'read_write'},
        {name: 'counters', view: counters, type: 'u32', access: 'read_write'}
      ],
      body: /* wgsl */ `
  let bin = accumulatorsOffset + index * ${binWidth}u;
  accumulators[bin] = 0u;
  accumulators[bin + 1u] = 0u;
  accumulators[bin + 2u] = 0u;
  ${hasFirstArrival ? 'accumulators[bin + 3u] = 0xffffffffu;' : ''}
  if (index == 0u) {
    counters[countersOffset] = 0u;
    counters[countersOffset + 1u] = 0u;
    counters[countersOffset + 2u] = 0u;
    counters[countersOffset + 3u] = 0u;
    counters[countersOffset + 4u] = 0u;${
      compositionState
        ? /* wgsl */ `
    counters[countersOffset + ${PARTICLE_FOOTPRINT_COMPOSITION_FALLBACK_COUNTER}u] = 0u;`
        : ''
    }
  }`
    })
  ];

  for (const [sliceIndex, slice] of velocitySlices.entries()) {
    const sliceId = `${id}-slice-${sliceIndex}`;
    const {horizontal, vertical} = slice;
    const horizontalValidity = horizontal.validity;
    const verticalValidity = vertical.validity;
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${sliceId}-pack`,
        operation,
        invocationCount: cellCount,
        bindings: [
          {name: 'horizontal', view: horizontal.storage.values, type: 'f32', access: 'read'},
          {name: 'vertical', view: vertical.storage.values, type: 'f32', access: 'read'},
          ...(horizontalValidity
            ? [
                {
                  name: 'horizontalValidity',
                  view: horizontalValidity,
                  type: 'u32',
                  access: 'read'
                } as const
              ]
            : []),
          ...(verticalValidity
            ? [
                {
                  name: 'verticalValidity',
                  view: verticalValidity,
                  type: 'u32',
                  access: 'read'
                } as const
              ]
            : []),
          {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
          {name: 'velocities', view: velocities, type: 'f32', access: 'read_write'}
        ],
        declarations: `${GET_NAN_WGSL}${IS_FINITE_VALUE_WGSL}override SLICE_WORD_OFFSET: u32;`,
        constants: {SLICE_WORD_OFFSET: 2 * cellCount * sliceIndex},
        body: /* wgsl */ `
  let base = velocitiesOffset + SLICE_WORD_OFFSET + 2u * index;
  let rawHorizontal = horizontal[horizontalOffset + index];
  let rawVertical = vertical[verticalOffset + index];
  let valid = isFiniteValue(rawHorizontal) && isFiniteValue(rawVertical)
    ${getNoDataCheck('rawHorizontal', horizontal.noDataValue)}
    ${getNoDataCheck('rawVertical', vertical.noDataValue)}
    ${horizontalValidity ? '&& horizontalValidity[horizontalValidityOffset + index] != 0u' : ''}
    ${verticalValidity ? '&& verticalValidity[verticalValidityOffset + index] != 0u' : ''};
  if (valid) {
    let worldHorizontal = rawHorizontal * ${getWGSLFloatLiteral(horizontal.scale ?? 1)} + ${getWGSLFloatLiteral(horizontal.offset ?? 0)};
    let worldVertical = rawVertical * ${getWGSLFloatLiteral(vertical.scale ?? 1)} + ${getWGSLFloatLiteral(vertical.offset ?? 0)};
    let inverseColumn = vec2<f32>(
      parameters[parametersOffset + 3u], parameters[parametersOffset + 4u]);
    let inverseRow = vec2<f32>(
      parameters[parametersOffset + 5u], parameters[parametersOffset + 6u]);
    let worldVelocity = vec2<f32>(worldHorizontal, worldVertical);
    let column = dot(inverseColumn, worldVelocity);
    let row = dot(inverseRow, worldVelocity);
    if (isFiniteValue(column) && isFiniteValue(row)) {
      velocities[base] = column;
      velocities[base + 1u] = row;
      return;
    }
  }
  velocities[base] = getNaN();
  velocities[base + 1u] = getNaN();`
      })
    );
  }

  if (compositionState && maximumSteps > 0) {
    nodes.push(
      createParticleFootprintShortMapNode(
        graph,
        id,
        grid.width,
        grid.height,
        velocities,
        parameters,
        compositionState,
        {...integrationConstants, ...compositionConstants}
      )
    );
  }

  const receptors =
    release.kind === 'cells'
      ? release.receptorCells
      : createTransientView(graph, `${id}-receptors`, 'uint32', cellCount);
  const maskCount =
    release.kind === 'mask'
      ? createTransientView(graph, `${id}-mask-count`, 'uint32', 1)
      : undefined;
  if (release.kind === 'mask' && maskCount) {
    const cellIds = createTransientView(graph, `${id}-cell-ids`, 'uint32', cellCount);
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-enumerate-cells`,
        operation,
        invocationCount: cellCount,
        bindings: [{name: 'cellIds', view: cellIds, type: 'u32', access: 'read_write'}],
        body: 'cellIds[cellIdsOffset + index] = index;'
      }),
      ...new GPUCompaction({
        id: `${id}-compact-mask`,
        input: cellIds,
        flags: release.mask,
        output: receptors,
        count: maskCount
      }).getCommandNodes(graph)
    );
  }

  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-integrate`,
      operation,
      invocationCount: particleCount,
      bindings: [
        {name: 'velocities', view: velocities, type: 'f32', access: 'read'},
        {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
        {name: 'receptors', view: receptors, type: 'u32', access: 'read'},
        ...(maskCount
          ? [{name: 'maskCount', view: maskCount, type: 'u32', access: 'read'} as const]
          : []),
        {name: 'accumulators', view: accumulators, type: 'atomic<u32>', access: 'read_write'},
        {name: 'counters', view: counters, type: 'atomic<u32>', access: 'read_write'},
        // Share one binding for diagnostic rows and the map table to fit alongside optional ports.
        ...(compositionState
          ? [
              {
                name: 'compositionState',
                view: compositionState,
                type: 'f32',
                access: 'read_write'
              } as const
            ]
          : []),
        ...(endpoints
          ? [{name: 'endpoints', view: endpoints, type: 'u32', access: 'read_write'} as const]
          : [])
      ],
      declarations:
        getParticleFootprintIntegrationWGSL(
          grid.width,
          grid.height,
          compositionState ? 'composition' : 'direct'
        ) +
        (compositionState
          ? 'override SHORT_MAP_WORD_OFFSET: u32;\n' + COMPOSE_PARTICLE_FOOTPRINT_WGSL
          : '') +
        (endpoints ? PARTICLE_FOOTPRINT_ENDPOINT_CODES_WGSL : ''),
      constants: {
        ...integrationConstants,
        ...(compositionState ? compositionConstants : {})
      },
      body: getParticleFootprintIntegrationBody(
        maskCount !== undefined,
        endpoints !== undefined,
        compositionState !== undefined
      )
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-publish`,
      operation,
      invocationCount: cellCount,
      bindings: [
        {name: 'accumulators', view: accumulators, type: 'u32', access: 'read'},
        {name: 'counters', view: counters, type: 'u32', access: 'read'},
        {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
        {name: 'dwellTime', view: output.dwellTime, type: 'f32', access: 'read_write'},
        {name: 'visitDensity', view: output.visitDensity, type: 'f32', access: 'read_write'},
        {name: 'sensitivity', view: output.sensitivity, type: 'f32', access: 'read_write'},
        ...(output.firstArrivalTime
          ? [
              {
                name: 'firstArrivalTime',
                view: output.firstArrivalTime,
                type: 'f32',
                access: 'read_write'
              } as const
            ]
          : [])
      ],
      declarations: hasFirstArrival ? GET_NAN_WGSL : '',
      body: /* wgsl */ `
  let bin = accumulatorsOffset + index * ${binWidth}u;
  let visits = accumulators[bin];
  let releases = counters[countersOffset];
  let divisor = f32(max(releases, 1u));
  var dwell = 0.0;
  if (releases != 0u) {
    let steps = f32(accumulators[bin + 1u]) / ${PARTICLE_FOOTPRINT_TIME_QUANTA}.0 +
      f32(accumulators[bin + 2u]) * ${2 ** 32 / PARTICLE_FOOTPRINT_TIME_QUANTA}.0;
    dwell = steps * parameters[parametersOffset];
  }
  dwellTime[dwellTimeOffset + index] = dwell;
  visitDensity[visitDensityOffset + index] = f32(visits) / divisor;
  sensitivity[sensitivityOffset + index] = dwell / divisor;
  ${
    hasFirstArrival
      ? /* wgsl */ `
  var firstTime = getNaN();
  let firstQuanta = accumulators[bin + 3u];
  if (firstQuanta != 0xffffffffu) {
    firstTime = (f32(firstQuanta) / ${PARTICLE_FOOTPRINT_TIME_QUANTA}.0) * parameters[parametersOffset];
  }
  firstArrivalTime[firstArrivalTimeOffset + index] = firstTime;`
      : ''
  }`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-publish-status`,
      operation,
      invocationCount: 1,
      bindings: [
        {name: 'counters', view: counters, type: 'u32', access: 'read'},
        {
          name: 'particleCount',
          view: output.status.particleCount,
          type: 'u32',
          access: 'read_write'
        },
        {name: 'escapedCount', view: output.status.escapedCount, type: 'u32', access: 'read_write'},
        {name: 'invalidCount', view: output.status.invalidCount, type: 'u32', access: 'read_write'},
        {name: 'stepCount', view: output.status.stepCount, type: 'u32', access: 'read_write'},
        {
          name: 'unresolvedCount',
          view: output.status.unresolvedCount,
          type: 'u32',
          access: 'read_write'
        },
        {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'},
        {
          name: 'approximation',
          view: output.status.approximation,
          type: 'u32',
          access: 'read_write'
        }
      ],
      body: /* wgsl */ `
  let releases = counters[countersOffset];
  let invalid = counters[countersOffset + 2u];
  particleCount[particleCountOffset] = releases;
  escapedCount[escapedCountOffset] = counters[countersOffset + 1u];
  invalidCount[invalidCountOffset] = invalid;
  stepCount[stepCountOffset] = counters[countersOffset + 3u];
  let unresolved = counters[countersOffset + 4u];
  unresolvedCount[unresolvedCountOffset] = unresolved;
  complete[completeOffset] = u32(releases != 0u && invalid == 0u && unresolved == 0u);
  approximation[approximationOffset] = 1u;`
    })
  );
  if (compositionState && output.composition) {
    nodes.push(
      createParticleFootprintCompositionPublishNode(
        graph,
        id,
        output.composition,
        particleCount,
        compositionState,
        counters
      )
    );
  }
  if (originAttribution && output.originAttribution && endpoints) {
    nodes.push(
      ...createParticleFootprintOriginNodes(
        graph,
        id,
        {
          attribution: originAttribution,
          endpoints,
          receptors,
          maskCount,
          footprintComplete: output.status.complete
        },
        output.originAttribution
      )
    );
  }
  return nodes;
}

function getNoDataCheck(value: string, noDataValue: number | undefined): string {
  return noDataValue !== undefined && Number.isFinite(noDataValue)
    ? `&& ${value} != ${getWGSLFloatLiteral(noDataValue)}`
    : '';
}
