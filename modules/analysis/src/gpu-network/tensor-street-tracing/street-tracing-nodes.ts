// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  createFillNode,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUNetworkNoding} from '../network-noding/index';
import {validateRasterStorageBindings} from '../../raster-analysis/raster-grid/raster-storage-preflight';
import type {GPUTensorFieldStreetTracingProps} from './gpu-tensor-field-street-tracing';
import {
  getStreetFieldWGSL,
  getStreetGridWGSL,
  getStreetInitializationWGSL,
  getStreetPathWGSL,
  getStreetTraceWGSL,
  STREET_TRACING_ACCEPTED,
  STREET_TRACING_AFFINE_WGSL,
  STREET_TRACING_CLAIM_WGSL,
  STREET_TRACING_DECIDE_WGSL,
  STREET_TRACING_EIGEN_WGSL,
  STREET_TRACING_OCCUPANCY_WGSL,
  STREET_TRACING_SPAN_STRIDE,
  STREET_TRACING_STATE_WORDS
} from './street-tracing-kernels';
import {STREET_TRACING_OPERATION} from './street-tracing-parameters';

export function getStreetTracingNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPUTensorFieldStreetTracingProps>,
  maximumIterations: number,
  network: GPUNetworkNoding
): GPUCommandNode<Parameters>[] {
  const {output, elevation, waterMask} = props;
  const cellCount = props.grid.width * props.grid.height;
  const candidateCount = 2 * props.seedColumns * props.seedRows;
  const candidateVertexCount = candidateCount * (2 * props.stepsPerDirection + 1);
  const occupancyCount = 2 * cellCount;
  const operation = STREET_TRACING_OPERATION;
  validateRasterStorageBindings(
    graph,
    id,
    [
      props.parameters,
      props.seed,
      props.basis,
      props.snapTolerance,
      elevation?.storage.values,
      elevation?.validity,
      waterMask?.storage.values,
      waterMask?.validity,
      output.eigenvectors,
      output.positions,
      output.lines.ids,
      output.lineOffsets,
      output.positionCount,
      ...Object.values(output.lines.status),
      ...Object.values(output.status)
    ],
    {
      field: 12 * cellCount,
      candidates: 8 * candidateVertexCount,
      spans: 4 * candidateCount * STREET_TRACING_SPAN_STRIDE,
      occupancy: 4 * occupancyCount
    }
  );
  // The delegate preflights its device-dependent bindings before tracing declares scratch.
  // Its commands are appended after the caller-owned polylines have been published.
  const networkNodes = network.getCommandNodes(graph);
  const words = (name: string, count: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', count);
  const state = words('state', STREET_TRACING_STATE_WORDS);
  const spans = words('spans', candidateCount * STREET_TRACING_SPAN_STRIDE);
  const keys = words('keys', candidateCount);
  const claims = words('claims', occupancyCount);
  const occupied = words('occupied', occupancyCount);
  const pointCounts = words('point-counts', candidateCount);
  const pointOffsets = words('point-offsets', candidateCount);
  const lineFlags = words('line-flags', candidateCount);
  const lineRanks = words('line-ranks', candidateCount);
  const published = words('published-counts', 2);
  const field = createTransientView(graph, `${id}-field`, 'float32x3', cellCount);
  const candidates = createTransientView(
    graph,
    `${id}-candidates`,
    'float32x2',
    candidateVertexCount
  );
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-indirect`,
    operation,
    shapes: [[occupancyCount], [candidateCount]]
  });
  const nodes: GPUCommandNode<Parameters>[] = [];
  const kernel = (
    name: string,
    descriptor: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) =>
    createWGSLKernelNode(graph, {
      id: `${id}-${name}`,
      operation,
      variant: name.replace(/-\d+$/, ''),
      ...descriptor
    });
  const affineSource = getStreetGridWGSL(props) + STREET_TRACING_AFFINE_WGSL;
  const pathSource = getStreetPathWGSL(props);
  const occupancySource = affineSource + pathSource + STREET_TRACING_OCCUPANCY_WGSL;
  const settingsBinding = {
    name: 'settings',
    view: props.parameters,
    type: 'f32',
    access: 'read'
  } as const;
  const stateBinding = {name: 'state', view: state, type: 'u32', access: 'read'} as const;
  const atomicStateBinding = {...stateBinding, access: 'read_write', type: 'atomic<u32>'} as const;
  const spansBinding = {name: 'spans', view: spans, type: 'u32', access: 'read'} as const;
  const candidatesBinding = {
    name: 'candidates',
    view: candidates,
    type: 'f32',
    access: 'read'
  } as const;
  const keysBinding = {name: 'keys', view: keys, type: 'u32', access: 'read'} as const;
  const fieldBinding = {name: 'field', view: field, type: 'f32', access: 'read'} as const;
  const occupiedBinding = {name: 'occupied', view: occupied, type: 'u32', access: 'read'} as const;
  const claimsBinding = {name: 'claims', view: claims, type: 'u32', access: 'read'} as const;
  const basisBindings: WGSLKernelBinding[] = props.basis
    ? [{name: 'basis', view: props.basis, type: 'f32', access: 'read'}]
    : [];
  const rasterBindings: WGSLKernelBinding[] = [];
  if (elevation) {
    rasterBindings.push({
      name: 'elevations',
      view: elevation.storage.values,
      type: 'f32',
      access: 'read'
    });
    if (elevation.validity) {
      rasterBindings.push({
        name: 'heightValidity',
        view: elevation.validity,
        type: 'u32',
        access: 'read'
      });
    }
  }
  if (waterMask) {
    rasterBindings.push({
      name: 'waterCells',
      view: waterMask.storage.values,
      type: 'u32',
      access: 'read'
    });
    if (waterMask.validity) {
      rasterBindings.push({
        name: 'waterValidity',
        view: waterMask.validity,
        type: 'u32',
        access: 'read'
      });
    }
  }
  nodes.push(
    kernel('initialize', {
      invocationCount: 1,
      bindings: [
        settingsBinding,
        ...basisBindings,
        {...stateBinding, access: 'read_write'},
        {name: 'snapTolerance', view: props.snapTolerance, type: 'f32', access: 'read'}
      ],
      declarations: affineSource + getStreetInitializationWGSL(props),
      body: /* wgsl */ `
  state[stateOffset] = u32(validParameters() && validBasis());
  state[stateOffset + 1u] = 0u;
  state[stateOffset + 2u] = 0u;
  state[stateOffset + 3u] = 0u;`
    }),
    kernel('tensor-field', {
      invocationCount: cellCount,
      bindings: [
        settingsBinding,
        stateBinding,
        ...basisBindings,
        ...rasterBindings,
        {...fieldBinding, access: 'read_write'}
      ],
      declarations: affineSource + getStreetFieldWGSL(props),
      body: /* wgsl */ `
  let tensor = evaluateCell(index);
  let base = fieldOffset + 3u * index;
  field[base] = tensor.x;
  field[base + 1u] = tensor.y;
  field[base + 2u] = tensor.z;`
    })
  );
  if (output.eigenvectors) {
    nodes.push(
      kernel('eigenvectors', {
        invocationCount: cellCount,
        bindings: [
          fieldBinding,
          settingsBinding,
          {name: 'vectors', view: output.eigenvectors, type: 'f32', access: 'read_write'}
        ],
        declarations: affineSource + STREET_TRACING_EIGEN_WGSL + GET_NAN_WGSL,
        body: /* wgsl */ `
  let sourceWord = fieldOffset + index * 3u;
  let base = vectorsOffset + index * 4u;
  let major = majorDirection(vec2f(field[sourceWord], field[sourceWord + 1u]));
  let directions = select(vec4f(major, perpendicular(major)),
    vec4f(getNaN()), all(major == vec2f(0.0)));
  vectors[base] = directions.x;
  vectors[base + 1u] = directions.y;
  vectors[base + 2u] = directions.z;
  vectors[base + 3u] = directions.w;`
      })
    );
  }
  nodes.push(
    createFillNode(graph, {
      id: `${id}-reset-occupied`,
      operation,
      view: occupied,
      type: 'u32',
      value: '0u'
    }),
    kernel('trace-seeds', {
      invocationCount: candidateCount,
      bindings: [
        settingsBinding,
        atomicStateBinding,
        fieldBinding,
        {...candidatesBinding, access: 'read_write'},
        {...spansBinding, access: 'read_write'},
        {...keysBinding, access: 'read_write'},
        {name: 'seedWord', view: props.seed, type: 'u32', access: 'read'}
      ],
      declarations:
        affineSource + STREET_TRACING_EIGEN_WGSL + pathSource + getStreetTraceWGSL(props),
      body: 'traceSeed(index);'
    })
  );
  const updateGate = (name: string, countPrevious: boolean) =>
    kernel(name, {
      invocationCount: 1,
      bindings: [{...stateBinding, access: 'read_write'}, gate.binding],
      body: /* wgsl */ `
  ${countPrevious ? 'state[stateOffset + 1u] += u32(dispatch[dispatchOffset] != 0u);' : ''}
  let pending = state[stateOffset + 2u];
  state[stateOffset + 3u] = pending;
  state[stateOffset + 2u] = 0u;
  ${gate.armWGSL}
  if (pending == 0u) { ${gate.disarmWGSL} }`
    });
  nodes.push(updateGate('arm-gate', false));
  for (let round = 0; round < maximumIterations; round++) {
    nodes.push(
      kernel(`clear-claims-${round}`, {
        invocationCount: occupancyCount,
        ...gate.getGate(0),
        bindings: [{...claimsBinding, access: 'read_write'}],
        body: 'claims[claimsOffset + index] = 0u;'
      }),
      kernel(`claim-${round}`, {
        invocationCount: candidateCount,
        ...gate.getGate(1),
        bindings: [
          settingsBinding,
          candidatesBinding,
          keysBinding,
          occupiedBinding,
          {...spansBinding, access: 'read_write'},
          {...claimsBinding, type: 'atomic<u32>', access: 'read_write'}
        ],
        declarations: occupancySource + STREET_TRACING_CLAIM_WGSL,
        body: 'claimLine(index);'
      }),
      kernel(`decide-${round}`, {
        invocationCount: candidateCount,
        ...gate.getGate(1),
        bindings: [
          settingsBinding,
          candidatesBinding,
          keysBinding,
          claimsBinding,
          atomicStateBinding,
          {...spansBinding, access: 'read_write'},
          {...occupiedBinding, access: 'read_write'}
        ],
        declarations: occupancySource + STREET_TRACING_DECIDE_WGSL,
        body: 'decideLine(index);'
      }),
      updateGate(`advance-gate-${round}`, true)
    );
  }
  nodes.push(
    kernel('measure-lines', {
      invocationCount: candidateCount,
      bindings: [
        spansBinding,
        {name: 'pointSizes', view: pointCounts, type: 'u32', access: 'read_write'},
        {name: 'lineFlags', view: lineFlags, type: 'u32', access: 'read_write'}
      ],
      body: /* wgsl */ `
  let spanBase = spansOffset + ${STREET_TRACING_SPAN_STRIDE}u * index;
  let accepted = spans[spanBase + 4u] == ${STREET_TRACING_ACCEPTED}u;
  lineFlags[lineFlagsOffset + index] = u32(accepted);
  pointSizes[pointSizesOffset + index] = select(0u, 1u + spans[spanBase + 2u] + spans[spanBase + 3u], accepted);`
    }),
    ...new GPUScan({
      id: `${id}-point-scan`,
      input: pointCounts,
      output: pointOffsets,
      mode: 'exclusive'
    }).getCommandNodes(graph),
    ...new GPUScan({
      id: `${id}-line-scan`,
      input: lineFlags,
      output: lineRanks,
      mode: 'inclusive'
    }).getCommandNodes(graph),
    createFillNode(graph, {
      id: `${id}-reset-publication`,
      operation,
      view: published,
      type: 'u32',
      value: '0u'
    })
  );

  const publicationSource = /* wgsl */ `
fn outputLine(slot: u32) -> u32 {
  let size = pointSizes[pointSizesOffset + slot];
  if (size == 0u) { return 0xffffffffu; }
  let rank = lineRanks[lineRanksOffset + slot] - 1u;
  let end = pointOffsets[pointOffsetsOffset + slot] + size;
  if (rank >= ${output.lines.ids.length}u || end > ${output.positions.length}u) { return 0xffffffffu; }
  return rank;
}`;
  const publicationBindings = [
    {name: 'pointSizes', view: pointCounts, type: 'u32', access: 'read'},
    {name: 'pointOffsets', view: pointOffsets, type: 'u32', access: 'read'},
    {name: 'lineRanks', view: lineRanks, type: 'u32', access: 'read'}
  ] as const;
  nodes.push(
    kernel('publish-positions', {
      invocationCount: candidateCount,
      bindings: [
        ...publicationBindings,
        settingsBinding,
        candidatesBinding,
        spansBinding,
        {name: 'positions', view: output.positions, type: 'f32', access: 'read_write'}
      ],
      declarations: affineSource + pathSource + publicationSource,
      body: /* wgsl */ `
  if (outputLine(index) == 0xffffffffu) { return; }
  let spanBase = spansOffset + index * SPAN_STRIDE;
  let first = index * PATH_STRIDE + STEPS_PER_DIRECTION - spans[spanBase + 2u];
  let positionStart = pointOffsets[pointOffsetsOffset + index];
  let size = pointSizes[pointSizesOffset + index];
  for (var vertex = 0u; vertex < PATH_STRIDE; vertex++) {
    if (vertex >= size) { break; }
    let world = pixelToWorld(readCandidate(first + vertex));
    let destination = positionsOffset + 2u * (positionStart + vertex);
    positions[destination] = world.x;
    positions[destination + 1u] = world.y;
  }`
    }),
    kernel('publish-lines', {
      invocationCount: candidateCount,
      bindings: [
        ...publicationBindings,
        {name: 'lineIds', view: output.lines.ids, type: 'u32', access: 'read_write'},
        {name: 'lineOffsets', view: output.lineOffsets, type: 'u32', access: 'read_write'},
        {name: 'published', view: published, type: 'atomic<u32>', access: 'read_write'}
      ],
      declarations: publicationSource,
      body: /* wgsl */ `
  let rank = outputLine(index);
  if (rank == 0xffffffffu) { return; }
  let end = pointOffsets[pointOffsetsOffset + index] + pointSizes[pointSizesOffset + index];
  lineIds[lineIdsOffset + rank] = index;
  lineOffsets[lineOffsetsOffset + rank + 1u] = end;
  atomicMax(&published[publishedOffset], rank + 1u);
  atomicMax(&published[publishedOffset + 1u], end);`
    }),
    kernel('pad-offsets', {
      invocationCount: output.lineOffsets.length,
      bindings: [
        {name: 'published', view: published, type: 'u32', access: 'read'},
        {name: 'lineOffsets', view: output.lineOffsets, type: 'u32', access: 'read_write'}
      ],
      body: /* wgsl */ `
  if (index == 0u) { lineOffsets[lineOffsetsOffset] = 0u; }
  if (index > published[publishedOffset]) {
    lineOffsets[lineOffsetsOffset + index] = published[publishedOffset + 1u];
  }`
    }),
    kernel('line-status', {
      invocationCount: 1,
      bindings: [
        publicationBindings[2],
        stateBinding,
        {name: 'published', view: published, type: 'u32', access: 'read'},
        {name: 'countOut', view: output.lines.status.count, type: 'u32', access: 'read_write'},
        {
          name: 'requiredOut',
          view: output.lines.status.requiredCount,
          type: 'u32',
          access: 'read_write'
        },
        {
          name: 'overflowOut',
          view: output.lines.status.overflow,
          type: 'u32',
          access: 'read_write'
        },
        {
          name: 'candidateOverflowOut',
          view: output.lines.status.candidateOverflow,
          type: 'u32',
          access: 'read_write'
        },
        {name: 'positionCountOut', view: output.positionCount, type: 'u32', access: 'read_write'}
      ],
      body: /* wgsl */ `
  let required = lineRanks[lineRanksOffset + ${candidateCount - 1}u];
  let count = published[publishedOffset];
  countOut[countOutOffset] = count;
  requiredOut[requiredOutOffset] = required;
  overflowOut[overflowOutOffset] = u32(count < required);
  candidateOverflowOut[candidateOverflowOutOffset] = state[stateOffset + 3u];
  positionCountOut[positionCountOutOffset] = published[publishedOffset + 1u];`
    }),
    kernel('iteration-status', {
      invocationCount: 1,
      bindings: [
        stateBinding,
        {name: 'validityOut', view: output.status.validity, type: 'u32', access: 'read_write'},
        {
          name: 'iterationCountOut',
          view: output.status.iterationCount,
          type: 'u32',
          access: 'read_write'
        },
        {name: 'convergedOut', view: output.status.converged, type: 'u32', access: 'read_write'},
        {
          name: 'limitOut',
          view: output.status.iterationLimitReached,
          type: 'u32',
          access: 'read_write'
        },
        {
          name: 'approximationOut',
          view: output.status.approximation,
          type: 'u32',
          access: 'read_write'
        }
      ],
      body: /* wgsl */ `
  let valid = state[stateOffset];
  let pending = state[stateOffset + 3u];
  validityOut[validityOutOffset] = valid;
  iterationCountOut[iterationCountOutOffset] = state[stateOffset + 1u];
  convergedOut[convergedOutOffset] = u32(valid != 0u && pending == 0u);
  limitOut[limitOutOffset] = pending;
  approximationOut[approximationOutOffset] = valid;`
    }),
    ...networkNodes,
    kernel('network-status', {
      invocationCount: 1,
      bindings: [
        stateBinding,
        {name: 'lineOverflow', view: output.lines.status.overflow, type: 'u32', access: 'read'},
        {
          name: 'networkOverflow',
          view: output.network.status.overflow,
          type: 'u32',
          access: 'read_write'
        },
        {
          name: 'uncertain',
          view: output.network.status.uncertainCount,
          type: 'u32',
          access: 'read'
        },
        {
          name: 'pieceCandidates',
          view: output.network.pieces.status.candidateOverflow,
          type: 'u32',
          access: 'read_write'
        },
        {name: 'completeOut', view: output.status.complete, type: 'u32', access: 'read_write'}
      ],
      body: /* wgsl */ `
  let inheritedLoss = state[stateOffset + 3u] != 0u || lineOverflow[lineOverflowOffset] != 0u;
  let candidateLoss = inheritedLoss || pieceCandidates[pieceCandidatesOffset] != 0u;
  let incomplete = state[stateOffset] == 0u || candidateLoss ||
    networkOverflow[networkOverflowOffset] != 0u || uncertain[uncertainOffset] != 0u;
  pieceCandidates[pieceCandidatesOffset] = u32(candidateLoss);
  networkOverflow[networkOverflowOffset] = u32(incomplete);
  completeOut[completeOutOffset] = u32(!incomplete);`
    })
  );
  return nodes;
}
