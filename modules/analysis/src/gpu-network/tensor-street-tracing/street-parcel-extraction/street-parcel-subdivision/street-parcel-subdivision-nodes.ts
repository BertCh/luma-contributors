// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../../../analysis-core/kernels/binary-search-wgsl';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength
} from '../../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../../../analysis-core/kernels/wgsl-kernel-nodes';
import {STREET_PARCEL_COORDINATE_WGSL} from '../street-parcel-kernels';
import type {GPUStreetParcelSubdivisionProps} from './gpu-street-parcel-subdivision';
import {
  SUBDIVISION_CLASSIFY_WGSL,
  SUBDIVISION_CODE_WGSL,
  SUBDIVISION_PLAN_WORDS,
  SUBDIVISION_READ_PLAN_WGSL,
  SUBDIVISION_WRITE_BOUNDARY_WGSL
} from './street-parcel-subdivision-kernels';
import {STREET_PARCEL_SUBDIVISION_OPERATION} from './street-parcel-subdivision-parameters';

const SUBDIVISION_LINE_WGSL = /* wgsl */ `
fn lineFirstPoint() -> vec2f {
  return vec2f(line[lineOffset], line[lineOffset + 1u]);
}
fn lineSecondPoint() -> vec2f {
  return vec2f(line[lineOffset + 2u], line[lineOffset + 3u]);
}
`;

export function validateStreetParcelSubdivisionScratch<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  parentCapacity: number
): void {
  const scratchBytes = parentCapacity * SUBDIVISION_PLAN_WORDS * Uint32Array.BYTES_PER_ELEMENT;
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'parent subdivision plan',
    scratchBytes,
    'reduce blocks.sourceFeatureRows length'
  );
  validateCapacity(
    id,
    'parent subdivision plan byteLength',
    scratchBytes,
    1,
    graph.device.limits.maxBufferSize
  );
}

/** Declares the node sequence after graph views and scratch capacity pass preflight. */
export function getStreetParcelSubdivisionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUStreetParcelSubdivisionProps
): readonly GPUCommandNode<Parameters>[] {
  const {blocks, output, parameters} = props;
  const {geometry, status} = output;
  const parentCapacity = blocks.sourceFeatureRows.length;
  const childCapacity = output.sourceFeatureRows.length;

  const words = (name: string, length: number) =>
    createTransientView(graph, `${id}-internal-${name}`, 'uint32', length);
  const read = getWGSLKernelBinding;
  const write: typeof read = (name, view) => getWGSLKernelBinding(name, view, 'read_write');
  const kernel = (
    name: string,
    configuration: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ) =>
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-${name}`,
      operation: STREET_PARCEL_SUBDIVISION_OPERATION,
      ...configuration
    });
  // Header: parent count, input incomplete, source candidate loss, invalid line/count header.
  const header = words('header', 4);
  // Diagnostics: invalid parents, unresolved parents.
  const diagnostics = words('diagnostics', 2);
  const plan = words('plan', parentCapacity * SUBDIVISION_PLAN_WORDS);
  const childDemand = words('child-demand', parentCapacity);
  const vertexDemand = words('vertex-demand', parentCapacity);
  const childPrefix = words('child-prefix', parentCapacity);
  const vertexPrefix = words('vertex-prefix', parentCapacity);
  // Publication: number of prefix parent slots, written children, required children, written vertices.
  const publication = words('publication', 4);
  const lineBinding = read('line', parameters);
  const headerBinding = read('header', header);
  const planBinding = read('plan', plan);
  const childPrefixBinding = read('childPrefix', childPrefix);
  const vertexPrefixBinding = read('vertexPrefix', vertexPrefix);
  const publicationBinding = read('publication', publication);
  const positionsBinding = read('positions', blocks.geometry.positions);

  return [
    kernel('read-block-status', {
      invocationCount: 1,
      bindings: [
        read('blockCount', blocks.status.count),
        read('blockRequired', blocks.status.requiredCount),
        read('blockOverflow', blocks.status.overflow),
        read('blockCandidate', blocks.status.candidateOverflow),
        read('blockIncomplete', blocks.status.inputIncomplete),
        read('blockInvalid', blocks.status.invalidCount),
        read('blockUnresolved', blocks.status.unresolvedCount),
        write('header', header)
      ],
      declarations: 'override PARENT_CAPACITY: u32;',
      constants: {PARENT_CAPACITY: parentCapacity},
      body: /* wgsl */ `
  let live = blockCount[blockCountOffset];
  let required = blockRequired[blockRequiredOffset];
  let invalid = live > PARENT_CAPACITY || required < live;
  header[headerOffset] = min(live, PARENT_CAPACITY);
  header[headerOffset + 1u] = u32(invalid || required != live ||
    blockOverflow[blockOverflowOffset] != 0u || blockCandidate[blockCandidateOffset] != 0u ||
    blockIncomplete[blockIncompleteOffset] != 0u || blockInvalid[blockInvalidOffset] != 0u ||
    blockUnresolved[blockUnresolvedOffset] != 0u);
  header[headerOffset + 2u] = u32(blockCandidate[blockCandidateOffset] != 0u);
  header[headerOffset + 3u] = u32(invalid);`
    }),
    kernel('check-line-and-certificate', {
      invocationCount: 1,
      bindings: [
        lineBinding,
        read('blockComplete', blocks.status.complete),
        write('header', header),
        write('diagnostics', diagnostics)
      ],
      declarations: STREET_PARCEL_COORDINATE_WGSL + SUBDIVISION_LINE_WGSL,
      body: /* wgsl */ `
  let first = lineFirstPoint();
  let second = lineSecondPoint();
  header[headerOffset + 1u] |= u32(blockComplete[blockCompleteOffset] != 1u);
  header[headerOffset + 3u] |= u32(!supportedPoint(first) || !supportedPoint(second) || all(first == second));
  diagnostics[diagnosticsOffset] = 0u;
  diagnostics[diagnosticsOffset + 1u] = 0u;`
    }),
    kernel('classify-shells', {
      invocationCount: parentCapacity,
      workgroupSize: 32,
      bindings: [
        headerBinding,
        lineBinding,
        positionsBinding,
        read('polygonOffsets', blocks.geometry.polygonOffsets),
        read('ringOffsets', blocks.geometry.ringOffsets),
        write('plan', plan),
        getWGSLKernelBinding('diagnostics', diagnostics, 'atomic')
      ],
      declarations:
        /* wgsl */ `
override INPUT_RING_CAPACITY: u32;
override INPUT_POSITION_CAPACITY: u32;
` +
        SUBDIVISION_CLASSIFY_WGSL +
        SUBDIVISION_LINE_WGSL,
      constants: {
        INPUT_RING_CAPACITY: blocks.geometry.ringOffsets.length - 1,
        INPUT_POSITION_CAPACITY: blocks.geometry.positions.length
      },
      body: /* wgsl */ `
  let address = planOffset + PLAN_WORDS * index;
  plan[address] = codeNotProcessed;
  if (index >= header[headerOffset] || header[headerOffset + 1u] != 0u ||
      header[headerOffset + 3u] != 0u) { return; }

  let result = planBlock(index, lineFirstPoint(), lineSecondPoint());
  plan[address] = result.code;
  if (result.code == codeInvalid) { atomicAdd(&diagnostics[diagnosticsOffset], 1u); }
  if (result.code == codeUnsupportedHole || result.code == codeUnsupportedShell ||
      result.code == codeUnresolved) { atomicAdd(&diagnostics[diagnosticsOffset + 1u], 1u); }
  if (result.code != codeSplit) { return; }

  plan[address + 1u] = result.shellStart;
  plan[address + 2u] = result.shellLength;
  writeHit(address + 3u, result.leftHit);
  writeHit(address + 7u, result.rightHit);`
    }),
    kernel('count-pair-demands', {
      invocationCount: parentCapacity,
      bindings: [
        planBinding,
        write('childDemand', childDemand),
        write('vertexDemand', vertexDemand)
      ],
      declarations: SUBDIVISION_CODE_WGSL + SUBDIVISION_READ_PLAN_WGSL,
      body: /* wgsl */ `
  let address = planOffset + PLAN_WORDS * index;
  var children = 0u;
  var vertices = 0u;
  if (plan[address] == codeSplit) {
    let leftHit = readHit(address + 3u);
    let rightHit = readHit(address + 7u);
    // The chains together use every source vertex and both copies of each interior hit.
    vertices = plan[address + 2u] + 2u + leftHit.interior + rightHit.interior;
    children = 2u;
  }
  childDemand[childDemandOffset + index] = children;
  vertexDemand[vertexDemandOffset + index] = vertices;`
    }),
    ...new GPUScan({
      id: `${id}-scan-children`,
      input: childDemand,
      output: childPrefix,
      mode: 'inclusive'
    }).getCommandNodes(graph),
    ...new GPUScan({
      id: `${id}-scan-vertices`,
      input: vertexDemand,
      output: vertexPrefix,
      mode: 'inclusive'
    }).getCommandNodes(graph),
    kernel('fit-whole-pairs', {
      invocationCount: 1,
      bindings: [childPrefixBinding, vertexPrefixBinding, write('publication', publication)],
      declarations:
        /* wgsl */ `
override PARENT_CAPACITY: u32;
override CHILD_CAPACITY: u32;
override VERTEX_CAPACITY: u32;
` +
        getBinarySearchWGSL('childPrefix') +
        getBinarySearchWGSL('vertexPrefix'),
      constants: {
        PARENT_CAPACITY: parentCapacity,
        CHILD_CAPACITY: childCapacity,
        VERTEX_CAPACITY: geometry.positions.length
      },
      body: /* wgsl */ `
  let parentEnd = min(
    upperBoundChildPrefix(0u, PARENT_CAPACITY, CHILD_CAPACITY),
    upperBoundVertexPrefix(0u, PARENT_CAPACITY, VERTEX_CAPACITY)
  );
  var children = 0u;
  var vertices = 0u;
  if (parentEnd > 0u) {
    children = childPrefix[childPrefixOffset + parentEnd - 1u];
    vertices = vertexPrefix[vertexPrefixOffset + parentEnd - 1u];
  }
  publication[publicationOffset] = parentEnd;
  publication[publicationOffset + 1u] = children;
  publication[publicationOffset + 2u] = childPrefix[childPrefixOffset + PARENT_CAPACITY - 1u];
  publication[publicationOffset + 3u] = vertices;`
    }),
    kernel('write-boundaries', {
      invocationCount: parentCapacity,
      bindings: [
        planBinding,
        publicationBinding,
        vertexPrefixBinding,
        positionsBinding,
        read('halfEdges', blocks.boundaryHalfEdges),
        write('outputPositions', geometry.positions),
        write('outputHalfEdges', output.boundaryHalfEdges)
      ],
      declarations: SUBDIVISION_CODE_WGSL + SUBDIVISION_WRITE_BOUNDARY_WGSL,
      body: /* wgsl */ `
  let address = planOffset + PLAN_WORDS * index;
  if (index >= publication[publicationOffset] || plan[address] != codeSplit) { return; }
  var vertexStart = 0u;
  if (index > 0u) { vertexStart = vertexPrefix[vertexPrefixOffset + index - 1u]; }
  let shellStart = plan[address + 1u];
  let shellLength = plan[address + 2u];
  let leftHit = readHit(address + 3u);
  let rightHit = readHit(address + 7u);
  writeChild(vertexStart, shellStart, shellLength, leftHit, rightHit);
  writeChild(vertexStart + childLength(leftHit, rightHit, shellLength), shellStart, shellLength, rightHit, leftHit);`
    }),
    kernel('write-child-offsets', {
      invocationCount: childCapacity + 1,
      bindings: [
        publicationBinding,
        childPrefixBinding,
        vertexPrefixBinding,
        planBinding,
        write('featureOffsets', geometry.featureOffsets),
        write('polygonOffsets', geometry.polygonOffsets),
        write('ringOffsets', geometry.ringOffsets),
        write('sourceRows', output.sourceFeatureRows)
      ],
      declarations: getBinarySearchWGSL('childPrefix') + SUBDIVISION_READ_PLAN_WGSL,
      body: /* wgsl */ `
  let written = publication[publicationOffset + 1u];
  let row = min(index, written);
  featureOffsets[featureOffsetsOffset + index] = row;
  polygonOffsets[polygonOffsetsOffset + index] = row;
  var vertexStart = publication[publicationOffset + 3u];
  if (index < written) {
    let parent = upperBoundChildPrefix(0u, publication[publicationOffset], index);
    sourceRows[sourceRowsOffset + index] = parent;
    vertexStart = 0u;
    if (parent > 0u) { vertexStart = vertexPrefix[vertexPrefixOffset + parent - 1u]; }
    if (index % 2u == 1u) {
      let address = planOffset + PLAN_WORDS * parent;
      vertexStart += childLength(readHit(address + 3u), readHit(address + 7u), plan[address + 2u]);
    }
  }
  ringOffsets[ringOffsetsOffset + index] = vertexStart;`
    }),
    kernel('write-parent-codes', {
      invocationCount: parentCapacity,
      bindings: [planBinding, publicationBinding, write('parentCodes', output.subdivisionCodes)],
      declarations: SUBDIVISION_CODE_WGSL + SUBDIVISION_READ_PLAN_WGSL,
      body: /* wgsl */ `
  let code = plan[planOffset + PLAN_WORDS * index];
  parentCodes[parentCodesOffset + index] =
    select(code, codeOverflow, code == codeSplit && index >= publication[publicationOffset]);`
    }),
    kernel('write-counts', {
      invocationCount: 1,
      bindings: [
        publicationBinding,
        headerBinding,
        write('countOut', status.count),
        write('requiredOut', status.requiredCount),
        write('overflowOut', status.overflow),
        write('candidateOut', status.candidateOverflow),
        write('inputIncompleteOut', status.inputIncomplete)
      ],
      body: /* wgsl */ `
  let count = publication[publicationOffset + 1u];
  let required = publication[publicationOffset + 2u];
  countOut[countOutOffset] = count;
  requiredOut[requiredOutOffset] = required;
  overflowOut[overflowOutOffset] = u32(count < required);
  candidateOut[candidateOutOffset] = header[headerOffset + 2u];
  inputIncompleteOut[inputIncompleteOutOffset] = header[headerOffset + 1u];`
    }),
    kernel('write-completeness', {
      invocationCount: 1,
      bindings: [
        publicationBinding,
        headerBinding,
        read('diagnostics', diagnostics),
        write('invalidOut', status.invalidCount),
        write('unresolvedOut', status.unresolvedCount),
        write('completeOut', status.complete)
      ],
      body: /* wgsl */ `
  let invalid = diagnostics[diagnosticsOffset] + header[headerOffset + 3u];
  let unresolved = diagnostics[diagnosticsOffset + 1u];
  invalidOut[invalidOutOffset] = invalid;
  unresolvedOut[unresolvedOutOffset] = unresolved;
  completeOut[completeOutOffset] = u32(invalid == 0u && unresolved == 0u &&
    header[headerOffset + 1u] == 0u && publication[publicationOffset + 1u] == publication[publicationOffset + 2u]);`
    })
  ];
}
