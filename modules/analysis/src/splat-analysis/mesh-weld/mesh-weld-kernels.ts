// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {createStableLexicographicIndexSortNodes} from '../../analysis-core/kernels/stable-lexicographic-index-sort';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUMeshWeldOutput, GPUMeshWeldProps} from './gpu-mesh-weld';
import {
  COPY_MESH_POSITION_WGSL,
  createMeshScratch,
  GET_MESH_COMPACT_ROW_WGSL,
  getMeshCompactStatusNodes,
  getMeshPositionBinding,
  getMeshScanNodes,
  MAXIMUM_MESH_SCAN_COMMAND_NODES,
  MESH_WELD_OPERATION
} from './mesh-conversion-kernels';
import {preflightMeshConversionKernels} from './mesh-conversion-layout';
import {GPU_MESH_WELD_MAXIMUM_QUANTIZED_COORDINATE} from './mesh-weld-parameters';

const QUANTIZED_KEY_BITS = 24;
const MAXIMUM_SORT_COMMAND_NODES = 6 * (2 + MAXIMUM_MESH_SCAN_COMMAND_NODES);
export const MAXIMUM_MESH_WELD_COMMAND_NODES =
  3 * MAXIMUM_SORT_COMMAND_NODES + 3 * MAXIMUM_MESH_SCAN_COMMAND_NODES + 14;

const QUANTIZE_MESH_POSITION_WGSL = /* wgsl */ `
const KEY_BIAS: u32 = ${GPU_MESH_WELD_MAXIMUM_QUANTIZED_COORDINATE}u;
const EXCLUDED_KEY: u32 = 0xffffffu;

fn quantizeMeshCoordinate(positionBits: u32, spacingBits: u32) -> u32 {
  let positionExponent = (positionBits >> 23u) & 0xffu;
  let spacingExponent = (spacingBits >> 23u) & 0xffu;
  if (positionExponent == 255u) { return EXCLUDED_KEY; }
  let exponentDifference = i32(max(positionExponent, 1u)) - i32(spacingExponent);
  if (exponentDifference < -1) { return KEY_BIAS; }
  // With normalized significands a shift of 24 or more implies magnitude > 2^23.
  if (exponentDifference > 23) { return EXCLUDED_KEY; }

  let positionMantissa = (positionBits & 0x7fffffu) | select(0x800000u, 0u, positionExponent == 0u);
  let spacingMantissa = (spacingBits & 0x7fffffu) | 0x800000u;
  var magnitude = 0u;
  if (exponentDifference == -1) {
    // The quotient is in [0, 1). Exactly one half rounds to zero.
    magnitude = u32(positionMantissa > spacingMantissa);
  } else {
    magnitude = positionMantissa / spacingMantissa;
    var remainder = positionMantissa - magnitude * spacingMantissa;
    // contract-allow: single-invocation The exponent difference above bounds this to 23 bit steps.
    for (var shift = 0; shift < exponentDifference; shift++) {
      remainder *= 2u;
      let nextBit = u32(remainder >= spacingMantissa);
      remainder -= nextBit * spacingMantissa;
      magnitude = 2u * magnitude + nextBit;
    }
    let twiceRemainder = 2u * remainder;
    if (twiceRemainder > spacingMantissa ||
        (twiceRemainder == spacingMantissa && (magnitude & 1u) != 0u)) {
      magnitude++;
    }
  }
  if (magnitude > KEY_BIAS) { return EXCLUDED_KEY; }
  return select(KEY_BIAS + magnitude, KEY_BIAS - magnitude, (positionBits >> 31u) != 0u);
}

fn getInputCornerKey(corner: u32, spacingBits: u32) -> vec3u {
  let word = inputPositionsOffset + corner * 3u;
  return vec3u(
    quantizeMeshCoordinate(inputPositions[word], spacingBits),
    quantizeMeshCoordinate(inputPositions[word + 1u], spacingBits),
    quantizeMeshCoordinate(inputPositions[word + 2u], spacingBits)
  );
}
fn storeCornerKey(corner: u32, key: vec3u) {
  xKeys[xKeysOffset + corner] = key.x;
  yKeys[yKeysOffset + corner] = key.y;
  zKeys[zKeysOffset + corner] = key.z;
  sourceOrder[sourceOrderOffset + corner] = corner;
}
`;

export function getMeshWeldNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  input: GPUMeshWeldProps['input'],
  output: GPUMeshWeldOutput,
  settings: GraphDataView<'float32'> | Float32Array,
  inputTriangleCapacity: number
) {
  const operation = MESH_WELD_OPERATION;
  const scratch = (name: string, length: number) => createMeshScratch(graph, id, name, length);
  const kernel = (
    variant: string,
    props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) => createWGSLKernelNode(graph, {id: `${id}-${variant}`, operation, variant, ...props});
  const inputStatus = input.status;
  const extraLossBindings = [
    ['candidateOverflow', inputStatus.candidateOverflow],
    ['unresolvedCount', inputStatus.unresolvedCount],
    ['precisionCullCount', inputStatus.precisionCullCount],
    ['sourceComplete', inputStatus.complete]
  ] as const;
  const lossBindings = extraLossBindings.flatMap(([name, view]) =>
    view ? [getWGSLKernelBinding(name, view)] : []
  );
  // The input summary binds four views plus supplied loss evidence. The nonempty key
  // pass reaches eight views, which bounds both the remaining kernels and primitives.
  const maximumBindings = inputTriangleCapacity > 0 ? 8 : 4 + lossBindings.length;
  const cornerCount = inputTriangleCapacity * 3;
  preflightMeshConversionKernels(graph, id, maximumBindings, cornerCount);
  // Two packed words give the clamped live face count and the upstream completeness predicate.
  const inputInfo = scratch('input-info', 2);
  const extraLoss = lossBindings
    .map(({name}) => ` || ${name}[${name}Offset] ${name === 'sourceComplete' ? '!= 1u' : '!= 0u'}`)
    .join('');
  const nodes = [
    kernel('input-status', {
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('sourceCount', inputStatus.count),
        getWGSLKernelBinding('sourceRequiredCount', inputStatus.requiredCount),
        getWGSLKernelBinding('sourceOverflow', inputStatus.overflow),
        ...lossBindings,
        getWGSLKernelBinding('inputInfo', inputInfo, 'read_write')
      ],
      body: /* wgsl */ `
let reported = sourceCount[sourceCountOffset];
let live = min(reported, ${inputTriangleCapacity}u);
let lost = live != reported || reported != sourceRequiredCount[sourceRequiredCountOffset] ||
  sourceOverflow[sourceOverflowOffset] != 0u${extraLoss};
inputInfo[inputInfoOffset] = live;
inputInfo[inputInfoOffset + 1u] = u32(!lost);
`
    })
  ];
  const vertexCapacity = output.positions.length;
  const triangleCapacity = output.triangles.length;
  const vertexStatus = (vertexPrefix?: GraphDataView<'uint32'>) =>
    kernel('vertex-counts', {
      invocationCount: 1,
      bindings: [
        ...(vertexPrefix ? [getWGSLKernelBinding('vertexPrefix', vertexPrefix)] : []),
        getWGSLKernelBinding('vertexCount', output.status.vertexCount, 'read_write'),
        getWGSLKernelBinding(
          'requiredVertexCount',
          output.status.requiredVertexCount,
          'read_write'
        ),
        getWGSLKernelBinding('approximation', output.status.approximation, 'read_write')
      ],
      body: /* wgsl */ `
let requiredVertices = ${vertexPrefix ? `vertexPrefix[vertexPrefixOffset + ${vertexPrefix.length - 1}u]` : '0u'};
vertexCount[vertexCountOffset] = min(requiredVertices, ${vertexCapacity}u);
requiredVertexCount[requiredVertexCountOffset] = requiredVertices;
approximation[approximationOffset] = 1u;
`
    });

  if (inputTriangleCapacity === 0) {
    nodes.push(
      vertexStatus(),
      ...getMeshCompactStatusNodes(graph, id, operation, output.status, inputInfo, triangleCapacity)
    );
    return nodes;
  }

  const {parameters, nodes: parameterNodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-internal-parameters`,
    settings
  );
  const xKeys = scratch('x-keys', cornerCount);
  const yKeys = scratch('y-keys', cornerCount);
  const zKeys = scratch('z-keys', cornerCount);
  const sourceOrder = scratch('source-order', cornerCount);
  const acceptedFlags = scratch('accepted-flags', inputTriangleCapacity);
  nodes.push(
    ...parameterNodes,
    kernel('keys', {
      invocationCount: inputTriangleCapacity,
      bindings: [
        getMeshPositionBinding('inputPositions', input.positions),
        {...getWGSLKernelBinding('settings', parameters), type: 'u32'},
        getWGSLKernelBinding('inputInfo', inputInfo),
        getWGSLKernelBinding('xKeys', xKeys, 'read_write'),
        getWGSLKernelBinding('yKeys', yKeys, 'read_write'),
        getWGSLKernelBinding('zKeys', zKeys, 'read_write'),
        getWGSLKernelBinding('sourceOrder', sourceOrder, 'read_write'),
        getWGSLKernelBinding('acceptedFlags', acceptedFlags, 'read_write')
      ],
      declarations: QUANTIZE_MESH_POSITION_WGSL,
      body: /* wgsl */ `
let firstCorner = index * 3u;
let spacingBits = settings[settingsOffset];
let validSpacing = spacingBits >= 0x00800000u && spacingBits < 0x7f800000u;
let excluded = vec3u(EXCLUDED_KEY);
var firstKey = excluded;
var secondKey = excluded;
var thirdKey = excluded;
if (index < inputInfo[inputInfoOffset] && validSpacing) {
  firstKey = getInputCornerKey(firstCorner, spacingBits);
  secondKey = getInputCornerKey(firstCorner + 1u, spacingBits);
  thirdKey = getInputCornerKey(firstCorner + 2u, spacingBits);
}
let accepted = all(firstKey != excluded) && all(secondKey != excluded) && all(thirdKey != excluded);
acceptedFlags[acceptedFlagsOffset + index] = u32(accepted);
storeCornerKey(firstCorner, select(excluded, firstKey, accepted));
storeCornerKey(firstCorner + 1u, select(excluded, secondKey, accepted));
storeCornerKey(firstCorner + 2u, select(excluded, thirdKey, accepted));
`
    })
  );

  // The shared helper runs least-to-most significant passes over original source row IDs.
  const sorted = createStableLexicographicIndexSortNodes(graph, {
    id: `${id}-internal-key-order`,
    operation,
    indices: sourceOrder,
    indicesAreIdentity: true,
    keys: [xKeys, yKeys, zKeys].map(view => ({view, keyBits: QUANTIZED_KEY_BITS}))
  });
  nodes.push(...sorted.nodes);

  const vertexFlags = scratch('vertex-flags', cornerCount);
  const vertexPrefix = scratch('vertex-prefix', cornerCount);
  const cornerVertices = scratch('corner-vertices', cornerCount);
  const sortedOrderBinding = getWGSLKernelBinding('sortedOrder', sorted.sortedIndices);
  nodes.push(
    kernel('mark-vertices', {
      invocationCount: cornerCount,
      bindings: [
        sortedOrderBinding,
        getWGSLKernelBinding('xKeys', xKeys),
        getWGSLKernelBinding('yKeys', yKeys),
        getWGSLKernelBinding('zKeys', zKeys),
        getWGSLKernelBinding('vertexFlags', vertexFlags, 'read_write')
      ],
      declarations: /* wgsl */ `
fn getSortedCornerKey(sortedRow: u32) -> vec3u {
  let corner = sortedOrder[sortedOrderOffset + sortedRow];
  return vec3u(xKeys[xKeysOffset + corner], yKeys[yKeysOffset + corner], zKeys[zKeysOffset + corner]);
}
`,
      body: /* wgsl */ `
let key = getSortedCornerKey(index);
var startsGroup = key.x != 0xffffffu;
if (startsGroup && index > 0u) {
  startsGroup = any(key != getSortedCornerKey(index - 1u));
}
vertexFlags[vertexFlagsOffset + index] = u32(startsGroup);
`
    }),
    ...getMeshScanNodes(graph, id, 'vertex-scan', vertexFlags, vertexPrefix),
    kernel('scatter-vertices', {
      invocationCount: cornerCount,
      bindings: [
        sortedOrderBinding,
        getWGSLKernelBinding('vertexPrefix', vertexPrefix),
        getWGSLKernelBinding('cornerVertices', cornerVertices, 'read_write'),
        ...(vertexCapacity
          ? [
              getWGSLKernelBinding('vertexFlags', vertexFlags),
              getMeshPositionBinding('inputPositions', input.positions),
              getMeshPositionBinding('outputPositions', output.positions, 'read_write'),
              getWGSLKernelBinding('vertexSourceRows', output.vertexSourceRows, 'read_write')
            ]
          : [])
      ],
      declarations: vertexCapacity ? COPY_MESH_POSITION_WGSL : '',
      body: /* wgsl */ `
let sourceCorner = sortedOrder[sortedOrderOffset + index];
let vertex = vertexPrefix[vertexPrefixOffset + index] - 1u;
// Only accepted faces read the IDs of their corners. Excluded corners own no vertex group.
cornerVertices[cornerVerticesOffset + sourceCorner] = vertex;
${
  vertexCapacity
    ? `
if (vertexFlags[vertexFlagsOffset + index] == 1u && vertex < ${vertexCapacity}u) {
  copyMeshPosition(sourceCorner, vertex);
  vertexSourceRows[vertexSourceRowsOffset + vertex] = sourceCorner;
}`
    : ''
}
`
    })
  );

  const eligibleFlags = scratch('eligible-flags', inputTriangleCapacity);
  const eligiblePrefix = scratch('eligible-prefix', inputTriangleCapacity);
  const acceptedPrefix = scratch('accepted-prefix', inputTriangleCapacity);
  const faceBindings = [getWGSLKernelBinding('cornerVertices', cornerVertices)];
  const getFace = /* wgsl */ `
fn getWeldedFace(sourceTriangle: u32) -> vec3u {
  let word = cornerVerticesOffset + sourceTriangle * 3u;
  return vec3u(cornerVertices[word], cornerVertices[word + 1u], cornerVertices[word + 2u]);
}
`;
  nodes.push(
    kernel('mark-faces', {
      invocationCount: inputTriangleCapacity,
      bindings: [
        ...faceBindings,
        getWGSLKernelBinding('acceptedFlags', acceptedFlags),
        getWGSLKernelBinding('eligibleFlags', eligibleFlags, 'read_write')
      ],
      declarations: getFace,
      body: /* wgsl */ `
let accepted = acceptedFlags[acceptedFlagsOffset + index] == 1u;
eligibleFlags[eligibleFlagsOffset + index] = u32(accepted && all(getWeldedFace(index) < vec3u(${vertexCapacity}u)));
`
    }),
    ...getMeshScanNodes(graph, id, 'eligible-face-scan', eligibleFlags, eligiblePrefix),
    ...getMeshScanNodes(graph, id, 'accepted-face-scan', acceptedFlags, acceptedPrefix)
  );

  if (triangleCapacity > 0 && vertexCapacity > 0) {
    nodes.push(
      kernel('emit-faces', {
        invocationCount: inputTriangleCapacity,
        bindings: [
          ...faceBindings,
          getWGSLKernelBinding('eligiblePrefix', eligiblePrefix),
          getWGSLKernelBinding('outputTriangles', output.triangles, 'read_write'),
          getWGSLKernelBinding('triangleSourceRows', output.triangleSourceRows, 'read_write')
        ],
        declarations: getFace + GET_MESH_COMPACT_ROW_WGSL,
        body: /* wgsl */ `
let destination = getMeshCompactRow(index);
if (destination >= ${triangleCapacity}u) { return; }
let face = getWeldedFace(index);
let word = outputTrianglesOffset + destination * 3u;
outputTriangles[word] = face.x;
outputTriangles[word + 1u] = face.y;
outputTriangles[word + 2u] = face.z;
triangleSourceRows[triangleSourceRowsOffset + destination] = index;
`
      })
    );
  }
  nodes.push(
    vertexStatus(vertexPrefix),
    ...getMeshCompactStatusNodes(
      graph,
      id,
      operation,
      output.status,
      inputInfo,
      triangleCapacity,
      acceptedPrefix,
      {eligiblePrefix, vertexPrefix, vertexCapacity}
    )
  );
  return nodes;
}
