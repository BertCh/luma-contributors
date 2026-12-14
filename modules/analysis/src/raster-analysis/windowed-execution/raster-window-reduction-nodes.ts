// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUHistogram, GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPURasterTileCoreExtract,
  type GPURasterBufferBand,
  type GPURasterPixelBounds,
  type GPURasterScalarFormat
} from '@luma.gl/graph/gpu-raster';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {captureGraphCommandNodes} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_ORDERED_KEY_FROM_BITS_WGSL,
  GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL,
  IS_FINITE_VALUE_BITS_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPURasterWindowReductionOutput} from './gpu-raster-window-reduction';
import {
  RASTER_WINDOW_FLOAT_SUM_WORD_COUNT,
  RASTER_WINDOW_WORKGROUP_SIZE,
  WINDOW_FLOAT_DIGIT_BITS,
  WINDOW_INTEGER_SUM_WORD_COUNT
} from './windowed-reduction-parameters';

const OPERATION = 'GPURasterWindowReduction';
const WORD_BYTES = Uint32Array.BYTES_PER_ELEMENT;
type WordView = GraphDataView<'uint32'>;

export type RasterWindowReductionNodeProps = {
  id: string;
  band: GPURasterBufferBand;
  noDataBits?: number;
  available: GPURasterPixelBounds;
  core: GPURasterPixelBounds;
  cellCount: number;
  histogramEdges: GraphDataView<GPURasterScalarFormat>;
  inputComplete?: WordView;
  output: GPURasterWindowReductionOutput;
  views: Readonly<Record<string, GraphDataView | undefined>>;
};

export function getRasterWindowReductionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {
    id,
    band,
    noDataBits,
    available,
    core,
    cellCount,
    histogramEdges,
    inputComplete,
    output
  }: RasterWindowReductionNodeProps
): GPUCommandNode<Parameters>[] {
  const internal = `${id}-internal`;
  const {format} = band;
  const isFloat = format === 'float32';
  const createWords = (name: string, length = cellCount) =>
    createContributorTransientView(graph, `${internal}-${name}`, 'uint32', length);
  const coreBits = createWords('core-values');
  const extentValues = isFloat
    ? createWords('extent-keys')
    : graph.createDataView(coreBits.buffer, {format, length: cellCount});
  const histogramValues = isFloat ? createWords('histogram-keys') : extentValues;
  const coreValidity = createWords('core-validity');
  const coreMask = createWords('core-mask');
  const bytePlanes = isFloat
    ? []
    : Array.from({length: WINDOW_INTEGER_SUM_WORD_COUNT}, (_, plane) => ({
        name: `bytePlane${plane}`,
        view: createWords(`byte-plane-${plane}`)
      }));
  // Copy raw words through the published extractor to preserve all binary32 storage bits,
  // including denormals, before inspecting the exponent or the nodata sentinel.
  const sourceValues = band.storage.values;
  const sourceBits = graph.createDataView(sourceValues.buffer, {
    format: 'uint32',
    length: sourceValues.length,
    byteOffset: sourceValues.byteOffset
  });
  const nodes = captureGraphCommandNodes(graph, () => {
    new GPURasterTileCoreExtract({
      id: `${id}-extract-core`,
      availablePixelBounds: available,
      corePixelBounds: core,
      input: {
        id: band.id,
        format: 'uint32',
        storage: {kind: 'buffer', values: sourceBits},
        validity: band.validity
      },
      output: coreBits,
      outputValidity: coreValidity
    }).addToGraph(graph);
  });
  const finite = isFloat ? ' && isFiniteValueBits(rawBits)' : '';
  const comparisonBits =
    isFloat && noDataBits !== undefined && (noDataBits & 0x7fffffff) === 0
      ? '(rawBits & 0x7fffffffu) != 0u'
      : `rawBits != ${noDataBits}u`;
  const noData = noDataBits === undefined ? '' : ` && ${comparisonBits}`;
  const prepareCoreBody = `let rawBits = coreBits[coreBitsOffset + index];
  let usable = coreValidity[coreValidityOffset + index] != 0u${finite}${noData};
  coreMask[coreMaskOffset + index] = u32(usable);`;
  const coreBindings: WGSLKernelBinding[] = [
    {name: 'coreBits', view: coreBits, type: 'u32', access: 'read'},
    {name: 'coreValidity', view: coreValidity, type: 'u32', access: 'read'},
    {name: 'coreMask', view: coreMask, type: 'u32', access: 'read_write'}
  ];
  if (isFloat) {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-clear-float-sum`,
        operation: OPERATION,
        view: output.sum,
        type: 'i32',
        value: '0'
      }),
      createFloatSumNode(
        graph,
        id,
        output.sum,
        cellCount,
        [
          ...coreBindings,
          {name: 'extentKeys', view: extentValues, type: 'u32', access: 'read_write'},
          {name: 'histogramKeys', view: histogramValues, type: 'u32', access: 'read_write'}
        ],
        prepareCoreBody
      )
    );
  } else {
    // Flip the signed high bit to bias int32 values before summing four unsigned byte planes.
    const biasedValue = format === 'sint32' ? 'rawBits ^ 0x80000000u' : 'rawBits';
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-prepare-core`,
        operation: OPERATION,
        variant: 'integer-byte-planes',
        invocationCount: cellCount,
        bindings: [
          ...coreBindings,
          ...bytePlanes.map(
            ({name, view}): WGSLKernelBinding => ({name, view, type: 'u32', access: 'read_write'})
          )
        ],
        body: `${prepareCoreBody}
  let bits = select(0u, ${biasedValue}, usable);
  ${bytePlanes
    .map(({name}, plane) => `${name}[${name}Offset + index] = (bits >> ${plane * 8}u) & 255u;`)
    .join('\n  ')}`
      })
    );
    for (const [plane, {view}] of bytePlanes.entries()) {
      const destination = graph.createDataView(output.sum.buffer, {
        format: 'uint32',
        length: 1,
        byteOffset: output.sum.byteOffset + plane * WORD_BYTES
      });
      nodes.push(
        ...new GPUReduction({
          id: `${internal}-sum-byte-${plane}`,
          input: view,
          output: destination,
          operation: 'sum'
        }).getCommandNodes(graph)
      );
    }
  }

  const edgeStorage = createWords('histogram-edges', histogramEdges.length);
  const stagedEdges = graph.createDataView(edgeStorage.buffer, {
    format: histogramValues.format,
    length: histogramEdges.length
  });
  const edgeComplete = createWords('edge-complete', 1);
  const reducedExtent = isFloat ? createWords('reduced-extent-keys', 2) : output.extent;
  nodes.push(
    createStageEdgesNode(graph, id, histogramEdges, stagedEdges, edgeComplete, inputComplete),
    ...new GPUReduction({
      id: `${internal}-count`,
      input: coreMask,
      output: output.validCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${internal}-extent`,
      input: extentValues,
      mask: coreMask,
      output: reducedExtent,
      operation: 'extent'
    }).getCommandNodes(graph),
    ...new GPUHistogram({
      id: `${internal}-histogram`,
      input: histogramValues,
      mask: coreMask,
      output: output.histogram,
      edges: stagedEdges
    }).getCommandNodes(graph)
  );
  if (isFloat) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-decode-extent`,
        operation: OPERATION,
        variant: 'decode-extent',
        invocationCount: 2,
        bindings: [
          {name: 'keys', view: reducedExtent, type: 'u32', access: 'read'},
          {name: 'extentBits', view: output.extent, type: 'u32', access: 'read_write'}
        ],
        declarations: DECODE_ORDERED_KEY_WGSL,
        // The upstream masked extent writes zero for an empty reduction. No finite key is zero.
        body: `let key = keys[keysOffset + index];
  var bits = 0u;
  if (key != 0u) { bits = bitcast<u32>(decodeOrderedKey(key)); }
  extentBits[extentBitsOffset + index] = bits;`
      })
    );
  }
  const publish = createWGSLKernelNode(graph, {
    id: `${id}-publish-complete`,
    operation: OPERATION,
    variant: 'publish-complete',
    invocationCount: 1,
    bindings: [
      {name: 'edgeComplete', view: edgeComplete, type: 'u32', access: 'read'},
      {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'}
    ],
    body: 'complete[completeOffset] = edgeComplete[edgeCompleteOffset];'
  });
  nodes.push({...publish, dependsOn: nodes.map(node => node.id)});
  return nodes;
}

function createFloatSumNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  sum: GraphDataView<'sint32' | 'uint32'>,
  cellCount: number,
  coreBindings: WGSLKernelBinding[],
  prepareCoreBody: string
): GPUCommandNode<Parameters> {
  const digitBits = WINDOW_FLOAT_DIGIT_BITS;
  const wordCount = RASTER_WINDOW_FLOAT_SUM_WORD_COUNT;
  const digitMask = (1 << digitBits) - 1;
  // A 24-bit significand shifted by at most six bits touches at most five base-128 digits.
  const digitCount = Math.ceil((24 + digitBits - 1) / digitBits);
  return createWGSLKernelNode(graph, {
    id: `${id}-prepare-core`,
    operation: OPERATION,
    variant: 'exact-float-digits',
    invocationCount: cellCount,
    workgroupSize: RASTER_WINDOW_WORKGROUP_SIZE,
    guardIndex: false,
    bindings: [
      ...coreBindings,
      {name: 'digitTotals', view: sum, type: 'atomic<i32>', access: 'read_write'}
    ],
    declarations: `${IS_FINITE_VALUE_BITS_WGSL}
${GET_ORDERED_KEY_FROM_BITS_WGSL}
${GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL}
var<workgroup> localDigits: array<atomic<i32>, ${wordCount}>;
fn addDigit(digitIndex: u32, coefficient: u32, direction: i32) {
  if (coefficient != 0u) {
    atomicAdd(&localDigits[digitIndex], direction * i32(coefficient));
  }
}`,
    // For a normal binary32 with biased exponent e, the integer significand is shifted by
    // e - 1 in units of 2^-149. Subnormals already use that unit without the implicit high bit.
    // Only a nonzero coefficient indexes the digit array. The top possible bit is 276.
    body: `let lane = localInvocationIndex;
  if (lane < ${wordCount}u) { atomicStore(&localDigits[lane], 0); }
  workgroupBarrier();
  if (index < INVOCATION_COUNT) {
    ${prepareCoreBody}
    extentKeys[extentKeysOffset + index] = getOrderedKeyFromBits(rawBits);
    histogramKeys[histogramKeysOffset + index] = getZeroNormalizedOrderedKeyFromBits(rawBits);
    if (usable) {
      let exponentBits = (rawBits >> 23u) & 255u;
      let shift = max(exponentBits, 1u) - 1u;
      let significand = (rawBits & 0x7fffffu) | select(0u, 0x800000u, exponentBits != 0u);
      let firstDigit = shift / ${digitBits}u;
      let digits = significand << (shift % ${digitBits}u);
      let direction = select(1i, -1i, (rawBits & 0x80000000u) != 0u);
      ${Array.from(
        {length: digitCount},
        (_, digit) =>
          `addDigit(firstDigit + ${digit}u, (digits >> ${digit * digitBits}u) & ${digitMask}u, direction);`
      ).join('\n      ')}
    }
  }
  workgroupBarrier();
  if (lane < ${wordCount}u) {
    let subtotal = atomicLoad(&localDigits[lane]);
    if (subtotal != 0) { atomicAdd(&digitTotals[digitTotalsOffset + lane], subtotal); }
  }`
  });
}

function createStageEdgesNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  input: GraphDataView<GPURasterScalarFormat>,
  edges: GraphDataView<GPURasterScalarFormat>,
  complete: WordView,
  inputComplete: WordView | undefined
): GPUCommandNode<Parameters> {
  const isFloat = input.format === 'float32';
  const inputBits = graph.createDataView(input.buffer, {
    format: 'uint32',
    length: input.length,
    byteOffset: input.byteOffset
  });
  const edgeBits = graph.createDataView(edges.buffer, {format: 'uint32', length: edges.length});
  const bindings: WGSLKernelBinding[] = [
    {name: 'inputEdges', view: inputBits, type: 'u32', access: 'read'},
    {name: 'stagedEdges', view: edgeBits, type: 'u32', access: 'read_write'},
    {name: 'edgeComplete', view: complete, type: 'u32', access: 'read_write'}
  ];
  if (inputComplete)
    bindings.push({name: 'upstream', view: inputComplete, type: 'u32', access: 'read'});
  const ordered =
    input.format === 'uint32'
      ? 'left < right'
      : input.format === 'sint32'
        ? 'bitcast<i32>(left) < bitcast<i32>(right)'
        : 'isFiniteValueBits(leftBits) && isFiniteValueBits(rightBits) && left < right';
  const encodeEdge = isFloat ? 'getZeroNormalizedOrderedKeyFromBits' : '';
  // Own the completion evidence because GPUHistogram's edge-validation flag is private.
  // Staging also permits the caller's edge and output views to share disjoint words.
  return createWGSLKernelNode(graph, {
    id: `${id}-stage-edges`,
    operation: OPERATION,
    variant: 'stage-edges',
    invocationCount: input.length - 1,
    workgroupSize: RASTER_WINDOW_WORKGROUP_SIZE,
    guardIndex: false,
    bindings,
    declarations: `${
      isFloat
        ? IS_FINITE_VALUE_BITS_WGSL +
          GET_ORDERED_KEY_FROM_BITS_WGSL +
          GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL
        : ''
    }
var<workgroup> invalidPairs: atomic<u32>;`,
    body: `let lane = localInvocationIndex;
  if (lane == 0u) { atomicStore(&invalidPairs, 0u); }
  workgroupBarrier();
  if (lane < INVOCATION_COUNT) {
    let leftBits = inputEdges[inputEdgesOffset + lane];
    let rightBits = inputEdges[inputEdgesOffset + lane + 1u];
    let left = ${encodeEdge ? `${encodeEdge}(leftBits)` : 'leftBits'};
    let right = ${encodeEdge ? `${encodeEdge}(rightBits)` : 'rightBits'};
    stagedEdges[stagedEdgesOffset + lane] = left;
    if (lane + 1u == INVOCATION_COUNT) {
      stagedEdges[stagedEdgesOffset + lane + 1u] = right;
    }
    if (!(${ordered})) { atomicStore(&invalidPairs, 1u); }
  }
  workgroupBarrier();
  if (lane == 0u) {
    edgeComplete[edgeCompleteOffset] = u32(atomicLoad(&invalidPairs) == 0u${inputComplete ? ' && upstream[upstreamOffset] == 1u' : ''});
  }`
  });
}
