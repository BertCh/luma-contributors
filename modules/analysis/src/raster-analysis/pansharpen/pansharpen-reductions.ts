// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUGraphDataView as GraphDataView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';

/** Fixed tree width for the largest (Gram–Schmidt) workgroup state. */
export const PANSHARPEN_REDUCTION_WIDTH = 64;
export const PANSHARPEN_GRAM_SCHMIDT_STATE_WORDS = 18;
export const PANSHARPEN_METRICS_STATE_WORDS = 23;
export const PANSHARPEN_QUALITY_STATE_WORDS = 7;

export const PANSHARPEN_OPERATION = 'GPURasterPansharpen';

export function getPansharpenReductionGroupCount(rowCount: number): number {
  return Math.ceil(rowCount / PANSHARPEN_REDUCTION_WIDTH);
}

/** Includes the sample pass even for a single input cell. */
export function getPansharpenReductionPassCount(rowCount: number): number {
  let levels = 1;
  for (
    let groups = getPansharpenReductionGroupCount(rowCount);
    groups > 1;
    groups = getPansharpenReductionGroupCount(groups)
  ) {
    levels++;
  }
  return levels;
}

type PansharpenMomentKernel = {
  stage: 'gram-schmidt' | 'metrics' | 'quality';
  wordCount: number;
  /** Declares Moments, mergeMoments, decodeMoments, and encodeMoments. */
  declarations: string;
  sampleBindings: WGSLKernelBinding[];
  mergeBindings?: WGSLKernelBinding[];
  /** Declares readPixel(index: u32) -> Moments. */
  sampleDeclarations: string;
  /** Optional final row in the combined metrics output state. */
  result?: GraphDataView<'uint32'>;
};

/** Hierarchical fixed tree. Only the initial level reads cells; subsequent levels merge tiles. */
export function createPansharpenMomentNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  cellCount: number,
  kernel: PansharpenMomentKernel
): {nodes: GPUCommandNode<Parameters>[]; result: GraphDataView<'uint32'>} {
  const nodes: GPUCommandNode<Parameters>[] = [];
  let rowCount = cellCount;
  let previous: GraphDataView<'uint32'> | undefined;
  for (let level = 0; ; level++) {
    const groupCount = getPansharpenReductionGroupCount(rowCount);
    const output =
      (groupCount === 1 ? kernel.result : undefined) ??
      createTransientView(
        graph,
        `${id}-${kernel.stage}-moments-${level}`,
        'uint32',
        groupCount * kernel.wordCount
      );
    const readValue = previous
      ? `decodeMoments(previousWordsOffset + index * ${kernel.wordCount}u)`
      : 'readPixel(index)';
    // Module strings for the storage codecs are specialized so a sample level has no previous
    // binding and publication kernels have no output-state binding.
    const codecs = getPansharpenMomentCodecs(
      kernel.stage,
      previous ? 'previousWords' : undefined,
      'nextWords'
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${kernel.stage}-reduce-${level}`,
        operation: PANSHARPEN_OPERATION,
        variant: `${kernel.stage}-${previous ? 'merge' : 'sample'}`,
        invocationCount: rowCount,
        workgroupSize: PANSHARPEN_REDUCTION_WIDTH,
        guardIndex: false,
        bindings: [
          ...(previous
            ? [getWGSLKernelBinding('previousWords', previous), ...(kernel.mergeBindings ?? [])]
            : kernel.sampleBindings),
          getWGSLKernelBinding('nextWords', output, 'read_write')
        ],
        declarations: `${kernel.declarations}
${previous ? '' : kernel.sampleDeclarations}
${codecs}
var<workgroup> momentRows: array<Moments, ${PANSHARPEN_REDUCTION_WIDTH}>;`,
        body: `var moments: Moments;
if (index < ${rowCount}u) { moments = ${readValue}; }
momentRows[localInvocationIndex] = moments;
workgroupBarrier();
for (var stride = ${PANSHARPEN_REDUCTION_WIDTH / 2}u; stride > 0u; stride >>= 1u) {
  if (localInvocationIndex < stride) {
    momentRows[localInvocationIndex] = mergeMoments(
      momentRows[localInvocationIndex], momentRows[localInvocationIndex + stride]
    );
  }
  workgroupBarrier();
}
if (localInvocationIndex == 0u && workgroupIndex < ${groupCount}u) {
  encodeMoments(nextWordsOffset + workgroupIndex * ${kernel.wordCount}u, momentRows[0]);
}`
      })
    );
    if (groupCount === 1) return {nodes, result: output};
    rowCount = groupCount;
    previous = output;
  }
}

const MOMENT_LAYOUTS = {
  'gram-schmidt': [
    ['count', 'u32'],
    ['bandAnchor', 'vec4f'],
    ['bandMeanOffset', 'vec4f'],
    ['bandCovariance', 'vec4f'],
    ['hasIntensityContrast', 'u32'],
    ['panAnchor', 'f32'],
    ['panMeanOffset', 'f32'],
    ['intensitySquares', 'f32'],
    ['panSquares', 'f32']
  ],
  metrics: [
    ['count', 'u32'],
    ['angleCount', 'u32'],
    ['angleSum', 'f32'],
    ['referenceMeanFallback', 'vec4f'],
    ['referenceSum', 'vec4f'],
    ['referenceSumCorrection', 'vec4f'],
    ['errorScale', 'vec4f'],
    ['scaledSquaredError', 'vec4f']
  ],
  quality: [
    ['uiqiWindowCount', 'u32'],
    ['q4BlockCount', 'u32'],
    ['q4Sum', 'f32'],
    ['uiqiSum', 'vec4f']
  ]
} as const;

/** Storage rows are tight uint32 words, independent of the workgroup struct's alignment. */
export function getPansharpenMomentCodecs(
  stage: PansharpenMomentKernel['stage'],
  input?: string,
  output?: string,
  typeName = 'Moments'
): string {
  const components = ['x', 'y', 'z', 'w'];
  const layout = MOMENT_LAYOUTS[stage];
  const reads: string[] = [];
  const writes: string[] = [];
  let word = 0;
  for (const [field, type] of layout) {
    const words = type === 'vec4f' ? components : [''];
    const fields = words.map(component => {
      const position = `position + ${word++}u`;
      const read = `${input}[${position}]`;
      const value = component ? `value.${field}.${component}` : `value.${field}`;
      const stored = type === 'u32' ? value : `bitcast<u32>(${value})`;
      writes.push(`  ${output}[${position}] = ${stored};`);
      return type === 'u32' ? read : `bitcast<f32>(${read})`;
    });
    reads.push(type === 'vec4f' ? `vec4f(${fields.join(', ')})` : fields[0]);
  }
  return `
struct ${typeName} { ${layout.map(([field, type]) => `${field}: ${type},`).join(' ')} }
${input ? `fn decode${typeName}(position: u32) -> ${typeName} { return ${typeName}(\n  ${reads.join(',\n  ')}\n); }` : ''}
${output ? `fn encode${typeName}(position: u32, value: ${typeName}) {\n${writes.join('\n')}\n}` : ''}
`;
}
