// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {RecordedExecutionInput} from '../recorded-execution/index';

const BLOCK_BY_OPERATION = {
  GPUReduction: 'reduction',
  GPUScan: 'scan',
  GPUCompaction: 'compaction',
  GPUSort: 'sort',
  GPUGridIndex: 'gridIndex'
} as const;

type PrimitiveId = (typeof BLOCK_BY_OPERATION)[keyof typeof BLOCK_BY_OPERATION];
export type BuildingBlockId = PrimitiveId | 'loadBalanced';

export type BuildingBlockUsage = {
  kernelCount: number;
  recordCount: number;
  /** Records without a confirmed use of this block and with unresolved attribution. */
  unknownRecordCount: number;
};

function getPrimitive(operation: string | undefined): PrimitiveId | undefined {
  return operation && Object.hasOwn(BLOCK_BY_OPERATION, operation)
    ? BLOCK_BY_OPERATION[operation as keyof typeof BLOCK_BY_OPERATION]
    : undefined;
}

/** Recognizes the two function declarations emitted by the recorded merge-path helper. */
function hasLoadBalancedKernel(source: string): boolean {
  const tokens =
    /\/\/|\/\*|\*\/|[\r\n]|\bfn[ \t]+(searchLoadBalancedPath|getLoadBalancedRowEnd)[ \t]*\(/g;
  const declarations = new Set<string>();
  let blockCommentDepth = 0;
  let lineComment = false;
  for (const [token, declaration] of source.matchAll(tokens)) {
    if (token === '\n' || token === '\r') lineComment = false;
    else if (lineComment) continue;
    else if (token === '/*') blockCommentDepth++;
    else if (token === '*/') blockCommentDepth--;
    else if (!blockCommentDepth && token === '//') lineComment = true;
    else if (!blockCommentDepth && declaration) {
      declarations.add(declaration);
      if (declarations.size === 2) return true;
    }
  }
  return false;
}

/** Counts attributed compiled compute nodes, including repeated nodes with the same operator. */
export function summarizeRecordedBuildingBlocks(
  records: Iterable<Pick<RecordedExecutionInput, 'graphs' | 'refs'>>
) {
  const blockIds: BuildingBlockId[] = [...Object.values(BLOCK_BY_OPERATION), 'loadBalanced'];
  const uses = Object.fromEntries(
    blockIds.map(id => [id, {kernelCount: 0, recordCount: 0, unknownRecordCount: 0}])
  ) as Record<BuildingBlockId, BuildingBlockUsage>;
  let recordCount = 0;
  let recordsWithoutCompiledGraphs = 0;
  let unattributedKernelCount = 0;
  let kernelsWithoutShaderText = 0;

  for (const record of records) {
    recordCount++;
    const graphs = record.graphs.filter(graph => graph.form === 'compiled');
    if (!graphs.length) recordsWithoutCompiledGraphs++;
    const mergePathBySource = new Map<string, boolean>();
    for (const source of record.refs.sources) {
      if (source.language === 'wgsl' && source.text !== undefined)
        mergePathBySource.set(source.id, hasLoadBalancedKernel(source.text));
    }
    const blocksInRecord = new Set<BuildingBlockId>();
    let incompleteAttribution = !graphs.length;
    let incompleteShaderText = !graphs.length;
    for (const node of graphs.flatMap(graph => graph.nodes)) {
      if (node.kind !== 'compute') continue;
      const mergePath = node.source === undefined ? undefined : mergePathBySource.get(node.source);
      if (mergePath === undefined) {
        kernelsWithoutShaderText++;
        incompleteShaderText = true;
      } else if (mergePath) {
        uses.loadBalanced.kernelCount++;
        blocksInRecord.add('loadBalanced');
      }

      // Public preflight can derive source.moduleId from a caller-chosen node ID. Attribute
      // primitives only through operation fields and leave conflicting primitive names unresolved.
      const annotated = getPrimitive(node.op);
      const workload = getPrimitive(node.workload?.operation);
      const conflict = annotated !== undefined && workload !== undefined && annotated !== workload;
      if (conflict || (!node.op && !node.workload?.operation)) {
        unattributedKernelCount++;
        incompleteAttribution = true;
        continue;
      }
      const block = annotated ?? workload;
      if (block) {
        uses[block].kernelCount++;
        blocksInRecord.add(block);
      }
    }
    for (const block of blockIds) {
      if (blocksInRecord.has(block)) uses[block].recordCount++;
      else if (block === 'loadBalanced' ? incompleteShaderText : incompleteAttribution)
        uses[block].unknownRecordCount++;
    }
  }

  return {
    recordCount,
    recordsWithoutCompiledGraphs,
    unattributedKernelCount,
    kernelsWithoutShaderText,
    uses
  };
}

// These count files containing a constructor or import, independent of the archive.
const SOURCE_PATTERNS: Record<BuildingBlockId, RegExp> = {
  reduction: /new GPUReduction\(/,
  scan: /new GPUScan\(/,
  compaction: /new GPUCompaction\(/,
  sort: /new GPUSort\(/,
  gridIndex: /new GPUGridIndex\(/,
  loadBalanced: /from '[./]*(analysis-core\/kernels\/)?load-balanced-for-each'/
};

export function countBuildingBlockSourceFiles(
  sources: Iterable<string>
): Record<BuildingBlockId, number> {
  const keys = Object.keys(SOURCE_PATTERNS) as BuildingBlockId[];
  const counts = Object.fromEntries(keys.map(key => [key, 0])) as Record<BuildingBlockId, number>;
  for (const source of sources) {
    for (const key of keys) {
      if (SOURCE_PATTERNS[key].test(source)) counts[key]++;
    }
  }
  return counts;
}
