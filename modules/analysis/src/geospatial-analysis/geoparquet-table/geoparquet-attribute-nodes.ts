// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUFlagOffsets} from '@luma.gl/graph/gpu-primitives';
import type {GPUParquetDecodedPage, GPUParquetFixedPageValues} from '@luma.gl/graph/gpu-parse';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUGeoParquetScalarAttributeOutput} from './geoparquet-table-types';

type AttributePage = GPUParquetDecodedPage & {values: GPUParquetFixedPageValues};

export function addGeoParquetScalarAttributeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  pages: readonly AttributePage[],
  output: GPUGeoParquetScalarAttributeOutput
): void {
  const failed = createTransientView(graph, `${id}-failed`, 'uint32', 1);
  const dummy = createTransientView(graph, `${id}-empty-values`, 'uint32', 1);
  graph.add(
    createFillNode(graph, {
      id: `${id}-clear`,
      operation: 'GPUGeoParquetTable',
      view: failed,
      type: 'u32',
      value: '0u'
    })
  );
  let nextRow = 0;
  const scalar = output.values.format === 'sint32' ? 'i32' : 'f32';
  for (const [pageIndex, page] of pages.entries()) {
    const length = page.plan.valueCount;
    const rowStart = nextRow;
    const pageId = `${id}-page-${pageIndex}`;
    nextRow += length;
    if (length === 0) continue;
    const {definitionLevels, values} = page;
    const physicalIndices = definitionLevels
      ? createTransientView(graph, `${pageId}-indices`, 'uint32', length)
      : undefined;
    const observed = definitionLevels
      ? createTransientView(graph, `${pageId}-physical-count`, 'uint32', 1)
      : undefined;
    if (definitionLevels && physicalIndices && observed) {
      graph.add(
        new GPUFlagOffsets({
          id: `${pageId}-physical-scan`,
          flags: definitionLevels,
          offsets: physicalIndices,
          count: observed
        })
      );
    }
    graph.add(
      createWGSLKernelNode(graph, {
        id: `${pageId}-align`,
        operation: 'GPUGeoParquetTable',
        variant: 'row-aligned-scalar',
        bindings: [
          getWGSLKernelBinding('words', values.values.length === 0 ? dummy : values.values),
          ...(definitionLevels && physicalIndices && observed
            ? [
                getWGSLKernelBinding('definitionLevels', definitionLevels),
                getWGSLKernelBinding('physicalIndices', physicalIndices),
                getWGSLKernelBinding('observed', observed)
              ]
            : []),
          getWGSLKernelBinding('alignedValues', output.values, 'read_write'),
          getWGSLKernelBinding('validity', output.validity, 'read_write'),
          getWGSLKernelBinding('failed', failed, 'atomic')
        ],
        invocationCount: length,
        declarations: 'override ROW_START: u32;\noverride PHYSICAL_COUNT: u32;',
        constants: {ROW_START: rowStart, PHYSICAL_COUNT: values.valueCount},
        body: /* wgsl */ `
  let row = ROW_START + index;
  let physicalIndex = ${definitionLevels ? 'physicalIndices[physicalIndicesOffset + index]' : 'index'};
  let present = ${definitionLevels ? 'definitionLevels[definitionLevelsOffset + index] == 1u' : 'true'};
  let countsAgree = ${definitionLevels ? 'observed[observedOffset] == PHYSICAL_COUNT' : 'true'};
  if (!countsAgree || (present && physicalIndex >= PHYSICAL_COUNT)) {
    atomicStore(&failed[failedOffset], 1u);
  }
  let accepted = countsAgree && present && physicalIndex < PHYSICAL_COUNT;
  var word = 0u;
  if (accepted) { word = words[wordsOffset + physicalIndex]; }
  alignedValues[alignedValuesOffset + row] = bitcast<${scalar}>(word);
  validity[validityOffset + row] = select(0u, 1u, accepted);`
      })
    );
  }
  graph.add(
    createWGSLKernelNode(graph, {
      id: `${id}-complete`,
      operation: 'GPUGeoParquetTable',
      bindings: [
        getWGSLKernelBinding('failed', failed),
        getWGSLKernelBinding('complete', output.complete, 'read_write')
      ],
      invocationCount: 1,
      body: 'complete[completeOffset] = select(0u, 1u, failed[failedOffset] == 0u);'
    })
  );
}
