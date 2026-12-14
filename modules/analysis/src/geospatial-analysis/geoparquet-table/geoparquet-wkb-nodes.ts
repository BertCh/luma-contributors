// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUParquetByteArrayPageValues,
  type GPUParquetDecodedPage
} from '@luma.gl/graph/gpu-parse';
import {fp64arithmetic} from '@luma.gl/shaders';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUGeoParquetTableOutput} from './geoparquet-table-types';
import {getGeoParquetWKBWalkWGSL} from './geoparquet-wkb-wgsl';

const AXIS_COUNT = 4;

type WKBPage = GPUParquetDecodedPage & {values: GPUParquetByteArrayPageValues};

export function addGeoParquetWKBNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  pages: readonly WKBPage[],
  rowCount: number,
  output: GPUGeoParquetTableOutput
): void {
  const {geometry, status} = output;
  const prefixLength = AXIS_COUNT * rowCount + 1;
  const counts = createTransientView(graph, `${id}-counts`, 'uint32', prefixLength);
  const prefix = createTransientView(graph, `${id}-prefix`, 'uint32', prefixLength);
  const dummy = createTransientView(graph, `${id}-empty-wkb-binding`, 'uint32', 1);
  graph.add(
    createFillNode(graph, {
      id: `${id}-clear-counts`,
      operation: 'GPUGeoParquetTable',
      view: counts,
      type: 'u32',
      value: '0u'
    })
  );

  let nextRow = 0;
  const pageBindings = pages.map((page, pageIndex) => {
    const rowStart = nextRow;
    nextRow += page.plan.valueCount;
    const pageId = `${id}-wkb-${pageIndex}`;
    const {definitionLevels, values} = page;
    const bindings: WGSLKernelBinding[] = [
      getWGSLKernelBinding('payload', values.values.length ? values.values : dummy),
      getWGSLKernelBinding('valueLengths', values.lengths.length ? values.lengths : dummy),
      getWGSLKernelBinding('valueOffsets', values.offsets.length ? values.offsets : dummy)
    ];
    if (definitionLevels && page.plan.valueCount > 0) {
      const physicalOffsets = createTransientView(
        graph,
        `${pageId}-physical-offsets`,
        'uint32',
        definitionLevels.length
      );
      graph.add(
        new GPUScan({
          id: `${pageId}-physical-scan`,
          input: definitionLevels,
          output: physicalOffsets
        })
      );
      // Keep page-row presence and physical rank in one binding for the polygon scatter.
      const rowLookup = createTransientView(
        graph,
        `${pageId}-row-lookup`,
        'uint32',
        definitionLevels.length
      );
      graph.add(
        createWGSLKernelNode(graph, {
          id: `${pageId}-row-lookup`,
          operation: 'GPUGeoParquetTable',
          bindings: [
            getWGSLKernelBinding('definitionLevels', definitionLevels),
            getWGSLKernelBinding('physicalOffsets', physicalOffsets),
            getWGSLKernelBinding('rowLookup', rowLookup, 'read_write')
          ],
          invocationCount: definitionLevels.length,
          declarations: 'override LAST_ROW: u32;\noverride PHYSICAL_COUNT: u32;',
          constants: {LAST_ROW: definitionLevels.length - 1, PHYSICAL_COUNT: values.valueCount},
          body: `
  let level = definitionLevels[definitionLevelsOffset + index];
  let observed = physicalOffsets[physicalOffsetsOffset + LAST_ROW] +
    definitionLevels[definitionLevelsOffset + LAST_ROW];
  if (observed != PHYSICAL_COUNT) {
    rowLookup[rowLookupOffset + index] = 0xfffffffeu;
    return;
  }
  rowLookup[rowLookupOffset + index] = select(
    select(0xfffffffeu, 0xffffffffu, level == 0u),
    physicalOffsets[physicalOffsetsOffset + index],
    level == 1u
  );`
        })
      );
      bindings.push(getWGSLKernelBinding('rowLookup', rowLookup));
    }
    return {page, pageId, rowStart, bindings};
  });

  for (const {page, pageId, rowStart, bindings} of pageBindings) {
    if (page.plan.valueCount === 0) continue;
    graph.add(
      createWGSLKernelNode(graph, {
        id: `${pageId}-classify`,
        operation: 'GPUGeoParquetTable',
        variant: 'bounded-wkb-classify',
        modules: [fp64arithmetic],
        bindings: [
          ...bindings,
          getWGSLKernelBinding('counts', counts, 'read_write'),
          getWGSLKernelBinding('validity', output.validity, 'read_write')
        ],
        invocationCount: page.plan.valueCount,
        declarations: WKB_PAGE_OVERRIDES + getGeoParquetWKBWalkWGSL(geometry.kind, false),
        constants: getPageConstants(page, rowStart, rowCount),
        body:
          getRowWalkSource(page, false) +
          `
  let accepted = walk.accepted && walkGeometry(&walk);
  let missing = physicalIndex == 0xffffffffu;
  validity[validityOffset + row] = select(0u, 1u, accepted);
  counts[countsOffset + row] = select(0u, walk.vertexCount, accepted);
  counts[countsOffset + ROW_COUNT + row] = select(0u, walk.partCount, accepted);
  counts[countsOffset + 2u * ROW_COUNT + row] = select(0u, walk.polygonCount, accepted);
  counts[countsOffset + 3u * ROW_COUNT + row] = select(1u, 0u, accepted || missing);`
      })
    );
  }
  graph.add(new GPUScan({id: `${id}-geometry-scan`, input: counts, output: prefix}));
  const publish = (
    suffix: string,
    bindings: readonly WGSLKernelBinding[],
    invocationCount: number,
    body: string
  ) =>
    graph.add(
      createWGSLKernelNode(graph, {
        id: `${id}-${suffix}`,
        operation: 'GPUGeoParquetTable',
        bindings: [getWGSLKernelBinding('prefix', prefix), ...bindings],
        invocationCount,
        declarations: WKB_PREFIX_DECLARATIONS,
        constants: {ROW_COUNT: rowCount},
        body
      })
    );
  const featureAxis = geometry.kind === 'points' ? 0 : geometry.kind === 'lines' ? 1 : 2;
  publish(
    'feature-offsets',
    [getWGSLKernelBinding('featureOffsets', geometry.featureOffsets, 'read_write')],
    rowCount + 1,
    `
  featureOffsets[featureOffsetsOffset + index] = prefixAt(${featureAxis}u, index);`
  );
  if (rowCount > 0) {
    graph.add(
      createWGSLKernelNode(graph, {
        id: `${id}-source-rows`,
        operation: 'GPUGeoParquetTable',
        bindings: [
          getWGSLKernelBinding('sourceFeatureRows', output.sourceFeatureRows, 'read_write')
        ],
        invocationCount: rowCount,
        body: 'sourceFeatureRows[sourceFeatureRowsOffset + index] = index;'
      })
    );
  }
  publish(
    'status',
    [
      getWGSLKernelBinding('vertexCount', status.vertexCount, 'read_write'),
      getWGSLKernelBinding('invalidCount', status.invalidCount, 'read_write'),
      getWGSLKernelBinding('layoutInvalid', status.layoutInvalid, 'read_write'),
      getWGSLKernelBinding('complete', status.complete, 'read_write')
    ],
    1,
    `
  let invalidRows = prefixAt(3u, ROW_COUNT);
  vertexCount[vertexCountOffset] = prefixAt(0u, ROW_COUNT);
  invalidCount[invalidCountOffset] = invalidRows;
  layoutInvalid[layoutInvalidOffset] = 0u;
  complete[completeOffset] = select(0u, 1u, invalidRows == 0u);`
  );

  const partOffsets =
    geometry.kind === 'lines'
      ? geometry.lineOffsets
      : geometry.kind === 'polygons'
        ? geometry.ringOffsets
        : undefined;
  const partCount =
    'lineCount' in status ? status.lineCount : 'ringCount' in status ? status.ringCount : undefined;
  if (partOffsets && partCount) {
    publish(
      'part-terminal',
      [
        getWGSLKernelBinding('partOffsets', partOffsets, 'read_write'),
        getWGSLKernelBinding('partCount', partCount, 'read_write')
      ],
      partOffsets.length,
      `
  let partTotal = prefixAt(1u, ROW_COUNT);
  if (index == 0u) { partCount[partCountOffset] = partTotal; }
  if (index >= partTotal) {
    partOffsets[partOffsetsOffset + index] = prefixAt(0u, ROW_COUNT);
  }`
    );
  }
  if (geometry.kind === 'polygons' && 'polygonCount' in status) {
    publish(
      'polygon-terminal',
      [
        getWGSLKernelBinding('polygonOffsets', geometry.polygonOffsets, 'read_write'),
        getWGSLKernelBinding('polygonCount', status.polygonCount, 'read_write')
      ],
      geometry.polygonOffsets.length,
      `
  let polygonTotal = prefixAt(2u, ROW_COUNT);
  if (index == 0u) { polygonCount[polygonCountOffset] = polygonTotal; }
  if (index >= polygonTotal) {
    polygonOffsets[polygonOffsetsOffset + index] = prefixAt(1u, ROW_COUNT);
  }`
    );
  }
  for (const {page, pageId, rowStart, bindings} of pageBindings) {
    if (page.values.valueCount === 0) continue;
    const emitBindings = [
      ...bindings,
      getWGSLKernelBinding('prefix', prefix),
      getWGSLKernelBinding(
        'positions',
        geometry.kind === 'points' ? geometry.positionCapacity : geometry.positions,
        'read_write'
      )
    ];
    if (partOffsets)
      emitBindings.push(getWGSLKernelBinding('partOffsets', partOffsets, 'read_write'));
    if (geometry.kind === 'polygons') {
      emitBindings.push(
        getWGSLKernelBinding('polygonOffsets', geometry.polygonOffsets, 'read_write')
      );
    }
    graph.add(
      createWGSLKernelNode(graph, {
        id: `${pageId}-scatter`,
        operation: 'GPUGeoParquetTable',
        variant: 'bounded-wkb-scatter',
        modules: [fp64arithmetic],
        bindings: emitBindings,
        invocationCount: page.plan.valueCount,
        declarations:
          WKB_PAGE_OVERRIDES + WKB_PREFIX_FUNCTION + getGeoParquetWKBWalkWGSL(geometry.kind, true),
        constants: getPageConstants(page, rowStart, rowCount),
        body:
          getRowWalkSource(page, true) +
          `
  if (walk.accepted && prefixAt(3u, row) == prefixAt(3u, row + 1u)) {
    _ = walkGeometry(&walk);
  }`
      })
    );
  }
}

const WKB_PAGE_OVERRIDES = /* wgsl */ `
override ROW_COUNT: u32;
override PAGE_ROW_START: u32;
override PAGE_PHYSICAL_COUNT: u32;
override PAGE_BYTE_LENGTH: u32;
`;

const WKB_PREFIX_FUNCTION = /* wgsl */ `
fn prefixAt(axis: u32, row: u32) -> u32 {
  let axisStart = prefixOffset + axis * ROW_COUNT;
  return prefix[axisStart + row] - prefix[axisStart];
}
`;

const WKB_PREFIX_DECLARATIONS = 'override ROW_COUNT: u32;\n' + WKB_PREFIX_FUNCTION;

function getPageConstants(page: WKBPage, rowStart: number, rowCount: number) {
  return {
    ROW_COUNT: rowCount,
    PAGE_ROW_START: rowStart,
    PAGE_PHYSICAL_COUNT: page.values.valueCount,
    PAGE_BYTE_LENGTH: page.values.byteLength
  };
}

function getRowWalkSource(page: WKBPage, emit: boolean): string {
  return /* wgsl */ `
  let row = PAGE_ROW_START + index;
  let physicalIndex = ${page.definitionLevels ? 'rowLookup[rowLookupOffset + index]' : 'index'};
  var walk = GeometryWalk(0u, 0u,
    ${emit ? 'prefixAt(0u, row), prefixAt(1u, row), prefixAt(2u, row)' : '0u, 0u, 0u'},
    0u, 0u, 0u, false);
  if (physicalIndex < PAGE_PHYSICAL_COUNT) {
    let byteStart = valueOffsets[valueOffsetsOffset + physicalIndex];
    let byteLength = valueLengths[valueLengthsOffset + physicalIndex];
    if (byteStart <= PAGE_BYTE_LENGTH && byteLength >= 5u && byteLength <= MAXIMUM_WKB_BYTES &&
        byteLength <= PAGE_BYTE_LENGTH - byteStart) {
      walk.cursor = byteStart;
      walk.end = byteStart + byteLength;
      walk.accepted = true;
    }
  }`;
}
