// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  addGPUParquetEncodedPageBatchToGraph,
  planGPUParquetEncodedPageBatch,
  type GPUParquetByteArrayPageValues,
  type GPUParquetDecodedPage,
  type GPUParquetDecodedPagePlan,
  type GPUParquetFixedPageValues
} from '@luma.gl/graph/gpu-parse';
import type {
  GPUMultipartPointGeometryPort,
  GPUPackedGeometryPort
} from '../../analysis-core/contracts/ports';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  captureGraphCommandNodes,
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {addGeoParquetScalarAttributeNodes} from './geoparquet-attribute-nodes';
import {preflightGeoParquetPlanning} from './geoparquet-file-budget';
import {
  readGeoParquetGeometryMetadata,
  validateGeoParquetGeometryKind,
  type GeoParquetGeometryMetadata
} from './geoparquet-metadata';
import {addGeoParquetNativeNodes, getGeoParquetNativeListDepth} from './geoparquet-native-nodes';
import {addGeoParquetWKBNodes} from './geoparquet-wkb-nodes';
import type {
  GPUGeoParquetBoundedPointGeometry,
  GPUGeoParquetScalarAttributeOutput,
  GPUGeoParquetTableOutput,
  GPUGeoParquetTableProps
} from './geoparquet-table-types';

// Bound graph size, byte-address arithmetic, and the aggregate of the WKB scan's four axes.
const MAXIMUM_PAGES_AND_COLUMNS = 32;
const MAXIMUM_ROWS_OR_SLOTS = 1_048_576;
const MAXIMUM_BATCH_BYTES = 64 * 1024 * 1024;
// Allows page decoding and page-local scans, four nested offset/flag scans, and fewer than
// two interval kernels per coordinate page on average (one pair per overlap).
const COMMAND_NODES_PER_PAGE_OR_COLUMN = 192;
const FIXED_COMMAND_NODES = 48;

type ColumnLayout =
  | {encoding: 'WKB'; columnIndex: number; decodedBytes: number}
  | {
      encoding: Exclude<GeoParquetGeometryMetadata['encoding'], 'WKB'>;
      xColumn: number;
      yColumn: number;
      rootDefinition: number;
      slotCount: number;
      physicalCount: number;
    };

/**
 * Creates an exact multipart point view for a consumer from a GPU-published vertex count.
 * Import the capacity and feature offsets into the consumer graph before calling this helper.
 */
export function createGeoParquetPointGeometryView<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  geometry: GPUGeoParquetBoundedPointGeometry,
  vertexCount: number
): GPUPackedGeometryPort<GPUMultipartPointGeometryPort> {
  const id = 'createGeoParquetPointGeometryView';
  const {positionCapacity, featureOffsets} = geometry;
  validateCapacity(id, 'vertexCount', vertexCount, 0, positionCapacity.length);
  validateGraphChunkBindingRanges(graph, id, {positionCapacity, featureOffsets});
  return {
    kind: 'points',
    positions: graph.createDataView(positionCapacity.buffer, {
      format: 'float32x2',
      byteOffset: positionCapacity.byteOffset,
      length: vertexCount
    }),
    featureOffsets
  };
}

/**
 * Decodes one framed GeoParquet row group through luma.gl, and materializes one geometry
 * column into caller-owned XY and offset views. Other projected columns remain available
 * as luma.gl decoded page views. Run one table producer per command graph.
 *
 * All props are compile-time, including the page upload and footer metadata. The graph publishes
 * positions rounded to float32 in source XY axis order. Downstream contributors select a spatial
 * context compatible with the recorded CRS and edge model. Native required XY children can have
 * independent page boundaries within the row group. Direct native callers must verify the original
 * schema and report indexed leaves as described by the pageBatch and nativeOffsetIndex props.
 */
export class GPUGeoParquetTable implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly metadata: GeoParquetGeometryMetadata;
  readonly output: GPUGeoParquetTableOutput;
  private readonly rowCount: number;
  private readonly pageBatch: GPUGeoParquetTableProps['pageBatch'];
  private readonly inputBuffer: Buffer;
  private readonly decodedPages?: readonly GPUParquetDecodedPage[];
  private readonly decodedViews: (GraphDataView | undefined)[] = [];
  private readonly nativeOffsetIndex: NonNullable<GPUGeoParquetTableProps['nativeOffsetIndex']>;
  private readonly columnLayout: ColumnLayout;
  private readonly scalarColumns: readonly {
    columnIndex: number;
    output: GPUGeoParquetScalarAttributeOutput;
  }[];
  private readonly outputViews: Readonly<Record<string, GraphDataView>>;
  private readonly attributePages = new WeakMap<object, readonly GPUParquetDecodedPage[]>();

  constructor(props: GPUGeoParquetTableProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'pageBatch',
      'inputBuffer',
      'decodedBatch',
      'geo',
      'geometryColumn',
      'rowCount',
      'nativeOffsetIndex',
      'output'
    ]);
    this.id = captured.id ?? 'GPUGeoParquetTable';
    const id = this.id;
    this.metadata = readGeoParquetGeometryMetadata(captured.geo, captured.geometryColumn, id);
    this.rowCount = captured.rowCount;
    validateCapacity(id, 'rowCount', this.rowCount, 0, MAXIMUM_ROWS_OR_SLOTS);
    this.pageBatch = captured.pageBatch;
    this.inputBuffer = captured.inputBuffer;
    const {pageBatch, inputBuffer} = this;
    validateGeoParquetPageBatchSize(id, pageBatch);
    const requiredUsage = Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST;
    validateRequirement(
      id,
      Boolean(inputBuffer) &&
        inputBuffer.byteLength >= Math.max(4, pageBatch.uploadData.byteLength) &&
        (inputBuffer.usage & requiredUsage) === requiredUsage,
      `inputBuffer must be the pageBatch upload with STORAGE, COPY_SRC and COPY_DST and at least ${Math.max(4, pageBatch.uploadData.byteLength)} bytes`
    );
    const pages = getValidatedGeoParquetPages(id, pageBatch);
    this.columnLayout = getColumnLayout(id, this.metadata, pageBatch, pages, this.rowCount);
    const nativeOffsetIndex = captured.nativeOffsetIndex;
    const xIndexed = nativeOffsetIndex === undefined ? false : nativeOffsetIndex?.x;
    const yIndexed = nativeOffsetIndex === undefined ? false : nativeOffsetIndex?.y;
    validateRequirement(
      id,
      typeof xIndexed === 'boolean' && typeof yIndexed === 'boolean',
      'nativeOffsetIndex.x and nativeOffsetIndex.y must both be boolean when supplied'
    );
    this.nativeOffsetIndex = {x: xIndexed, y: yIndexed};

    this.output = snapshotOutput(id, captured.output);
    validateGeoParquetGeometryKind(id, this.metadata, this.output.geometry.kind);
    this.scalarColumns = Object.entries(this.output.attributes ?? {}).map(([name, output]) => ({
      columnIndex: getScalarColumnIndex(
        id,
        name,
        output.values?.format,
        pageBatch,
        pages,
        this.rowCount
      ),
      output
    }));
    this.outputViews = validateOutput(id, this.output, this.rowCount, this.columnLayout);
    for (const [name, view] of Object.entries(this.outputViews)) {
      validateRequirement(
        id,
        getGraphViewBufferIdentity(view) !== inputBuffer,
        `${name} must use storage separate from inputBuffer`
      );
    }
    const {decodedBatch} = captured;
    if (decodedBatch) {
      validateRequirement(
        id,
        decodedBatch.inputBuffer === inputBuffer && decodedBatch.pages.length === pages.length,
        'decodedBatch must share the inputBuffer and page count of pageBatch'
      );
      this.decodedPages = decodedBatch.pages.map((page, index) => {
        validateRequirement(
          id,
          page.mode === 'gpu' && page.plan === pages[index],
          'decodedBatch must use the same pageBatch template in decoder order'
        );
        const {values, repetitionLevels, definitionLevels} = page;
        this.decodedViews.push(repetitionLevels, definitionLevels);
        if (values.layout === 'split-uint64') {
          this.decodedViews.push(values.low, values.high);
        } else {
          this.decodedViews.push(values.values);
          if (values.layout === 'byte-array')
            this.decodedViews.push(values.lengths, values.offsets);
        }
        return page;
      });
      validateGraphOutputsDisjointFromInputs(id, this.outputViews, this.decodedViews);
    }
    this.estimatedCommandNodeCount = getGeoParquetCommandNodeBudget(id, pageBatch);
  }

  /** Raw attribute page views in decoder order, available after graph.add(table). */
  getDecodedAttributePages<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUParquetDecodedPage[] {
    const pages = this.attributePages.get(graph);
    validateRequirement(this.id, pages !== undefined, 'graph must first add this table');
    return pages;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, output, rowCount, columnLayout} = this;
    validateRequirement(
      id,
      graph.device === this.inputBuffer.device,
      'inputBuffer must belong to the graph device'
    );
    validateGraphViewsBelongToGraph(id, graph, this.decodedViews);
    validateGraphChunkBindingRanges(graph, id, this.outputViews);
    const scratchBytes =
      columnLayout.encoding === 'WKB'
        ? (4 * rowCount + 1) * 4
        : Math.max(columnLayout.slotCount * 12, (columnLayout.slotCount + 1) * 4);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'rowCount scratch',
      scratchBytes,
      'use a smaller row group'
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'pageBatch upload',
      Math.max(4, this.pageBatch.uploadData.byteLength),
      'use a smaller page batch'
    );
    for (const page of this.pageBatch.pages) {
      if (page.mode === 'gpu') {
        validateGPUStorageBindingByteLength(
          graph.device,
          id,
          'pageBatch decoded page',
          Math.max(4, Math.ceil(page.values.decodedByteLength / 4) * 4),
          'use smaller pages'
        );
      }
    }

    let attributes: GPUParquetDecodedPage[] = [];
    const nodes = captureGraphCommandNodes(graph, () => {
      const pages =
        this.decodedPages ??
        addGPUParquetEncodedPageBatchToGraph(graph, this.pageBatch, this.inputBuffer).pages.filter(
          (page): page is GPUParquetDecodedPage => page.mode === 'gpu'
        );
      const selectFixedPages = (columnIndex: number) =>
        pages.filter(
          (page): page is GPUParquetDecodedPage & {values: GPUParquetFixedPageValues} =>
            page.plan.columnIndex === columnIndex &&
            page.plan.valueCount > 0 &&
            page.values.layout === 'packed-bytes'
        );
      if (columnLayout.encoding === 'WKB') {
        const geometryPages = pages.filter(
          (page): page is GPUParquetDecodedPage & {values: GPUParquetByteArrayPageValues} =>
            page.plan.columnIndex === columnLayout.columnIndex &&
            page.values.layout === 'byte-array'
        );
        addGeoParquetWKBNodes(graph, id, geometryPages, rowCount, output);
        attributes = pages.filter(page => page.plan.columnIndex !== columnLayout.columnIndex);
      } else {
        if (columnLayout.slotCount === 0) {
          addGeoParquetWKBNodes(graph, id, [], rowCount, output);
        } else {
          addGeoParquetNativeNodes(
            graph,
            id,
            {
              pages: selectFixedPages(columnLayout.xColumn),
              hasOffsetIndex: this.nativeOffsetIndex.x
            },
            {
              pages: selectFixedPages(columnLayout.yColumn),
              hasOffsetIndex: this.nativeOffsetIndex.y
            },
            columnLayout.encoding,
            columnLayout.rootDefinition,
            rowCount,
            output
          );
        }
        attributes = pages.filter(
          page =>
            page.plan.columnIndex !== columnLayout.xColumn &&
            page.plan.columnIndex !== columnLayout.yColumn
        );
      }
      for (const {columnIndex, output: attribute} of this.scalarColumns) {
        addGeoParquetScalarAttributeNodes(
          graph,
          `${id}-attribute-${columnIndex}`,
          selectFixedPages(columnIndex),
          attribute
        );
      }
    });
    validateCapacity(
      id,
      'pageBatch command node count',
      nodes.length,
      0,
      this.estimatedCommandNodeCount
    );
    this.attributePages.set(graph, Object.freeze(attributes));
    return nodes;
  }
}

function validateGeoParquetPageBatchSize(
  id: string,
  pageBatch: GPUGeoParquetTableProps['pageBatch']
) {
  validateRequirement(
    id,
    pageBatch?.shape === 'gpu-parquet-page-batch-plan',
    'pageBatch must be produced by planGPUParquetEncodedPageBatch'
  );
  validateCapacity(
    id,
    'pageBatch.pages.length',
    pageBatch.pages.length,
    0,
    MAXIMUM_PAGES_AND_COLUMNS
  );
  validateCapacity(
    id,
    'pageBatch.source.columns.length',
    pageBatch.source.columns.length,
    1,
    MAXIMUM_PAGES_AND_COLUMNS
  );
  validateCapacity(
    id,
    'pageBatch.uploadData.byteLength',
    pageBatch.uploadData.byteLength,
    0,
    MAXIMUM_BATCH_BYTES
  );
}

function getValidatedGeoParquetPages(
  id: string,
  pageBatch: GPUGeoParquetTableProps['pageBatch']
): GPUParquetDecodedPagePlan[] {
  const pages: GPUParquetDecodedPagePlan[] = [];
  let decodedBytes = 0;
  for (const page of pageBatch.pages) {
    validateRequirement(
      id,
      page.mode === 'gpu',
      `pageBatch.pages must all support GPU decoding; ${page.path.join('.')} page ${page.pageOrdinal}${page.mode === 'cpu-fallback' ? ` requires CPU fallback (${page.reason})` : ''}`
    );
    validateCapacity(id, 'pageBatch page valueCount', page.valueCount, 0, MAXIMUM_ROWS_OR_SLOTS);
    validateCapacity(
      id,
      'pageBatch page decodedByteLength',
      page.values.decodedByteLength,
      0,
      MAXIMUM_BATCH_BYTES
    );
    decodedBytes += page.values.decodedByteLength;
    pages.push(page);
  }
  validateCapacity(id, 'pageBatch total decoded bytes', decodedBytes, 0, MAXIMUM_BATCH_BYTES);
  return pages;
}

function getGeoParquetCommandNodeBudget(
  id: string,
  pageBatch: GPUGeoParquetTableProps['pageBatch']
): number {
  const commandNodeCount =
    FIXED_COMMAND_NODES +
    COMMAND_NODES_PER_PAGE_OR_COLUMN * (pageBatch.pages.length + pageBatch.source.columns.length);
  validateCommandNodeBudget(id, commandNodeCount);
  return commandNodeCount;
}

/** @internal Plans and checks file-derived inputs before callers allocate device resources. */
export function prepareGeoParquetTableInput(
  id: string,
  batch: GPUGeoParquetTableProps['pageBatch']['source'],
  metadata: GeoParquetGeometryMetadata,
  rowCount: number,
  scalarColumns: readonly string[],
  remainingFrameBytes: number
) {
  validateCapacity(id, 'rowCount', rowCount, 0, MAXIMUM_ROWS_OR_SLOTS);
  validateCapacity(
    id,
    'pageBatch.source.columns.length',
    batch.columns.length,
    1,
    MAXIMUM_PAGES_AND_COLUMNS
  );
  validateCapacity(
    id,
    'pageBatch.pages.length',
    batch.columns.reduce((count, column) => count + column.pages.length, 0),
    0,
    MAXIMUM_PAGES_AND_COLUMNS
  );
  preflightGeoParquetPlanning(
    id,
    batch,
    MAXIMUM_ROWS_OR_SLOTS,
    MAXIMUM_BATCH_BYTES,
    remainingFrameBytes
  );
  const pageBatch = planGPUParquetEncodedPageBatch(batch);
  validateGeoParquetPageBatchSize(id, pageBatch);
  const pages = getValidatedGeoParquetPages(id, pageBatch);
  const layout = getColumnLayout(id, metadata, pageBatch, pages, rowCount);
  const attributes = Object.fromEntries(
    scalarColumns.map(name => {
      const column = batch.columns.find(
        candidate => candidate.path.length === 1 && candidate.path[0] === name
      );
      const format = column?.physicalType === 'INT32' ? 'sint32' : 'float32';
      getScalarColumnIndex(id, name, format, pageBatch, pages, rowCount);
      return [name, format] as const;
    })
  );
  getGeoParquetCommandNodeBudget(id, pageBatch);
  return {pageBatch, attributes, outputLengths: getGeoParquetOutputLengths(layout)};
}

function getCheckedColumnPages(
  id: string,
  columnIndex: number,
  plan: GPUGeoParquetTableProps['pageBatch'],
  pages: readonly GPUParquetDecodedPagePlan[]
): GPUParquetDecodedPagePlan[] {
  const column = plan.source.columns[columnIndex];
  const selected = pages.filter(page => page.columnIndex === columnIndex);
  validateRequirement(
    id,
    selected.reduce((sum, page) => sum + page.valueCount, 0) === column.valueCount,
    `pageBatch planned slot count for ${column.path.join('.')} must equal the captured column valueCount`
  );
  validateRequirement(
    id,
    selected.length === column.pages.length &&
      selected.every(
        (page, pageIndex) =>
          page.pageIndex === pageIndex &&
          page.pageOrdinal === pageIndex &&
          page.path.length === column.path.length &&
          page.path.every((name, index) => name === column.path[index]) &&
          page.physicalType === column.physicalType &&
          page.values.valueCount === page.physicalValueCount &&
          Boolean(page.definitionLevels) === column.maxDefinitionLevel > 0 &&
          Boolean(page.repetitionLevels) === column.maxRepetitionLevel > 0
      ),
    `pageBatch planned paths and level streams for ${column.path.join('.')} must match the captured column schema`
  );
  return selected;
}

function getScalarColumnIndex(
  id: string,
  name: string,
  format: string | undefined,
  plan: GPUGeoParquetTableProps['pageBatch'],
  pages: readonly GPUParquetDecodedPagePlan[],
  rowCount: number
): number {
  const columnIndex = plan.source.columns.findIndex(
    column => column.path.length === 1 && column.path[0] === name
  );
  const column = plan.source.columns[columnIndex];
  const path = `output.attributes.${name}`;
  validateRequirement(
    id,
    Boolean(column) &&
      ((column.physicalType === 'INT32' && format === 'sint32') ||
        (column.physicalType === 'FLOAT' && format === 'float32')) &&
      column.maxRepetitionLevel === 0 &&
      (column.maxDefinitionLevel === 0 || column.maxDefinitionLevel === 1),
    `${path} requires a top-level required or optional INT32 (sint32) or FLOAT (float32) column`
  );
  validateRequirement(id, column.valueCount === rowCount, `${path} valueCount must equal rowCount`);
  const attributePages = getCheckedColumnPages(id, columnIndex, plan, pages);
  validateRequirement(
    id,
    attributePages.every(
      page =>
        (page.values.kind === 'plain-fixed' || page.values.kind === 'byte-stream-split') &&
        page.values.decodedByteLength === 4 * page.physicalValueCount &&
        (column.maxDefinitionLevel !== 0 || page.valueCount === page.physicalValueCount)
    ),
    `${path} requires packed scalar pages with PLAIN or BYTE_STREAM_SPLIT encoding`
  );
  return columnIndex;
}

function getColumnLayout(
  id: string,
  metadata: GeoParquetGeometryMetadata,
  plan: GPUGeoParquetTableProps['pageBatch'],
  pages: readonly GPUParquetDecodedPagePlan[],
  rowCount: number
): ColumnLayout {
  const columns = plan.source.columns;
  const selected = columns.flatMap((column, index) =>
    column.path[0] === metadata.columnName ? [{column, index}] : []
  );
  if (metadata.encoding === 'WKB') {
    const entry = selected[0];
    validateRequirement(
      id,
      selected.length === 1 &&
        entry.column.path.length === 1 &&
        entry.column.physicalType === 'BYTE_ARRAY' &&
        entry.column.maxRepetitionLevel === 0 &&
        (entry.column.maxDefinitionLevel === 0 || entry.column.maxDefinitionLevel === 1),
      'geometryColumn must be a top-level required or optional BYTE_ARRAY for WKB'
    );
    validateRequirement(
      id,
      entry.column.valueCount === rowCount,
      'rowCount must equal the WKB column valueCount'
    );
    const geometryPages = getCheckedColumnPages(id, entry.index, plan, pages);
    validateRequirement(
      id,
      geometryPages.every(
        page =>
          page.values.kind === 'empty-byte-array' ||
          page.values.kind === 'plain-byte-array' ||
          page.values.kind === 'delta-length-byte-array' ||
          page.values.kind === 'delta-byte-array' ||
          page.values.kind === 'dictionary-byte-array'
      ),
      'pageBatch selected WKB pages must expose packed byte arrays'
    );
    validateRequirement(
      id,
      entry.column.maxDefinitionLevel !== 0 ||
        geometryPages.every(page => page.valueCount === page.physicalValueCount),
      'pageBatch required WKB pages must provide one physical value per row'
    );
    return {
      encoding: 'WKB',
      columnIndex: entry.index,
      decodedBytes: geometryPages.reduce((sum, page) => sum + page.values.decodedByteLength, 0)
    };
  }

  const xEntry = selected.find(entry => entry.column.path.at(-1) === 'x');
  const yEntry = selected.find(entry => entry.column.path.at(-1) === 'y');
  const depth = getGeoParquetNativeListDepth(metadata.encoding);
  validateRequirement(
    id,
    selected.length === 2 &&
      xEntry !== undefined &&
      yEntry !== undefined &&
      xEntry.column.path.length === 2 + 2 * depth &&
      yEntry.column.path.length === xEntry.column.path.length &&
      xEntry.column.path.slice(0, -1).every((name, index) => name === yEntry.column.path[index]) &&
      xEntry.column.physicalType === 'DOUBLE' &&
      yEntry.column.physicalType === 'DOUBLE',
    'geometryColumn native encoding must contain exactly the x and y DOUBLE leaves in standard LIST groups'
  );
  const rootDefinition = xEntry.column.maxDefinitionLevel - depth;
  validateRequirement(
    id,
    xEntry.column.maxRepetitionLevel === depth &&
      yEntry.column.maxRepetitionLevel === depth &&
      (rootDefinition === 0 || rootDefinition === 1) &&
      yEntry.column.maxDefinitionLevel === xEntry.column.maxDefinitionLevel,
    'geometryColumn native levels must match the encoding depth with only the outer geometry optional'
  );
  const xPlans = getCheckedColumnPages(id, xEntry.index, plan, pages);
  const yPlans = getCheckedColumnPages(id, yEntry.index, plan, pages);
  const slotCount = xEntry.column.valueCount;
  validateRequirement(
    id,
    yEntry.column.valueCount === slotCount,
    'pageBatch native x and y column slot counts must match within the row group'
  );
  validateCapacity(id, 'geometryColumn native slot count', slotCount, 0, MAXIMUM_ROWS_OR_SLOTS);
  validateRequirement(
    id,
    rowCount <= slotCount &&
      (rowCount !== 0 || slotCount === 0) &&
      (depth !== 0 || rowCount === slotCount),
    'rowCount must fit the native slot count, and equal it for Point or an empty group'
  );
  for (const page of [...xPlans, ...yPlans]) {
    validateRequirement(
      id,
      (page.values.kind === 'plain-fixed' || page.values.kind === 'byte-stream-split') &&
        page.values.decodedByteLength === 8 * page.physicalValueCount,
      'pageBatch native coordinate pages must expose packed DOUBLE words with PLAIN or BYTE_STREAM_SPLIT encoding'
    );
  }
  const physicalCount = xPlans.reduce((sum, page) => sum + page.physicalValueCount, 0);
  validateRequirement(
    id,
    yPlans.reduce((sum, page) => sum + page.physicalValueCount, 0) === physicalCount,
    'pageBatch native x and y physical value counts must match within the row group'
  );
  // At a shared end slot the required siblings have consumed the same logical prefix.
  // This preserves framing refusal for aligned pages with differing physical counts.
  const xPhysicalByEndSlot = new Map<number, number>();
  let xEndSlot = 0;
  let xPhysicalPrefix = 0;
  for (const page of xPlans) {
    xEndSlot += page.valueCount;
    xPhysicalPrefix += page.physicalValueCount;
    xPhysicalByEndSlot.set(xEndSlot, xPhysicalPrefix);
  }
  let yEndSlot = 0;
  let yPhysicalPrefix = 0;
  for (const page of yPlans) {
    yEndSlot += page.valueCount;
    yPhysicalPrefix += page.physicalValueCount;
    const xCount = xPhysicalByEndSlot.get(yEndSlot);
    validateRequirement(
      id,
      xCount === undefined || xCount === yPhysicalPrefix,
      `pageBatch native x and y cumulative physical value counts must match at shared slot boundary ${yEndSlot}`
    );
  }
  return {
    encoding: metadata.encoding,
    xColumn: xEntry.index,
    yColumn: yEntry.index,
    rootDefinition,
    slotCount,
    physicalCount
  };
}

function snapshotOutput(id: string, output: GPUGeoParquetTableOutput): GPUGeoParquetTableOutput {
  validateRequirement(
    id,
    Boolean(output?.geometry && output.status),
    'output requires geometry and status'
  );
  const {geometry, status, validity, sourceFeatureRows, attributes} = output;
  validateRequirement(
    id,
    geometry.kind === 'points' || geometry.kind === 'lines' || geometry.kind === 'polygons',
    'output.geometry.kind must be points, lines or polygons'
  );
  validateRequirement(
    id,
    !('sourceIds' in geometry) || geometry.sourceIds === undefined,
    'output.geometry.sourceIds has no writer; use output.sourceFeatureRows'
  );
  const statusFields = ['complete', 'invalidCount', 'layoutInvalid', 'vertexCount'];
  if (geometry.kind === 'lines') statusFields.push('lineCount');
  if (geometry.kind === 'polygons') statusFields.push('ringCount', 'polygonCount');
  validateStatusFields(
    id,
    status,
    statusFields,
    key => `output.status.${String(key)} has no writer`
  );
  const common = {
    validity,
    sourceFeatureRows,
    attributes:
      attributes &&
      Object.freeze(
        Object.fromEntries(
          Object.entries(attributes).map(([name, attribute]) => [
            name,
            Object.freeze({
              values: attribute.values,
              validity: attribute.validity,
              complete: attribute.complete
            })
          ])
        )
      ),
    geometry: {
      featureOffsets: geometry.featureOffsets
    },
    status: {
      complete: status.complete,
      invalidCount: status.invalidCount,
      layoutInvalid: status.layoutInvalid,
      vertexCount: status.vertexCount
    }
  };
  if (geometry.kind === 'points') {
    return Object.freeze({
      ...common,
      geometry: Object.freeze({
        ...common.geometry,
        kind: 'points',
        positionCapacity: geometry.positionCapacity
      }),
      status: Object.freeze(common.status)
    });
  }
  if (geometry.kind === 'lines') {
    validateRequirement(id, 'lineCount' in status, 'output.status.lineCount is required for lines');
    return Object.freeze({
      ...common,
      geometry: Object.freeze({
        ...common.geometry,
        kind: 'lines',
        positions: geometry.positions,
        lineOffsets: geometry.lineOffsets
      }),
      status: Object.freeze({...common.status, lineCount: status.lineCount})
    });
  }
  validateRequirement(
    id,
    'polygonCount' in status && 'ringCount' in status,
    'output.status.polygonCount and output.status.ringCount are required for polygons'
  );
  return Object.freeze({
    ...common,
    geometry: Object.freeze({
      ...common.geometry,
      kind: 'polygons',
      positions: geometry.positions,
      ringOffsets: geometry.ringOffsets,
      polygonOffsets: geometry.polygonOffsets
    }),
    status: Object.freeze({
      ...common.status,
      polygonCount: status.polygonCount,
      ringCount: status.ringCount
    })
  });
}

function getGeoParquetOutputLengths(layout: ColumnLayout) {
  if (layout.encoding === 'WKB') {
    return {
      positions: Math.max(1, Math.floor(layout.decodedBytes / 16)),
      lineOffsets: Math.floor(layout.decodedBytes / 9) + 1,
      polygonOffsets: Math.floor(layout.decodedBytes / 9) + 1,
      ringOffsets: Math.floor(layout.decodedBytes / 4) + 1
    };
  }
  return {
    positions: Math.max(1, layout.physicalCount),
    lineOffsets: layout.slotCount + 1,
    polygonOffsets: layout.slotCount + 1,
    ringOffsets: layout.slotCount + 1
  };
}

function validateOutput(
  id: string,
  output: GPUGeoParquetTableOutput,
  rowCount: number,
  layout: ColumnLayout
): Readonly<Record<string, GraphDataView>> {
  const {geometry, status} = output;
  const views: Record<string, GraphDataView> = {};
  const check = (
    name: string,
    view: GraphDataView,
    format: 'uint32' | 'float32x2' | 'float32' | 'sint32',
    length: number,
    exact = true
  ) => {
    const path = `output.${name}`;
    validateSinglePackedView(view, [format], {id, contributor: 'GPUGeoParquetTable'}, path);
    if (exact) validateViewLength(id, path, view, length);
    else validateCapacity(id, `${path}.length`, view.length, length, MAXIMUM_BATCH_BYTES / 4);
    views[path] = view;
  };
  const outputLengths = getGeoParquetOutputLengths(layout);
  if (geometry.kind === 'points') {
    check(
      'geometry.positionCapacity',
      geometry.positionCapacity,
      'float32x2',
      outputLengths.positions,
      false
    );
  } else {
    check('geometry.positions', geometry.positions, 'float32x2', outputLengths.positions, false);
  }
  check('geometry.featureOffsets', geometry.featureOffsets, 'uint32', rowCount + 1);
  check('sourceFeatureRows', output.sourceFeatureRows, 'uint32', rowCount);
  check('validity', output.validity, 'uint32', rowCount);
  if (geometry.kind === 'lines') {
    check('geometry.lineOffsets', geometry.lineOffsets, 'uint32', outputLengths.lineOffsets, false);
  }
  for (const [name, attribute] of Object.entries(output.attributes ?? {})) {
    check(`attributes.${name}.values`, attribute.values, attribute.values.format, rowCount);
    check(`attributes.${name}.validity`, attribute.validity, 'uint32', rowCount);
    check(`attributes.${name}.complete`, attribute.complete, 'uint32', 1);
  }
  if (geometry.kind === 'polygons') {
    check(
      'geometry.polygonOffsets',
      geometry.polygonOffsets,
      'uint32',
      outputLengths.polygonOffsets,
      false
    );
    check('geometry.ringOffsets', geometry.ringOffsets, 'uint32', outputLengths.ringOffsets, false);
  }
  for (const [name, view] of Object.entries(status)) check(`status.${name}`, view, 'uint32', 1);
  // Kernels bind several outputs in later dispatches alongside read-only status; keep physical
  // resources disjoint even when the caller could otherwise provide non-overlapping subranges.
  const usedBuffers = new Set<ReturnType<typeof getGraphViewBufferIdentity>>();
  for (const [name, view] of Object.entries(views)) {
    const buffer = getGraphViewBufferIdentity(view);
    validateRequirement(id, !usedBuffers.has(buffer), `${name} must use a distinct output buffer`);
    usedBuffers.add(buffer);
  }
  return Object.freeze(views);
}
