// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUFlagOffsets, GPUSegmentOffsets} from '@luma.gl/graph/gpu-primitives';
import type {GPUParquetDecodedPage, GPUParquetFixedPageValues} from '@luma.gl/graph/gpu-parse';
import {fp64arithmetic} from '@luma.gl/shaders';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GeoParquetGeometryMetadata} from './geoparquet-metadata';
import type {GPUGeoParquetTableOutput} from './geoparquet-table-types';
import {GEOPARQUET_FLOAT_WORDS_WGSL} from './geoparquet-wkb-wgsl';

type NativeEncoding = Exclude<GeoParquetGeometryMetadata['encoding'], 'WKB'>;
type NativePage = GPUParquetDecodedPage & {values: GPUParquetFixedPageValues};
type NativeLeaf = {pages: readonly NativePage[]; hasOffsetIndex: boolean};
type Uint32View = GraphDataView<'uint32'>;
type SlotSelection = {flags: Uint32View; indices: Uint32View; count: Uint32View};

export function getGeoParquetNativeListDepth(encoding: NativeEncoding): number {
  switch (encoding) {
    case 'point':
      return 0;
    case 'linestring':
    case 'multipoint':
      return 1;
    case 'polygon':
    case 'multilinestring':
      return 2;
    case 'multipolygon':
      return 3;
  }
}

function getContainerStarts(encoding: NativeEncoding, rootDefinition: number) {
  const starts = [{definition: 0, repetition: 0}];
  // The analysis layout uses a part per present single line or polygon, even if empty.
  if (encoding === 'linestring' || encoding === 'polygon') {
    starts.push({definition: rootDefinition, repetition: 0});
  }
  for (let depth = 1; depth < getGeoParquetNativeListDepth(encoding); depth++) {
    starts.push({definition: rootDefinition + depth, repetition: depth});
  }
  return starts;
}

export function addGeoParquetNativeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  xLeaf: NativeLeaf,
  yLeaf: NativeLeaf,
  encoding: NativeEncoding,
  rootDefinition: number,
  rowCount: number,
  output: GPUGeoParquetTableOutput
): void {
  const maximumRepetition = getGeoParquetNativeListDepth(encoding);
  const maximumDefinition = rootDefinition + maximumRepetition;
  const slotCount = xLeaf.pages.reduce((sum, page) => sum + page.plan.valueCount, 0);
  const {status, geometry} = output;
  const positions = geometry.kind === 'points' ? geometry.positionCapacity : geometry.positions;
  const levels = createTransientView(graph, `${id}-native-levels`, 'uint32x3', slotCount);
  const coordinates = createTransientView(
    graph,
    `${id}-native-coordinates`,
    'float32x2',
    slotCount
  );
  const rowsWithFailures = createTransientView(
    graph,
    `${id}-native-row-failures`,
    'uint32',
    rowCount
  );
  const layoutFailure = createTransientView(graph, `${id}-native-layout-failure`, 'uint32', 1);
  const slotFailures = createTransientView(
    graph,
    `${id}-native-slot-failures`,
    'uint32',
    slotCount
  );
  const dummy = createTransientView(graph, `${id}-empty-native-binding`, 'uint32', 1);
  const kernel = (suffix: string, props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) =>
    graph.add(
      createWGSLKernelNode(graph, {
        id: `${id}-${suffix}`,
        operation: 'GPUGeoParquetTable',
        ...props
      })
    );
  const clear = (suffix: string, view: Uint32View) =>
    graph.add(
      createFillNode(graph, {
        id: `${id}-${suffix}`,
        operation: 'GPUGeoParquetTable',
        view,
        type: 'u32',
        value: '0u'
      })
    );
  const selection = (suffix: string, length: number): SlotSelection => ({
    flags: createTransientView(graph, `${id}-${suffix}-flags`, 'uint32', length),
    indices: createTransientView(graph, `${id}-${suffix}-indices`, 'uint32', length),
    count: createTransientView(graph, `${id}-${suffix}-count`, 'uint32', 1)
  });
  const scanFlags = (suffix: string, selected: SlotSelection) =>
    graph.add(
      new GPUFlagOffsets({
        id: `${id}-${suffix}-scan`,
        flags: selected.flags,
        offsets: selected.indices,
        count: selected.count
      })
    );
  const vertices = selection('native-vertices', slotCount);

  const prepareLeaf = (axis: 'x' | 'y', {pages, hasOffsetIndex}: NativeLeaf) => {
    let slotEnd = 0;
    return pages.map((page, pageIndex) => {
      const slotStart = slotEnd;
      const length = page.plan.valueCount;
      slotEnd += length;
      const mustStartRow =
        hasOffsetIndex ||
        slotStart === 0 ||
        page.plan.pageType === 'data-v2' ||
        pages[pageIndex - 1]?.plan.pageType === 'data-v2';
      const label = `internal-native-${axis}-physical-${pageIndex}`;
      const physical = selection(label, length);
      kernel(`${label}-flags`, {
        bindings: [
          getWGSLKernelBinding('definitions', page.definitionLevels ?? dummy),
          getWGSLKernelBinding('physicalFlags', physical.flags, 'read_write')
        ],
        invocationCount: length,
        declarations: 'override MAXIMUM_DEFINITION: u32;',
        constants: {MAXIMUM_DEFINITION: maximumDefinition},
        body: /* wgsl */ `
  var present = true;
  if (MAXIMUM_DEFINITION != 0u) {
    present = definitions[definitionsOffset + index] == MAXIMUM_DEFINITION;
  }
  physicalFlags[physicalFlagsOffset + index] = select(0u, 1u, present);`
      });
      scanFlags(label, physical);
      return {page, slotStart, slotEnd, mustStartRow, physical};
    });
  };
  const xSpans = prepareLeaf('x', xLeaf);
  const ySpans = prepareLeaf('y', yLeaf);

  // Within the row group, both required children have one slot per logical row for Point,
  // or per shared nested level entry for LIST. Nulls occupy slots but have no physical value.
  // Sweep the two half-open partitions: every overlap ends at a page boundary of either leaf.
  const overlaps = [];
  let xPageIndex = 0;
  let yPageIndex = 0;
  while (xPageIndex < xSpans.length && yPageIndex < ySpans.length) {
    const xSpan = xSpans[xPageIndex];
    const ySpan = ySpans[yPageIndex];
    const slotStart = Math.max(xSpan.slotStart, ySpan.slotStart);
    const slotEnd = Math.min(xSpan.slotEnd, ySpan.slotEnd);
    overlaps.push({xSpan, ySpan, slotStart, length: slotEnd - slotStart});
    if (xSpan.slotEnd === slotEnd) xPageIndex++;
    if (ySpan.slotEnd === slotEnd) yPageIndex++;
  }

  for (const [intervalIndex, {xSpan, ySpan, slotStart, length}] of overlaps.entries()) {
    kernel(`native-pack-levels-${intervalIndex}`, {
      bindings: [
        getWGSLKernelBinding('xDefinitions', xSpan.page.definitionLevels ?? dummy),
        getWGSLKernelBinding('yDefinitions', ySpan.page.definitionLevels ?? dummy),
        getWGSLKernelBinding('xRepetitions', xSpan.page.repetitionLevels ?? dummy),
        getWGSLKernelBinding('yRepetitions', ySpan.page.repetitionLevels ?? dummy),
        getWGSLKernelBinding('xObservedCount', xSpan.physical.count),
        getWGSLKernelBinding('yObservedCount', ySpan.physical.count),
        getWGSLKernelBinding('levels', levels, 'read_write')
      ],
      invocationCount: length,
      declarations: /* wgsl */ `
override MAXIMUM_DEFINITION: u32;
override MAXIMUM_REPETITION: u32;
override SLOT_START: u32;
override X_LOCAL_START: u32;
override Y_LOCAL_START: u32;
override X_MUST_START_ROW: u32;
override Y_MUST_START_ROW: u32;
override X_PHYSICAL_COUNT: u32;
override Y_PHYSICAL_COUNT: u32;
`,
      constants: {
        MAXIMUM_DEFINITION: maximumDefinition,
        MAXIMUM_REPETITION: maximumRepetition,
        SLOT_START: slotStart,
        X_LOCAL_START: slotStart - xSpan.slotStart,
        Y_LOCAL_START: slotStart - ySpan.slotStart,
        X_MUST_START_ROW: xSpan.mustStartRow ? 1 : 0,
        Y_MUST_START_ROW: ySpan.mustStartRow ? 1 : 0,
        X_PHYSICAL_COUNT: xSpan.page.values.valueCount,
        Y_PHYSICAL_COUNT: ySpan.page.values.valueCount
      },
      body: /* wgsl */ `
  let xIndex = X_LOCAL_START + index;
  let yIndex = Y_LOCAL_START + index;
  var definition = 0u;
  var otherDefinition = 0u;
  var repetition = 0u;
  var otherRepetition = 0u;
  if (MAXIMUM_DEFINITION != 0u) {
    definition = xDefinitions[xDefinitionsOffset + xIndex];
    otherDefinition = yDefinitions[yDefinitionsOffset + yIndex];
  }
  if (MAXIMUM_REPETITION != 0u) {
    repetition = xRepetitions[xRepetitionsOffset + xIndex];
    otherRepetition = yRepetitions[yRepetitionsOffset + yIndex];
  }
  let badSlot = definition != otherDefinition || repetition != otherRepetition ||
    definition > MAXIMUM_DEFINITION;
  let badLayout = (repetition == 0u) != (otherRepetition == 0u) ||
    repetition > MAXIMUM_REPETITION || otherRepetition > MAXIMUM_REPETITION ||
    (X_MUST_START_ROW != 0u && xIndex == 0u && repetition != 0u) ||
    (Y_MUST_START_ROW != 0u && yIndex == 0u && otherRepetition != 0u) ||
    xObservedCount[xObservedCountOffset] != X_PHYSICAL_COUNT ||
    yObservedCount[yObservedCountOffset] != Y_PHYSICAL_COUNT;
  let word = levelsOffset + 3u * (SLOT_START + index);
  levels[word] = definition;
  levels[word + 1u] = repetition;
  levels[word + 2u] = select(0u, 1u, badSlot) | select(0u, 2u, badLayout);`
    });
  }

  // Pack all levels first so continuation checks can inspect the previous slot across overlaps.
  for (const [intervalIndex, {xSpan, ySpan, slotStart, length}] of overlaps.entries()) {
    const xValues = xSpan.page.values;
    const yValues = ySpan.page.values;
    kernel(`native-check-coordinates-${intervalIndex}`, {
      modules: [fp64arithmetic],
      bindings: [
        getWGSLKernelBinding('levels', levels),
        getWGSLKernelBinding('xPhysicalIndices', xSpan.physical.indices),
        getWGSLKernelBinding('yPhysicalIndices', ySpan.physical.indices),
        getWGSLKernelBinding('wordsX', xValues.valueCount ? xValues.values : dummy),
        getWGSLKernelBinding('wordsY', yValues.valueCount ? yValues.values : dummy),
        getWGSLKernelBinding('coordinates', coordinates, 'read_write'),
        getWGSLKernelBinding('vertexFlags', vertices.flags, 'read_write'),
        getWGSLKernelBinding('slotFailures', slotFailures, 'read_write')
      ],
      invocationCount: length,
      declarations:
        GEOPARQUET_FLOAT_WORDS_WGSL +
        /* wgsl */ `
override MAXIMUM_DEFINITION: u32;
override ROOT_DEFINITION: u32;
override SLOT_START: u32;
override X_LOCAL_START: u32;
override Y_LOCAL_START: u32;
override X_PHYSICAL_COUNT: u32;
override Y_PHYSICAL_COUNT: u32;
override ALLOW_EMPTY: u32;
`,
      constants: {
        MAXIMUM_DEFINITION: maximumDefinition,
        ROOT_DEFINITION: rootDefinition,
        SLOT_START: slotStart,
        X_LOCAL_START: slotStart - xSpan.slotStart,
        Y_LOCAL_START: slotStart - ySpan.slotStart,
        X_PHYSICAL_COUNT: xValues.valueCount,
        Y_PHYSICAL_COUNT: yValues.valueCount,
        ALLOW_EMPTY: encoding === 'point' ? 1 : 0
      },
      body: /* wgsl */ `
  let slot = SLOT_START + index;
  let levelWord = levelsOffset + 3u * slot;
  let definition = levels[levelWord];
  let repetition = levels[levelWord + 1u];
  var failures = levels[levelWord + 2u];
  // Repetition depth d continues the d-th list from the previous slot, possibly on a V1 page.
  if (repetition != 0u && slot != 0u && (failures & 2u) == 0u) {
    let requiredDefinition = ROOT_DEFINITION + repetition;
    if (definition < requiredDefinition || levels[levelWord - 3u] < requiredDefinition) {
      failures |= 1u;
    }
  }
  var hasVertex = 0u;
  if (definition == MAXIMUM_DEFINITION && failures == 0u) {
    let xPhysicalIndex = xPhysicalIndices[xPhysicalIndicesOffset + X_LOCAL_START + index];
    let yPhysicalIndex = yPhysicalIndices[yPhysicalIndicesOffset + Y_LOCAL_START + index];
    if (xPhysicalIndex < X_PHYSICAL_COUNT && yPhysicalIndex < Y_PHYSICAL_COUNT) {
      let wordX = wordsXOffset + 2u * xPhysicalIndex;
      let wordY = wordsYOffset + 2u * yPhysicalIndex;
      let sourceX = vec2u(wordsX[wordX + 1u], wordsX[wordX]);
      let sourceY = vec2u(wordsY[wordY + 1u], wordsY[wordY]);
      let emptyPoint = isNan64(sourceX) && isNan64(sourceY);
      if (ALLOW_EMPTY == 0u || !emptyPoint) {
        let roundedX = narrowCoordinate(sourceX);
        let roundedY = narrowCoordinate(sourceY);
        if (isFinite32(roundedX) && isFinite32(roundedY)) {
          hasVertex = 1u;
          coordinates[coordinatesOffset + 2u * slot] = bitcast<f32>(roundedX);
          coordinates[coordinatesOffset + 2u * slot + 1u] = bitcast<f32>(roundedY);
        } else {
          failures |= 1u;
        }
      }
    } else {
      failures |= 2u;
    }
  }
  vertexFlags[vertexFlagsOffset + slot] = hasVertex;
  slotFailures[slotFailuresOffset + slot] = failures;`
    });
  }
  scanFlags('native-vertices', vertices);

  const depths = getContainerStarts(encoding, rootDefinition).map((threshold, depth) => {
    const selected = selection(`native-depth-${depth}`, slotCount);
    kernel(`native-container-starts-${depth}`, {
      bindings: [
        getWGSLKernelBinding('levels', levels),
        getWGSLKernelBinding('starts', selected.flags, 'read_write')
      ],
      invocationCount: slotCount,
      declarations: 'override MINIMUM_DEFINITION: u32;\noverride MAXIMUM_REPETITION: u32;',
      constants: {
        MINIMUM_DEFINITION: threshold.definition,
        MAXIMUM_REPETITION: threshold.repetition
      },
      body: /* wgsl */ `
  let word = levelsOffset + 3u * index;
  starts[startsOffset + index] = select(0u, 1u,
    levels[word] >= MINIMUM_DEFINITION && levels[word + 1u] <= MAXIMUM_REPETITION);`
    });
    const offsets = createTransientView(
      graph,
      `${id}-native-list-offsets-${depth}`,
      'uint32',
      slotCount + 1
    );
    return {...selected, offsets};
  });
  clear('clear-native-layout-failure', layoutFailure);
  // A container counts its immediate children's start flags. Build from the coordinate stream
  // outward so the child prefix and total are available at each parent level.
  for (let depth = depths.length - 1; depth >= 0; depth--) {
    const parent = depths[depth];
    const child = depths[depth + 1] ?? vertices;
    graph.add(
      new GPUSegmentOffsets({
        id: `${id}-native-offsets-${depth}`,
        segmentStartFlags: parent.flags,
        segmentIndices: parent.indices,
        segmentCount: parent.count,
        segmentOffsets: parent.offsets,
        elementFlags: child.flags,
        elementOffsets: child.indices
      })
    );
    kernel(`native-check-terminal-${depth}`, {
      bindings: [
        getWGSLKernelBinding('listOffsets', parent.offsets),
        getWGSLKernelBinding('parentCount', parent.count),
        getWGSLKernelBinding('childCount', child.count),
        getWGSLKernelBinding('layoutFailure', layoutFailure, 'atomic')
      ],
      invocationCount: 1,
      body: /* wgsl */ `
  let terminal = listOffsets[listOffsetsOffset + parentCount[parentCountOffset]];
  if (terminal != childCount[childCountOffset]) {
    atomicStore(&layoutFailure[layoutFailureOffset], 1u);
  }`
    });
  }

  const root = depths[0];
  clear('clear-native-row-failures', rowsWithFailures);
  kernel('native-attribute-failures-to-rows', {
    bindings: [
      getWGSLKernelBinding('slotFailures', slotFailures),
      getWGSLKernelBinding('rootStarts', root.flags),
      getWGSLKernelBinding('rootIndices', root.indices),
      getWGSLKernelBinding('rowsWithFailures', rowsWithFailures, 'atomic'),
      getWGSLKernelBinding('layoutFailure', layoutFailure, 'atomic')
    ],
    invocationCount: slotCount,
    declarations: 'override ROW_COUNT: u32;',
    constants: {ROW_COUNT: rowCount},
    body: /* wgsl */ `
  let failures = slotFailures[slotFailuresOffset + index];
  if (failures == 0u) { return; }
  let rootsSeen = rootIndices[rootIndicesOffset + index] + rootStarts[rootStartsOffset + index];
  if ((failures & 2u) != 0u || rootsSeen == 0u || rootsSeen > ROW_COUNT) {
    atomicStore(&layoutFailure[layoutFailureOffset], 1u);
  } else {
    atomicStore(&rowsWithFailures[rowsWithFailuresOffset + rootsSeen - 1u], 1u);
  }`
  });
  const rejectedRows = createTransientView(graph, `${id}-native-rejected-count`, 'uint32', 1);
  scanFlags('native-rejected-rows', {
    flags: rowsWithFailures,
    indices: createTransientView(graph, `${id}-native-rejected-indices`, 'uint32', rowCount),
    count: rejectedRows
  });
  kernel('native-status', {
    bindings: [
      getWGSLKernelBinding('rowFailures', rejectedRows),
      getWGSLKernelBinding('layoutFailure', layoutFailure),
      getWGSLKernelBinding('rootCount', root.count),
      getWGSLKernelBinding('liveVertices', vertices.count),
      getWGSLKernelBinding('complete', status.complete, 'read_write'),
      getWGSLKernelBinding('layoutInvalid', status.layoutInvalid, 'read_write'),
      getWGSLKernelBinding('invalidCount', status.invalidCount, 'read_write'),
      getWGSLKernelBinding('vertexCount', status.vertexCount, 'read_write')
    ],
    invocationCount: 1,
    declarations: 'override ROW_COUNT: u32;',
    constants: {ROW_COUNT: rowCount},
    body: /* wgsl */ `
  let brokenLayout = layoutFailure[layoutFailureOffset] != 0u ||
    rootCount[rootCountOffset] != ROW_COUNT;
  let failures = rowFailures[rowFailuresOffset];
  let succeeded = !brokenLayout && failures == 0u;
  layoutInvalid[layoutInvalidOffset] = select(0u, 1u, brokenLayout);
  invalidCount[invalidCountOffset] = select(failures, 0u, brokenLayout);
  complete[completeOffset] = select(0u, 1u, succeeded);
  vertexCount[vertexCountOffset] = select(0u, liveVertices[liveVerticesOffset], succeeded);`
  });

  clear('clear-native-validity', output.validity);
  kernel('native-validity', {
    bindings: [
      getWGSLKernelBinding('complete', status.complete),
      getWGSLKernelBinding('levels', levels),
      getWGSLKernelBinding('starts', root.flags),
      getWGSLKernelBinding('rowIndices', root.indices),
      getWGSLKernelBinding('validity', output.validity, 'read_write')
    ],
    invocationCount: slotCount,
    declarations: 'override ROOT_DEFINITION: u32;',
    constants: {ROOT_DEFINITION: rootDefinition},
    body: /* wgsl */ `
  if (complete[completeOffset] != 0u && starts[startsOffset + index] != 0u) {
    let row = rowIndices[rowIndicesOffset + index];
    validity[validityOffset + row] = select(0u, 1u, levels[levelsOffset + 3u * index] >= ROOT_DEFINITION);
  }`
  });
  kernel('native-source-rows', {
    bindings: [getWGSLKernelBinding('sourceFeatureRows', output.sourceFeatureRows, 'read_write')],
    invocationCount: rowCount,
    body: 'sourceFeatureRows[sourceFeatureRowsOffset + index] = index;'
  });
  kernel('native-positions', {
    bindings: [
      getWGSLKernelBinding('complete', status.complete),
      getWGSLKernelBinding('vertexFlags', vertices.flags),
      getWGSLKernelBinding('vertexIndices', vertices.indices),
      getWGSLKernelBinding('coordinates', coordinates),
      getWGSLKernelBinding('positions', positions, 'read_write')
    ],
    invocationCount: slotCount,
    body: /* wgsl */ `
  if (complete[completeOffset] != 0u && vertexFlags[vertexFlagsOffset + index] != 0u) {
    let vertex = vertexIndices[vertexIndicesOffset + index];
    positions[positionsOffset + 2u * vertex] = coordinates[coordinatesOffset + 2u * index];
    positions[positionsOffset + 2u * vertex + 1u] = coordinates[coordinatesOffset + 2u * index + 1u];
  }`
  });

  function publishOffsets(depth: number, destination: Uint32View, outputCount?: Uint32View): void {
    const container = depths[depth];
    kernel(`native-publish-offsets-${depth}`, {
      bindings: [
        getWGSLKernelBinding('complete', status.complete),
        getWGSLKernelBinding('offsets', container.offsets),
        getWGSLKernelBinding('rows', container.count),
        getWGSLKernelBinding('destination', destination, 'read_write'),
        ...(outputCount ? [getWGSLKernelBinding('outputCount', outputCount, 'read_write')] : [])
      ],
      invocationCount: destination.length,
      body: /* wgsl */ `
  let succeeded = complete[completeOffset] != 0u;
  let liveRows = select(0u, rows[rowsOffset], succeeded);
  ${outputCount ? 'if (index == 0u) { outputCount[outputCountOffset] = liveRows; }' : ''}
  var offset = 0u;
  if (succeeded) {
    offset = offsets[offsetsOffset + min(index, liveRows)];
  }
  destination[destinationOffset + index] = offset;`
    });
  }
  publishOffsets(0, geometry.featureOffsets);
  if (geometry.kind === 'lines' && 'lineCount' in status) {
    publishOffsets(1, geometry.lineOffsets, status.lineCount);
  }
  if (geometry.kind === 'polygons' && 'polygonCount' in status) {
    publishOffsets(1, geometry.polygonOffsets, status.polygonCount);
    publishOffsets(2, geometry.ringOffsets, status.ringCount);
  }
}
