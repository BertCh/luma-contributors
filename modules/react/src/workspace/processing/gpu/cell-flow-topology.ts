// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  addCellFlowTopologyRecipe,
  GPUCellGeometry,
  GPU_CELL_GEOMETRY_H3_MAXIMUM_VERTEX_COUNT
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {Device} from '@luma.gl/core/api';
import {getRes0Cells, getResolution} from 'h3-js';
import {readNumericAttribute, type MapFeature} from '../../../map/features';
import type {MapDataset} from '../../session';
import type {ToolImplementation, ToolInput, ToolRun, ToolValues} from '../types';
import {preserveVectorSummary} from '../vector-common';
import {requireColumnDevice, runColumnGraph} from './column-graph';
import {
  cacheH3Preparation,
  checkH3Binding,
  checkH3Capacity,
  createCellFeature,
  createCellStorage,
  createH3OutputCheck,
  H3_DIRECTIONS,
  H3_EDGE_VERTICES,
  type H3OutputRun,
  H3WebGPUUnsupported,
  MAXIMUM_H3_CELLS,
  MAXIMUM_H3_ROWS,
  readCellBoundary,
  writeCellKey
} from './gm-3-cells';
import {getFloat32Summary} from './gv-7-precision';
import {readFloat32Buffer, readUint32Buffer} from './pack';

const CONTRIBUTORS = ['addCellFlowTopologyRecipe', 'GPUCellGeometry'];
const VERTICES = GPU_CELL_GEOMETRY_H3_MAXIMUM_VERTEX_COUNT;
const INVALID_CELL_ROW = 0xffffffff;
const MAXIMUM_PAIR_VISITS = 64_000_000;
const AUDIT_FIELDS = ['invalidFlow', 'flowStatus'] as const;
const EMPTY_FLOW_MESSAGE =
  'No matching H3 flows. Choose row audit to check IDs, adjacency and amounts.';

type FlowInput = ToolInput & {values: ToolValues; device?: Device};
type CellIdentifier = {cell: string; resolution: number};

const prepareH3Flows = cacheH3Preparation(
  (input: ToolInput, originField: string, destinationField: string, flowField: string) => {
    const {layer, rows} = input;
    checkH3Capacity(
      'H3 cell flows',
      rows.length,
      MAXIMUM_H3_ROWS,
      'selected pairs',
      rows.length * 64
    );
    const identifiers = new Map<string, CellIdentifier | undefined>();
    function readIdentifier(value: unknown) {
      if (typeof value !== 'string' || !/^[0-9a-f]{15}$/i.test(value)) return undefined;
      if (!identifiers.has(value)) {
        const cell = value.toLowerCase();
        if (!identifiers.has(cell)) {
          // h3-js returns -1 for a structurally invalid cell, so this one conversion suffices.
          const resolution = getResolution(cell);
          identifiers.set(cell, resolution === -1 ? undefined : {cell, resolution});
        }
        if (value !== cell) identifiers.set(value, identifiers.get(cell));
      }
      return identifiers.get(value);
    }

    let commonResolution: number | undefined;
    let firstResolution: number | undefined;
    // Select the resolution of the recipe's input table from the endpoint keys alone.
    // Keep the actual amounts independent so the GPU decides if an uploaded pair is valid.
    const endpoints = rows.map(row => {
      const {properties} = layer.features[row];
      const origin = readIdentifier(properties[originField]);
      const destination = readIdentifier(properties[destinationField]);
      firstResolution ??= origin?.resolution ?? destination?.resolution;
      if (origin && origin.resolution === destination?.resolution) {
        if (commonResolution !== undefined && commonResolution !== origin.resolution)
          throw new H3WebGPUUnsupported(
            'WebGPU requires one H3 resolution across pairs with matching endpoint resolutions. Filter to one resolution or choose the CPU engine.'
          );
        commonResolution = origin.resolution;
      }
      return {origin, destination};
    });
    const resolution = commonResolution ?? firstResolution ?? 0;
    const cellRows = new Map<string, number>();
    for (const identifier of identifiers.values()) {
      if (identifier?.resolution === resolution && !cellRows.has(identifier.cell))
        cellRows.set(identifier.cell, cellRows.size);
    }
    const cells = [...cellRows.keys()];
    const cellCount = Math.max(cells.length, 1);
    checkH3Capacity(
      'H3 cell flows',
      cellCount,
      MAXIMUM_H3_CELLS,
      'distinct cells',
      rows.length * 64 + cellCount * 512
    );
    // The recipe scans all pairs once per cell and once per each of its six direction slots.
    if (cellCount * rows.length * (1 + H3_DIRECTIONS) > MAXIMUM_PAIR_VISITS)
      throw new H3WebGPUUnsupported(
        'H3 cell flows exceed the 64,000,000 WebGPU cell and edge pair-scan limit. Filter the pairs or choose the CPU engine.'
      );

    const origins = new Uint32Array(rows.length);
    const destinations = new Uint32Array(rows.length);
    const amounts = new Float32Array(rows.length);
    const words = new Uint32Array(cellCount * 2);
    // The recipe requires a nonempty table. This placeholder is never referenced by a pair.
    if (!cells.length) writeCellKey(words, 0, getRes0Cells()[0]);
    cells.forEach((cell, row) => writeCellKey(words, row, cell));
    for (const [index, {origin, destination}] of endpoints.entries()) {
      // A cross-resolution pair keeps its in-table endpoint. The other endpoint cannot be
      // referenced in the recipe's single-resolution table. Retain both for the audit label.
      const originRow = origin ? cellRows.get(origin.cell) : undefined;
      const destinationRow = destination ? cellRows.get(destination.cell) : undefined;
      origins[index] = originRow ?? INVALID_CELL_ROW;
      destinations[index] = destinationRow ?? INVALID_CELL_ROW;
      const flow = readNumericAttribute(layer.features[rows[index]].properties[flowField]);
      const packedFlow = Math.fround(flow);
      if (
        flow >= 0 &&
        !Number.isFinite(packedFlow) &&
        originRow !== undefined &&
        destinationRow !== undefined
      )
        throw new H3WebGPUUnsupported(
          'An H3 flow exceeds the float32 range. Choose the CPU engine.'
        );
      // Preserve the sign of a rejected negative amount even on devices that flush subnormals.
      amounts[index] = flow < 0 ? Math.min(packedFlow, -(2 ** -126)) : packedFlow;
    }
    return {cells, words, resolution, origins, destinations, amounts, endpoints};
  }
);

export function packH3Flows(input: FlowInput, device: Device | undefined) {
  const packed = prepareH3Flows(
    input,
    String(input.values['origin']),
    String(input.values['destination']),
    String(input.values['flow'])
  );
  checkH3Binding(
    device,
    'H3 cell flows',
    Math.max(
      input.rows.length * 4,
      (packed.words.length / 2) * H3_DIRECTIONS * H3_EDGE_VERTICES * 8
    )
  );
  return packed;
}

type PackedFlows = ReturnType<typeof packH3Flows>;

function getNeighborSlot(
  neighbors: Uint32Array,
  cells: Uint32Array,
  origin: number,
  destination: number
) {
  const start = origin * H3_DIRECTIONS;
  const destinationWord = destination * 2;
  for (let direction = 0; direction < H3_DIRECTIONS; direction++) {
    const slot = start + direction;
    if (
      neighbors[slot * 2] === cells[destinationWord] &&
      neighbors[slot * 2 + 1] === cells[destinationWord + 1]
    )
      return slot;
  }
  return -1;
}

export function assembleH3FlowAudit(
  input: ToolRun,
  packed: PackedFlows,
  validity: Uint32Array,
  neighbors: Uint32Array
) {
  return input.rows.map((row, index): MapFeature => {
    const feature = input.layer.features[row];
    const {origin, destination} = packed.endpoints[index];
    const originRow = packed.origins[index];
    const destinationRow = packed.destinations[index];
    return {
      ...feature,
      properties: {
        ...feature.properties,
        invalidFlow: 1 - validity[index],
        flowStatus: !validity[index]
          ? !origin
            ? 'Invalid origin'
            : !destination
              ? 'Invalid destination'
              : origin.resolution !== destination.resolution
                ? 'Different resolutions'
                : 'Invalid flow'
          : originRow === destinationRow
            ? 'Same cell'
            : getNeighborSlot(neighbors, packed.words, originRow, destinationRow) >= 0
              ? 'Neighbors'
              : 'Distant'
      }
    };
  });
}

export function assembleH3FlowBorders(
  packed: PackedFlows,
  validity: Uint32Array,
  neighbors: Uint32Array,
  edgeFlows: Float32Array,
  boundaries: Float32Array,
  boundaryCounts: Uint32Array,
  checkOutput?: ReturnType<typeof createH3OutputCheck>
) {
  const edges = new Map<number, number>();
  packed.origins.forEach((origin, pair) => {
    const destination = packed.destinations[pair];
    if (!validity[pair] || origin === destination) return;
    const [firstRow, secondRow] =
      packed.cells[origin] < packed.cells[destination]
        ? [origin, destination]
        : [destination, origin];
    const forward = getNeighborSlot(neighbors, packed.words, firstRow, secondRow);
    const reverse = getNeighborSlot(neighbors, packed.words, secondRow, firstRow);
    if (forward < 0 && reverse < 0) return;
    if (forward < 0 || reverse < 0)
      throw new Error('WebGPU returned inconsistent H3 neighbor slots. Choose the CPU engine.');
    // A selected adjacent pair can have zero flow. The pair table, rather than a positive
    // edge-flow test, decides which GPU-computed boundaries become output features.
    edges.set(forward, reverse);
  });
  checkOutput?.(edges.size, 6);
  return Array.from(edges, ([forward, reverse]): MapFeature => {
    const first = packed.cells[Math.floor(forward / H3_DIRECTIONS)];
    const second = packed.cells[Math.floor(reverse / H3_DIRECTIONS)];
    const firstToSecond = edgeFlows[forward];
    const secondToFirst = edgeFlows[reverse];
    if (!Number.isFinite(firstToSecond) || !Number.isFinite(secondToFirst))
      throw new Error('An H3 border total exceeds the float32 range. Choose the CPU engine.');
    return {
      type: 'Feature',
      geometry: {
        type: 'LineString',
        coordinates: readCellBoundary(
          boundaries,
          forward,
          boundaryCounts[forward],
          H3_EDGE_VERTICES,
          false
        )
      },
      properties: {
        first,
        second,
        firstToSecond,
        secondToFirst,
        exchange: firstToSecond + secondToFirst,
        netToSecond: firstToSecond - secondToFirst
      }
    };
  });
}

const implementation: ToolImplementation = {
  contributors: CONTRIBUTORS,
  difference:
    'WebGPU uses float32 coordinates and input-order sums, so fine-resolution boundaries can collapse and small amounts can disappear beside large ones. Use the CPU engine for collapsed boundaries or to audit pairs from multiple H3 resolutions together.',
  supports(input: FlowInput) {
    try {
      packH3Flows(input, input.device);
      return true;
    } catch (error) {
      if (error instanceof H3WebGPUUnsupported) return false;
      throw error;
    }
  },
  async run(input: H3OutputRun): Promise<MapDataset> {
    const device = requireColumnDevice(input);
    const {rows, layer, values, signal, progress} = input;
    if (!rows.length) throw new Error(EMPTY_FLOW_MESSAGE);
    const product =
      values['product'] === 'audit' || values['product'] === 'borders'
        ? values['product']
        : 'cells';
    const checkOutput = createH3OutputCheck(input);
    if (product === 'audit') {
      checkOutput(rows.length, new Set([...layer.keys, ...AUDIT_FIELDS]).size, () => {
        const selectedFields = new Set<string>(AUDIT_FIELDS);
        for (const row of rows) {
          for (const key of Object.keys(layer.features[row].properties)) selectedFields.add(key);
        }
        return selectedFields.size;
      });
    }
    progress?.(0, 'Packing H3 flow pairs');
    signal.throwIfAborted();
    const packed = packH3Flows(input, device);
    return runColumnGraph(input, 'atlas-h3-cell-flows', async context => {
      const {graph, submit} = context;
      const storage = createCellStorage(context);
      const cellCount = packed.words.length / 2;
      const edgeCount = cellCount * H3_DIRECTIONS;
      const cells = storage('cells', 'uint32x2', packed.words);
      const invalidCount = storage('invalid-count', 'uint32', 1);
      const validity = storage('validity', 'uint32', rows.length);
      const neighbors = product !== 'cells' && storage('neighbors', 'uint32x2', 2 * edgeCount);
      const totals =
        product === 'cells'
          ? {
              incoming: storage('incoming', 'float32', cellCount),
              outgoing: storage('outgoing', 'float32', cellCount),
              boundaries: storage('cell-boundaries', 'float32x2', cellCount * VERTICES * 2),
              counts: storage('cell-boundary-counts', 'uint32', cellCount)
            }
          : undefined;
      const borders =
        product === 'borders'
          ? {
              flows: storage('edge-flows', 'float32', edgeCount),
              boundaries: storage('edge-boundaries', 'float32x2', edgeCount * H3_EDGE_VERTICES * 2),
              counts: storage('edge-boundary-counts', 'uint32', edgeCount)
            }
          : undefined;
      addCellFlowTopologyRecipe(graph, {
        cells: cells.view,
        origins: storage('origins', 'uint32', packed.origins).view,
        destinations: storage('destinations', 'uint32', packed.destinations).view,
        values: storage('flow-amounts', 'float32', packed.amounts).view,
        output: {
          incomingTotals: totals?.incoming.view,
          outgoingTotals: totals?.outgoing.view,
          neighboringCells: neighbors ? neighbors.view : undefined,
          edgeFlows: borders?.flows.view,
          boundaries: borders?.boundaries.view,
          boundaryCounts: borders?.counts.view,
          validity: validity.view,
          status: {invalidCount: invalidCount.view}
        }
      });
      if (totals)
        graph.add(
          new GPUCellGeometry({
            family: 'h3',
            cells: cells.view,
            output: {boundaries: totals.boundaries.view, vertexCounts: totals.counts.view}
          })
        );

      await submit();
      progress?.(0.8, 'Reading H3 flow results');
      const [[invalid], pairValidity] = await Promise.all([
        readUint32Buffer(invalidCount.buffer, signal, 1),
        readUint32Buffer(validity.buffer, signal, rows.length)
      ]);
      const activeCells = new Set<number>();
      let validPairs = 0;
      pairValidity.forEach((valid, row) => {
        if (valid) {
          validPairs++;
          activeCells.add(packed.origins[row]);
          activeCells.add(packed.destinations[row]);
        }
      });
      if (validPairs + invalid !== rows.length)
        throw new Error('addCellFlowTopologyRecipe returned inconsistent pair validity.');

      let features: MapFeature[];
      if (totals) {
        checkOutput(activeCells.size, 5);
        const [incoming, outgoing, coordinates, counts] = await Promise.all([
          readFloat32Buffer(totals.incoming.buffer, signal, cellCount),
          readFloat32Buffer(totals.outgoing.buffer, signal, cellCount),
          readFloat32Buffer(totals.boundaries.buffer, signal, cellCount * VERTICES * 2),
          readUint32Buffer(totals.counts.buffer, signal, cellCount)
        ]);
        features = Array.from(activeCells, row => {
          const cell = packed.cells[row];
          const inflow = incoming[row];
          const outflow = outgoing[row];
          if (!Number.isFinite(inflow) || !Number.isFinite(outflow))
            throw new Error('An H3 cell total exceeds the float32 range. Choose the CPU engine.');
          return createCellFeature(
            cell,
            packed.resolution,
            readCellBoundary(coordinates, row, counts[row], VERTICES, true),
            {inflow, outflow, balance: inflow - outflow}
          );
        });
      } else {
        if (!neighbors) throw new Error('Missing H3 neighbor output.');
        const adjacent = await readUint32Buffer(neighbors.buffer, signal, edgeCount * 2);
        if (borders) {
          const [flows, coordinates, counts] = await Promise.all([
            readFloat32Buffer(borders.flows.buffer, signal, edgeCount),
            readFloat32Buffer(borders.boundaries.buffer, signal, edgeCount * H3_EDGE_VERTICES * 2),
            readUint32Buffer(borders.counts.buffer, signal, edgeCount)
          ]);
          features = assembleH3FlowBorders(
            packed,
            pairValidity,
            adjacent,
            flows,
            coordinates,
            counts,
            checkOutput
          );
        } else {
          features = assembleH3FlowAudit(input, packed, pairValidity, adjacent);
        }
      }
      if (!features.length) throw new Error(EMPTY_FLOW_MESSAGE);
      // Direct totals retain GPU storage precision. Host arithmetic and exact counts keep
      // their own precision, even if the source had fields under the same names.
      const precision =
        product === 'audit'
          ? undefined
          : getFloat32Summary(
              {...layer, summary: undefined},
              product === 'borders' ? ['firstToSecond', 'secondToFirst'] : ['inflow', 'outflow']
            );
      const dataset: MapDataset = {
        name: 'H3 flows · ' + layer.name,
        summary: [
          {label: 'Valid pairs', value: validPairs},
          {label: 'Rejected pairs', value: invalid},
          {label: 'Distinct cells', value: activeCells.size},
          ...(precision ?? [])
        ],
        source: `${layer.name} · ${rows.length} pairs · ${invalid} invalid · ${
          product === 'borders'
            ? 'Adjacent exchanges only'
            : product === 'audit'
              ? 'All selected pairs'
              : 'All valid pairs'
        } · WebGPU (${(totals ? CONTRIBUTORS : CONTRIBUTORS.slice(0, 1)).join(', ')})`,
        features,
        style:
          product === 'audit'
            ? {field: 'invalidFlow', palette: 'Ember'}
            : product === 'borders'
              ? {field: 'exchange', size: 5, palette: 'Viridis'}
              : {field: 'balance', method: 'symmetric', palette: 'Diverging'}
      };
      return product === 'audit' ? preserveVectorSummary(layer, dataset, AUDIT_FIELDS) : dataset;
    });
  }
};

export default implementation;
