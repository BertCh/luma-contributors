// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getCPUOperationUint32Rows} from '../../analysis-core/operations/cpu-operation-rows';
import {validateOperationGraphNames} from '../../analysis-core/operations/gpu-contributor-operation';
import {CPU_S2_COVERING_MAXIMUM_LEVEL} from './cpu-s2-covering-geometry';

/** Bounds the CPU sort and the number of cells visited at each of at most 30 levels. */
export const MAXIMUM_S2_COVERING_MINIMIZATION_CELLS = 65_536;

export type S2CoveringMinimizationOptions = {
  id?: string;
  /** Packed input capacity for one region. Only the written prefix is used. */
  inputCapacity: number;
  /** Also the fixed output capacity. */
  maximumCellCount: number;
  /** Shallowest allowed level, 0 by default. Input cells must also meet this bound. */
  minimumLevel?: number;
  /** Exterior permits adding area to meet the budget. Interior only merges complete quartets. */
  mode: 'exterior' | 'interior';
};

export type S2CoveringMinimizationInput = {
  /** uint32x2 low/high S2 IDs; levels can be mixed and rows need not be sorted. */
  cells: Uint32Array;
  /** One uint32x2 row [written, required], as in the existing cap and polygon covers. */
  counts: Uint32Array;
  /** One legacy cover status word (zero on success). */
  status: Uint32Array;
};

type S2CoveringMinimizationStatus = {
  count: number;
  requiredCount: number;
  overflow: number;
  complete: number;
  approximation: number;
  inputIncomplete: number;
  invalidCount: number;
};

export type S2CoveringMinimizationResult = {
  /** Sorted, nonoverlapping S2 IDs, followed by zeroes through maximumCellCount. */
  cells: Uint32Array;
  status: S2CoveringMinimizationStatus;
};

const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'complete',
  'approximation',
  'inputIncomplete',
  'invalidCount'
] as const;

// The sentinel is at an even-numbered bit 0..60. Bits 61..63 identify one of six faces.
const S2_MARKER_MASK = 0x1555555555555555n;
const LOW_WORD_MASK = 0xffffffffn;

type Cell = {
  key: bigint;
  marker: bigint;
  firstLeaf: bigint;
  lastLeaf: bigint;
};

function makeCell(key: bigint, marker: bigint): Cell {
  return {key, marker, firstLeaf: key - marker + 1n, lastLeaf: key + marker - 1n};
}

function getAncestor(cell: Cell, marker: bigint): Cell {
  return makeCell((cell.key & -marker) | marker, marker);
}

function normalizeCells(cells: Cell[], maximumMarker: bigint): Cell[] {
  // A parent starting at the same leaf as a descendant must come first.
  cells.sort((first, second) =>
    first.firstLeaf < second.firstLeaf
      ? -1
      : first.firstLeaf > second.firstLeaf
        ? 1
        : first.marker > second.marker
          ? -1
          : first.marker < second.marker
            ? 1
            : 0
  );
  const normalized: Cell[] = [];
  for (const cell of cells) {
    const previous = normalized[normalized.length - 1];
    if (previous && cell.lastLeaf <= previous.lastLeaf) continue;
    normalized.push(cell);
    while (normalized.length >= 4) {
      const last = normalized[normalized.length - 1];
      if (last.marker >= maximumMarker) break;
      const parent = getAncestor(last, last.marker << 2n);
      const firstChildKey = parent.key - 3n * last.marker;
      const start = normalized.length - 4;
      if (
        ![0n, 1n, 2n, 3n].every((child, index) => {
          const candidate = normalized[start + index];
          return (
            candidate.marker === last.marker &&
            candidate.key === firstChildKey + 2n * child * last.marker
          );
        })
      )
        break;
      normalized.length = start;
      normalized.push(parent);
    }
  }
  return normalized;
}

function coarsenCells(cells: Cell[], maximumMarker: bigint, maximumCellCount: number): Cell[] {
  if (cells.length <= maximumCellCount) return cells;
  // A deeper cell has a smaller marker. Skip all levels below the deepest cell.
  let smallestMarker = maximumMarker;
  for (const cell of cells) {
    if (cell.marker < smallestMarker) smallestMarker = cell.marker;
  }
  // At each depth, active descendants of one parent form a contiguous run. Use
  // deepest groups first and ascending parent ID within that depth.
  for (
    let marker = smallestMarker << 2n;
    marker <= maximumMarker && cells.length > maximumCellCount;
    marker <<= 2n
  ) {
    const next: Cell[] = [];
    let count = cells.length;
    let start = 0;
    while (start < cells.length) {
      const first = cells[start];
      if (count <= maximumCellCount || first.marker >= marker) {
        next.push(first);
        start++;
        continue;
      }
      const parent = getAncestor(first, marker);
      let end = start + 1;
      while (end < cells.length && cells[end].lastLeaf <= parent.lastLeaf) end++;
      const groupCount = end - start;
      start = end;
      if (groupCount === 1) {
        next.push(first);
        continue;
      }

      count -= groupCount - 1;
      let merged = parent;
      // The new cell is the only possible source of a newly complete quartet. Its siblings
      // can come from both sides of the scan cursor. Absorb them before checking the budget
      // again, and repeat at the next level if the replacement completes another quartet.
      while (merged.marker < maximumMarker) {
        const ancestor = getAncestor(merged, merged.marker << 2n);
        const firstChildKey = ancestor.key - 3n * merged.marker;
        const childStride = 2n * merged.marker;
        const leftCount = Number((merged.key - firstChildKey) / childStride);
        const rightCount = 3 - leftCount;
        if (next.length < leftCount || cells.length - start < rightCount) break;
        let child = 0;
        for (; child < 4; child++) {
          if (child === leftCount) continue;
          const sibling =
            child < leftCount
              ? next[next.length - leftCount + child]
              : cells[start + child - leftCount - 1];
          if (sibling.key !== firstChildKey + BigInt(child) * childStride) break;
        }
        if (child < 4) break;
        next.length -= leftCount;
        start += rightCount;
        count -= 3;
        merged = ancestor;
      }
      next.push(merged);
    }
    cells = next;
  }
  return cells;
}

function prepareOptions(input: S2CoveringMinimizationOptions) {
  const captured = captureConstructionFields(input, [
    'id',
    'inputCapacity',
    'maximumCellCount',
    'minimumLevel',
    'mode'
  ]);
  const {
    id = 's2-covering-minimization',
    inputCapacity,
    maximumCellCount,
    minimumLevel = 0,
    mode
  } = captured;
  validateCapacity(id, 'inputCapacity', inputCapacity, 1, MAXIMUM_S2_COVERING_MINIMIZATION_CELLS);
  validateCapacity(
    id,
    'maximumCellCount',
    maximumCellCount,
    0,
    MAXIMUM_S2_COVERING_MINIMIZATION_CELLS
  );
  validateCapacity(id, 'minimumLevel', minimumLevel, 0, CPU_S2_COVERING_MAXIMUM_LEVEL);
  validateRequirement(
    id,
    mode === 'interior' || mode === 'exterior',
    "mode must be 'interior' or 'exterior'"
  );
  return {id, inputCapacity, maximumCellCount, minimumLevel, mode};
}

function minimizeCovering(
  input: S2CoveringMinimizationInput,
  options: ReturnType<typeof prepareOptions>
): S2CoveringMinimizationResult {
  const {id, inputCapacity, maximumCellCount, minimumLevel, mode} = options;
  validateRequirement(
    id,
    input.cells.length === inputCapacity * 2,
    `cells must contain ${inputCapacity} uint32x2 rows`
  );
  validateRequirement(id, input.counts.length === 2, 'counts must contain one uint32x2 row');
  validateRequirement(id, input.status.length === 1, 'input status must contain one uint32 row');
  const [written, required] = input.counts;
  const result: S2CoveringMinimizationResult = {
    cells: new Uint32Array(maximumCellCount * 2),
    status: {
      count: 0,
      requiredCount: 0,
      overflow: 0,
      complete: 0,
      approximation: 0,
      inputIncomplete: Number(
        input.status[0] !== 0 || written !== required || written > inputCapacity
      ),
      invalidCount: 0
    }
  };
  const {status} = result;
  if (status.inputIncomplete) return result;

  const maximumMarker = 1n << BigInt(2 * (CPU_S2_COVERING_MAXIMUM_LEVEL - minimumLevel));
  const cells: Cell[] = [];
  for (let row = 0; row < written; row++) {
    const key = (BigInt(input.cells[2 * row + 1]) << 32n) | BigInt(input.cells[2 * row]);
    const marker = key & -key;
    if (key >> 61n >= 6n || (marker & S2_MARKER_MASK) === 0n || marker > maximumMarker) {
      status.invalidCount++;
    } else {
      cells.push(makeCell(key, marker));
    }
  }
  if (status.invalidCount) return result;

  const normalized = normalizeCells(cells, maximumMarker);
  const selected =
    mode === 'exterior' ? coarsenCells(normalized, maximumMarker, maximumCellCount) : normalized;
  status.approximation = Number(selected.length < normalized.length);
  status.requiredCount = selected.length;
  status.count = Math.min(selected.length, maximumCellCount);
  status.overflow = Number(status.requiredCount > status.count);
  status.complete = Number(status.overflow === 0);
  for (let row = 0; row < status.count; row++) {
    const {key} = selected[row];
    result.cells[2 * row] = Number(key & LOW_WORD_MASK);
    result.cells[2 * row + 1] = Number(key >> 32n);
  }
  return result;
}

/**
 * Normalizes a complete S2 cover and applies a cell budget. The result remains a superset
 * of the input cover in exterior mode when complete is 1. Interior mode preserves the input
 * union when complete, and the published prefix remains interior on overflow. requiredCount
 * counts cells before the final capacity clamp, after all allowed merges for this budget.
 */
export function computeS2CoveringMinimizationOnCPU(
  input: S2CoveringMinimizationInput,
  options: S2CoveringMinimizationOptions
): S2CoveringMinimizationResult {
  return minimizeCovering(input, prepareOptions(options));
}

export type CPUS2CoveringMinimizationOperationProps = S2CoveringMinimizationOptions & {
  /** Logical value names for one region's existing cap or polygon cover outputs. */
  input: {cells: string; counts: string; status: string};
  output: {cells: string; status: Record<keyof S2CoveringMinimizationStatus, string>};
};

/** Bounded CPU minimization stage for a cap, polygon or caller-supplied S2 cell union. */
export class CPUS2CoveringMinimizationOperation extends CPUAnalysisOperation {
  constructor(inputProps: CPUS2CoveringMinimizationOperationProps) {
    const options = prepareOptions(inputProps);
    const {id, maximumCellCount} = options;
    const ports = captureConstructionFields(inputProps, ['input', 'output']);
    validateRequirement(id, ports.input != null, 'input must name cells, counts and status');
    validateRequirement(id, ports.output != null, 'output must name cells and status');
    const capturedInput = captureConstructionFields(ports.input, ['cells', 'counts', 'status']);
    const input = {
      cells: capturedInput.cells,
      counts: capturedInput.counts,
      status: capturedInput.status
    };
    const output = captureConstructionFields(ports.output, ['cells', 'status']);
    validateRequirement(
      id,
      output.status != null,
      'output.status must name the seven status destinations'
    );
    const status = captureWritableStatusFields(
      id,
      output.status,
      STATUS_FIELDS,
      'output.status',
      'resource-names'
    );
    const names = {
      minimizedCells: output.cells,
      ...Object.fromEntries(STATUS_FIELDS.map(field => [field, status[field]] as const))
    };
    validateOperationGraphNames(id, input, names);
    super({
      id,
      inputs: input,
      outputs: {
        [names.minimizedCells]: {type: 'vector', format: 'uint32x2', length: maximumCellCount},
        ...Object.fromEntries(
          STATUS_FIELDS.map(field => [status[field], {type: 'vector', format: 'uint32', length: 1}])
        )
      },
      execute({inputs}) {
        const result = minimizeCovering(
          {
            cells: getCPUOperationUint32Rows(id, inputs, 'cells', 'uint32x2'),
            counts: getCPUOperationUint32Rows(id, inputs, 'counts', 'uint32x2'),
            status: getCPUOperationUint32Rows(id, inputs, 'status')
          },
          options
        );
        return {
          [names.minimizedCells]: result.cells,
          ...Object.fromEntries(
            STATUS_FIELDS.map(field => [status[field], Uint32Array.of(result.status[field])])
          )
        };
      }
    });
  }
}
