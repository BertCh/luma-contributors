// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUVehicleRelocation,
  GPUVehicleRelocationCode,
  type GPUVehicleRelocationProps
} from '../../../src/gpu-network/vehicle-relocation/index';
import {
  findReservedIdentifiers,
  stripWGSLComments
} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  DIRECTED_FLEET,
  MISSING_MOVE,
  TIED_FLEET,
  enumerateRelocations,
  getExactFleetCost,
  getFleetCost,
  getFleetLoads,
  getWideFleet
} from './vehicle-relocation-oracle';

function createProps(stopCount = 5, vehicleCount = 2) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let viewIndex = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length = 1) =>
    createTransientView(graph, `relocation-test-${viewIndex++}`, format, length);
  const customerCount = stopCount - 1;
  const candidateCount = customerCount * (customerCount + vehicleCount);
  const props: GPUVehicleRelocationProps = {
    id: 'relocation',
    matrix: {
      values: view('float32', stopCount * stopCount),
      rowCount: stopCount,
      columnCount: stopCount,
      startsPerRow: 1,
      startNodes: view('uint32', stopCount),
      targetNodes: view('uint32', stopCount),
      direction: 'start-to-target',
      converged: view('uint32'),
      sourceComplete: view('uint32'),
      costLimit: view('float32')
    },
    customerRows: view('uint32', customerCount),
    routeOffsets: view('uint32', vehicleCount + 1),
    vehicleCapacities: view('uint32', vehicleCount),
    customerDemands: view('uint32', customerCount),
    output: {
      customerRows: view('uint32', customerCount),
      routeOffsets: view('uint32', vehicleCount + 1),
      routeLoads: view('uint32', vehicleCount),
      cost: view('float32'),
      selectedMove: view('uint32'),
      validity: view('uint32'),
      candidateDelta: view('float32', candidateCount),
      candidateValidity: view('uint32', candidateCount),
      status: {complete: view('uint32'), code: view('uint32')}
    }
  };
  return {graph, props, view};
}

it('pins every directed candidate delta, the chosen key, and the exact capacitated optimum', () => {
  expect(getFleetCost(DIRECTED_FLEET)).toBe(30);
  const result = enumerateRelocations(DIRECTED_FLEET);
  expect(result.candidateDelta).toEqual([
    Infinity,
    Infinity,
    Infinity,
    Infinity,
    6,
    2,
    Infinity,
    Infinity,
    Infinity,
    Infinity,
    5,
    5,
    Infinity,
    Infinity,
    Infinity,
    Infinity,
    -7,
    -9,
    Infinity,
    Infinity,
    Infinity,
    Infinity,
    Infinity,
    Infinity
  ]);
  expect(result.selectedMove).toBe(17);
  expect(result.tours).toEqual([
    [1, 2],
    [4, 3]
  ]);
  expect(getFleetLoads(result.tours, DIRECTED_FLEET.demands)).toEqual([2, 2]);
  expect(result.cost).toBe(21);
  expect(getExactFleetCost(DIRECTED_FLEET)).toBe(21);

  const full = {
    ...DIRECTED_FLEET,
    tours: [
      [1, 3],
      [2, 4]
    ],
    capacities: [2, 2]
  };
  const blocked = enumerateRelocations(full);
  expect(blocked.selectedMove).toBe(MISSING_MOVE);
  expect(blocked.candidateValidity).toEqual(Array(24).fill(0));
  expect(blocked.cost).toBe(35);
  expect(getExactFleetCost(full)).toBe(21);
});

it('orders equal improvements by source position then by insertion gap', () => {
  const result = enumerateRelocations(TIED_FLEET);
  expect(result.candidateDelta).toEqual([Infinity, Infinity, -5, -5, -5, -5, Infinity, Infinity]);
  expect(result.selectedMove).toBe(2);
  expect(result.tours).toEqual([[], [1, 2]]);
  const wide = enumerateRelocations(getWideFleet());
  expect(wide.selectedMove).toBe(416);
  expect(wide.cost).toBe(22);
  expect(wide.candidateValidity.reduce((total, valid) => total + valid, 0)).toBe(2);
});

it('requires a feasible seed even when one relocation would repair it', () => {
  const fixture = {...TIED_FLEET, capacities: [0, 2]};
  expect(getFleetCost(fixture)).toBe(Infinity);
  expect(getFleetCost(fixture, [[], [1, 2]])).toBe(7);
  expect(() => enumerateRelocations(fixture)).toThrow(
    'enumerateRelocations requires a feasible seed fleet'
  );
});

it('pins the six public status code values', () => {
  expect(GPUVehicleRelocationCode).toEqual({
    Success: 0,
    MatrixIncomplete: 1,
    InvalidMatrixAxes: 2,
    InvalidTours: 3,
    CapacityExceeded: 4,
    UnreachableTour: 5
  });
});

it('checks matrix metadata, named shape bounds, mandatory views and optional certificate lengths', () => {
  const {props, view} = createProps();
  const withMatrix = (overrides: Partial<typeof props.matrix>) => () =>
    new GPUVehicleRelocation({...props, matrix: {...props.matrix, ...overrides}});
  expect(() => new GPUVehicleRelocation({...props, matrix: undefined!})).toThrow(
    /^relocation matrix must supply/
  );
  expect(() => new GPUVehicleRelocation({...props, output: undefined!})).toThrow(
    /^relocation output must supply/
  );
  for (const rowCount of [1, 65, 2.5]) {
    expect(withMatrix({rowCount})).toThrow(
      /^relocation matrix.rowCount must be an integer in \[2, 64\]/
    );
  }
  expect(withMatrix({columnCount: 4})).toThrow(
    /^relocation matrix.columnCount must equal matrix.rowCount/
  );
  expect(withMatrix({startsPerRow: 2})).toThrow(/^relocation matrix.startsPerRow must be 1/);
  expect(withMatrix({startRows: view('uint32', 5)})).toThrow(
    /^relocation matrix.startsPerRow must be 1/
  );
  expect(withMatrix({direction: undefined!})).toThrow(/^relocation matrix.direction must be/);
  expect(withMatrix({targetNodes: undefined})).toThrow(
    /^relocation matrix.targetNodes must be a packed uint32 view of 5 rows/
  );
  expect(withMatrix({values: view('float32', 24)})).toThrow(
    /^relocation matrix.values must have 25 rows/
  );
  expect(withMatrix({startNodes: view('uint32', 4)})).toThrow(
    /^relocation matrix.startNodes must have 5 rows/
  );
  expect(withMatrix({targetNodes: view('uint32', 4)})).toThrow(
    /^relocation matrix.targetNodes must have 5 rows/
  );
  expect(withMatrix({costLimit: view('float32', 2)})).toThrow(
    /^relocation matrix.costLimit must have 1 rows/
  );
  expect(withMatrix({converged: view('uint32', 2)})).toThrow(
    /^relocation matrix.converged must have 1 rows/
  );
  expect(withMatrix({sourceComplete: view('uint32', 2)})).toThrow(
    /^relocation matrix.sourceComplete must have 1 rows/
  );
  expect(() => new GPUVehicleRelocation({...props, vehicleCapacities: undefined!})).toThrow(
    /^relocation vehicleCapacities must supply a packed uint32 view/
  );
  expect(() => new GPUVehicleRelocation({...props, vehicleCapacities: view('uint32', 17)})).toThrow(
    /^relocation vehicleCapacities.length must be an integer in \[1, 16\]/
  );
  expect(() => new GPUVehicleRelocation({...props, customerRows: view('uint32', 3)})).toThrow(
    /^relocation customerRows must have 4 rows/
  );
  expect(() => new GPUVehicleRelocation({...props, routeOffsets: view('uint32', 4)})).toThrow(
    /^relocation routeOffsets must have 3 rows/
  );
  expect(() => new GPUVehicleRelocation({...props, customerDemands: view('uint32', 3)})).toThrow(
    /^relocation customerDemands must have 4 rows/
  );
});

it('refuses incompatible destinations, unsupported status words and writable aliases', () => {
  const {props, view} = createProps();
  const {output} = props;
  const withOutput = (overrides: Partial<typeof output>) => () =>
    new GPUVehicleRelocation({...props, output: {...output, ...overrides}});
  for (const [field, format, length] of [
    ['customerRows', 'uint32', 4],
    ['routeOffsets', 'uint32', 3],
    ['routeLoads', 'uint32', 2],
    ['cost', 'float32', 1],
    ['selectedMove', 'uint32', 1],
    ['validity', 'uint32', 1],
    ['candidateDelta', 'float32', 24],
    ['candidateValidity', 'uint32', 24]
  ] as const) {
    expect(withOutput({[field]: view(format, length + 1)})).toThrow(
      `relocation output.${field} must have ${length} rows`
    );
  }
  expect(withOutput({cost: view('uint32') as unknown as typeof output.cost})).toThrow(
    /^relocation output.cost must be packed, uint32-aligned float32 GPU data/
  );
  expect(withOutput({status: undefined!})).toThrow(
    /^relocation output.status must supply complete and code/
  );
  for (const field of ['complete', 'code'] as const) {
    expect(withOutput({status: {...output.status, [field]: view('uint32', 2)}})).toThrow(
      `relocation output.status.${field} must have 1 rows`
    );
  }
  const unsupportedStatus = {...output.status, overflow: view('uint32')};
  expect(withOutput({status: unsupportedStatus})).toThrow(
    /^relocation output.status.overflow must be one of/
  );
  expect(withOutput({selectedMove: output.validity})).toThrow(/^relocation .*output\./);
  expect(withOutput({customerRows: props.customerRows})).toThrow(
    /output.customerRows conflicts with customerRows/
  );
  expect(withOutput({cost: props.matrix.costLimit})).toThrow(
    /output.cost conflicts with matrix.costLimit/
  );
});

it('captures validated shapes and declares the complete maximal reduction and publication', () => {
  const {graph, props, view} = createProps(64, 16);
  props.matrix.direction = 'target-to-start';
  const code = props.output.status.code;
  const relocation = new GPUVehicleRelocation(props);
  props.matrix.rowCount = 2;
  props.matrix.direction = 'start-to-target';
  props.output.status.code = view('uint32');
  expect(relocation.props.output.status.code).toBe(code);
  const nodes = relocation.getCommandNodes(graph);
  expect(nodes).toHaveLength(10);
  expect(nodes).toHaveLength(relocation.estimatedCommandNodeCount);
  const parsed = getParsedKernelSources(nodes);
  const kernels = parsed.configurations;
  expect(kernels).toHaveLength(10);
  for (const {id, source} of kernels) {
    expect(findReservedIdentifiers(stripWGSLComments(source)), id).toEqual([]);
  }
  expect(nodes.map(node => node.id)).toContain('relocation-reduce-relocations-4');
  const source = kernels.map(configuration => configuration.source).join('\n');
  expect(source).toContain('destinationRow * STOP_COUNT + sourceRow');
  expect(source).toContain('const VEHICLE_COUNT: u32 = 16u;');
  expect(source).toContain('const STOP_COUNT: u32 = 64u;');
  for (const id of ['relocation-score-relocations', 'relocation-publish-summary']) {
    for (const {source: shader} of parsed.getConfigurations(id)) {
      expect(shader).toContain('fn roundExactRouteCostMagnitude(');
      expect(shader).toContain('return sign | roundExactRouteCostMagnitude(&magnitude);');
    }
  }
});
