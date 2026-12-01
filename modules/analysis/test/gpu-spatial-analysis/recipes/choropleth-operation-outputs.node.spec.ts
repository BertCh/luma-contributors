// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  createPointsInPolygonsChoroplethOperation,
  type PointsInPolygonsChoroplethOperationProps
} from '../../../src/gpu-spatial-analysis/recipes/points-in-polygons-choropleth-operation';
import {createCPUPointsInPolygonsChoroplethOperation} from '../../../src/gpu-spatial-analysis/recipes/cpu-points-in-polygons-choropleth-operation';

const input: PointsInPolygonsChoroplethOperationProps = {
  points: {kind: 'points', positions: {value: 'points', length: 1}},
  polygons: {
    kind: 'polygons',
    positions: {value: 'vertices', length: 3},
    featureOffsets: {value: 'features', length: 2},
    polygonOffsets: {value: 'polygons', length: 2},
    ringOffsets: {value: 'rings', length: 2}
  },
  candidateCapacity: 1,
  output: {counts: 'counts', overflow: 'overflow', uncertainCount: 'uncertainCount'}
};

class GetterBackedOutputs {
  get counts() {
    return 'counts';
  }

  get overflow() {
    return 'overflow';
  }

  get uncertainCount() {
    return 'uncertainCount';
  }
}

for (const factory of [
  createPointsInPolygonsChoroplethOperation,
  createCPUPointsInPolygonsChoroplethOperation
]) {
  it(`${factory.name} declares required outputs supplied through class getters`, () => {
    const operation = factory({...input, output: new GetterBackedOutputs()});
    expect(Object.keys(operation.outputs)).toEqual(['counts', 'overflow', 'uncertainCount']);
  });

  it(`${factory.name} preserves enumerable output order before getter-backed outputs`, () => {
    const output = Object.defineProperties(new GetterBackedOutputs(), {
      uncertainCount: {enumerable: true, value: 'uncertainCount'},
      overflow: {enumerable: true, value: 'overflow'}
    });
    expect(Object.keys(factory({...input, output}).outputs)).toEqual([
      'uncertainCount',
      'overflow',
      'counts'
    ]);
  });

  it(`${factory.name} rejects an unknown output before reading its value`, () => {
    let unknownReads = 0;
    const output = {
      ...input.output,
      get extra() {
        unknownReads++;
        return 'unused';
      }
    };
    expect(() => factory({...input, output})).toThrow(
      'points-in-polygons-choropleth-operation output.extra is not an output of this operation (known: counts, featureValues, overflow, uncertainCount)'
    );
    expect(unknownReads).toBe(0);
  });

  it(`${factory.name} rejects an unknown output whose value is undefined`, () => {
    const output = {...input.output, extra: undefined};
    expect(() => factory({...input, output})).toThrow(
      'output.extra is not an output of this operation'
    );
  });
}
