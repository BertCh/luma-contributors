// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {getGPUSpatialCorrelogramParameterValues} from '../../src/dataframe-analysis/pair-statistics/spatial-correlogram-parameters';
import {getGPUVariogramParameterValues} from '../../src/dataframe-analysis/pair-statistics/variogram-parameters';
import {createTopologyOutput} from '../gpu-spatial-analysis/geometry-refinement/topology-output';

export type ScratchTestPort = <Format extends 'uint32' | 'float32' | 'float32x2' | 'float32x4'>(
  name: string,
  format: Format,
  length: number,
  values?: ArrayLike<number>
) => GraphDataView<Format>;

export function createVariogramScratchCase(
  port: ScratchTestPort,
  statisticsName = 'spatial-correlogram-statistics'
) {
  const parameters = getGPUVariogramParameterValues({bounds: [0, 0, 4, 1], maximumDistance: 1.5});
  return {
    id: 'variogram',
    positions: port('variogram-positions', 'float32x2', 4, [0, 0, 1, 0, 2, 0, 3, 0]),
    values: port('variogram-input', 'float32', 4, [0, 2, 4, 6]),
    parameters: port('variogram-frame', 'float32', parameters.length, parameters),
    gridSize: [4, 2] as [number, number],
    lagCount: 1,
    output: {
      semivariances: port('variogram-semivariance', 'float32', 1),
      pairCounts: port('variogram-pairs', 'uint32', 1),
      statistics: port(statisticsName, 'float32', 5)
    }
  };
}

export function createCorrelogramScratchCase(
  port: ScratchTestPort,
  statisticsName = 'variogram-statistics'
) {
  const parameters = getGPUSpatialCorrelogramParameterValues({
    bounds: [0, 0, 4, 1],
    maximumDistance: 2.5
  });
  return {
    id: 'spatial-correlogram',
    positions: port('correlogram-positions', 'float32x2', 4, [0, 0, 1, 0, 2, 0, 3, 0]),
    values: port('correlogram-input', 'float32', 4, [1, 1, 5, 5]),
    parameters: port('correlogram-frame', 'float32', parameters.length, parameters),
    gridSize: [4, 2] as [number, number],
    bandCount: 1,
    output: {
      moransI: port('correlogram-I', 'float32', 1),
      pairCounts: port('correlogram-pairs', 'uint32', 1),
      statistics: port(statisticsName, 'float32', 5)
    }
  };
}

export function createBranchingScratchCases(port: ScratchTestPort, collide: boolean) {
  const chainId = 'scratch-chain';
  const cycleId = 'scratch-cycle';
  const chainFractions = new Float32Array(24);
  chainFractions[0] = 1; // Cell 0 routes east to cell 1, which routes east to cell 2.
  chainFractions[8] = 1;
  const cycleFractions = new Float32Array(24);
  cycleFractions[0] = 1;
  cycleFractions[8 + 4] = 1; // Cell 1 routes west to cell 0. Cell 2 is an isolated outlet.
  const common = {
    grid: {width: 3, height: 1, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
    mode: 'transport',
    maximumIterations: 8,
    maximumWalkLength: 1
  } as const;
  return {
    chain: {
      ...common,
      id: chainId,
      values: port('chain-injections', 'float32', 3, [2, 3, 5]),
      fractions: port('chain-fractions', 'float32', 24, chainFractions),
      output: {
        values: port('chain-values', 'float32', 3),
        status: port(collide ? `${cycleId}-status` : 'chain-public-status', 'uint32', 3),
        unresolvedCount: port('chain-unresolved', 'uint32', 1)
      }
    },
    cycle: {
      ...common,
      id: cycleId,
      values: port('cycle-injections', 'float32', 3, [7, 11, 13]),
      fractions: port('cycle-fractions', 'float32', 24, cycleFractions),
      output: {
        values: port('cycle-values', 'float32', 3),
        status: port(collide ? `${chainId}-status` : 'cycle-public-status', 'uint32', 3),
        unresolvedCount: port('cycle-unresolved', 'uint32', 1)
      }
    }
  };
}

export const PRECISION_SCRATCH_CASES = [
  {
    id: 'scratch-unit-grid',
    positions: [-0.5, 0.5, 4.5, 0.5, 4.5, 3.5, -0.5, 3.5],
    gridSize: 1,
    step: 1
  },
  {
    id: 'scratch-coarser-grid',
    positions: [0.5, 0.5, 500000, 0.5, 500000, 4, 0.5, 4],
    gridSize: 0.1,
    // The x extent in requested units is just under 5 million. Its enclosing power of two
    // is 2^23, so lattice sizing against the 2^22 limit doubles the requested grid step.
    step: 2 * Math.fround(0.1)
  }
] as const;

export function createPrecisionScratchCase(
  port: ScratchTestPort,
  fixture: (typeof PRECISION_SCRATCH_CASES)[number]
) {
  const {id, positions, gridSize} = fixture;
  let outputIndex = 0;
  return {
    id,
    polygons: {
      kind: 'polygons' as const,
      positions: port(`${id}-input`, 'float32x2', 4, positions),
      ringOffsets: port(`${id}-input-ring-offsets`, 'uint32', 2, [0, 4]),
      polygonOffsets: port(`${id}-input-polygon-offsets`, 'uint32', 2, [0, 1]),
      featureOffsets: port(`${id}-input-feature-offsets`, 'uint32', 2, [0, 1])
    },
    gridSize,
    intersectionCapacity: 8,
    lattice: port(`${id}-published-lattice`, 'float32', 4),
    output: createTopologyOutput((format, length) =>
      port(`${id}-out-${outputIndex++}`, format, length)
    )
  };
}
