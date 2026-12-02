// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUMultiscaleGeographicallyWeightedRegression} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-multiscale-geographically-weighted-regression';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

function createSnapshotFixture(graph: GPUCommandGraph) {
  return {
    id: 'mgwr-snapshot',
    positions: createTransientView(graph, 'positions', 'float32x2', 8),
    predictors: createTransientView(graph, 'predictors', 'float32', 8),
    response: createTransientView(graph, 'response', 'float32', 8),
    parameters: createTransientView(graph, 'parameters', 'float32', 3),
    predictorCount: 1,
    maximumIterations: 1,
    output: {
      coefficients: createTransientView(graph, 'coefficients', 'float32', 16),
      fitted: createTransientView(graph, 'fitted', 'float32', 8),
      status: {
        codes: createTransientView(graph, 'codes', 'uint32', 8),
        iterationCount: createTransientView(graph, 'iterations', 'uint32', 1)
      }
    },
    inference: {
      output: {
        standardErrors: createTransientView(graph, 'standard-errors', 'float32', 16),
        effectiveParameters: createTransientView(graph, 'effective-parameters', 'float32', 2),
        summary: createTransientView(graph, 'summary', 'float32', 4),
        status: createTransientView(graph, 'inference-status', 'uint32', 1)
      }
    }
  };
}

it('publishes to the fitted view validated at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const props = createSnapshotFixture(graph);
    const {fitted} = props.output;
    const contributor = new GPUMultiscaleGeographicallyWeightedRegression(props);
    props.output.fitted = props.response;
    contributor.getCommandNodes(graph);
    const publish = getWGSLKernelNodeRecord(graph, `${contributor.id}-publish`)!;
    expect(publish.bindings.find(binding => binding.name === 'fitted')?.view === fitted).toBe(true);
  } finally {
    device.destroy();
  }
});

it('reads declared getters once and retains the grid and nested settings', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const props = createSnapshotFixture(graph);
    const grid: [number, number] = [2, 3];
    let gridReads = 0;
    let fittedReads = 0;
    const {fitted, status} = props.output;
    const inferenceOutput = props.inference.output;
    const bandwidthSelection = {criterion: 'AICc' as const, searchMethod: 'finite-grid' as const};
    const contributor = new GPUMultiscaleGeographicallyWeightedRegression({
      ...props,
      kernel: 'bisquare',
      get indexGridSize() {
        gridReads++;
        return grid;
      },
      bandwidthSelection,
      bandwidthCandidates: createTransientView(graph, 'bandwidth-candidates', 'float32', 2),
      bandwidthCandidateCount: 1,
      output: {
        ...props.output,
        get fitted() {
          fittedReads++;
          return fitted;
        }
      }
    });
    grid[0] = 0;
    status.codes = createTransientView(graph, 'replacement-codes', 'uint32', 8);
    inferenceOutput.standardErrors = props.output.coefficients;
    const nodes = contributor.getCommandNodes(graph);
    expect([gridReads, fittedReads]).toEqual([1, 1]);
    expect(contributor.props.indexGridSize).toEqual([2, 3]);
    expect(contributor.props.output.status.codes === status.codes).toBe(false);
    expect(
      contributor.props.inference?.output.standardErrors === inferenceOutput.standardErrors
    ).toBe(false);
    expect(contributor.props.bandwidthSelection).toEqual(bandwidthSelection);
    expect(contributor.props.bandwidthSelection === bandwidthSelection).toBe(false);
    expect(nodes.some(node => node.id === `${contributor.id}-full-inference-publish`)).toBe(true);
  } finally {
    device.destroy();
  }
});

it.each(['own', 'inherited'])('rejects overlapping %s inference output fields', location => {
  const device = createNullWebGPUDevice();
  try {
    const props = createSnapshotFixture(new GPUCommandGraph(device));
    props.inference.output.standardErrors = props.output.coefficients;
    if (location === 'inherited') {
      props.inference.output = Object.create(props.inference.output);
    }
    expect(() => new GPUMultiscaleGeographicallyWeightedRegression(props)).toThrow(
      /mgwr-snapshot.*coefficients and inference\.output\.standardErrors logical writable byte ranges must not overlap/
    );
  } finally {
    device.destroy();
  }
});

for (const [port, required] of [
  ['coefficients', 6],
  ['fitted', 3]
] as const) {
  for (const delta of [-1, 1]) {
    it(`names output.${port} and its exact size for length ${required + delta}`, () => {
      const device = createNullWebGPUDevice();
      try {
        const graph = new GPUCommandGraph(device);
        const output = {
          coefficients: createTransientView(
            graph,
            'coefficients',
            'float32',
            port === 'coefficients' ? required + delta : 6
          ),
          fitted: createTransientView(
            graph,
            'fitted',
            'float32',
            port === 'fitted' ? required + delta : 3
          ),
          status: {
            codes: createTransientView(graph, 'codes', 'uint32', 3),
            iterationCount: createTransientView(graph, 'iterations', 'uint32', 1)
          }
        };
        expect(
          () =>
            new GPUMultiscaleGeographicallyWeightedRegression({
              id: 'mgwr-validation',
              positions: createTransientView(graph, 'positions', 'float32x2', 3),
              predictors: createTransientView(graph, 'predictors', 'float32', 3),
              response: createTransientView(graph, 'response', 'float32', 3),
              parameters: createTransientView(graph, 'parameters', 'float32', 3),
              predictorCount: 1,
              output
            })
        ).toThrow(
          new RegExp(`mgwr-validation.*output\\.${port}\\.length.*\\[${required}, ${required}\\]`)
        );
      } finally {
        device.destroy();
      }
    });
  }
}

for (const [port, required] of [
  ['standardErrors', 6],
  ['summary', 4]
] as const) {
  it(`names inference.output.${port} and its exact size`, () => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      expect(
        () =>
          new GPUMultiscaleGeographicallyWeightedRegression({
            id: 'mgwr-inference-validation',
            positions: createTransientView(graph, 'positions', 'float32x2', 3),
            predictors: createTransientView(graph, 'predictors', 'float32', 3),
            response: createTransientView(graph, 'response', 'float32', 3),
            parameters: createTransientView(graph, 'parameters', 'float32', 3),
            predictorCount: 1,
            inference: {
              output: {
                standardErrors: createTransientView(
                  graph,
                  'standard-errors',
                  'float32',
                  port === 'standardErrors' ? 5 : 6
                ),
                effectiveParameters: createTransientView(
                  graph,
                  'effective-parameters',
                  'float32',
                  2
                ),
                summary: createTransientView(
                  graph,
                  'inference-summary',
                  'float32',
                  port === 'summary' ? 3 : 4
                ),
                status: createTransientView(graph, 'inference-status', 'uint32', 1)
              }
            },
            output: {
              coefficients: createTransientView(graph, 'coefficients', 'float32', 6),
              fitted: createTransientView(graph, 'fitted', 'float32', 3),
              status: {
                codes: createTransientView(graph, 'codes', 'uint32', 3),
                iterationCount: createTransientView(graph, 'iterations', 'uint32', 1)
              }
            }
          })
      ).toThrow(
        new RegExp(
          `mgwr-inference-validation.*inference\\.output\\.${port}\\.length.*when inference is requested.*\\[${required}, ${required}\\]`
        )
      );
    } finally {
      device.destroy();
    }
  });
}

for (const [rows, maximumIterations, expected] of [
  [129, 1, /response\.length.*when inference is requested.*128/],
  // 128³ × (1+1) × 128 = 536870912 > 268435456; the row limit alone accepts 128.
  [128, 128, /inference work.*when inference is requested.*268435456/]
] as const) {
  it(`enforces shared full-inference bounds at ${rows} rows and ${maximumIterations} sweeps`, () => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      let serial = 0;
      const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
        format: Format,
        length: number
      ) => createTransientView(graph, `inference-limit-${serial++}`, format, length);
      expect(
        () =>
          new GPUMultiscaleGeographicallyWeightedRegression({
            id: 'mgwr-inference-limits',
            positions: view('float32x2', rows),
            predictors: view('float32', rows),
            response: view('float32', rows),
            predictorCount: 1,
            parameters: view('float32', 3),
            maximumIterations,
            output: {
              coefficients: view('float32', rows * 2),
              fitted: view('float32', rows),
              status: {codes: view('uint32', rows), iterationCount: view('uint32', 1)}
            },
            inference: {
              output: {
                standardErrors: view('float32', rows * 2),
                effectiveParameters: view('float32', 2),
                summary: view('float32', 4),
                status: view('uint32', 1)
              }
            }
          })
      ).toThrow(expected);
    } finally {
      device.destroy();
    }
  });
}
