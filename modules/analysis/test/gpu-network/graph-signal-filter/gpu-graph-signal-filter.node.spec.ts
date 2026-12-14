// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {describe, expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUGraphSignalFilterParameterValues,
  GPUGraphSignalFilter,
  type GPUGraphSignalFilterBand,
  type GPUGraphSignalFilterBandParameters,
  type GPUGraphSignalFilterProps,
  type GPUGraphSignalFilterStatus
} from '../../../src/gpu-network/graph-signal-filter/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  evaluateGraphSignalSpectrally,
  getLoopedPairSignal,
  getWeightedPathSignal
} from './graph-signal-filter-oracle';

function createContext() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let counter = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `view-${counter++}`, format, length);
  const filters: GPUGraphSignalFilterBand[] = [{name: 'local', kind: 'heat'}];
  const props: GPUGraphSignalFilterProps = {
    id: 'signal-test',
    topology: {
      offsets: view('uint32', 5),
      neighbors: view('uint32', 4),
      weights: view('float32', 4),
      status: {complete: view('uint32', 1)}
    },
    signal: view('float32', 4),
    filters,
    parameters: view('float32', 3),
    maximumIterations: 2,
    polynomialDegree: 3,
    output: {
      filtered: view('float32', 4),
      validity: view('uint32', 4),
      lambdaUpperBound: view('float32', 1),
      status: {
        invalidCount: view('uint32', 1),
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        complete: view('uint32', 1),
        approximation: view('uint32', 1),
        inputIncomplete: view('uint32', 1)
      }
    }
  };
  return {device, graph, view, props, filters};
}

type Context = ReturnType<typeof createContext>;

describe('GPUGraphSignalFilter construction', () => {
  const refusals: [string, (context: Context) => void, RegExp][] = [
    [
      'degree budget',
      ({props}) => {
        props.polynomialDegree = 129;
      },
      /polynomialDegree.*128/
    ],
    [
      'power budget',
      ({props}) => {
        props.maximumIterations = -1;
      },
      /maximumIterations.*0.*64/
    ],
    [
      'CSR missing',
      ({props}) => {
        Reflect.deleteProperty(props, 'topology');
      },
      /topology must supply/
    ],
    [
      'no vertices',
      ({props, view}) => {
        props.topology.offsets = view('uint32', 1);
      },
      /topology vertex count.*1/
    ],
    [
      'vertex cap',
      ({props, view}) => {
        props.topology.offsets = view('uint32', 1_048_578);
      },
      /topology vertex count.*1048576/
    ],
    [
      'slot cap',
      ({props, view}) => {
        props.topology.neighbors = view('uint32', 8_388_609);
      },
      /topology.neighbors length.*8388608/
    ],
    [
      'offset format',
      ({props, view}) => {
        props.topology.offsets = view('float32', 5) as unknown as GraphDataView<'uint32'>;
      },
      /topology.offsets.*uint32/
    ],
    [
      'weight count',
      ({props, view}) => {
        props.topology.weights = view('float32', 3);
      },
      /topology.weights must have 4 rows/
    ],
    [
      'input certificate shape',
      ({props, view}) => {
        props.topology.status = {complete: view('uint32', 2)};
      },
      /topology.status.complete must have 1 rows/
    ],
    [
      'unknown input status',
      ({props, view}) => {
        Object.assign(props.topology.status!, {overflow: view('uint32', 1)});
      },
      /topology.status.overflow is unsupported/
    ],
    [
      'missing input certificate',
      ({props}) => {
        Reflect.deleteProperty(props.topology.status!, 'complete');
      },
      /topology.status.complete must be one packed view/
    ],
    [
      'signal size',
      ({props, view}) => {
        props.signal = view('float32', 3);
      },
      /signal must have 4 rows/
    ],
    [
      'filter array',
      ({props}) => {
        Reflect.deleteProperty(props, 'filters');
      },
      /filters must be an array/
    ],
    [
      'filter count',
      ({props}) => {
        props.filters = [];
      },
      /filters.length.*1.*8/
    ],
    [
      'missing filter',
      ({props}) => {
        props.filters = new Array<GPUGraphSignalFilterBand>(1);
      },
      /filters\[0\] must supply name and kind/
    ],
    [
      'duplicate name',
      ({props, filters}) => {
        props.filters = [filters[0], filters[0]];
      },
      /filters\[1\].name must be a unique nonempty string/
    ],
    [
      'unknown kind',
      ({filters}) => {
        Reflect.set(filters[0], 'kind', 'lowPass');
      },
      /filters\[0\].kind.*heat.*bandPass.*wavelet/
    ],
    [
      'parameter size',
      ({props, view}) => {
        props.parameters = view('float32', 1);
      },
      /parameters must have 3 rows/
    ],
    [
      'output missing',
      ({props}) => {
        Reflect.deleteProperty(props, 'output');
      },
      /output must be supplied/
    ],
    [
      'wrong band rows',
      ({props, view}) => {
        props.output.filtered = view('float32', 5);
      },
      /output.filtered must have 4 rows/
    ],
    [
      'validity rows',
      ({props, view}) => {
        props.output.validity = view('uint32', 1);
      },
      /output.validity must have 4 rows/
    ],
    [
      'eigenvalue bound rows',
      ({props, view}) => {
        props.output.lambdaUpperBound = view('float32', 2);
      },
      /output.lambdaUpperBound must have 1 rows/
    ],
    [
      'output status missing',
      ({props}) => {
        Reflect.deleteProperty(props.output, 'status');
      },
      /output.status must be supplied/
    ],
    [
      'unknown status',
      ({props, view}) => {
        Object.assign(props.output.status, {overflow: view('uint32', 1)});
      },
      /output.status.overflow is unsupported/
    ],
    [
      'output scalar shape',
      ({props, view}) => {
        props.output.status.converged = view('uint32', 2);
      },
      /output.status.converged must have 1 rows/
    ],
    [
      'shared writable binding',
      ({props}) => {
        props.output.status.converged = props.output.status.iterationCount;
      },
      /.*aligned binding byte ranges must not overlap/
    ],
    [
      'alias of signal',
      ({props}) => {
        props.output.filtered = props.signal;
      },
      /.*output.filtered conflicts with signal/
    ],
    [
      'combined command budget',
      ({props, view}) => {
        const vertexCount = 1_048_576;
        props.topology.offsets = view('uint32', vertexCount + 1);
        props.signal = view('float32', vertexCount);
        props.output.filtered = view('float32', vertexCount);
        props.output.validity = view('uint32', vertexCount);
        props.maximumIterations = 64;
        props.polynomialDegree = 128;
      },
      /estimated command node count must be at most 32768/
    ]
  ];

  it.each(refusals)('refuses %s', (_, change, message) => {
    const context = createContext();
    try {
      change(context);
      expect(() => new GPUGraphSignalFilter(context.props)).toThrow(
        new RegExp(`^signal-test ${message.source}`)
      );
    } finally {
      context.device.destroy();
    }
  });

  it('snapshots shared ports and filter kinds, gates sparse rounds, and stays within its estimate', () => {
    const {device, graph, props, filters} = createContext();
    try {
      recordWGSLKernelNodes(graph);
      props.maximumIterations = 3;
      const producer = new GPUGraphSignalFilter(props);
      const weights = props.topology.weights;
      props.polynomialDegree = 0;
      props.maximumIterations = 0;
      props.topology.weights = props.signal;
      filters[0].kind = 'wavelet';
      const status = props.output.status;
      props.output.status = {} as GPUGraphSignalFilterStatus;
      const nodes = producer.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
      expect(nodes.filter(node => node.id.includes('-scalar-row'))).toHaveLength(6);
      expect(
        nodes
          .filter(node => node.id.includes('-scalar-row'))
          .every(node => node.condition?.source === 'gpu' && node.condition.mode === 'indirect')
      ).toBe(true);
      const coefficients = getWGSLKernelNodeRecord(graph, 'signal-test-coefficients');
      expect(coefficients?.source).toContain('array<u32, FILTER_COUNT>(0u)');
      expect(coefficients?.constants).toMatchObject({POLYNOMIAL_DEGREE: 3});
      expect(coefficients?.source).toContain('phase % period');
      expect(coefficients?.source).toContain('min(wrapped, period - wrapped)');
      expect(coefficients?.source).toContain('min(reflected, 2u * QUADRATURE_COUNT - reflected)');
      expect(coefficients?.source).toContain('quadratureCosine(term * samplePhase)');
      const firstBasis = getWGSLKernelNodeRecord(graph, 'signal-test-chebyshev-1-basis');
      expect(firstBasis?.body).toContain('nextBasis[nextBasisOffset + index] = scaled;');
      expect(firstBasis?.body).toContain('firstResponse[firstResponseOffset + index] = scaled;');
      expect(getWGSLKernelNodeRecord(graph, 'signal-test-chebyshev-3-basis')?.source).toContain(
        '2.0 * (shifted + endpointSign * firstResponse[firstResponseOffset + index]) - previous'
      );
      const validation = getWGSLKernelNodeRecord(graph, 'signal-test-validate-vertices');
      expect(validation?.bindings.find(binding => binding.name === 'weights')?.view).toBe(weights);
      const normalization = getWGSLKernelNodeRecord(graph, 'signal-test-normalize-weights');
      expect(normalization?.bindings.find(binding => binding.name === 'weights')?.view).toBe(
        weights
      );

      const updates = nodes.filter(node => node.id.endsWith('-update-bound'));
      expect(updates).toHaveLength(3);
      const conditions = updates.map(({condition}) => {
        expect(condition).toMatchObject({source: 'gpu', mode: 'indirect'});
        if (condition?.source !== 'gpu') throw new Error('expected an indirect power updater');
        return condition;
      });
      expect(conditions[0].buffer).not.toBe(conditions[1].buffer);
      expect(conditions[2].buffer).toBe(conditions[0].buffer);
      expect(conditions[2].byteOffset).toBe((conditions[0].byteOffset ?? 0) + 12);
      const firstUpdate = getWGSLKernelNodeRecord(graph, updates[0].id);
      const secondUpdate = getWGSLKernelNodeRecord(graph, updates[1].id);
      expect(
        firstUpdate?.bindings.find(binding => binding.name === 'nextUpdates')?.view.buffer
      ).toBe(conditions[1].buffer);
      expect(
        secondUpdate?.bindings.find(binding => binding.name === 'nextUpdates')?.view.buffer
      ).toBe(conditions[2].buffer);
      expect(secondUpdate?.constants).toMatchObject({NEXT_UPDATE_WORD: 3});
      expect(
        nodes
          .at(-1)
          ?.resources?.some(resource => 'buffer' in resource && resource.buffer === status.complete)
      ).toBe(true);
    } finally {
      device.destroy();
    }
  });

  it('declares a two-vertex filter with the default power and polynomial budgets', () => {
    const {device, graph, props, view} = createContext();
    try {
      props.maximumIterations = undefined;
      props.polynomialDegree = undefined;
      props.topology.offsets = view('uint32', 3);
      props.topology.neighbors = view('uint32', 2);
      props.topology.weights = view('float32', 2);
      props.signal = view('float32', 2);
      props.output.filtered = view('float32', 2);
      props.output.validity = view('uint32', 2);
      expect(() => graph.add(new GPUGraphSignalFilter(props))).not.toThrow();
    } finally {
      device.destroy();
    }
  });

  it('checks the same filter count used for snapshotting even if a getter grows the array', () => {
    const {device, props, filters, view} = createContext();
    try {
      filters[0] = {
        get name() {
          for (let index = 0; index < 8; index++) {
            filters.push({name: `extra-${index}`, kind: 'wavelet'});
          }
          return 'local';
        },
        kind: 'heat'
      };
      props.parameters = view('float32', 19);
      props.output.filtered = view('float32', 36);
      props.output.validity = view('uint32', 36);
      expect(() => new GPUGraphSignalFilter(props)).toThrow(
        /^signal-test parameters must have 3 rows/
      );
      expect(filters).toHaveLength(9);
    } finally {
      device.destroy();
    }
  });
});

it('packs parameter slots, refusing invalid scales, ordering and tolerance after float32 rounding', () => {
  const pack = getGPUGraphSignalFilterParameterValues;
  expect(
    Array.from(
      pack(
        [
          {kind: 'heat', scale: 0.5},
          {kind: 'bandPass', scale: 1, longScale: 2},
          {kind: 'wavelet', scale: 4}
        ],
        0.125
      )
    )
  ).toEqual([0.125, 0.5, 0, 1, 2, 4, 0]);
  expect(() => pack([])).toThrow(/^graph-signal-filter settings.length.*1.*8/);
  expect(() => pack(new Array<GPUGraphSignalFilterBandParameters>(1))).toThrow(
    /^graph-signal-filter settings\[0\] must supply kind and scale/
  );
  expect(() => pack([{kind: 'heat', scale: 0}])).toThrow(
    /^graph-signal-filter settings\[0\].scale/
  );
  expect(() => pack([{kind: 'bandPass', scale: 1, longScale: Infinity}])).toThrow(
    /^graph-signal-filter settings\[0\].longScale/
  );
  expect(() => pack([{kind: 'bandPass', scale: 1, longScale: 1 + 1e-9}])).toThrow(
    /^graph-signal-filter settings\[0\].longScale must be greater than scale in float32/
  );
  expect(() => pack([{kind: 'wavelet', scale: 1}], NaN)).toThrow(
    /^graph-signal-filter tolerance.*0.*2/
  );
});

it('packs the same accessor values and count it validated', () => {
  let kindReads = 0;
  let scaleReads = 0;
  let longScaleReads = 0;
  const settings: GPUGraphSignalFilterBandParameters[] = [
    {
      get kind(): 'bandPass' {
        kindReads++;
        return 'bandPass';
      },
      get scale() {
        scaleReads++;
        settings.push({kind: 'heat', scale: NaN});
        return scaleReads === 1 ? 1 : NaN;
      },
      get longScale() {
        longScaleReads++;
        return longScaleReads === 1 ? 2 : NaN;
      }
    }
  ];
  expect(Array.from(getGPUGraphSignalFilterParameterValues(settings, 0))).toEqual([0, 1, 2]);
  expect([kindReads, scaleReads, longScaleReads, settings.length]).toEqual([1, 1, 1, 2]);
});

it('recovers the normalized path spectrum and hand-computed responses of its alternating mode', () => {
  const fixture = getWeightedPathSignal();
  fixture.signal.set([Math.sqrt(2), -Math.sqrt(5), Math.sqrt(3), 0]);
  const {eigenvalues, filtered} = evaluateGraphSignalSpectrally(fixture, [
    {kind: 'heat', scale: 0.5},
    {kind: 'bandPass', scale: 0.5, longScale: 1},
    {kind: 'wavelet', scale: 0.75},
    {kind: 'wavelet', scale: 2}
  ]);
  const sorted = Array.from(eigenvalues).sort((first, second) => first - second);
  [0, 0, 1, 2].forEach((value, index) => expect(sorted[index]).toBeCloseTo(value, 13));
  const heat = Math.exp(-1);
  [heat, heat - Math.exp(-2), 19 / 16, 1 / 2].forEach((gain, band) => {
    fixture.signal.forEach((value, row) =>
      expect(filtered[band * fixture.signal.length + row]).toBeCloseTo(gain * value, 6)
    );
  });
});

it('includes self weights in the degree and cancels them in the Laplacian numerator', () => {
  const fixture = getLoopedPairSignal();
  const {eigenvalues, filtered} = evaluateGraphSignalSpectrally(fixture, [
    {kind: 'heat', scale: 1}
  ]);
  // L has rank one and trace 1/4 + 1/8. e^-L = I + (e^(-3/8) - 1) * L / (3/8).
  expect(Math.max(...eigenvalues)).toBeCloseTo(3 / 8, 14);
  const projection = (-1 / 4 - 3 / Math.sqrt(32)) / (3 / 8);
  expect(filtered[0]).toBeCloseTo(-1 + Math.expm1(-3 / 8) * projection, 13);
});

it('retains the normalized diagonal when self weights hide the reciprocal weight in the degree', () => {
  const fixture = getLoopedPairSignal();
  fixture.weights.set([2 ** 40, 2 ** -20, 2 ** -20, 2 ** 40]);
  fixture.signal.set([2 ** 60, -(2 ** 60)]);
  const {eigenvalues, filtered} = evaluateGraphSignalSpectrally(fixture, [
    {kind: 'wavelet', scale: 1}
  ]);
  // [1, -1] is an eigenvector with eigenvalue 2w / (selfWeight + w), approximately 2^-59.
  expect(Math.max(...eigenvalues) * 2 ** 59).toBeCloseTo(1, 13);
  expect(filtered[0]).toBeCloseTo(2, 13);
  expect(filtered[1]).toBeCloseTo(-2, 13);
});
