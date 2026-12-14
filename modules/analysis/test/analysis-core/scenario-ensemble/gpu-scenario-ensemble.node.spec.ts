// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUScenarioEnsemble,
  type GPUScenarioEnsembleProps
} from '../../../src/analysis-core/scenario-ensemble/gpu-scenario-ensemble';
import {SCENARIO_ENSEMBLE_RANDOM_WGSL} from '../../../src/analysis-core/scenario-ensemble/scenario-ensemble-kernels';
import {getScenarioEnsembleBatchParameterValues} from '../../../src/analysis-core/scenario-ensemble/scenario-ensemble-parameters';
import {computeEnsembleFoldOracle} from '../../dataframe/ensemble-fold/ensemble-fold-oracle';
import {
  createInputBuffer,
  createNullWebGPUDevice,
  createOutputBuffer
} from '../../utils/gpu-contributor-test-utils';
import {createScenarioFixture} from './scenario-ensemble-fixture';
import {computeScenarioFixtureOnCPU} from './scenario-ensemble-oracle';

it('checks a one-cell addressed draw and an independently hand-computed fold', () => {
  // Golden words end in 0x05, 0xb8 and 0xe2. The low bits are 1 + 4 * (0 ^ 2).
  const observation = computeScenarioFixtureOnCPU(0, 0, [2], [3], 5, 1);
  expect(Array.from(observation.values)).toEqual([19]);
  expect(Array.from(observation.mask)).toEqual([1]);

  const records = [1, 4, 7].map(value => ({values: Float32Array.of(value)}));
  const [result] = computeEnsembleFoldOracle(records, 1, [0, 8], 4, [4], [0.5]);
  expect(result).toMatchObject({
    validCount: 3,
    minimum: 1,
    maximum: 7,
    mean: 4,
    variance: 6,
    exceedanceProbability: [1 / 3],
    percentiles: [4]
  });
  const [masked] = computeEnsembleFoldOracle(
    [...records, {values: Float32Array.of(99), mask: Uint32Array.of(0)}],
    1,
    [0, 8],
    4,
    [4],
    [0.5]
  );
  expect(masked).toMatchObject({outsideRange: false, validCount: 3, exceedanceProbability: [0.25]});
});

const INVALID_COUNTS: readonly [Partial<GPUScenarioEnsembleProps>, string][] = [
  [{device: undefined}, 'device must be WebGPU'],
  [{cellCount: 0}, 'cellCount must be an integer in [1, 4294967294]'],
  [{scenarioCount: 0}, 'scenarioCount must be an integer in [1, 65535]'],
  [{scenarioCount: 65536}, 'scenarioCount must be an integer in [1, 65535]'],
  [{scenarioOffset: 0xffffffff}, 'scenarioOffset must be an integer in [0, 4294967291]'],
  [{scenariosPerBatch: 6}, 'scenariosPerBatch must be an integer in [1, 5]'],
  [{scenariosPerBatch: 1.5}, 'scenariosPerBatch must be an integer in [1, 5]'],
  [{parameterCount: 0}, 'parameterCount must be an integer in [1, 4294967294]'],
  [{maximumModelCommandNodes: 0}, 'maximumModelCommandNodes must be an integer in [1, 4294967295]'],
  [{maximumModelCommandNodes: 32768}, 'estimated command node count must be at most 32768'],
  [{batches: []}, 'batches must have 3 entries'],
  [{addModelNodes: undefined}, 'addModelNodes must supply a GPU model adapter'],
  [{fold: undefined}, 'fold and output must supply scratch and result buffers'],
  [{cellCount: 0xfffffffe}, 'state.moments.length must be at most 4294967294'],
  [{parameterCount: 0xfffffffe}, 'batches[0].parameters word count must be at most 4294967294']
];

it.each(INVALID_COUNTS)('checks the named construction limit for %j', (invalid, message) => {
  const fixture = createScenarioFixture(createNullWebGPUDevice());
  try {
    expect(() => new GPUScenarioEnsemble({...fixture.props, ...invalid})).toThrow(
      `scenario-ensemble ${message}`
    );
  } finally {
    fixture.destroy();
  }
});

it('preflights the model parameter binding before declaring its nodes', () => {
  const device = createNullWebGPUDevice();
  const fixture = createScenarioFixture(device);
  const parameters = createOutputBuffer(device, 64);
  Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 255});
  const ensemble = new GPUScenarioEnsemble({
    ...fixture.props,
    parameterCount: 32,
    batches: fixture.props.batches.map(batch => ({...batch, parameters})),
    addModelNodes: () => {
      throw new Error('adapter ran before binding preflight');
    }
  });
  try {
    expect(() => ensemble.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      'scenario-ensemble batches[0].parameters needs 256 bytes in one binding (limit 255)'
    );
  } finally {
    ensemble.destroy();
    parameters.destroy();
    fixture.destroy();
  }
});

it('preflights the fold histogram through both graph entry points', () => {
  const device = createNullWebGPUDevice();
  const fixture = createScenarioFixture(device);
  Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 191});
  const ensemble = new GPUScenarioEnsemble({
    ...fixture.props,
    addModelNodes: () => {
      throw new Error('adapter ran before binding preflight');
    }
  });
  const message =
    'scenario-ensemble fold.state.histogram needs 192 bytes in one binding (limit 191)';
  try {
    expect(() => ensemble.getCommandNodes(new GPUCommandGraph(device))).toThrow(message);
    expect(() => ensemble.getSummaryCommandNodes(new GPUCommandGraph(device))).toThrow(message);
  } finally {
    ensemble.destroy();
    fixture.destroy();
  }
});

it('refuses incompatible buffers, undeclared state and unwritten destinations', () => {
  const device = createNullWebGPUDevice();
  const fixture = createScenarioFixture(device);
  const storageOnly = createInputBuffer(device, new Float32Array(6));
  const foreign = createInputBuffer(createNullWebGPUDevice(), Uint32Array.of(0));
  const oversizedQueries = createInputBuffer(device, new Uint32Array(17));
  const {props} = fixture;
  const {output, fold} = props;
  const refuse = (message: string, overrides: Partial<GPUScenarioEnsembleProps>) => {
    expect(() => new GPUScenarioEnsemble({...props, ...overrides})).toThrow(
      `scenario-ensemble ${message}`
    );
  };
  try {
    refuse('seed must be a live buffer on device', {seed: foreign});
    refuse('output.values must have 3 buffers', {output: {...output, values: []}});
    refuse('output.validity must have 3 buffers when supplied', {
      output: {...output, validity: []}
    });
    refuse('output.values[0] must hold at least 24 bytes', {
      output: {...output, values: [props.seed, ...output.values.slice(1)]}
    });
    refuse('output.values[0] must have STORAGE and COPY_SRC usage', {
      output: {...output, values: [storageOnly, ...output.values.slice(1)]}
    });
    refuse('output.values[1] must not alias output.values[0]', {
      output: {...output, values: [output.values[0], output.values[0], output.values[2]]}
    });
    refuse('output.values[0] must not alias batches[0].state.height', {
      output: {...output, values: [props.batches[0].state.height, ...output.values.slice(1)]}
    });
    refuse('batches[0].state must contain only names declared in stateLayout', {stateLayout: {}});
    refuse('batches[0].state.height must be a live buffer on device', {
      batches: [{parameters: props.batches[0].parameters}, ...props.batches.slice(1)]
    });
    refuse('stateLayout.height.length must be an integer in [1, 4294967294]', {
      stateLayout: {height: {format: 'float32', length: 0}}
    });
    refuse('configuration.binCount must be an integer in [1, 64]', {fold: {...fold, binCount: 65}});
    refuse('configuration.thresholdCount must be an integer in [0, 16]', {
      fold: {...fold, thresholdCount: 17}
    });
    refuse('fold.percentileParameters word count must be an integer in [1, 16]', {
      fold: {...fold, percentileParameters: oversizedQueries}
    });
    refuse(
      'fold.state.exceedanceCounts must be present exactly when fold.thresholdCount is positive',
      {
        fold: {...fold, state: {...fold.state, exceedanceCounts: undefined}}
      }
    );
    refuse(
      'output.summary.exceedanceProbability must be present exactly when fold.thresholdCount is positive',
      {
        output: {...output, summary: {...output.summary, exceedanceProbability: undefined}}
      }
    );
    refuse('output.summary.percentiles and fold.percentileParameters must be supplied together', {
      fold: {...fold, percentileParameters: undefined}
    });
    const status = {...output.summary.status, overflow: output.summary.status.complete};
    refuse('output.summary.status.overflow has no writer', {
      output: {...output, summary: {...output.summary, status}}
    });
    refuse('output.summary.status.complete must not alias output.summary.status.iterationCount', {
      output: {
        ...output,
        summary: {
          ...output.summary,
          status: {
            ...output.summary.status,
            complete: output.summary.status.iterationCount
          }
        }
      }
    });
  } finally {
    storageOnly.destroy();
    foreign.destroy();
    oversizedQueries.destroy();
    fixture.destroy();
  }
});

it('stages exactly the original five lanes and excludes the padded sixth lane', () => {
  const device = createNullWebGPUDevice();
  const fixture = createScenarioFixture(device);
  const ensemble = new GPUScenarioEnsemble(fixture.props);
  try {
    // Changing the caller's nested maps and array entries must not change the validated graph.
    const {output, fold} = fixture.props;
    output.values[0] = output.values[1];
    output.values.pop();
    fold.state.histogram = fold.state.moments;
    const nodes = ensemble.getCommandNodes(new GPUCommandGraph(device));
    expect(nodes).toHaveLength(22);
    expect(ensemble.estimatedCommandNodeCount).toBe(25);
    expect(nodes[0].id).toBe('scenario-ensemble-forward');
    expect(nodes[1].id).toBe('scenario-ensemble-fold-reset');
    expect(nodes.at(-1)?.id).toBe('scenario-ensemble-fold-status');
    const copyNodes = nodes.filter(node => node.type === 'copy' && node.id.endsWith('-stage'));
    expect(copyNodes.map(node => node.id)).toEqual([
      'scenario-ensemble-batch-0-lane-0-stage',
      'scenario-ensemble-batch-0-lane-1-stage',
      'scenario-ensemble-batch-1-lane-0-stage',
      'scenario-ensemble-batch-1-lane-1-stage',
      'scenario-ensemble-batch-2-lane-0-stage'
    ]);
    expect(
      copyNodes.map(node =>
        node.resources?.flatMap(resource =>
          'buffer' in resource &&
          resource.usage === 'copy-source' &&
          resource.buffer instanceof GraphDataView
            ? [resource.buffer.byteOffset]
            : []
        )
      )
    ).toEqual([
      [0, 0],
      [12, 12],
      [0, 0],
      [12, 12],
      [0, 0]
    ]);
    expect(getScenarioEnsembleBatchParameterValues(105, 1)).toEqual(Uint32Array.of(105, 1));
    expect(SCENARIO_ENSEMBLE_RANDOM_WGSL).toContain(
      'CounterRandomKey(seed, firstScenario + lane, cell, step, draw)'
    );
    expect(() => ensemble.getCommandNodes(new GPUCommandGraph(createNullWebGPUDevice()))).toThrow(
      'scenario-ensemble graph must use the ensemble device'
    );
    ensemble.destroy();
    expect(() => ensemble.compile()).toThrow('scenario-ensemble ensemble must be live');
  } finally {
    ensemble.destroy();
    fixture.destroy();
  }
});

it('captures batch and output memberships before evaluating nested descriptor getters', () => {
  const device = createNullWebGPUDevice();
  const fixture = createScenarioFixture(device, 1, false, false);
  const {props} = fixture;
  const batches = props.batches.slice(0, 2);
  const values = props.output.values.slice(0, 2);
  const secondValue = values[1];
  const terrain = props.shared.terrain;
  const ensemble = new GPUScenarioEnsemble({
    ...props,
    scenarioCount: 2,
    batches,
    output: {...props.output, values},
    shared: {
      terrain: {
        format: terrain.format,
        length: terrain.length,
        get buffer() {
          batches.pop();
          values.pop();
          return terrain.buffer;
        }
      }
    }
  });
  try {
    expect(batches).toHaveLength(1);
    expect(values).toHaveLength(1);
    const nodes = ensemble.getCommandNodes(new GPUCommandGraph(device));
    expect(
      nodes[0].resources?.some(
        use =>
          'buffer' in use &&
          use.buffer instanceof GraphDataView &&
          use.buffer.buffer.defaultBuffer === secondValue &&
          use.usage === 'storage-read-write'
      )
    ).toBe(true);
    expect(nodes.map(node => node.id)).toContain('scenario-ensemble-batch-1-lane-0-stage');
  } finally {
    ensemble.destroy();
    fixture.destroy();
  }
});

it('enforces the entire returned-node budget and protects declared read-only ports', () => {
  const device = createNullWebGPUDevice();
  const fixture = createScenarioFixture(device);
  const check = (addModelNodes: GPUScenarioEnsembleProps['addModelNodes'], error: string) => {
    const ensemble = new GPUScenarioEnsemble({...fixture.props, addModelNodes});
    try {
      expect(() => new GPUCommandGraph(device).add(ensemble)).toThrow(`scenario-ensemble ${error}`);
    } finally {
      ensemble.destroy();
    }
  };
  const addFixtureNodes = fixture.props.addModelNodes;
  try {
    check(() => [], 'addModelNodes command count must be an integer in [1, 1]');
    check(context => {
      const [node] = addFixtureNodes(context);
      return [node, {...node, id: 'second-node'}];
    }, 'addModelNodes command count must be an integer in [1, 1]');
    check(context => {
      const [node] = addFixtureNodes(context);
      context.graph.add(node);
      return [{...node, id: 'second-node'}];
    }, 'addModelNodes must return its nodes for scheduling');
    check(context => {
      const [node] = addFixtureNodes(context);
      if (node.type === 'compute') context.graph.addComputePass(node);
      return [node];
    }, 'addModelNodes must return its nodes for scheduling');
    check(context => {
      const [node] = addFixtureNodes(context);
      return [
        {
          ...node,
          resources: [
            ...(node.resources ?? []),
            {buffer: context.shared['terrain'], usage: 'storage-write'}
          ]
        }
      ];
    }, 'addModelNodes node fixture-model must treat shared:terrain as read-only');
    check(context => {
      const [node] = addFixtureNodes(context);
      return [{...node, resources: []}];
    }, 'addModelNodes must declare a write to output.values');
  } finally {
    fixture.destroy();
  }
});
