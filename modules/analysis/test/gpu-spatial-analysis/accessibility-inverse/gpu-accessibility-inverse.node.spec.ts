// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  getGPUAccessibilityInverseParameterValues,
  GPU_ACCESSIBILITY_INVERSE_PARAMETER_LENGTH,
  GPUAccessibilityInverse,
  type GPUAccessibilityInverseProps
} from '../../../src/gpu-spatial-analysis/accessibility-inverse/index';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  computeAccessibilityLossOnCPU,
  createAccessibilityTwinExperiment,
  differentiateAccessibilityLossOnCPU,
  fitAccessibilityOnCPU,
  predictAccessibilityOnCPU
} from './accessibility-inverse-oracle';

function createProps(
  view: ReturnType<typeof createKernelAuditContext>['view']
): GPUAccessibilityInverseProps {
  return {
    positions: view('float32x2', 3),
    observedAccessibility: view('float32', 3),
    mask: view('uint32', 3),
    initialFacilities: view('float32x2', 2),
    parameters: view('float32', GPU_ACCESSIBILITY_INVERSE_PARAMETER_LENGTH),
    maximumIterations: 2,
    output: {
      facilities: view('float32x2', 2),
      gradients: view('float32x2', 2),
      residual: view('float32', 1),
      lossHistory: view('float32', 3),
      validity: view('uint32', 1),
      status: {
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        invalidCount: view('uint32', 1),
        unresolvedCount: view('uint32', 1),
        approximation: view('uint32', 1)
      }
    }
  };
}

it('validates named budgets, coordinate context, and packed input ports before declaring work', () => {
  const {graph, view, buffer, device} = createKernelAuditContext(
    'accessibility-inverse-validation'
  );
  try {
    const props = createProps(view);
    for (const maximumIterations of [-1, 0.5, 513]) {
      expect(() => new GPUAccessibilityInverse({...props, maximumIterations})).toThrow(
        'accessibility-inverse maximumIterations must be an integer in [0, 512]'
      );
    }
    for (const count of [0, 16_385]) {
      expect(
        () => new GPUAccessibilityInverse({...props, positions: view('float32x2', count)})
      ).toThrow('accessibility-inverse positions.length must be an integer in [1, 16384]');
    }
    for (const count of [0, 17]) {
      expect(
        () =>
          new GPUAccessibilityInverse({
            ...props,
            initialFacilities: view('float32x2', count)
          })
      ).toThrow('accessibility-inverse initialFacilities.length must be an integer in [1, 16]');
    }
    expect(
      () =>
        new GPUAccessibilityInverse({
          ...props,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}
        })
    ).toThrow('accessibility-inverse does not support longitude-latitude coordinates');
    expect(
      () =>
        new GPUAccessibilityInverse({
          ...props,
          spatialContext: {coordinateSpace: 'planar', metric: 'none'}
        })
    ).toThrow('accessibility-inverse does not support the none metric');
    const strided = graph.createDataView(buffer(36), {
      format: 'float32x2',
      length: 3,
      byteStride: 12
    });
    expect(() => new GPUAccessibilityInverse({...props, positions: strided})).toThrow(
      'accessibility-inverse positions must be packed, uint32-aligned float32x2 GPU data'
    );
    expect(
      () =>
        new GPUAccessibilityInverse({
          ...props,
          observedAccessibility: view('uint32', 3) as unknown as GraphDataView<'float32'>
        })
    ).toThrow(
      'accessibility-inverse observedAccessibility must be packed, uint32-aligned float32 GPU data'
    );
    expect(
      () => new GPUAccessibilityInverse({...props, observedAccessibility: view('float32', 2)})
    ).toThrow('accessibility-inverse observedAccessibility must have 3 rows');
    expect(() => new GPUAccessibilityInverse({...props, mask: view('uint32', 2)})).toThrow(
      'accessibility-inverse mask must have 3 rows'
    );
    expect(() => new GPUAccessibilityInverse({...props, parameters: view('float32', 3)})).toThrow(
      'accessibility-inverse parameters must have 4 rows'
    );
  } finally {
    device.destroy();
  }
});

it('validates output lengths, status destinations and buffer separation', () => {
  const {view, device} = createKernelAuditContext('accessibility-inverse-output-validation');
  try {
    const props = createProps(view);
    const {output} = props;
    const wrongOutputs = [
      ['facilities', view('float32x2', 1), 2],
      ['gradients', view('float32x2', 1), 2],
      ['lossHistory', view('float32', 2), 3],
      ['residual', view('float32', 2), 1],
      ['validity', view('uint32', 2), 1]
    ] as const;
    for (const [name, destination, length] of wrongOutputs) {
      expect(
        () =>
          new GPUAccessibilityInverse({
            ...props,
            output: {...output, [name]: destination}
          })
      ).toThrow(`accessibility-inverse output.${name} must have ${length} rows`);
    }
    for (const name of Object.keys(output.status)) {
      expect(
        () =>
          new GPUAccessibilityInverse({
            ...props,
            output: {...output, status: {...output.status, [name]: view('uint32', 2)}}
          })
      ).toThrow(`accessibility-inverse output.status.${name} must have 1 rows`);
    }
    const unsupported = {...output.status, complete: view('uint32', 1)};
    expect(
      () => new GPUAccessibilityInverse({...props, output: {...output, status: unsupported}})
    ).toThrow('accessibility-inverse output.status.complete has no writer');
    expect(
      () =>
        new GPUAccessibilityInverse({
          ...props,
          output: {...output, facilities: output.gradients}
        })
    ).toThrow(
      /accessibility-inverse .*output\.facilities.*output\.gradients.*aligned binding byte ranges must not overlap/
    );
    expect(
      () =>
        new GPUAccessibilityInverse({
          ...props,
          output: {...output, facilities: props.initialFacilities}
        })
    ).toThrow(
      'accessibility-inverse outputs must not share buffers with inputs: output.facilities conflicts with initialFacilities'
    );
  } finally {
    device.destroy();
  }
});

it('snapshots the shape and gates every evaluation and Adam dispatch', () => {
  const context = createKernelAuditContext('accessibility-inverse-nodes');
  const {graph, view, device} = context;
  try {
    const props = createProps(view);
    const history = props.output.lossHistory;
    const iterationCount = props.output.status.iterationCount;
    const contributor = new GPUAccessibilityInverse(props);
    props.maximumIterations = 100;
    props.positions = view('float32x2', 17);
    props.initialFacilities = view('float32x2', 5);
    props.output.lossHistory = view('float32', 7);
    props.output.status.iterationCount = view('uint32', 1);
    recordWGSLKernelNodes(graph);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes).toHaveLength(27);
    expect(new Set(nodes.map(node => node.id)).size).toBe(nodes.length);
    expect(contributor.props.output.lossHistory).toBe(history);
    expect(contributor.props.output.status.iterationCount).toBe(iterationCount);
    const first = getWGSLKernelNodeRecord(graph, 'accessibility-inverse-iteration-0-observations');
    expect(first?.invocationCount).toBe(3);
    expect(first?.declarations).toContain('const FACILITY_COUNT: u32 = 2u;');
    expect(first?.declarations).toContain('exponentialWeights[facility] / weightSum');
    expect(first?.body).toContain('residual * evaluation.derivatives[facility]');
    const historyInitialization = getWGSLKernelNodeRecord(
      graph,
      'accessibility-inverse-initialize-history'
    );
    expect(historyInitialization?.declarations).toContain('var bits = 0x7fc00000u;');
    expect(historyInitialization?.body).toContain('= getNaN();');
    expect(historyInitialization?.body).not.toContain('bitcast<f32>(0x7fc00000u)');
    for (let iteration = 0; iteration <= 2; iteration++) {
      const suffixes = ['observations', 'sum', 'gradient', 'evaluate-stop'];
      if (iteration < 2) suffixes.push('adam-control', 'adam-update');
      for (const suffix of suffixes) {
        const id = `accessibility-inverse-iteration-${iteration}-${suffix}`;
        expect(nodes.find(node => node.id === id)?.condition).toMatchObject({
          source: 'gpu',
          mode: 'indirect'
        });
      }
    }
    const initialStop = nodes.find(node => node.id.endsWith('iteration-0-evaluate-stop'));
    const nextStop = nodes.find(node => node.id.endsWith('iteration-1-evaluate-stop'));
    expect(initialStop?.condition?.source).toBe('gpu');
    expect(nextStop?.condition?.source).toBe('gpu');
    if (initialStop?.condition?.source === 'gpu' && nextStop?.condition?.source === 'gpu') {
      expect(initialStop.condition.buffer).not.toBe(nextStop.condition.buffer);
      const successor = getWGSLKernelNodeRecord(graph, initialStop.id)?.bindings.find(
        binding => binding.name === 'nextDispatch'
      );
      expect(successor?.view.buffer).toBe(nextStop.condition.buffer);
    }
    expect(nodes.filter(node => node.workload?.operation === 'GPUAdamStep')).toHaveLength(4);
  } finally {
    device.destroy();
  }
});

it('refuses graph views from another graph before allocating work', () => {
  const original = createKernelAuditContext('accessibility-inverse-owner');
  const other = createKernelAuditContext('accessibility-inverse-other');
  try {
    const contributor = new GPUAccessibilityInverse(createProps(original.view));
    const before = getAuditResourceCounts(other);
    expect(() => contributor.getCommandNodes(other.graph)).toThrow(
      'accessibility-inverse views must belong to the target graph'
    );
    expect(getAuditResourceCounts(other)).toEqual(before);
  } finally {
    original.device.destroy();
    other.device.destroy();
  }
});

it('refuses oversized contribution scratch before allocating work', () => {
  const context = createKernelAuditContext('accessibility-inverse-storage');
  const {graph, view, device} = context;
  try {
    const contributor = new GPUAccessibilityInverse(createProps(view));
    Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 64});
    const before = getAuditResourceCounts(context);
    // Four gradient and five diagnostic segments, with three float32 rows each.
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      'accessibility-inverse observation and facility contribution scratch needs 108 bytes in one binding (limit 64)'
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    device.destroy();
  }
});

it.each([
  ['maxStorageBufferBindingSize', 32, 'iteration gate needs 48 bytes in one binding (limit 32)'],
  ['maxStorageBuffersPerShaderStage', 7, 'storage bindings per kernel must be at most 7'],
  ['maxComputeWorkgroupSizeX', 128, 'reduction workgroup size X must be at most 128'],
  ['maxComputeInvocationsPerWorkgroup', 128, 'reduction workgroup invocations must be at most 128'],
  ['maxComputeWorkgroupStorageSize', 1020, 'reduction workgroup storage bytes must be at most 1020']
] as const)('preflights %s before registration and allows retry with the same ID', (name, limit, message) => {
  const context = createKernelAuditContext('accessibility-inverse-preflight');
  const {graph, view, device} = context;
  try {
    const props = createProps(view);
    const contributor = new GPUAccessibilityInverse({
      ...props,
      maximumIterations: 0,
      positions: view('float32x2', 1),
      observedAccessibility: view('float32', 1),
      mask: view('uint32', 1),
      initialFacilities: view('float32x2', 1),
      output: {
        ...props.output,
        facilities: view('float32x2', 1),
        gradients: view('float32x2', 1),
        lossHistory: view('float32', 1)
      }
    });
    const original = Object.getOwnPropertyDescriptor(device.limits, name)!;
    Object.defineProperty(device.limits, name, {...original, value: limit});
    const before = getAuditResourceCounts(context);
    expect(() => graph.add(contributor)).toThrow(`accessibility-inverse ${message}`);
    expect(getAuditResourceCounts(context)).toEqual(before);
    Object.defineProperty(device.limits, name, original);
    graph.add(contributor);
    expect(getAuditResourceCounts(context).nodes).toBe(contributor.estimatedCommandNodeCount);
  } finally {
    device.destroy();
  }
});

it('packs the four finite float32 parameter words and refuses out-of-range representations', () => {
  const values = getGPUAccessibilityInverseParameterValues({
    temperature: 2,
    distanceSmoothing: 0.25,
    learningRate: 0.125,
    lossTolerance: 0
  });
  expect(Array.from(values)).toEqual([2, 0.25, 0.125, 0]);
  for (const [name, value] of [
    ['temperature', 0],
    ['distanceSmoothing', 1e-60],
    ['learningRate', Infinity],
    ['lossTolerance', -1],
    ['lossTolerance', 2e12]
  ] as const) {
    expect(() => getGPUAccessibilityInverseParameterValues({[name]: value})).toThrow(
      `accessibility-inverse ${name} must be a finite number in [`
    );
  }
});

it('matches a 5-12-13 smoothed distance, closed-form gradient, and a two-facility soft minimum', () => {
  const input = {
    positions: [0, 0],
    facilities: [3, 4],
    observations: [11],
    temperature: 2,
    distanceSmoothing: 12
  };
  expect(computeAccessibilityLossOnCPU(input)).toBe(2);
  const [eastGradient, northGradient] = differentiateAccessibilityLossOnCPU(input);
  expect(eastGradient).toBeCloseTo(6 / 13, 8);
  expect(northGradient).toBeCloseTo(8 / 13, 8);
  const [predicted] = predictAccessibilityOnCPU([0, 0], [0, 0, 3, 0], {
    temperature: 1 / Math.log(2),
    distanceSmoothing: 4
  });
  // Distances 4 and 5 give shifted weights 1 and 1/2, so the mean weight is 3/4.
  expect(predicted).toBeCloseTo(4 - Math.log2(0.75), 12);
});

it('recovers the synthetic facility locations and preserves reflection ambiguity for line data', () => {
  const experiment = createAccessibilityTwinExperiment();
  const fitted = fitAccessibilityOnCPU(experiment, experiment.learningRate, 64);
  for (const [coordinate, truth] of experiment.truth.entries()) {
    expect(Math.abs(fitted.facilities[coordinate] - truth)).toBeLessThan(0.03);
  }
  expect(fitted.lossHistory[64]).toBeLessThan(fitted.lossHistory[0] * 0.02);

  const positions = [-2, 0, 0, 0, 2, 0];
  const settings = {temperature: 0.5, distanceSmoothing: 0.1};
  const above = predictAccessibilityOnCPU(positions, [-1, 1, 1, 3], settings);
  const reflected = predictAccessibilityOnCPU(positions, [-1, -1, 1, -3], settings);
  expect(above).toEqual(reflected);
});
