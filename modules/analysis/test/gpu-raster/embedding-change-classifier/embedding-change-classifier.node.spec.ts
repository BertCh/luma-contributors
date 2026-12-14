// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPURasterEmbeddingChangeClassifier,
  GPURasterEmbeddingChangeClassifierOperation,
  getGPURasterEmbeddingChangeClassifierLayout,
  type GPURasterEmbeddingChangeClassifierProps,
  type RasterEmbeddingChangeClassifierOperationProps
} from '../../../src/raster-analysis/embedding-change-classifier/index';
import {
  createKernelAuditContext,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  aggregateChangeZonesOnCPU,
  classifyCosineOtsuOnCPU,
  classifyEmbeddingsOnCPU,
  embeddingChangeWeightRangeCases,
  getOtsuThresholdOnCPU
} from './embedding-change-classifier-reference';

function makeProps({view}: KernelAuditContext): GPURasterEmbeddingChangeClassifierProps {
  return {
    id: 'change-test',
    pixelCount: 3,
    dimensions: 2,
    before: view('float32', 6),
    after: view('float32', 6),
    model: {kind: 'cosine-otsu'},
    output: {
      changeProbability: view('float32', 3),
      labels: view('uint32', 3),
      validity: view('uint32', 3),
      status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
    }
  };
}

function makeNamedProps(): RasterEmbeddingChangeClassifierOperationProps {
  return {
    id: 'named-change-test',
    pixelCount: 3,
    dimensions: 2,
    before: 'previous',
    after: 'later',
    model: {kind: 'cosine-otsu'},
    output: {
      changeProbability: 'probability',
      labels: 'labels',
      validity: 'valid',
      status: {complete: 'complete', approximation: 'approximate'}
    }
  };
}

const refusalCases: {
  message: string;
  change: (props: GPURasterEmbeddingChangeClassifierProps, context: KernelAuditContext) => void;
}[] = [
  {
    message: 'pixelCount must be an integer in [1, 65536]',
    change: props => {
      props.pixelCount = 0;
    }
  },
  {
    message: 'dimensions must be an integer in [1, 1024]',
    change: props => {
      props.dimensions = 1025;
    }
  },
  {
    message: 'dimensions must be an integer in [1, 256]',
    change: (props, {view}) => {
      props.dimensions = 257;
      props.model = {
        kind: 'weights',
        classNames: ['none', 'change'],
        parameters: view('float32', 10)
      };
    }
  },
  {
    message: 'before must have 6 rows',
    change: (props, {view}) => {
      props.before = view('float32', 5);
    }
  },
  {
    message: 'after must be packed, uint32-aligned float32 GPU data',
    change: (props, {view}) => {
      props.after = view('uint32', 6) as unknown as GraphDataView<'float32'>;
    }
  },
  {
    message: 'beforeMask must have 3 rows',
    change: (props, {view}) => {
      props.beforeMask = view('uint32', 2);
    }
  },
  {
    message: 'afterMask must have 3 rows',
    change: (props, {view}) => {
      props.afterMask = view('uint32', 4);
    }
  },
  {
    message: 'output.changeProbability must have 3 rows',
    change: (props, {view}) => {
      props.output.changeProbability = view('float32', 2);
    }
  },
  {
    message: 'output.labels must have 3 rows',
    change: (props, {view}) => {
      props.output.labels = view('uint32', 2);
    }
  },
  {
    message: 'output.validity must have 3 rows',
    change: (props, {view}) => {
      props.output.validity = view('uint32', 2);
    }
  },
  {
    message: 'output.status.complete must have 1 rows',
    change: (props, {view}) => {
      props.output.status.complete = view('uint32', 2);
    }
  },
  {
    message: 'output.status.approximation must have 1 rows',
    change: (props, {view}) => {
      props.output.status.approximation = view('uint32', 2);
    }
  },
  {
    message: 'output must supply changeProbability, labels, validity and status',
    change: props => {
      Object.assign(props, {output: undefined});
    }
  },
  {
    message: 'output.status must supply complete and approximation scalars',
    change: props => {
      Object.assign(props.output, {status: undefined});
    }
  },
  {
    message: 'output.status.overflow has no writer; supported fields: complete, approximation',
    change: (props, {view}) => {
      Object.assign(props.output.status, {overflow: view('uint32', 1)});
    }
  },
  {
    message: 'model.classNames must be an array of 2 to 16 names',
    change: props => {
      Object.assign(props.model, {kind: 'weights'});
    }
  },
  {
    message: 'model.kind must be weights, fit or cosine-otsu',
    change: props => {
      Object.assign(props.model, {kind: 'unknown'});
    }
  },
  {
    message: 'model.pixelRows must be a packed uint32 view',
    change: props => {
      Object.assign(props.model, {kind: 'fit', classNames: ['none', 'change']});
    }
  },
  {
    message: 'model.classNames.length must be an integer in [2, 16]',
    change: (props, {view}) => {
      props.model = {kind: 'weights', classNames: ['unchanged'], parameters: view('float32', 18)};
    }
  },
  {
    message: 'model.classNames must contain unique nonempty strings',
    change: (props, {view}) => {
      props.model = {
        kind: 'weights',
        classNames: ['same', 'same'],
        parameters: view('float32', 18)
      };
    }
  },
  {
    message: 'model.hiddenWidth must be an integer in [1, 32]',
    change: (props, {view}) => {
      props.model = {
        kind: 'weights',
        classNames: ['none', 'change'],
        hiddenWidth: 33,
        parameters: view('float32', 18)
      };
    }
  },
  {
    message: 'model.parameters must have 18 rows',
    change: (props, {view}) => {
      props.model = {
        kind: 'weights',
        classNames: ['none', 'change'],
        parameters: view('float32', 17)
      };
    }
  },
  {
    message: 'model.pixelRows.length must be an integer in [1, 4096]',
    change: (props, {view}) => {
      props.model = {
        kind: 'fit',
        classNames: ['none', 'change'],
        pixelRows: view('uint32', 4097),
        labels: view('uint32', 4097)
      };
    }
  },
  {
    message: 'model.labels must have 2 rows',
    change: (props, {view}) => {
      props.model = {
        kind: 'fit',
        classNames: ['none', 'change'],
        pixelRows: view('uint32', 2),
        labels: view('uint32', 1)
      };
    }
  },
  {
    message: 'output.threshold requires model.kind cosine-otsu',
    change: (props, {view}) => {
      props.model = {
        kind: 'weights',
        classNames: ['none', 'change'],
        parameters: view('float32', 18)
      };
      props.output.threshold = view('float32', 1);
    }
  },
  {
    message: 'output.threshold must have 1 rows',
    change: (props, {view}) => {
      props.output.threshold = view('float32', 2);
    }
  },
  {
    message: 'output.fittedParameters requires model.kind fit',
    change: (props, {view}) => {
      props.output.fittedParameters = view('float32', 18);
    }
  },
  {
    message: 'output.fittedParameters must have 18 rows',
    change: (props, {view}) => {
      props.model = {
        kind: 'fit',
        classNames: ['none', 'change'],
        pixelRows: view('uint32', 2),
        labels: view('uint32', 2)
      };
      props.output.fittedParameters = view('float32', 10);
    }
  },
  {
    message: 'zones and output.zones must be supplied together',
    change: (props, {view}) => {
      props.zones = {zoneRaster: view('uint32', 3), zoneCount: 2};
    }
  },
  {
    message: 'zones.zoneCount must be an integer in [1, 65536]',
    change: (props, {view}) => {
      props.zones = {zoneRaster: view('uint32', 3), zoneCount: 0};
      props.output.zones = {mean: view('float32', 2), validCount: view('uint32', 2)};
    }
  },
  {
    message: 'zones.zoneRaster must have 3 rows',
    change: (props, {view}) => {
      props.zones = {zoneRaster: view('uint32', 2), zoneCount: 2};
      props.output.zones = {mean: view('float32', 2), validCount: view('uint32', 2)};
    }
  },
  {
    message: 'output.zones.mean must have 2 rows',
    change: (props, {view}) => {
      props.zones = {zoneRaster: view('uint32', 3), zoneCount: 2};
      props.output.zones = {mean: view('float32', 1), validCount: view('uint32', 2)};
    }
  },
  {
    message: 'output.zones.validCount must have 2 rows',
    change: (props, {view}) => {
      props.zones = {zoneRaster: view('uint32', 3), zoneCount: 2};
      props.output.zones = {mean: view('float32', 2), validCount: view('uint32', 1)};
    }
  },
  {
    message:
      'output.labels chunk 0 and output.validity chunk 0 aligned binding byte ranges must not overlap',
    change: props => {
      props.output.validity = props.output.labels;
    }
  },
  {
    message:
      'outputs must not share buffers with inputs: output.changeProbability conflicts with before',
    change: (props, {graph}) => {
      props.output.changeProbability = graph.createDataView(props.before.buffer, {
        format: 'float32',
        length: 3
      });
    }
  },
  {
    message: 'scratchByteLength must be at most 134217728',
    change: (props, {view}) => {
      props.pixelCount = 131_072;
      props.dimensions = 128;
      props.before = view('float32', props.pixelCount * props.dimensions);
      props.after = view('float32', props.pixelCount * props.dimensions);
      props.output.changeProbability = view('float32', props.pixelCount);
      props.output.labels = view('uint32', props.pixelCount);
      props.output.validity = view('uint32', props.pixelCount);
      props.model = {
        kind: 'weights',
        classNames: ['none', 'change'],
        parameters: view('float32', 1026)
      };
    }
  }
];

it.each(refusalCases)('rejects $message during construction', ({message, change}) => {
  const context = createKernelAuditContext('embedding-change-refusal');
  try {
    const props = makeProps(context);
    change(props, context);
    const prefix = message.startsWith('scratchByteLength')
      ? 'change-test pixelCount, dimensions, classCount, model.hiddenWidth and trainingRowCount '
      : 'change-test ';
    expect(() => new GPURasterEmbeddingChangeClassifier(props)).toThrow(prefix + message);
  } finally {
    context.device.destroy();
  }
});

it('packs feature-major weights and a bias after each layer', () => {
  const layout = getGPURasterEmbeddingChangeClassifierLayout(2, 3, 2);
  expect(
    layout.layers.map(layer => [layer.weightOffset, layer.biasOffset, layer.activation])
  ).toEqual([
    [0, 16, 'relu'],
    [18, 24, 'identity']
  ]);
  expect(layout.parameterCount).toBe(27);
});

it('snapshots the constructor shape and declares bounded feature, fit and publication passes', () => {
  const context = createKernelAuditContext('embedding-change-fit');
  try {
    const props = makeProps(context);
    const classNames = ['unchanged', 'flooding', 'construction'];
    props.model = {
      kind: 'fit',
      classNames,
      pixelRows: context.view('uint32', 4),
      labels: context.view('uint32', 4)
    };
    props.beforeMask = context.view('uint32', 3);
    props.afterMask = context.view('uint32', 3);
    props.zones = {zoneCount: 2, zoneRaster: context.view('uint32', 3)};
    props.output.zones = {mean: context.view('float32', 2), validCount: context.view('uint32', 2)};
    props.output.fittedParameters = context.view('float32', 27);
    const classifier = new GPURasterEmbeddingChangeClassifier(props);
    classNames.push('urban expansion');
    props.dimensions = 19;
    props.zones.zoneCount = 99;
    props.model.labels = context.view('uint32', 1);
    props.output.status.complete = context.view('uint32', 2);

    const nodes = classifier.getCommandNodes(context.graph);
    expect(nodes.length).toBeLessThanOrEqual(classifier.estimatedCommandNodeCount);
    const source = getGPUCommandNodeKernelSources(nodes)
      .map(kernel => kernel.source)
      .join('\n');
    expect(source).toContain('const DIMENSIONS = 2u;');
    expect(source).toContain('featureStart + 2u * DIMENSIONS + band');
    expect(source).toContain('featureStart + 3u * DIMENSIONS + band');
    expect(source).toContain('addFixedPointToClassSums(label * 9u + component');
    expect(source).toContain('difference * (centroid + referenceCentroid)');
    expect(source).toContain('const CLASS_COUNT = 3u;');
    expect(source).toContain('softmaxWeight');
    expect(source).toContain('headComplete[headCompleteOffset] != 1u');
  } finally {
    context.device.destroy();
  }
});

it('declares named graph-value output contracts with the right lengths', () => {
  const operation = new GPURasterEmbeddingChangeClassifierOperation({
    pixelCount: 3,
    dimensions: 2,
    before: 'previous',
    after: 'later',
    model: {
      kind: 'fit',
      classNames: ['none', 'change'],
      pixelRows: 'training-rows',
      labels: 'training-labels'
    },
    zones: {zoneCount: 2, zoneRaster: 'objects'},
    output: {
      changeProbability: 'probability',
      labels: 'labels',
      validity: 'valid',
      fittedParameters: 'fitted',
      zones: {mean: 'means', validCount: 'counts'},
      status: {complete: 'complete', approximation: 'approximate'}
    }
  });
  expect(operation.outputs['fittedParameters']).toEqual({
    value: 'fitted',
    format: 'float32',
    length: 18
  });
  expect(operation.outputs['zoneMean']).toEqual({value: 'means', format: 'float32', length: 2});
  expect(operation.outputs['complete']).toEqual({value: 'complete', format: 'uint32', length: 1});
});

it('accepts ordinary status metadata in both forms', () => {
  const context = createKernelAuditContext('embedding-change-status-metadata');
  try {
    const props = makeProps(context);
    const named = makeNamedProps();
    Object.assign(props.output.status, {source: 7});
    Object.assign(named.output.status, {source: 7});
    expect(() => new GPURasterEmbeddingChangeClassifier(props)).not.toThrow();
    const operation = new GPURasterEmbeddingChangeClassifierOperation(named);
    expect(operation.outputs['complete']?.value).toBe('complete');
    expect(operation.outputs).not.toHaveProperty('source');
  } finally {
    context.device.destroy();
  }
});

it('rejects a view destination installed by the supported complete getter', () => {
  const context = createKernelAuditContext('embedding-change-status-getter');
  try {
    const props = makeProps(context);
    const {status} = props.output;
    const complete = status.complete;
    const overflow = context.view('uint32', 1);
    Object.defineProperty(status, 'complete', {
      get() {
        Object.assign(status, {overflow});
        return complete;
      }
    });
    expect(() => new GPURasterEmbeddingChangeClassifier(props)).toThrow(
      'change-test output.status.overflow was added or removed while output.status was being read'
    );
  } finally {
    context.device.destroy();
  }
});

it('rejects a graph name installed by the supported complete getter', () => {
  const props = makeNamedProps();
  const {status} = props.output;
  Object.defineProperty(status, 'complete', {
    get() {
      Object.assign(status, {overflow: 'overflow-destination'});
      return 'complete';
    }
  });
  expect(() => new GPURasterEmbeddingChangeClassifierOperation(props)).toThrow(
    'named-change-test output.status.overflow was added or removed while output.status was being read'
  );
});

it('refuses cosine rasters above the published Otsu exact-moment limit in both forms', () => {
  const histogram = new Array<number>(256).fill(0);
  histogram[128] = 524_288;
  histogram[129] = 1;
  histogram[131] = 1;
  // Compare splits after 128 and 129. Their objectives are about 4.19e6 and 4.72e6.
  expect(getOtsuThresholdOnCPU(histogram)).toBe(130 / 256);

  const context = createKernelAuditContext('embedding-change-otsu-limit');
  try {
    const pixelCount = 524_290;
    const message = 'pixelCount must be an integer in [1, 65536]';
    expect(
      () => new GPURasterEmbeddingChangeClassifier({...makeProps(context), pixelCount})
    ).toThrow(`change-test ${message}`);
    expect(
      () => new GPURasterEmbeddingChangeClassifierOperation({...makeNamedProps(), pixelCount})
    ).toThrow(`named-change-test ${message}`);
  } finally {
    context.device.destroy();
  }
});

it.each(embeddingChangeWeightRangeCases)('CPU oracle: $name', fixture => {
  const oracle = classifyEmbeddingsOnCPU(fixture.embeddings, {
    kind: 'weights',
    classCount: 2,
    parameters: fixture.parameters
  });
  expect(oracle.pixels.map(pixel => pixel.changeProbability)).toEqual(fixture.probability);
  expect(oracle.pixels.map(pixel => pixel.label)).toEqual(fixture.labels);
  expect(oracle.pixels.map(pixel => pixel.validity)).toEqual(fixture.validity);
  expect(oracle.complete).toBe(fixture.complete);
});

it('fits labelled centroids and returns the sum of all changed-class probabilities', () => {
  const embeddings = {dimensions: 1, before: [0, 1, -1, 1, 0], after: [0, -1, 1, -1, 0]};
  const model = {kind: 'fit', classCount: 3, pixelRows: [0, 1, 2], labels: [0, 1, 2]} as const;
  const result = classifyEmbeddingsOnCPU(embeddings, model);
  expect(result.complete).toBe(1);
  expect(result.pixels.map(pixel => pixel.label)).toEqual([0, 1, 2, 1, 0]);
  // The two changed prototypes are equally far from the all-zero point, at squared distance 7.
  expect(result.pixels[0].changeProbability).toBeCloseTo(2 / (Math.exp(3.5) + 2), 12);
  expect(classifyEmbeddingsOnCPU(embeddings, {...model, labels: [0, 1, 1]}).complete).toBe(0);
});

it('uses the lowest Otsu boundary in empty bins and ignores missing groups when aggregating', () => {
  const result = classifyCosineOtsuOnCPU({
    dimensions: 1,
    before: [1, 1, 0, NaN],
    after: [1, -1, 0, -1]
  });
  expect(result.threshold).toBe(1 / 256);
  expect(result.pixels.map(pixel => pixel.label)).toEqual([0, 1, 0, 0xffffffff]);
  expect(aggregateChangeZonesOnCPU(result.pixels, [2, 2, 0xffffffff, 1], 3)).toEqual({
    mean: [NaN, NaN, 0.5],
    validCount: [0, 0, 2]
  });
});
