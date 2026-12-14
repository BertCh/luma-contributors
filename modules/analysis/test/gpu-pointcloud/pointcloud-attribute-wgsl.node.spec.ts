// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createRequire} from 'node:module';
import {expect, it} from 'vitest';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getGPUVectorFormatInfo} from '@luma.gl/graph/api';
import {
  GPUPointCloudVoxelMerge,
  type PointCloudAttributeFormat,
  type GPUPointCloudVoxelMergeProps
} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  flattenPointCloudAttribute,
  getPointCloudAttributeComponents,
  readPointCloudAttribute,
  writePointCloudAttribute
} from '../../src/pointcloud-analysis/operations/pointcloud-attribute';
import {createNullWebGPUDevice, createVectorView} from '../utils/gpu-contributor-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {getPointCloudRuntimeKernelNodes} from '../../src/pointcloud-analysis/operations/pointcloud-chunk-kernel-nodes';

it('reports point-cloud components for packed formats and a JavaScript vertex-list format', () => {
  const commonJS: typeof import('@luma.gl/graph/api') = createRequire(import.meta.url)(
    '@luma.gl/graph/api'
  );
  for (const [format, components] of [
    ['float32', 1],
    ['float32x2', 2],
    ['float32x3', 3],
    ['float32x4', 4]
  ] as const) {
    expect(getPointCloudAttributeComponents(format)).toBe(components);
    expect(getGPUVectorFormatInfo(format).components).toBe(components);
    expect(commonJS.getGPUVectorFormatInfo(format).components).toBe(components);
  }
  const vertexList = 'vertex-list<float32x3>' as unknown as PointCloudAttributeFormat;
  expect(getPointCloudAttributeComponents(vertexList)).toBe(3);
  expect(getPointCloudAttributeComponents('bogusx4' as PointCloudAttributeFormat)).toBe(4);
});

it('flattens packed point-cloud rows at their byte offset and rejects a padded stride', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {buffer} = createTransientView(graph, 'attribute', 'float32', 10);
    const packed = graph.createDataView(buffer, {format: 'float32x3', length: 2, byteOffset: 4});
    const padded = graph.createDataView(buffer, {
      format: 'float32x3',
      length: 2,
      byteOffset: 4,
      byteStride: 16
    });
    const flattened = flattenPointCloudAttribute(graph, packed);
    expect(flattened).toMatchObject({format: 'float32', length: 6, byteOffset: 4});
    expect(flattened.buffer).toBe(buffer);
    expect(() => flattenPointCloudAttribute(graph, padded)).toThrow(
      'pointcloud-attribute attribute views must be tightly packed'
    );
  } finally {
    device.destroy();
  }
});

it('preserves JavaScript flattening of a vertex-list view with an explicit scalar stride', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {buffer} = createTransientView(graph, 'attribute', 'float32', 10);
    const view = graph.createDataView(buffer, {
      format: 'vertex-list<float32x3>',
      length: 2,
      byteOffset: 4,
      rowByteLength: 4,
      byteStride: 4
    });
    const flattened = flattenPointCloudAttribute(
      graph,
      view as unknown as GraphDataView<PointCloudAttributeFormat>
    );
    expect(flattened).toMatchObject({format: 'float32', length: 2, byteOffset: 4});
    expect(flattened.buffer).toBe(buffer);
    const vectorStride = graph.createDataView(buffer, {
      format: 'vertex-list<float32x3>',
      length: 2,
      byteOffset: 4,
      rowByteLength: 12,
      byteStride: 12
    });
    expect(() =>
      flattenPointCloudAttribute(
        graph,
        vectorStride as unknown as GraphDataView<PointCloudAttributeFormat>
      )
    ).toThrow('pointcloud-attribute attribute views must be tightly packed');
  } finally {
    device.destroy();
  }
});

it('declares a voxel merge without attribute means', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const makeColumns = (id: string) => ({
      counts: createTransientView(graph, `${id}-counts`, 'uint32', 1),
      centroids: createTransientView(graph, `${id}-centroids`, 'float32x3', 1),
      representatives: createTransientView(graph, `${id}-representatives`, 'uint32', 1)
    });
    const nodes = new GPUPointCloudVoxelMerge({
      partitionPolicy: 'disjoint-owned-rows',
      parts: [{...makeColumns('input'), sourceRowOffset: 0}],
      output: {...makeColumns('output'), status: createTransientView(graph, 'status', 'uint32', 1)}
    }).getCommandNodes(graph);
    expect(nodes.map(node => node.id)).not.toContain('gpu-pointcloud-voxel-merge-attribute-clear');
    expect(nodes.length).toBeGreaterThan(1);
  } finally {
    device.destroy();
  }
});

it.each([false, true])('validates voxel ports before route selection (chunked=%s)', chunked => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const view = <Format extends PointCloudAttributeFormat | 'uint32'>(
      name: string,
      format: Format
    ) => {
      const packed = createTransientView(graph, name, format, 1);
      return chunked ? createVectorView(name, format, [packed]) : packed;
    };
    const columns = (name: string) => ({
      counts: view(`${name}-counts`, 'uint32'),
      centroids: view(`${name}-centroids`, 'float32x3'),
      representatives: view(`${name}-representatives`, 'uint32'),
      attribute: {
        means: view(`${name}-means`, 'float32x4'),
        counts: view(`${name}-attribute-counts`, 'uint32')
      }
    });
    const part = {...columns('input'), sourceRowOffset: 0};
    const output = {...columns('output'), status: view('status', 'uint32')};
    const partitionPolicy = 'disjoint-owned-rows';
    expect(new GPUPointCloudVoxelMerge({partitionPolicy, parts: [part], output})).toBeDefined();

    const rejectPort = (testPart: unknown, testOutput: unknown, message: string) => {
      expect(
        () =>
          new GPUPointCloudVoxelMerge({
            partitionPolicy,
            parts: [testPart],
            output: testOutput
          } as GPUPointCloudVoxelMergeProps)
      ).toThrow(`gpu-pointcloud-voxel-merge ${message}`);
    };
    rejectPort(
      part,
      {...output, counts: view('wrong-count', 'float32')},
      'output.counts must have format uint32'
    );
    rejectPort(
      {...part, representatives: undefined},
      output,
      'parts[0].representatives must be a either graph view of uint32'
    );
    rejectPort(
      {...part, centroids: view('wrong-centroid', 'float32x2')},
      output,
      'parts[0].centroids must have format float32x3'
    );
    rejectPort(
      part,
      {...output, status: undefined},
      'output.status must be a either graph view of uint32'
    );
    rejectPort(
      part,
      {...output, attribute: {...output.attribute, counts: view('wrong-support', 'float32')}},
      'output.attribute.counts must have format uint32'
    );
    rejectPort(
      {...part, attribute: {...part.attribute, means: undefined}},
      output,
      'parts[0].attribute.means must be a either graph view'
    );
    rejectPort(
      {...part, attribute: {...part.attribute, means: view('wrong-means', 'uint32')}},
      output,
      'parts[0].attribute.means must have format float32'
    );
    rejectPort(
      {...part, attribute: {...part.attribute, means: view('different-width', 'float32x2')}},
      output,
      'parts[0].attribute.means must have the format of output.attribute.means'
    );
  } finally {
    device.destroy();
  }
});

it.each([
  'float32',
  'float32x4'
] as const)('keeps extreme voxel means finite and preserves ordinary words (%s attributes)', attributeFormat => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const memory = createCPUGraphMemory();
    const attributeComponents = getPointCloudAttributeComponents(attributeFormat);
    const maximum = new Float32Array(new Uint32Array([0x7f7fffff]).buffer)[0];
    const ordinary = Array.from({length: 24}, (_, index) => ({
      firstCount: index === 0 ? 0 : index % 2 ? 2 ** 24 + index : 33 * index,
      secondCount: index === 1 ? 0 : index + 1,
      first: Math.fround((index - 12) * 1.234567 * 2 ** (index - 12)),
      second: Math.fround((6 - index) * 12.34567 * 2 ** (12 - index))
    }));
    const cases = [
      {firstCount: 2 ** 24, secondCount: 1, first: maximum, second: maximum},
      {firstCount: 1, secondCount: 2 ** 24, first: -maximum, second: -maximum},
      {firstCount: 1, secondCount: 1, first: Math.fround(3e38), second: Math.fround(-3e38)},
      ...ordinary
    ];
    const columns = (name: string) => ({
      counts: createTransientView(graph, `${name}-counts`, 'uint32', cases.length),
      centroids: createTransientView(graph, `${name}-centroids`, 'float32x3', cases.length),
      representatives: createTransientView(
        graph,
        `${name}-representatives`,
        'uint32',
        cases.length
      ),
      attribute: {
        means: createTransientView(graph, `${name}-means`, attributeFormat, cases.length),
        counts: createTransientView(graph, `${name}-attribute-counts`, 'uint32', cases.length)
      }
    });
    const parts = (['first', 'second'] as const).map((name, sourceRowOffset) => {
      const part = {...columns(name), sourceRowOffset};
      const counts = new Uint32Array(cases.map(row => row[`${name}Count`]));
      const means = cases.map(row => row[name]);
      memory.write(part.counts, counts);
      memory.write(part.attribute.counts, counts);
      memory.write(part.centroids, new Float32Array(means.flatMap(mean => [mean, mean, mean])));
      memory.write(
        part.attribute.means,
        new Float32Array(means.flatMap(mean => Array<number>(attributeComponents).fill(mean)))
      );
      return part;
    });
    const output = {
      ...columns('output'),
      status: createTransientView(graph, 'status', 'uint32', cases.length)
    };
    const contributor = new GPUPointCloudVoxelMerge({
      partitionPolicy: 'disjoint-owned-rows',
      parts,
      output
    });
    executeCommandNodesOnCPU(contributor.getCommandNodes(graph), memory);

    const extremeWords = [0x7f7fffff, 0xff7fffff, 0];
    const centroidWords = memory.readUint32(output.centroids);
    const attributeWords = memory.readUint32(output.attribute.means);
    expect([...centroidWords.slice(0, 9)]).toEqual(
      extremeWords.flatMap(word => [word, word, word])
    );
    const extremeAttributeWordCount = extremeWords.length * attributeComponents;
    expect([...attributeWords.slice(0, extremeAttributeWordCount)]).toEqual(
      extremeWords.flatMap(word => Array<number>(attributeComponents).fill(word))
    );

    // Run the previous expressions for each merge from the same zero-initialized state.
    const legacyInitial = columns('legacy-initial');
    const legacyIntermediate = columns('legacy-intermediate');
    const legacyOutput = columns('legacy-output');
    for (const [partIndex, part] of parts.entries()) {
      const first = partIndex === 0 ? legacyInitial : legacyIntermediate;
      const next = partIndex === 0 ? legacyIntermediate : legacyOutput;
      executeCommandNodesOnCPU(
        [
          ...getPointCloudRuntimeKernelNodes(graph, {
            id: `legacy-centroid-${partIndex}`,
            length: cases.length,
            inputs: {
              firstMeans: first.centroids,
              secondMeans: part.centroids,
              firstCounts: first.counts,
              secondCounts: part.counts
            },
            outputs: {nextMeans: next.centroids},
            body: 'let first=f32(readFirstCounts(index));let second=f32(readSecondCounts(index));var mean=readFirstMeans(index);if(second>0.0){mean=mean*(first/(first+second))+readSecondMeans(index)*(second/(first+second));}writeNextMeans(index,mean);'
          }),
          ...getPointCloudRuntimeKernelNodes(graph, {
            id: `legacy-attribute-${partIndex}`,
            length: cases.length,
            inputs: {
              firstMeans: flattenPointCloudAttribute(graph, first.attribute.means),
              secondMeans: flattenPointCloudAttribute(graph, part.attribute.means),
              firstCounts: first.attribute.counts,
              secondCounts: part.attribute.counts
            },
            outputs: {
              nextAttributeCount: next.attribute.counts,
              nextAttributeMean: flattenPointCloudAttribute(graph, next.attribute.means)
            },
            body: `let first=readFirstCounts(index);let second=readSecondCounts(index);var mean=${readPointCloudAttribute('FirstMeans', 'index', attributeComponents)};if(second>0u){mean=mean*(f32(first)/(f32(first)+f32(second)))+${readPointCloudAttribute('SecondMeans', 'index', attributeComponents)}*(f32(second)/(f32(first)+f32(second)));}writeNextAttributeCount(index,first+second);${writePointCloudAttribute('NextAttributeMean', 'index', 'mean', attributeComponents)}`
          })
        ],
        memory
      );
      memory.write(next.counts, memory.readUint32(part.counts));
    }
    const legacyCentroidWords = memory.readUint32(legacyOutput.centroids);
    const legacyAttributeWords = memory.readUint32(legacyOutput.attribute.means);
    expect(legacyCentroidWords[0]).toBe(0x7f800000);
    expect(legacyAttributeWords[0]).toBe(0x7f800000);
    expect(centroidWords.slice(9)).toEqual(legacyCentroidWords.slice(9));
    expect(attributeWords.slice(extremeAttributeWordCount)).toEqual(
      legacyAttributeWords.slice(extremeAttributeWordCount)
    );
    const expectedCounts = cases.map(({firstCount, secondCount}) => firstCount + secondCount);
    expect([...memory.readUint32(output.counts)]).toEqual(expectedCounts);
    // The interpreter can round a local u32 when f32() also reads it. Compare the attribute
    // count words with the unchanged legacy write under the same interpreter.
    expect(memory.readUint32(output.attribute.counts)).toEqual(
      memory.readUint32(legacyOutput.attribute.counts)
    );
    expect([...memory.readUint32(output.status)]).toEqual(cases.map(() => 0));
  } finally {
    device.destroy();
  }
});

// DPC-107: compound row and value expressions keep their meaning. Row `index + 1u` of a
// three-component attribute starts at word `(index + 1u) * 3u`; `index + 1u * 3u` would address
// `index + 3u`. The first component of `value + bias` is `(value + bias).x`, not `value + bias.x`.
it('readPointCloudAttribute and writePointCloudAttribute parenthesise compound arguments', () => {
  expect(readPointCloudAttribute('Values', 'index + 1u', 3)).toBe(
    'vec3f(readValues((index + 1u) * 3u + 0u), readValues((index + 1u) * 3u + 1u), readValues((index + 1u) * 3u + 2u))'
  );
  expect(readPointCloudAttribute('Values', 'index + 1u', 1)).toBe(
    'readValues((index + 1u) * 1u + 0u)'
  );
  expect(writePointCloudAttribute('Out', 'index + 1u', 'value + bias', 2)).toBe(
    'writeOut((index + 1u) * 2u + 0u, (value + bias).x);\nwriteOut((index + 1u) * 2u + 1u, (value + bias).y);'
  );
  expect(writePointCloudAttribute('Out', 'row', 'a * b', 1)).toBe(
    'writeOut(row * 1u + 0u, (a * b));'
  );
});

it('readPointCloudAttribute and writePointCloudAttribute leave plain identifiers unchanged', () => {
  // The text GPUPointCloudVoxelMerge emits today stays byte-identical.
  expect(readPointCloudAttribute('FirstMeans', 'index', 2)).toBe(
    'vec2f(readFirstMeans(index * 2u + 0u), readFirstMeans(index * 2u + 1u))'
  );
  expect(writePointCloudAttribute('NextAttributeMean', 'index', 'mean', 2)).toBe(
    'writeNextAttributeMean(index * 2u + 0u, mean.x);\nwriteNextAttributeMean(index * 2u + 1u, mean.y);'
  );
});
