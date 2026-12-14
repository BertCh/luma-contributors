// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {Buffer} from '@luma.gl/core';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {expect, it, vi} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPUHotSpotAnalysis,
  GPULocalMoran,
  GPULocalGeary
} from '../../../src/gpu-spatial-analysis/spatial-autocorrelation/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';

function setupStatusValidation(chunked: boolean) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `status-validation-${serial++}`, format, length);
  const weights = {
    offsets: view('uint32', 5),
    neighbors: view('uint32', 8),
    weights: view('float32', 8)
  };
  return {
    device,
    graph,
    view,
    weights,
    props: {
      id: 'analytic-status-validation',
      values: view('float32', 4),
      mask: view('uint32', 4),
      parameters: view('float32', 8),
      weights: chunked ? {rowCount: 4, chunks: [{rowStart: 0, rowCount: 4, weights}]} : weights,
      output: {zScores: view('float32', 4), statistic: view('float32', 4)}
    }
  };
}

for (const contributorClass of [GPULocalMoran, GPUHotSpotAnalysis, GPULocalGeary]) {
  for (const scope of ['packed', 'chunk root', 'chunk local'] as const) {
    for (const field of [
      'iterationLimitReached',
      'unresolvedCount',
      'converged',
      'requiredCount',
      'complete'
    ] as const) {
      it(`${contributorClass.name} validates ${field} on ${scope} weights`, () => {
        const {device, graph, view, weights, props} = setupStatusValidation(false);
        try {
          const evidence = view('uint32', 1);
          const status = {[field]: evidence};
          const weightedProps = {
            ...props,
            weights:
              scope === 'packed'
                ? {...weights, status}
                : {
                    rowCount: 4,
                    status: scope === 'chunk root' ? status : undefined,
                    chunks: [
                      {
                        rowStart: 0,
                        rowCount: 4,
                        weights: scope === 'chunk local' ? {...weights, status} : weights
                      }
                    ]
                  }
          };
          if (field === 'requiredCount' && contributorClass === GPULocalMoran) {
            const nodes = new contributorClass(weightedProps).getCommandNodes(graph);
            expect(
              nodes.some(node =>
                node.resources?.some(
                  resource =>
                    'buffer' in resource &&
                    resource.buffer === evidence &&
                    resource.usage === 'storage-read'
                )
              )
            ).toBe(true);
          } else {
            const path =
              scope === 'chunk local' && field !== 'complete'
                ? 'weights.chunks[0].weights.status'
                : 'weights.status';
            expect(() => new contributorClass(weightedProps)).toThrow(`${path}.${field}`);
            if (field === 'requiredCount') {
              const qualified = new contributorClass({
                ...weightedProps,
                weights: {
                  ...weightedProps.weights,
                  status: {...weightedProps.weights.status, overflow: view('uint32', 1)}
                }
              });
              expect(() => graph.add(qualified)).not.toThrow();
            }
          }
        } finally {
          device.destroy();
        }
      });
    }
  }

  it(`${contributorClass.name} rejects unwritten output status fields and reads each getter once`, () => {
    const {device, graph, view, props} = setupStatusValidation(false);
    try {
      const invalidCount = view('uint32', 1);
      const complete = view('uint32', 1);
      const readInvalidCount = vi.fn(() => invalidCount);
      const readComplete = vi.fn(() => complete);
      const readExtra = vi.fn(() => complete);
      const allowed = Object.defineProperty({}, 'invalidCount', {get: readInvalidCount}) as {
        invalidCount: GraphDataView<'uint32'>;
      };
      const inherited: typeof allowed = Object.create(
        Object.defineProperty(allowed, 'complete', {get: readComplete})
      );
      const hidden = Object.defineProperty({invalidCount}, 'diagnostic', {get: readExtra});
      const enumerable = {invalidCount, complete};
      for (const [status, field] of [
        [enumerable, 'complete'],
        [inherited, 'complete'],
        [hidden, 'diagnostic']
      ] as const) {
        expect(() => new contributorClass({...props, output: {...props.output, status}})).toThrow(
          `analytic-status-validation output.status.${field} has no writer`
        );
      }
      expect(readInvalidCount).toHaveBeenCalledTimes(1);
      expect(readComplete).toHaveBeenCalledTimes(1);
      expect(readExtra).toHaveBeenCalledTimes(1);

      const readUndefined = vi.fn(() => undefined);
      const readAllowed = vi.fn(() => invalidCount);
      const status = {
        get invalidCount() {
          return readAllowed();
        },
        get complete() {
          return readUndefined();
        }
      };
      const contributor = new contributorClass({...props, output: {...props.output, status}});
      expect(contributor.props.output.status?.invalidCount).toBe(invalidCount);
      expect(() => graph.add(contributor)).not.toThrow();
      expect(readAllowed).toHaveBeenCalledTimes(1);
      expect(readUndefined).toHaveBeenCalledTimes(1);
    } finally {
      device.destroy();
    }
  });

  it(`${contributorClass.name} accepts disjoint writable fields in one imported layout`, () => {
    const {device, graph, props} = setupStatusValidation(false);
    const storage = device.createBuffer({byteLength: 133 * 4, usage: Buffer.STORAGE});
    try {
      const packed = importGraphBuffer(graph, 'packed-writable', storage, 'float32', 133);
      const result = graph.createDataView(packed.buffer, {format: 'float32', length: 4});
      const globalStatistics = graph.createDataView(packed.buffer, {
        format: 'float32',
        length: 5,
        byteOffset: 256
      });
      const neighborCounts = graph.createDataView(packed.buffer, {
        format: 'uint32',
        length: 4,
        byteOffset: 512
      });
      const output =
        contributorClass === GPULocalGeary
          ? {statistic: result, globalStatistics}
          : {zScores: result, globalStatistics, neighborCounts};
      const contributor = new contributorClass({...props, output: {...props.output, ...output}});
      expect(() => graph.add(contributor)).not.toThrow();
    } finally {
      storage.destroy();
      device.destroy();
    }
  });

  it(`${contributorClass.name} ignores unused output fields in a shared caller configuration`, () => {
    const {device, graph, props, view} = setupStatusValidation(false);
    try {
      const result = view('float32', 4);
      // Only one spelling is a port of each class. The other is an unused extra property.
      const contributor = new contributorClass({
        ...props,
        output: {
          zScores: result,
          statistic: result,
          status: {invalidCount: view('uint32', 1), overflow: view('uint32', 1)}
        }
      });
      const records = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
      for (const record of records) {
        const reflection = new WgslReflect(record.source);
        const used = reflection.entry.compute.flatMap(entry =>
          entry.resources.map(resource => resource.name)
        );
        expect(
          [...reflection.storage, ...reflection.uniforms].map(binding => binding.name).sort(),
          record.id
        ).toEqual([...new Set(used)].sort());
      }
    } finally {
      device.destroy();
    }
  });

  for (const chunked of [false, true]) {
    it(`${contributorClass.name} rejects nonscalar invalidCount at construction and permits ${chunked ? 'chunked' : 'whole'} retry`, () => {
      const {device, graph, view, props} = setupStatusValidation(chunked);
      try {
        const invalidCount = view('uint32', 2);
        const correctedCount = graph.createDataView(invalidCount.buffer, {
          format: 'uint32',
          length: 1
        });
        const overflow = view('uint32', 1);
        const allocate = vi.spyOn(graph, 'createTransientBuffer');
        expect(
          () =>
            new contributorClass({
              ...props,
              output: {...props.output, status: {invalidCount, overflow}}
            })
        ).toThrow(/^analytic-status-validation invalidCount must contain one uint32 row$/);
        expect(allocate).not.toHaveBeenCalled();
        expect(() =>
          graph.add(
            new contributorClass({
              ...props,
              output: {...props.output, status: {invalidCount: correctedCount, overflow}}
            })
          )
        ).not.toThrow();
        expect(allocate).toHaveBeenCalled();
      } finally {
        device.destroy();
      }
    });

    for (const binding of ['invalidCount', 'overflow', 'inputOverflow'] as const) {
      it(`${contributorClass.name} preflights ${binding} before allocation and permits ${chunked ? 'chunked' : 'whole'} retry`, () => {
        const {device, graph, view, props} = setupStatusValidation(chunked);
        try {
          const storage = view('uint32', 17);
          const oversized = graph.createDataView(storage.buffer, {
            format: 'uint32',
            length: 1,
            byteOffset: 64
          });
          const corrected = graph.createDataView(storage.buffer, {
            format: 'uint32',
            length: 1,
            // An aligned binding of exactly 64 bytes remains accepted.
            byteOffset: 60
          });
          const invalidCount = view('uint32', 1);
          const overflow = view('uint32', 1);
          const inputOverflow = view('uint32', 1);
          const createContributor = (statusBinding: GraphDataView<'uint32'>) =>
            new contributorClass({
              ...props,
              weights: {
                ...props.weights,
                status: {overflow: binding === 'inputOverflow' ? statusBinding : inputOverflow}
              },
              output: {
                ...props.output,
                status: {
                  invalidCount: binding === 'invalidCount' ? statusBinding : invalidCount,
                  overflow: binding === 'overflow' ? statusBinding : overflow
                }
              }
            });
          Object.assign(device.limits, {maxStorageBufferBindingSize: 64});
          const rejected = createContributor(oversized);
          const retry = createContributor(corrected);
          const allocate = vi.spyOn(graph, 'createTransientBuffer');
          expect(() => graph.add(rejected)).toThrow(/68.*64/);
          expect(allocate).not.toHaveBeenCalled();
          expect(() => graph.add(retry)).not.toThrow();
          expect(allocate).toHaveBeenCalled();
        } finally {
          device.destroy();
        }
      });
    }
  }

  it(`${contributorClass.name} exposes optional named status within core binding limits`, () => {
    const device = createNullWebGPUDevice();
    const graph = new GPUCommandGraph(device);
    let serial = 0;
    const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
      createTransientView(graph, `analytic-status-${serial++}`, format, length);
    const props = {
      values: view('float32', 5),
      mask: view('uint32', 5),
      parameters: view('float32', 8),
      weights: {
        offsets: view('uint32', 6),
        neighbors: view('uint32', 8),
        weights: view('float32', 8)
      },
      output: {zScores: view('float32', 5), statistic: view('float32', 5)}
    };
    try {
      const plain = new contributorClass(props).getCommandNodes(graph);
      expect(plain.some(node => node.id.endsWith('-invalid-rows'))).toBe(false);
      for (const chunked of [false, true]) {
        const nodes = new contributorClass({
          ...props,
          id: `status-${chunked}`,
          weights: chunked
            ? {rowCount: 5, chunks: [{rowStart: 0, rowCount: 5, weights: props.weights}]}
            : props.weights,
          multipleTesting: 'benjamini-hochberg',
          output: {
            ...props.output,
            status: {invalidCount: view('uint32', 1), overflow: view('uint32', 1)}
          }
        }).getCommandNodes(graph);
        expect(nodes.some(node => node.id.endsWith('-invalid-rows'))).toBe(true);
        expect(nodes.some(node => node.id.endsWith('-overflow-status'))).toBe(true);
        const statusNodes = nodes.filter(
          node => node.id.endsWith('-invalid-rows') || node.id.endsWith('-overflow-status')
        );
        expect(getParsedKernelSources(statusNodes).size).toBe(2);
        for (const kernel of getGPUCommandNodeKernelSources(nodes)) {
          expect(getStorageBindingCount(kernel.source), kernel.id).toBeLessThanOrEqual(8);
        }
      }
      const invalid = view('float32', 1) as unknown as GraphDataView<'uint32'>;
      expect(
        () =>
          new contributorClass({
            ...props,
            output: {...props.output, status: {invalidCount: invalid}}
          })
      ).toThrow(/invalidCount/);
      expect(
        () =>
          new contributorClass({
            ...props,
            output: {...props.output, status: {overflow: view('uint32', 0)}}
          })
      ).toThrow(/overflow/);
      const alias = graph.createDataView(
        (contributorClass === GPULocalGeary ? props.output.statistic : props.output.zScores).buffer,
        {
          format: 'uint32',
          length: 1
        }
      );
      expect(
        () =>
          new contributorClass({...props, output: {...props.output, status: {invalidCount: alias}}})
      ).toThrow(/share buffers/);
      const shared = view('uint32', 1);
      expect(
        () =>
          new contributorClass({
            ...props,
            output: {...props.output, status: {invalidCount: shared, overflow: shared}}
          })
      ).toThrow(/share buffers/);
      const inputAlias = graph.createDataView(props.values.buffer, {format: 'uint32', length: 1});
      expect(
        () =>
          new contributorClass({
            ...props,
            output: {...props.output, status: {invalidCount: inputAlias}}
          })
      ).toThrow(/share buffers/);
      const foreignGraph = new GPUCommandGraph(device);
      const foreign = createTransientView(foreignGraph, 'foreign-status', 'uint32', 1);
      expect(() =>
        new contributorClass({
          ...props,
          output: {...props.output, status: {invalidCount: foreign}}
        }).getCommandNodes(graph)
      ).toThrow(/target graph/);
    } finally {
      device.destroy();
    }
  });
}
