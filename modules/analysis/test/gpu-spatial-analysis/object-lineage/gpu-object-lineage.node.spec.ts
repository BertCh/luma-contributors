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
  GPUObjectLineage,
  GPU_OBJECT_LINEAGE_EVENT as EVENT,
  GPU_OBJECT_LINEAGE_NO_ROW as NO_ROW
} from '../../../src/gpu-spatial-analysis/object-lineage/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {createLineageProps, LINKS, METRICS, type LineageTestView} from './object-lineage-fixture';
import {referenceLineage} from './object-lineage-reference';

function withFixture(
  check: (fixture: {
    graph: GPUCommandGraph;
    props: ReturnType<typeof createLineageProps>;
    view: LineageTestView;
  }) => void
) {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const view: LineageTestView = (name, format, length) =>
      createTransientView(graph, name, format, length);
    check({graph, view, props: createLineageProps(view, view)});
  } finally {
    device.destroy();
  }
}

describe('GPUObjectLineage', () => {
  it('keeps distinct branch IDs, uses the earliest merge identity and emits ordered events', () => {
    const {objectIds, history, events} = referenceLineage(METRICS, LINKS);
    expect(objectIds).toEqual([0, 1, 2, 3, 1, 0, 6, 7, 3, 0, 6, 3, 0, 13, 3]);
    expect(history.map(row => row.observation)).toEqual([
      0, 5, 9, 12, 1, 4, 2, 3, 8, 11, 14, 6, 10, 7, 13
    ]);
    expect(
      history.slice(0, 4).map(row => [row.object, row.epoch, row.area, row.perimeter])
    ).toEqual([
      [0, 0, 8, 12],
      [0, 1, 5, 10],
      [0, 2, 6, 10],
      [0, 3, 5, 10]
    ]);
    expect(events.slice(4)).toEqual([
      [1, EVENT.disappear, 2, NO_ROW, 1],
      [1, EVENT.appear, NO_ROW, 7, 1],
      [1, EVENT.split, 0, 5, 0.5],
      [1, EVENT.split, 0, 6, 0.375],
      [1, EVENT.move, 1, 4, 0.75],
      [1, EVENT.modify, 3, 8, 0.875],
      [2, EVENT.disappear, 7, NO_ROW, 1],
      [2, EVENT.merge, 4, 9, 0.25],
      [2, EVENT.merge, 5, 9, 0.625],
      [3, EVENT.split, 9, 12, 0.5],
      [3, EVENT.merge, 9, 12, 0.5],
      [3, EVENT.split, 9, 13, 0.375],
      [3, EVENT.merge, 10, 12, 0.25]
    ]);
  });

  it('does not bridge empty epochs or infer a disappearance after the final epoch', () => {
    const {objectIds, events, history} = referenceLineage([[[2, 6]], [], [[NaN, 6]]], [[], []]);
    expect(objectIds).toEqual([0, 1]);
    expect(events).toEqual([
      [0, EVENT.appear, NO_ROW, 0, 1],
      [1, EVENT.disappear, 0, NO_ROW, 1],
      [2, EVENT.appear, NO_ROW, 1, 1]
    ]);
    expect(history[1]).toEqual({
      object: 1,
      observation: 1,
      epoch: 2,
      area: NaN,
      perimeter: NaN,
      validity: 0
    });
  });

  it('refuses unsupported counts, ports, formats and aliased destinations by name', () => {
    withFixture(({props, view}) => {
      const {epochs, transitions, output} = props;
      expect(() => new GPUObjectLineage({...props, epochs: []})).toThrow(
        /^GPUObjectLineage epochs\.length.*\[1, 64\]/
      );
      expect(() => new GPUObjectLineage({...props, epochs: Array(65).fill(epochs[0])})).toThrow(
        /^GPUObjectLineage epochs\.length.*\[1, 64\]/
      );
      expect(() => new GPUObjectLineage({...props, transitions: []})).toThrow(
        /^GPUObjectLineage transitions\.length.*\[3, 3\]/
      );
      expect(
        () =>
          new GPUObjectLineage({
            ...props,
            epochs: [
              {
                areas: view('too-many-areas', 'float32', 262145),
                lengths: view('too-many-perimeters', 'float32', 262145)
              }
            ],
            transitions: []
          })
      ).toThrow(/^GPUObjectLineage epochs total observation count.*262144/);
      expect(
        () =>
          new GPUObjectLineage({
            ...props,
            epochs: [
              {...epochs[0], lengths: view('short-length', 'float32', 3)},
              ...epochs.slice(1)
            ]
          })
      ).toThrow(/^GPUObjectLineage epochs\[0\]\.lengths must have 4 rows/);
      expect(
        () =>
          new GPUObjectLineage({
            ...props,
            transitions: [
              {...transitions[0], parameters: view('short-params', 'float32', 1)},
              ...transitions.slice(1)
            ]
          })
      ).toThrow(/^GPUObjectLineage transitions\[0\]\.parameters must have 9 rows/);
      const {conflation} = transitions[0];
      const withConflation = (patched: typeof conflation) =>
        new GPUObjectLineage({
          ...props,
          transitions: [{...transitions[0], conflation: patched}, ...transitions.slice(1)]
        });
      expect(() =>
        withConflation({...conflation, leftRows: view('too-many-pairs', 'uint32', 262145)})
      ).toThrow(/^GPUObjectLineage transitions\[0\]\.conflation\.leftRows\.length.*262144/);
      expect(() =>
        withConflation({...conflation, rightRows: view('short-right-pairs', 'uint32', 2)})
      ).toThrow(/^GPUObjectLineage transitions\[0\]\.conflation\.rightRows must have 7 rows/);
      expect(() =>
        withConflation({
          ...conflation,
          scores: view(
            'wrong-score-format',
            'float32x2',
            7
          ) as unknown as GraphDataView<'float32x3'>
        })
      ).toThrow(
        /^GPUObjectLineage transitions\[0\]\.conflation\.scores must be packed, uint32-aligned float32x3/
      );
      expect(() =>
        withConflation({
          ...conflation,
          left: {...conflation.left, componentRows: view('short-components', 'uint32', 3)}
        })
      ).toThrow(
        /^GPUObjectLineage transitions\[0\]\.conflation\.left\.componentRows must have 4 rows/
      );
      expect(() =>
        withConflation({
          ...conflation,
          status: {...conflation.status, complete: view('bad-certificate', 'uint32', 2)}
        })
      ).toThrow(
        /^GPUObjectLineage transitions\[0\]\.conflation\.status\.complete must have 1 rows/
      );
      expect(
        () =>
          new GPUObjectLineage({
            ...props,
            output: {...output, objectIds: view('short-ids', 'uint32', 1)}
          })
      ).toThrow(/^GPUObjectLineage output\.objectIds must have 15 rows/);
      expect(
        () =>
          new GPUObjectLineage({
            ...props,
            output: {
              ...output,
              history: {...output.history, validity: view('short-validity', 'uint32', 1)}
            }
          })
      ).toThrow(/^GPUObjectLineage output\.history\.validity must have 15 rows/);
      expect(
        () =>
          new GPUObjectLineage({
            ...props,
            output: {
              ...output,
              events: {...output.events, epochs: view('too-many-events', 'uint32', 2097153)}
            }
          })
      ).toThrow(/^GPUObjectLineage output\.events\.epochs\.length.*2097152/);
      expect(
        () =>
          new GPUObjectLineage({
            ...props,
            output: {
              ...output,
              events: {...output.events, confidence: view('short-confidence', 'float32', 1)}
            }
          })
      ).toThrow(/^GPUObjectLineage output\.events\.confidence must have 24 rows/);
      expect(
        () =>
          new GPUObjectLineage({
            ...props,
            output: {...output, status: {...output.status, count: view('bad-count', 'uint32', 2)}}
          })
      ).toThrow(/^GPUObjectLineage output\.status\.count must have 1 rows/);
      const status = {...output.status, unresolvedCount: view('unsupported-status', 'uint32', 1)};
      expect(() => new GPUObjectLineage({...props, output: {...output, status}})).toThrow(
        /^GPUObjectLineage .*output\.status\.unresolvedCount/
      );
      expect(
        () =>
          new GPUObjectLineage({
            ...props,
            output: {...output, history: {...output.history, objectIds: output.objectIds}}
          })
      ).toThrow(/^GPUObjectLineage .*output\.objectIds.*output\.history\.objectIds/);
      expect(
        () =>
          new GPUObjectLineage({
            ...props,
            output: {...output, status: {...output.status, count: conflation.status.count}}
          })
      ).toThrow(
        /^GPUObjectLineage outputs must not share buffers with inputs.*output\.status\.count/
      );
    });
  });

  it('names missing arrays and nested records in constructor errors', () => {
    withFixture(({props}) => {
      const missingEpochs: Partial<typeof props> = {...props};
      delete missingEpochs.epochs;
      expect(() => new GPUObjectLineage(missingEpochs as typeof props)).toThrow(
        /^GPUObjectLineage epochs must be an array of epoch records/
      );

      const missingHistory: Partial<typeof props.output> = {...props.output};
      delete missingHistory.history;
      expect(
        () =>
          new GPUObjectLineage({
            ...props,
            output: missingHistory as typeof props.output
          })
      ).toThrow(/^GPUObjectLineage output\.history must be a record/);

      const transition = props.transitions[0];
      const missingLeft: Partial<typeof transition.conflation> = {...transition.conflation};
      delete missingLeft.left;
      expect(
        () =>
          new GPUObjectLineage({
            ...props,
            transitions: [
              {...transition, conflation: missingLeft as typeof transition.conflation},
              ...props.transitions.slice(1)
            ]
          })
      ).toThrow(/^GPUObjectLineage transitions\[0\]\.conflation\.left must be a record/);
    });
  });

  it('refuses an excessive aggregate of individually valid pair capacities', () => {
    withFixture(({props, view}) => {
      const {epochs, transitions} = props;
      const sameEpochs = Array(5).fill(epochs[0]);
      const base = transitions[0];
      const transition = {
        ...base,
        conflation: {
          ...base.conflation,
          leftRows: view('maximum-left-pairs', 'uint32', 262144),
          rightRows: view('maximum-right-pairs', 'uint32', 262144),
          scores: view('maximum-scores', 'float32x3', 262144),
          right: base.conflation.left
        }
      };
      expect(
        () =>
          new GPUObjectLineage({
            ...props,
            epochs: sameEpochs,
            transitions: Array(4).fill(transition)
          })
      ).toThrow(/^GPUObjectLineage transitions total event slot count.*1048576/);
    });
  });

  it('snapshots nested ports and declares bounded selection, inheritance and publication kernels', () => {
    withFixture(({graph, props, view}) => {
      const contributor = new GPUObjectLineage(props);
      const firstMatch = props.transitions[0].conflation.left.matchRows;
      props.transitions[0].conflation.left.matchRows = view('replacement', 'uint32', 1);
      props.output.events.eventTypes = view('replacement-event-types', 'uint32', 1);
      expect(contributor.props.transitions[0].conflation.left.matchRows).toBe(firstMatch);
      expect(contributor.props.output.events.eventTypes.length).toBe(24);

      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      const sources = getParsedKernelSources(nodes);
      for (const {id, source} of sources.configurations) {
        expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
      }
      expect(sources.get('GPUObjectLineage-epoch-1-select-pairs')).toContain(
        'if (isConflationGroupEdge(overlap))'
      );
      const metricsSource = sources.get('GPUObjectLineage-epoch-1-read-metrics');
      expect(metricsSource).toContain('var<storage, read> areas: array<u32>');
      expect(metricsSource).toContain('isFiniteNonnegativeMetric(areaBits)');
      expect(sources.get('GPUObjectLineage-epoch-2-offer-identities')).toContain('atomicMin');
      expect(sources.get('GPUObjectLineage-publish-events')).toContain('end - start == 2u');
      expect(() => contributor.getCommandNodes(new GPUCommandGraph(graph.device))).toThrow(
        /^GPUObjectLineage views must belong to the target graph/
      );
    });
  });
});
