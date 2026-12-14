// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView,
  GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import {afterAll, describe, expect, it} from 'vitest';
import {
  captureWritableStatusFields,
  isGPUStatusDestination,
  validateWritableStatusFields
} from '../../src/analysis-core/kernels/construction-snapshot';
import {validateWritableBuffersDisjointFromReadOnly} from '../../src/analysis-core/kernels/gpu-contributor-utils';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';

const SUPPORTED_FIELDS = ['count', 'overflow'] as const;

type ExampleStatus = {count?: unknown; overflow?: unknown; complete?: unknown};

describe('writable status destinations', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const view: GraphDataView = createTransientView(graph, 'complete', 'uint32', 1);
  const buffer = device.createBuffer({byteLength: 4, usage: Buffer.STORAGE});
  afterAll(() => {
    buffer.destroy();
    device.destroy();
  });

  it('captures supported own fields and rejects an own unsupported view by path', () => {
    const status: ExampleStatus = {count: 'count-view', overflow: 'overflow-view'};
    expect(captureWritableStatusFields('example', status, SUPPORTED_FIELDS)).toEqual({
      count: 'count-view',
      overflow: 'overflow-view'
    });
    expect(Object.isFrozen(captureWritableStatusFields('example', status, SUPPORTED_FIELDS))).toBe(
      true
    );
    expect(() =>
      captureWritableStatusFields(
        'example',
        {count: 'count-view', complete: view} as ExampleStatus,
        SUPPORTED_FIELDS
      )
    ).toThrow(/^example output\.status\.complete has no writer; supported fields: count, overflow/);
    expect(() =>
      validateWritableStatusFields('example', {complete: buffer}, SUPPORTED_FIELDS)
    ).toThrow(/complete has no writer/);
  });

  it('treats string resource names as destinations only for named operations', () => {
    const named = {count: 'count-resource', complete: 'certificate'} as ExampleStatus;
    expect(() => validateWritableStatusFields('example', named, SUPPORTED_FIELDS)).not.toThrow();
    expect(() =>
      captureWritableStatusFields(
        'example',
        named,
        SUPPORTED_FIELDS,
        'output.status',
        'resource-names'
      )
    ).toThrow(/output\.status\.complete has no writer/);
  });

  it('ignores plain non-view metadata on a status object', () => {
    expect(
      captureWritableStatusFields(
        'example',
        {
          count: 'count-view',
          label: 'trial status',
          complete: 1,
          notes: {kind: 'note'}
        } as ExampleStatus,
        SUPPORTED_FIELDS
      )
    ).toEqual({count: 'count-view'});
  });

  it('rejects inherited and non-enumerable destinations; ignores unsupported getters unread', () => {
    let reads = 0;
    class ClassStatus {
      count = 'count-view';
      get complete() {
        reads++;
        return view;
      }
    }
    // Round 5 lead rule: an unsupported accessor is ignored without being read, as at base.
    expect(() =>
      validateWritableStatusFields('example', new ClassStatus(), SUPPORTED_FIELDS)
    ).not.toThrow();

    const inherited = Object.create({complete: view}) as ExampleStatus;
    inherited.count = 'count-view';
    expect(() => validateWritableStatusFields('example', inherited, SUPPORTED_FIELDS)).toThrow(
      /complete has no writer/
    );

    const hidden = Object.defineProperty({count: 'count-view'}, 'complete', {
      enumerable: false,
      value: view
    });
    expect(() => validateWritableStatusFields('example', hidden, SUPPORTED_FIELDS)).toThrow(
      /complete has no writer/
    );
    expect(reads).toBe(0);
  });

  it('accepts class constructors, symbols, null prototypes and explicitly undefined fields', () => {
    class ClassStatus {
      count = 'count-view';
      [Symbol.toStringTag] = 'ClassStatus';
    }
    expect(() =>
      validateWritableStatusFields('example', new ClassStatus(), SUPPORTED_FIELDS)
    ).not.toThrow();
    const bare = Object.assign(Object.create(null) as ExampleStatus, {count: 'count-view'});
    expect(captureWritableStatusFields('example', bare, SUPPORTED_FIELDS)).toEqual({
      count: 'count-view'
    });
    expect(() =>
      validateWritableStatusFields(
        'example',
        {count: 'count-view', complete: undefined},
        SUPPORTED_FIELDS
      )
    ).not.toThrow();
  });

  it('follows property lookup: an own data field shadows an inherited destination', () => {
    // F5 review item 9: own `complete: undefined` over a prototype `complete` must not throw.
    for (const prototypeValue of ['unused', view]) {
      const shadowing = Object.create({complete: prototypeValue}) as ExampleStatus;
      shadowing.complete = undefined;
      shadowing.count = 'count-view';
      expect(() =>
        validateWritableStatusFields('example', shadowing, SUPPORTED_FIELDS)
      ).not.toThrow();
    }
  });

  it('reads each supported getter once and names a nested path', () => {
    let reads = 0;
    const status = {
      get count() {
        reads++;
        return 'count-view';
      }
    };
    expect(captureWritableStatusFields('example', status, ['count'])).toEqual({
      count: 'count-view'
    });
    expect(reads).toBe(1);
    expect(() =>
      validateWritableStatusFields(
        {id: 'layer-7', contributor: 'example'},
        {complete: view},
        ['count'],
        'output.components.status'
      )
    ).toThrow(/output\.components\.status\.complete has no writer/);
  });

  it('round 3: never reads a getter nested inside plain metadata', () => {
    let reads = 0;
    const notes = {
      get format() {
        reads++;
        throw new Error('metadata read');
      },
      get byteLength() {
        reads++;
        return 4;
      }
    };
    expect(
      captureWritableStatusFields('example', {count: 'count-view', notes} as ExampleStatus, [
        'count'
      ])
    ).toEqual({count: 'count-view'});
    expect(reads).toBe(0);
  });

  it('round 3: an inherited non-function constructor is checked like any key', () => {
    const parent = Object.create({constructor: view}) as ExampleStatus;
    parent.count = 'count-view';
    expect(() => validateWritableStatusFields('example', parent, SUPPORTED_FIELDS)).toThrow(
      /output\.status\.constructor has no writer/
    );
    class ClassStatus {
      count = 'count-view';
    }
    expect(() =>
      validateWritableStatusFields('example', new ClassStatus(), SUPPORTED_FIELDS)
    ).not.toThrow();
  });

  it('round 3: rejects a destination that a supported getter adds during capture', () => {
    const status: ExampleStatus = {
      get count() {
        (this as ExampleStatus).complete = view;
        return 'count-view';
      }
    };
    expect(() => captureWritableStatusFields('example', status, SUPPORTED_FIELDS)).toThrow(
      /output\.status\.complete (has no writer|was added or removed)/
    );
  });

  it('round 4: rejects a supported field installed by another getter during capture', () => {
    const status: ExampleStatus = {
      get count() {
        (this as ExampleStatus).overflow = view;
        return 'count-view';
      }
    };
    expect(() => captureWritableStatusFields('example', status, SUPPORTED_FIELDS)).toThrow(
      /output\.status\.overflow was added or removed while output\.status was being read/
    );
  });

  it('round 4: classifies GPU views and buffers as destinations and everything else as metadata', () => {
    expect(
      captureWritableStatusFields(
        'example',
        {count: 'count-view', complete: {format: 'json', data: [], chunks: []}} as ExampleStatus,
        SUPPORTED_FIELDS
      )
    ).toEqual({count: 'count-view'});
    const redefined = createTransientView(graph, 'redefined', 'uint32', 1);
    Object.defineProperty(redefined, 'format', {get: () => 'uint32'});
    const proxied = new Proxy(view, {
      getOwnPropertyDescriptor: () => ({value: 'label', configurable: true, enumerable: true})
    });
    const vector = new GraphVectorView({
      id: 'vector',
      name: 'vector',
      format: 'uint32',
      length: 1,
      valueLength: 1,
      stride: 1,
      byteStride: 4,
      rowByteLength: 4,
      data: [view]
    });
    for (const complete of [view, redefined, proxied, vector, buffer]) {
      expect(() => validateWritableStatusFields('example', {complete}, SUPPORTED_FIELDS)).toThrow(
        /complete has no writer/
      );
    }
  });

  it('round 5: CPU attachments and JSON vector-shaped records are metadata', () => {
    const attachment = {format: 'png', byteOffset: 0, buffer: new ArrayBuffer(32)};
    const manifest = {id: 'images', name: 'photos', format: 'png', data: [], chunks: []};
    let elementReads = 0;
    const lazyRows: unknown[] = [];
    Object.defineProperty(lazyRows, 0, {
      enumerable: true,
      get() {
        elementReads++;
        throw new Error('metadata rows unavailable');
      }
    });
    const lazy = {id: 'rows', name: 'rows', format: 'json', data: lazyRows, chunks: []};
    for (const notes of [attachment, manifest, lazy]) {
      expect(isGPUStatusDestination(notes)).toBe(false);
      expect(
        captureWritableStatusFields(
          'example',
          {count: 'count-view', notes} as ExampleStatus,
          SUPPORTED_FIELDS
        )
      ).toEqual({count: 'count-view'});
    }
    expect(elementReads).toBe(0);
    expect(isGPUStatusDestination(view)).toBe(true);
    expect(isGPUStatusDestination(buffer)).toBe(true);
    expect(isGPUStatusDestination({format: 'uint32', byteOffset: 0, buffer})).toBe(true);
    expect(isGPUStatusDestination({format: 'uint32', byteOffset: 0, buffer: view.buffer})).toBe(
      true
    );
  });

  it('round 5: constant metadata getters and memoizing getters are accepted', () => {
    let labelReads = 0;
    const labelled = {
      count: 'count-view',
      get label() {
        labelReads++;
        return 'trial';
      }
    } as ExampleStatus;
    expect(captureWritableStatusFields('example', labelled, SUPPORTED_FIELDS)).toEqual({
      count: 'count-view'
    });
    expect(labelReads).toBe(0);
    let countReads = 0;
    const memoizing = {
      get count() {
        countReads++;
        (this as Record<string, unknown>)['cache'] = {hits: 1};
        return view;
      }
    } as ExampleStatus;
    expect(captureWritableStatusFields('example', memoizing, SUPPORTED_FIELDS)).toEqual({
      count: view
    });
    expect(countReads).toBe(1);
  });

  it('sees enumerable views added to Object.prototype', () => {
    const prototype = Object.prototype as Record<string, unknown>;
    prototype['complete'] = view;
    try {
      expect(() =>
        validateWritableStatusFields('example', {count: 'count-view'}, SUPPORTED_FIELDS)
      ).toThrow(/complete has no writer/);
    } finally {
      delete prototype['complete'];
    }
  });
});

describe('read-only and writable buffer aliasing', () => {
  it('rejects one physical buffer bound read-only and writable at disjoint ranges', () => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const bufferProps = {byteLength: 1024, usage: Buffer.STORAGE | Buffer.COPY_DST};
      const shared = graph.importBuffer(
        {id: 'shared', ...bufferProps},
        device.createBuffer(bufferProps)
      );
      const positions = graph.createDataView(shared, {format: 'float32', length: 4});
      const intersects = graph.createDataView(shared, {
        format: 'uint32',
        length: 4,
        byteOffset: 256
      });
      const separate: GraphDataView = createTransientView(graph, 'separate', 'uint32', 4);

      expect(() =>
        validateWritableBuffersDisjointFromReadOnly(
          'example',
          {'output.intersects': intersects},
          {'output.positions': positions}
        )
      ).toThrow(
        /^example output\.intersects must not share a buffer with read-only output\.positions in one dispatch/
      );
      expect(() =>
        validateWritableBuffersDisjointFromReadOnly(
          'example',
          {'output.intersects': separate, 'output.unused': undefined},
          {'output.positions': positions}
        )
      ).not.toThrow();
      // Writable views may share one buffer at disjoint ranges; that is not this helper's rule.
      expect(() =>
        validateWritableBuffersDisjointFromReadOnly(
          'example',
          {'output.positions': positions, 'output.intersects': intersects},
          {}
        )
      ).not.toThrow();
    } finally {
      device.destroy();
    }
  });
});
