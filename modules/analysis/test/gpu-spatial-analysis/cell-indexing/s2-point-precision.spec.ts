// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {CPUPointToCellOperation} from '../../../src/gpu-spatial-analysis/cell-indexing/cpu-point-to-cell-operation';
import {GPUPointToCell} from '../../../src/gpu-spatial-analysis/cell-indexing/gpu-point-to-cell';
import {
  GPUPointToCellOperation,
  type PointToCellOperationProps
} from '../../../src/gpu-spatial-analysis/cell-indexing/gpu-point-to-cell-operation';
import {
  createInputBuffer,
  createOutputBuffer,
  createVectorView,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph, type OperationGraphProps} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  getS2PointPrecisionCutoffFixture,
  getS2PointPrecisionFaceFixture,
  getS2PointPrecisionFixture,
  S2_POINT_PRECISION_LEVELS
} from './s2-point-precision-fixture';

it.each(
  S2_POINT_PRECISION_LEVELS
)('matches CPU keys, validity and unresolved count at S2 level %i', async resolution => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = getS2PointPrecisionFixture(resolution);
  const props: PointToCellOperationProps = {
    family: 's2',
    resolution,
    precision: 'double-single',
    longitudePolicy: resolution === 30 ? 'wrap' : 'family-default',
    rowCount: fixture.mask.length,
    positions: 'positions',
    mask: 'mask',
    output: {cells: 'cells', validity: 'validity', status: {unresolvedCount: 'unresolved'}}
  };
  const inputs: OperationGraphProps['inputs'] = {
    positions: {format: 'float32x2', values: fixture.positions},
    mask: {format: 'uint32', values: fixture.mask}
  };
  const expected = {
    cells: fixture.cells,
    validity: fixture.validity,
    unresolved: Uint32Array.of(fixture.unresolvedCount)
  };
  for (const Operation of [GPUPointToCellOperation, CPUPointToCellOperation]) {
    const result = await runOperationGraph(device, {
      inputs,
      operations: [new Operation(props)],
      outputs: ['cells', 'validity', 'unresolved']
    });
    expect(result).toEqual(expected);
  }
}, 180_000);

it.each([
  {resolution: 26, fixture: getS2PointPrecisionFaceFixture()},
  {resolution: 30, fixture: getS2PointPrecisionCutoffFixture()}
])('matches literal S2 edge and face keys in both operations at level $resolution', async ({
  resolution,
  fixture
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const Operation of [GPUPointToCellOperation, CPUPointToCellOperation]) {
    const result = await runOperationGraph(device, {
      inputs: {positions: {format: 'float32x2', values: fixture.positions}},
      operations: [
        new Operation({
          family: 's2',
          precision: 'double-single',
          resolution,
          rowCount: fixture.validity.length,
          positions: 'positions',
          output: {cells: 'cells', validity: 'validity', status: {unresolvedCount: 'unresolved'}}
        })
      ],
      outputs: ['cells', 'validity', 'unresolved']
    });
    expect(result).toEqual({
      cells: fixture.cells,
      validity: fixture.validity,
      unresolved: Uint32Array.of(fixture.unresolvedCount)
    });
  }
}, 180_000);

it('recomputes the unresolved count across offset chunks sharing its output buffer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = getS2PointPrecisionFixture(30);
  const rowCount = fixture.mask.length;
  const graph = new GPUCommandGraph(device);
  const positions = createInputBuffer(device, fixture.positions);
  const mask = createInputBuffer(device, fixture.mask);
  const keyWordCount = rowCount * 2;
  const outputBuffer = createOutputBuffer(device, keyWordCount + 3);
  try {
    const positionView = importGraphBuffer(graph, 'positions', positions, 'float32x2', rowCount);
    const maskView = importGraphBuffer(graph, 'mask', mask, 'uint32', rowCount);
    const cellView = importGraphBuffer(
      graph,
      'cells-and-count',
      outputBuffer,
      'uint32x2',
      rowCount
    );
    const slices = [
      [0, 8],
      [8, 0],
      [8, rowCount - 8]
    ];
    graph.add(
      new GPUPointToCell({
        family: 's2',
        resolution: 30,
        precision: 'double-single',
        positions: createVectorView(
          'position-chunks',
          'float32x2',
          slices.map(([start, length]) =>
            graph.createDataView(positionView.buffer, {
              format: 'float32x2',
              length,
              byteOffset: start * 8
            })
          )
        ),
        mask: createVectorView(
          'mask-chunks',
          'uint32',
          slices.map(([start, length]) =>
            graph.createDataView(maskView.buffer, {format: 'uint32', length, byteOffset: start * 4})
          )
        ),
        output: {
          cells: createVectorView(
            'cell-chunks',
            'uint32x2',
            slices.map(([start, length]) =>
              graph.createDataView(cellView.buffer, {
                format: 'uint32x2',
                length,
                byteOffset: start * 8
              })
            )
          ),
          status: {
            unresolvedCount: graph.createDataView(cellView.buffer, {
              format: 'uint32',
              length: 1,
              byteOffset: (keyWordCount + 1) * 4
            })
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      outputBuffer.write(Uint32Array.of(19, 99, 23), keyWordCount * 4);
      submitGraph(device, compiled, undefined);
      expect(await readUint32(outputBuffer)).toEqual([
        ...fixture.cells,
        19,
        fixture.unresolvedCount,
        23
      ]);

      mask.write(new Uint32Array(rowCount));
      submitGraph(device, compiled, undefined);
      expect(await readUint32(outputBuffer)).toEqual([...Array(keyWordCount).fill(0), 19, 0, 23]);
    } finally {
      compiled.destroy();
    }
  } finally {
    positions.destroy();
    mask.destroy();
    outputBuffer.destroy();
  }
}, 180_000);

it('publishes zero unresolved rows from both empty named operations', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const props: PointToCellOperationProps = {
    family: 's2',
    precision: 'double-single',
    resolution: 30,
    rowCount: 0,
    positions: 'positions',
    output: {cells: 'cells', validity: 'validity', status: {unresolvedCount: 'unresolved'}}
  };
  for (const Operation of [GPUPointToCellOperation, CPUPointToCellOperation]) {
    const result = await runOperationGraph(device, {
      inputs: {positions: {format: 'float32x2', values: new Float32Array()}},
      operations: [new Operation(props)],
      outputs: ['cells', 'validity', 'unresolved']
    });
    expect(result).toEqual({
      cells: new Uint32Array(),
      validity: new Uint32Array(),
      unresolved: Uint32Array.of(0)
    });
  }

  const graph = new GPUCommandGraph(device);
  const countBuffer = createOutputBuffer(device, 3);
  const operation = new GPUPointToCellOperation(props);
  try {
    const positions = createTransientView(graph, 'empty-positions', 'float32x2', 0);
    const backing = importGraphBuffer(graph, 'count-buffer', countBuffer, 'uint32', 3);
    const unresolvedCount = graph.createDataView(backing.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    graph.add(
      operation.createContributor(port => {
        if (port === 'positions') return positions as never;
        if (port === 'unresolvedCount') return unresolvedCount as never;
        throw new Error(`Unexpected empty GPU point-to-cell port ${port}`);
      })
    );
    const compiled = graph.compile();
    try {
      countBuffer.write(Uint32Array.of(19, 99, 23));
      submitGraph(device, compiled, undefined);
      expect(await readUint32(countBuffer)).toEqual([19, 0, 23]);
    } finally {
      compiled.destroy();
    }
  } finally {
    operation.destroy();
    countBuffer.destroy();
  }
});

it('keeps legacy float32 words and indexes the off-centre row with or without the status port', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // Fixture row 3 has IJ offsets (+1.25, +1.5) from the face centre before flooring.
  const offCentre = getS2PointPrecisionFixture(30).positions.slice(6, 8);
  const props: PointToCellOperationProps = {
    family: 's2',
    resolution: 30,
    rowCount: 4,
    positions: 'positions',
    mask: 'mask',
    output: {cells: 'cells', validity: 'validity'}
  };
  for (const precision of [undefined, 'float32'] as const) {
    const result = await runOperationGraph(device, {
      inputs: {
        positions: {format: 'float32x2', values: Float32Array.of(0, 0, ...offCentre, 0, 0, NaN, 0)},
        mask: {format: 'uint32', values: Uint32Array.of(1, 1, 0, 1)}
      },
      operations: [new GPUPointToCellOperation({...props, precision})],
      outputs: ['cells', 'validity']
    });
    // Both valid rows round to the central IJ in float32. Face 0, first digit 2, later digits 0.
    expect(result).toEqual({
      cells: Uint32Array.of(1, 0x10000000, 1, 0x10000000, 0, 0, 0, 0),
      validity: Uint32Array.of(1, 1, 0, 0)
    });
  }
  for (const status of [undefined, {unresolvedCount: 'unresolved'}]) {
    const result = await runOperationGraph(device, {
      inputs: {positions: {format: 'float32x2', values: offCentre}},
      operations: [
        new GPUPointToCellOperation({
          ...props,
          precision: 'double-single',
          rowCount: 1,
          mask: undefined,
          output: {...props.output, status}
        })
      ],
      outputs: status ? ['cells', 'validity', 'unresolved'] : ['cells', 'validity']
    });
    // The retained IJ offsets change the last Hilbert digit from 0 to 2.
    expect(result).toEqual({
      cells: Uint32Array.of(5, 0x10000000),
      validity: Uint32Array.of(1),
      ...(status ? {unresolved: Uint32Array.of(0)} : {})
    });
  }
}, 180_000);
