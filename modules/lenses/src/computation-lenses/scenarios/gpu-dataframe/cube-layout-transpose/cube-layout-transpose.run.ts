// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {
  createGPUComputationCaptures,
  createGPUComputationRecord,
  getGPUComputationAdapter,
  type GPUComputationRecordWithSidecars
} from '@luma-contributors/analysis/computation-record';
import {mergeGPUCoreFormulaRefsForGraphs} from '../../../../computation-views/packs/gpu-core/formulas';
import {destroyLensResources} from '../../../lens-view-snapshot';
import {assertValidLensRecord, assertValidLensSidecars} from '../../../validate-lens-record';
import {
  createDataFrameChoice,
  createDataFrameLensGraph,
  preparePairStatisticsViews
} from '../dataframe-lens-support';
import {runExample} from './cube-layout-transpose.example';
import {
  CUBE_LAYOUT_TRANSPOSE_DATASET_VERSION,
  CUBE_LAYOUT_TRANSPOSE_SCENARIO_ID
} from './cube-layout-transpose-scenario';
import {CUBE_LAYOUT_TRANSPOSE_OPERATOR} from './operator';

const CELL_COUNT = 2;
const PERIOD_COUNT = 3;
const ELEMENT_COUNT = CELL_COUNT * PERIOD_COUNT;
const MISSING_COUNT = 0xffffffff;
const UNWRITTEN_COUNT = 0x12345678;

async function recordCubeLayoutTranspose(
  device: Device,
  readback: boolean
): Promise<GPUComputationRecordWithSidecars> {
  const id = CUBE_LAYOUT_TRANSPOSE_SCENARIO_ID;
  const graph = createDataFrameLensGraph<undefined>(device, id);
  const buffers: Buffer[] = [];
  const upload = <Format extends 'uint32' | 'uint32x2'>(
    identifier: string,
    data: Uint32Array,
    format: Format
  ) => {
    const buffer = device.createBuffer({
      id: identifier,
      data,
      usage: Buffer.STORAGE | Buffer.COPY_SRC
    });
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id: identifier, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format, length: ELEMENT_COUNT});
  };

  try {
    // Cell-major input groups all three periods for North Quay, then for South Quay.
    const values = upload(
      'cellMajorValues',
      Uint32Array.of(11, 0, 13, 21, MISSING_COUNT, 23),
      'uint32'
    );
    const sourceIds = upload(
      'sourceIds',
      Uint32Array.of(701, 90, 701, 40, 701, 70, 205, 90, 205, 40, 205, 70),
      'uint32x2'
    );
    // Fixture metadata lets the datum view follow an output slot back to its input identity.
    const sourceRows = upload('sourceRows', Uint32Array.of(0, 3, 1, 4, 2, 5), 'uint32');
    // A missed write must differ even where the expected count is zero.
    const output = upload(
      'periodMajorValues',
      new Uint32Array(ELEMENT_COUNT).fill(UNWRITTEN_COUNT),
      'uint32'
    );
    await runExample(graph, {values, cellCount: CELL_COUNT, periodCount: PERIOD_COUNT, output});

    const prepared = preparePairStatisticsViews(device, graph, id, {
      cellMajorValues: {
        view: values,
        role: 'input',
        keySpace: 'cell-major',
        meaning: 'Packed counts at cell × 3 + period. The word 0xffffffff marks a missing count.'
      },
      sourceIds: {
        view: sourceIds,
        role: 'input',
        keySpace: 'cell-major',
        meaning:
          '[cell ID, period ID]. Cells: 701 North Quay, 205 South Quay. Periods: 90 Dawn, 40 Midday, 70 Dusk.'
      },
      sourceRows: {
        view: sourceRows,
        role: 'intermediate',
        keySpace: 'period-major',
        meaning: 'Cell-major input slot of each period-major output slot, supplied by the fixture.'
      },
      periodMajorValues: {
        view: output,
        role: 'output',
        keySpace: 'period-major',
        meaning:
          'Packed counts at period × 2 + cell. The word 0xffffffff still marks a missing count.'
      }
    });
    try {
      const {description} = prepared;
      const record = createGPUComputationRecord({
        id,
        adapter: getGPUComputationAdapter(device),
        domains: ['gpu-dataframe', id],
        graphs: [description],
        formulas: mergeGPUCoreFormulaRefsForGraphs(
          [description],
          [CUBE_LAYOUT_TRANSPOSE_OPERATOR.formula]
        ),
        datasetVersion: CUBE_LAYOUT_TRANSPOSE_DATASET_VERSION,
        parameters: {missingCountWord: MISSING_COUNT},
        choices: [
          createDataFrameChoice('order', 'from', 'cell-major', {
            alternatives: ['cell-major', 'period-major']
          }),
          createDataFrameChoice('order', 'cellCount', CELL_COUNT),
          createDataFrameChoice('order', 'periodCount', PERIOD_COUNT)
        ],
        axes: {
          axes: [
            {
              id: 'entity',
              label: 'Period-major output slot',
              kind: 'data',
              keySpace: 'period-major',
              size: ELEMENT_COUNT
            }
          ],
          keySpaces: [
            {
              id: 'cell-major',
              label: 'Cell-major input (North Quay, South Quay; three periods per cell)',
              indexSpace: '2d',
              shape: [PERIOD_COUNT, CELL_COUNT],
              size: ELEMENT_COUNT
            },
            {
              id: 'period-major',
              label: 'Period-major output (Dawn, Midday, Dusk; two cells per period)',
              indexSpace: '2d',
              shape: [CELL_COUNT, PERIOD_COUNT],
              size: ELEMENT_COUNT
            }
          ],
          relations: [
            {
              id: 'output-to-input-slot',
              from: 'period-major',
              to: 'cell-major',
              cardinality: '1:1',
              kind: 'buffer',
              timeDependent: false,
              ref: {layout: 'index', resource: 'sourceRows', capture: 'sourceRows'}
            }
          ]
        }
      });
      assertValidLensRecord(record);
      if (!readback) return record;
      const captures = createGPUComputationCaptures({
        runId: record.runId,
        executionId: record.executionId,
        snapshots: await prepared.read()
      });
      assertValidLensSidecars(record, {captures});
      return {...record, captures};
    } finally {
      prepared.destroy();
    }
  } finally {
    destroyLensResources(buffers);
  }
}

/** Execute the contributor and capture the input and output words in their own layouts. */
export function run(device: Device): Promise<GPUComputationRecordWithSidecars> {
  return recordCubeLayoutTranspose(device, true);
}

/** Declare the same graph and capture slots without submitting it. */
export function describeStructure(device: Device): Promise<GPUComputationRecordWithSidecars> {
  return recordCubeLayoutTranspose(device, false);
}
