// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUComputationCapture} from '@luma-contributors/analysis/computation-record';
import {createKeyRelationGraphFromRecord} from '../../../../computation-views/hosts/record-relations';
import type {
  ViewContext,
  ViewPackRegistration,
  ViewRegistration
} from '../../../../computation-views/registry/view-registration';
import {h, type ViewElementNode} from '../../../../computation-views/view-node';
import {
  DATUM_RECEIPT_VIEW,
  type DatumReceiptModel
} from '../../../../computation-views/views/datum-receipt';
import {
  FORMULA_CARD_VIEW,
  type FormulaCardModel
} from '../../../../computation-views/views/formula-card';
import {
  getAdapterLabel,
  getCaptureFirstKey,
  getCaptureProvenance,
  getCaptureRowCount,
  getCaptureValue,
  getDatumKeySpace,
  getPinnedEntity
} from '../../../../computation-views/views/record-queries';
import {
  CUBE_LAYOUT_TRANSPOSE_DATASET_VERSION,
  CUBE_LAYOUT_TRANSPOSE_SCENARIO_ID,
  QUAY_CELL_NAMES,
  QUAY_PERIOD_NAMES
} from './cube-layout-transpose-scenario';

function isCubeFixture({record}: ViewContext): boolean {
  return (
    record.id === CUBE_LAYOUT_TRANSPOSE_SCENARIO_ID &&
    record.datasetVersion === CUBE_LAYOUT_TRANSPOSE_DATASET_VERSION
  );
}

function getCubeCaptures({record}: ViewContext) {
  const snapshots = record.captures?.snapshots ?? [];
  const find = (name: string, keySpace: string, components: number) =>
    snapshots.find(
      capture =>
        capture.name === name &&
        capture.keySpace === keySpace &&
        capture.elementType === 'u32' &&
        (capture.components ?? 1) === components
    );
  const cellMajor = find('cellMajorValues', 'cell-major', 1);
  const periodMajor = find('periodMajorValues', 'period-major', 1);
  const sourceRows = find('sourceRows', 'period-major', 1);
  const sourceIds = find('sourceIds', 'cell-major', 2);
  const missingCountWord = record.parameters?.['missingCountWord'];
  return cellMajor && periodMajor && sourceRows && sourceIds && typeof missingCountWord === 'number'
    ? {cellMajor, periodMajor, sourceRows, sourceIds, missingCountWord}
    : undefined;
}

function readCount(capture: GPUComputationCapture, slot: number, missingCountWord: number) {
  const word = getCaptureValue(capture, slot);
  return word === missingCountWord ? undefined : word;
}

function getCubeDatum(context: ViewContext) {
  const entity = getPinnedEntity(context);
  const keySpace = getDatumKeySpace(context);
  const captures = getCubeCaptures(context);
  if (
    entity === undefined ||
    !captures ||
    (keySpace !== 'period-major' && keySpace !== 'cell-major')
  )
    return undefined;
  const otherSpace = keySpace === 'period-major' ? 'cell-major' : 'period-major';
  const mapping = createKeyRelationGraphFromRecord(context.record).mapKeys(
    [entity],
    keySpace,
    otherSpace
  );
  if (mapping.status !== 'ok' || mapping.keys.size !== 1) return undefined;
  const [otherSlot] = mapping.keys;
  const inputSlot = keySpace === 'cell-major' ? entity : otherSlot;
  const outputSlot = keySpace === 'period-major' ? entity : otherSlot;
  const {cellMajor, periodMajor, sourceIds, missingCountWord} = captures;
  const cellId = getCaptureValue(sourceIds, inputSlot);
  const periodId = sourceIds.values[(inputSlot - getCaptureFirstKey(sourceIds)) * 2 + 1];
  if (
    cellId === undefined ||
    periodId === undefined ||
    getCaptureValue(cellMajor, inputSlot) === undefined ||
    getCaptureValue(periodMajor, outputSlot) === undefined
  )
    return undefined;
  return {
    ...captures,
    entity,
    keySpace,
    inputSlot,
    outputSlot,
    cellId,
    periodId,
    input: readCount(cellMajor, inputSlot, missingCountWord),
    output: readCount(periodMajor, outputSlot, missingCountWord)
  };
}

type CubeDatum = NonNullable<ReturnType<typeof getCubeDatum>>;

function describeWorkedCopy(
  {inputSlot, outputSlot, input, output}: CubeDatum,
  fadedSymbolIds: readonly string[]
): string {
  const inputValue = input === undefined ? '\\text{missing}' : String(input);
  if (fadedSymbolIds.length === 0 && output === input) {
    return `Y[${outputSlot}]=X[${inputSlot}]=${inputValue}`;
  }
  const placeholder = '\\htmlClass{lens-formula-placeholder}{?}';
  const visibleInput = fadedSymbolIds.includes('input') ? placeholder : inputValue;
  const visibleOutput = fadedSymbolIds.includes('output')
    ? placeholder
    : (output ?? '\\text{missing}');
  return `Y[${outputSlot}]=${visibleOutput},\\quad X[${inputSlot}]=${visibleInput}`;
}

type CubeResultTable = {
  label: string;
  keySpace: string;
  provenance: ReturnType<typeof getCaptureProvenance>;
  rows: {slot: number; value: string}[];
};

function renderCubeTable(table: CubeResultTable): ViewElementNode {
  return h(
    'table',
    {class: 'cv-table', 'data-key-space': table.keySpace},
    h('caption', null, table.label),
    h(
      'thead',
      null,
      h('tr', null, h('th', {scope: 'col'}, 'Slot'), h('th', {scope: 'col'}, 'Count'))
    ),
    h(
      'tbody',
      null,
      table.rows.map(({slot, value}) => {
        const label = slot.toString();
        return h(
          'tr',
          {'data-cube-slot': slot},
          h(
            'th',
            {scope: 'row'},
            table.keySpace === 'period-major'
              ? h(
                  'button',
                  {
                    type: 'button',
                    'data-action': 'pick',
                    'data-axis': 'entity',
                    'data-key-space': table.keySpace,
                    'data-key': slot
                  },
                  label
                )
              : label
          ),
          h('td', {'data-provenance': table.provenance}, value)
        );
      })
    )
  );
}

const CUBE_RESULT_VIEW: ViewRegistration<CubeResultTable[]> = {
  id: 'cube-layout-transpose-result',
  label: 'Cube layout result',
  rung: 'result',
  recordType: 'record',
  order: 40,
  signature: {binds: [], free: ['entity'], layout: {entity: 'position'}},
  descriptor: {audience: 'public', task: 'present', interaction: 'low'},
  level: 'realized',
  grain: 'contributor',
  isActive: isCubeFixture,
  satisfies: context =>
    getCubeCaptures(context)
      ? {ok: true}
      : {ok: false, reason: 'Cube words or missing-count metadata are unavailable'},
  build(context) {
    const captures = getCubeCaptures(context);
    if (!captures)
      throw new Error('Cube result requires captured words and missing-count metadata');
    return [captures.cellMajor, captures.periodMajor].map(capture => ({
      label: capture === captures.cellMajor ? 'Cell-major input' : 'Period-major output',
      keySpace: capture === captures.cellMajor ? 'cell-major' : 'period-major',
      provenance: getCaptureProvenance(capture),
      rows: Array.from({length: getCaptureRowCount(capture)}, (_, index) => {
        const slot = getCaptureFirstKey(capture) + index;
        const count = readCount(capture, slot, captures.missingCountWord);
        return {slot, value: String(count ?? 'missing')};
      })
    }));
  },
  render: tables =>
    h('section', {class: 'lens-view lens-result-view'}, tables.map(renderCubeTable)),
  describe: (tables, context) => ({
    subject: 'Cube counts in cell-major and period-major order',
    keyNumber: {label: 'output slots', value: tables[1].rows.length},
    facts: ['Each period contains both quay cells. Missing counts remain missing.'],
    provenance: tables[1].provenance,
    adapterLabel: getAdapterLabel(context.record)
  })
};

function formatSourceName(names: Readonly<Record<number, string>>, identifier: number): string {
  const name = names[identifier];
  return name === undefined ? String(identifier) : `${name} (${identifier})`;
}

const CUBE_DATUM_VIEW: ViewRegistration<DatumReceiptModel> = {
  ...DATUM_RECEIPT_VIEW,
  id: 'cube-layout-transpose-datum',
  order: 40,
  isActive: isCubeFixture,
  satisfies: context =>
    getCubeDatum(context)
      ? {ok: true}
      : {ok: false, reason: 'Pin a cube slot with a captured source mapping'},
  build(context) {
    const datum = getCubeDatum(context);
    if (!datum) throw new Error('Cube receipt requires a captured source mapping');
    const row = (capture: GPUComputationCapture, name: string, value: number | string) => ({
      captureId: capture.id,
      name,
      value: String(value),
      stage: 'order',
      provenance: getCaptureProvenance(capture),
      provisional: false
    });
    return {
      entity: datum.entity,
      keySpace: datum.keySpace,
      keySpaceLabel: `${datum.keySpace} slot`,
      rows: [
        row(datum.sourceRows, 'Source slot', datum.inputSlot),
        row(datum.sourceIds, 'Cell', formatSourceName(QUAY_CELL_NAMES, datum.cellId)),
        row(datum.sourceIds, 'Period', formatSourceName(QUAY_PERIOD_NAMES, datum.periodId)),
        row(datum.cellMajor, 'Cell-major count', datum.input ?? 'missing'),
        row(datum.periodMajor, 'Period-major count', datum.output ?? 'missing')
      ],
      neighbourhoods: []
    };
  }
};

const CUBE_FORMULA_VIEW: ViewRegistration<FormulaCardModel> = {
  ...FORMULA_CARD_VIEW,
  id: 'cube-layout-transpose-formula',
  order: 40,
  isActive: isCubeFixture,
  build(context) {
    const model = FORMULA_CARD_VIEW.build(context);
    const datum = getCubeDatum(context);
    if (!datum) return {...model, workedTex: undefined};
    const symbols = model.symbols.map(symbol => {
      const isInput = symbol.id === 'input';
      const capture = isInput ? datum.cellMajor : datum.periodMajor;
      const value = isInput ? datum.input : datum.output;
      return {...symbol, value, captureId: capture.id, provenance: getCaptureProvenance(capture)};
    });
    const fadedSymbolIds = ['output', 'input']
      .filter(id => symbols.some(symbol => symbol.id === id && symbol.value !== undefined))
      .slice(0, model.fadeStep);
    return {
      ...model,
      symbols,
      fadedSymbolIds,
      workedTex: describeWorkedCopy(datum, fadedSymbolIds)
    };
  }
};

/** Scoped result, datum and formula views for both live and archived cube recordings. */
export const CUBE_LAYOUT_TRANSPOSE_VIEW_PACK: ViewPackRegistration = {
  id: CUBE_LAYOUT_TRANSPOSE_SCENARIO_ID,
  views: [CUBE_RESULT_VIEW, CUBE_DATUM_VIEW, CUBE_FORMULA_VIEW]
};
