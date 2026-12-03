// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Writes building-blocks.json from the archive and analysis source inventory.
// Run from website/:
//   node --experimental-strip-types src/components/meta/pages/building-blocks/generate-data.ts
//
// - Twenty rows of the time-window-filter record (every 75th of 1,500), with their recorded
//   timestamps, recorded mask and the slot each kept row has in the recorded `ids` output.
// - The recorded mask summed over 16 slices of the 1,500 rows (the leaves of the reduction figure).
// - The recorded command ids of cell aggregation, which its collapsed view model folds.
// - Per building block, recorded kernel attribution and source files that construct it.

import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {fromRecordedLensFile} from '@luma-contributors/lenses/computation-lenses/registry';
import {
  countBuildingBlockSourceFiles,
  summarizeRecordedBuildingBlocks
} from './recorded-usage.ts';

const pageDirectory = path.dirname(fileURLToPath(import.meta.url));
const repositoryDirectory = path.resolve(pageDirectory, '../../../../../..');
const recordsDirectory = path.join(repositoryDirectory, 'docs/lens-records');
const sourceDirectory = path.join(repositoryDirectory, 'modules/analysis/src');

function readRecord(scenarioId: string) {
  const text = fs.readFileSync(path.join(recordsDirectory, `${scenarioId}.json`), 'utf8');
  const envelope = fromRecordedLensFile(JSON.parse(text));
  if (envelope.scenarioId !== scenarioId)
    throw new Error(`${scenarioId}: record envelope identifies ${envelope.scenarioId}`);
  return envelope.record;
}

function getCompiledGraph(record: ReturnType<typeof readRecord>) {
  return record.graphs.find(graph => graph.form === 'compiled') ?? record.graphs[0];
}

function getCapture(record: ReturnType<typeof readRecord>, name: string): number[] {
  const capture = record.captures?.snapshots.find(snapshot => snapshot.name === name);
  if (!capture) throw new Error(`missing capture ${name}`);
  return Array.from(capture.values);
}

// Time window filter

const TOY_ROW_STRIDE = 75;
const TOY_ROW_COUNT = 20;
const REDUCTION_LEAF_COUNT = 16;

const timeWindowRecord = readRecord('gpu-dataframe.time-window-filter');
const timestamps = getCapture(timeWindowRecord, 'timestamps');
const outputMask = getCapture(timeWindowRecord, 'outputMask');
const packedRows = getCapture(timeWindowRecord, 'rows');
const [keptCount] = getCapture(timeWindowRecord, 'count');
const slotByRow = new Map<number, number>();
for (let slot = 0; slot < keptCount; slot++) slotByRow.set(packedRows[slot], slot);

const toyRows = Array.from({length: TOY_ROW_COUNT}, (_, index) => {
  const row = index * TOY_ROW_STRIDE;
  return {
    row,
    timestamp: timestamps[row],
    flag: outputMask[row] ? 1 : 0,
    // Slot of this row in the recorded, packed `rows` output; -1 when the row was not kept.
    recordedSlot: slotByRow.get(row) ?? -1
  };
});

const reductionLeaves = Array.from({length: REDUCTION_LEAF_COUNT}, (_, leaf) => {
  const begin = Math.round((leaf * outputMask.length) / REDUCTION_LEAF_COUNT);
  const end = Math.round(((leaf + 1) * outputMask.length) / REDUCTION_LEAF_COUNT);
  let kept = 0;
  for (let row = begin; row < end; row++) kept += outputMask[row] ? 1 : 0;
  return {begin, end, kept};
});

// Cell aggregation

const cellAggregationKernels = getCompiledGraph(
  readRecord('gpu-spatial-analysis.cell-aggregation')
).nodes.map(node => node.id);

function* readRecordedRuns() {
  for (const file of fs.readdirSync(recordsDirectory).sort()) {
    if (file.endsWith('.json')) yield readRecord(file.slice(0, -5));
  }
}

function* readSources(directory: string): Generator<string> {
  for (const entry of fs.readdirSync(directory, {withFileTypes: true})) {
    const entryPath = path.join(directory, entry.name);
    if (entry.isDirectory()) {
      if (entry.name !== 'test' && entry.name !== 'tests') yield* readSources(entryPath);
    } else if (/\.ts$/.test(entry.name) && !/\.(spec|test)\.ts$/.test(entry.name)) {
      yield fs.readFileSync(entryPath, 'utf8');
    }
  }
}

const output = {
  timeWindow: {
    rowCount: timestamps.length,
    keptCount,
    stride: TOY_ROW_STRIDE,
    rows: toyRows
  },
  reductionLeaves,
  cellAggregationKernels,
  blocks: {
    ...summarizeRecordedBuildingBlocks(readRecordedRuns()),
    sourceFiles: countBuildingBlockSourceFiles(readSources(sourceDirectory))
  }
};
fs.writeFileSync(path.join(pageDirectory, 'building-blocks.json'), `${JSON.stringify(output)}\n`);
process.stdout.write(`${JSON.stringify(output.blocks)}\n`);
