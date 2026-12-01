// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {BarChartData} from '../chart-types';
import {formatInteger, sliceSections} from './b9-shared';

export const NO_BAND = 0xffffffff;

const INCOMPLETE_SEARCH = 'Incomplete search';

type CatchmentSummaryBuffers<SourceBuffer> = {
  bandKeys: SourceBuffer;
  bandCounts: SourceBuffer;
  bandCount: SourceBuffer;
  bandOverflow: SourceBuffer;
  bandSums: SourceBuffer;
  triangleCount: SourceBuffer;
  triangleOverflow: SourceBuffer;
  tableCount: SourceBuffer;
  outlineCount: SourceBuffer;
  outlineOverflow: SourceBuffer;
  ringCount: SourceBuffer;
  ringOverflow: SourceBuffer;
  serviceAreaConverged: SourceBuffer;
};

/** Defines the ordered readback and decodes the concatenated source buffers. */
export function createCatchmentSummary<SourceBuffer>(
  buffers: CatchmentSummaryBuffers<SourceBuffer>,
  bandTableCapacity: number,
  fixedBreakMinutes: readonly number[],
  totalPopulation: number,
  totalTracts: number
) {
  const sources = [
    {buffer: buffers.bandKeys, size: bandTableCapacity * 4},
    {buffer: buffers.bandCounts, size: bandTableCapacity * 4},
    {buffer: buffers.bandCount, size: 4},
    {buffer: buffers.bandOverflow, size: 4},
    {buffer: buffers.bandSums, size: bandTableCapacity * 4},
    {buffer: buffers.triangleCount, size: 4},
    {buffer: buffers.triangleOverflow, size: 4},
    {buffer: buffers.tableCount, size: 4},
    {buffer: buffers.outlineCount, size: 4},
    {buffer: buffers.outlineOverflow, size: 4},
    {buffer: buffers.ringCount, size: 4},
    {buffer: buffers.ringOverflow, size: 4},
    {buffer: buffers.serviceAreaConverged, size: 4}
  ];
  const sizes = sources.map(({size}) => size);

  return {
    sources,
    decode(bytes: ArrayBuffer) {
      const [
        keyBytes,
        countBytes,
        rowCountWords,
        bandOverflowWords,
        sumBytes,
        triangleCountWords,
        triangleOverflowWords,
        tableCountWords,
        outlineCountWords,
        outlineOverflowWords,
        ringCountWords,
        ringOverflowWords,
        convergenceWords
      ] = sliceSections(bytes, sizes);
      void bandOverflowWords;
      let servedBands = INCOMPLETE_SEARCH;
      let servedWithin = INCOMPLETE_SEARCH;
      let unreachedTracts = INCOMPLETE_SEARCH;
      let bandPopulation: BarChartData | null = null;
      if (new Uint32Array(convergenceWords)[0] === 1) {
        const keys = new Uint32Array(keyBytes);
        const counts = new Uint32Array(countBytes);
        const sums = new Float32Array(sumBytes);
        const rowCount = Math.min(new Uint32Array(rowCountWords)[0], bandTableCapacity);
        const perBand = new Float32Array(fixedBreakMinutes.length);
        let unreachedCount = 0;
        for (let row = 0; row < rowCount; row++) {
          const key = keys[row];
          if (key < perBand.length) perBand[key] = sums[row];
          if (key === NO_BAND) unreachedCount = counts[row];
        }
        let cumulative = 0;
        const parts = fixedBreakMinutes.map((minutes, band) => {
          cumulative += perBand[band];
          return `${minutes % 1 === 0 ? minutes : minutes.toFixed(1)} min ${((100 * cumulative) / Math.max(totalPopulation, 1)).toFixed(0)}%`;
        });
        servedBands = parts.join(' / ');
        servedWithin = `${formatInteger(cumulative)} of ${formatInteger(totalPopulation)}`;
        unreachedTracts = `${formatInteger(unreachedCount)} of ${formatInteger(totalTracts)}`;
        bandPopulation = {
          kind: 'bars',
          values: Array.from(perBand),
          labels: fixedBreakMinutes.map(minutes => `${minutes} min`),
          highlight: [fixedBreakMinutes.length - 1]
        };
      }
      return {
        servedBands,
        servedWithin,
        unreachedTracts,
        bandPopulation,
        triangleCount: new Uint32Array(triangleCountWords)[0],
        triangleOverflow: new Uint32Array(triangleOverflowWords)[0],
        tableCount: new Uint32Array(tableCountWords)[0],
        outlineCount: new Uint32Array(outlineCountWords)[0],
        outlineOverflow: new Uint32Array(outlineOverflowWords)[0],
        ringCount: new Uint32Array(ringCountWords)[0],
        ringOverflow: new Uint32Array(ringOverflowWords)[0]
      };
    }
  };
}
