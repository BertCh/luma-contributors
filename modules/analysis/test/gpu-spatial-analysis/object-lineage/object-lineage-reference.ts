// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_OBJECT_LINEAGE_EVENT as EVENT,
  GPU_OBJECT_LINEAGE_NO_ROW as NO_ROW
} from '../../../src/gpu-spatial-analysis/object-lineage/index';

export type ReferenceMetrics = readonly (readonly (readonly [number, number])[])[];
export type ReferenceLink = readonly [
  leftRow: number,
  rightRow: number,
  confidence: number,
  change?: 'move' | 'modify'
];

export function referenceLineage(
  epochs: ReferenceMetrics,
  transitions: readonly (readonly ReferenceLink[])[]
) {
  const offsets = [0];
  for (const epoch of epochs) offsets.push(offsets.at(-1)! + epoch.length);
  const objectIds = epochs[0].map((_, row) => row);
  const events: [number, number, number, number, number][] = objectIds.map(row => [
    0,
    EVENT.appear,
    NO_ROW,
    row,
    1
  ]);

  for (const [index, links] of transitions.entries()) {
    const leftStart = offsets[index];
    const rightStart = offsets[index + 1];
    const epoch = index + 1;
    const byLeft = epochs[index].map((_, row) => links.filter(link => link[0] === row));
    const byRight = epochs[epoch].map((_, row) => links.filter(link => link[1] === row));
    for (const [leftRow, outgoing] of byLeft.entries()) {
      if (outgoing.length === 0) {
        events.push([epoch, EVENT.disappear, leftStart + leftRow, NO_ROW, 1]);
      }
    }
    for (const [rightRow, incoming] of byRight.entries()) {
      const offered = incoming.filter(([leftRow]) =>
        byLeft[leftRow].every(link => link[1] >= rightRow)
      );
      objectIds.push(
        Math.min(rightStart + rightRow, ...offered.map(link => objectIds[leftStart + link[0]]))
      );
      if (incoming.length === 0) {
        events.push([epoch, EVENT.appear, NO_ROW, rightStart + rightRow, 1]);
      }
    }

    const orderedLinks = [...links].sort(
      (first, second) => first[0] - second[0] || first[1] - second[1]
    );
    for (const [leftRow, rightRow, confidence, change] of orderedLinks) {
      const publish = (kind: number) =>
        events.push([epoch, kind, leftStart + leftRow, rightStart + rightRow, confidence]);
      if (byLeft[leftRow].length > 1) publish(EVENT.split);
      if (byRight[rightRow].length > 1) publish(EVENT.merge);
      if (change) publish(EVENT[change]);
    }
  }

  const history = epochs.flatMap((metrics, epoch) =>
    metrics.map(([area, perimeter], row) => {
      const observation = offsets[epoch] + row;
      const usable =
        Number.isFinite(area) && Number.isFinite(perimeter) && area >= 0 && perimeter >= 0;
      return {
        observation,
        object: objectIds[observation],
        epoch,
        area: usable ? area : NaN,
        perimeter: usable ? perimeter : NaN,
        validity: Number(usable)
      };
    })
  );
  history.sort((first, second) => first.object - second.object || first.epoch - second.epoch);
  return {objectIds, events, history};
}
