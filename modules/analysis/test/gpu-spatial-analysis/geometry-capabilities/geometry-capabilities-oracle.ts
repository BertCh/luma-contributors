// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Position = readonly [longitude: number, latitude: number];

/** Walk an unwrapped segment, clipping it to longitude strips and translating each part back. */
export function cutLinesOnCPU(lines: readonly (readonly Position[])[]) {
  const pieces: {source: number; positions: Position[]}[] = [];
  for (const [source, line] of lines.entries()) {
    let piece: Position[] | undefined;
    for (let row = 1; row < line.length; row++) {
      let [firstLongitude, firstLatitude] = line[row - 1];
      let [secondLongitude, secondLatitude] = line[row];
      if (Math.abs(firstLongitude) === 180 && Math.abs(secondLongitude) === 180) {
        firstLongitude = 180;
        secondLongitude = 180;
      }
      const delta = secondLongitude - firstLongitude;
      const unwrappedEnd = secondLongitude - (Math.abs(delta) > 180 ? 360 * Math.sign(delta) : 0);
      const segmentEnd = unwrappedEnd;
      const cuts: number[] = [firstLongitude];
      if (Math.min(firstLongitude, segmentEnd) < -180) {
        if (Math.max(firstLongitude, segmentEnd) > -180) cuts.push(-180);
      }
      if (Math.max(firstLongitude, segmentEnd) > 180) {
        if (Math.min(firstLongitude, segmentEnd) < 180) cuts.push(180);
      }
      cuts.push(segmentEnd);
      for (let interval = 1; interval < cuts.length; interval++) {
        const start = cuts[interval - 1];
        const end = cuts[interval];
        const midpoint = (start + end) / 2;
        const shift = Math.abs(midpoint) > 180 ? 360 * Math.sign(midpoint) : 0;
        const latitude = (longitude: number) =>
          firstLatitude +
          ((longitude - firstLongitude) / (segmentEnd - firstLongitude)) *
            (secondLatitude - firstLatitude);
        const first: Position = [start - shift, interval === 1 ? firstLatitude : latitude(start)];
        const last: Position = [
          end - shift,
          interval === cuts.length - 1 ? secondLatitude : latitude(end)
        ];
        const previous = piece?.at(-1);
        if (!piece || !previous || previous[0] !== first[0] || previous[1] !== first[1]) {
          piece = [first];
          pieces.push({source, positions: piece});
        }
        piece.push(last);
      }
    }
  }
  return pieces;
}

export type Rectangle = readonly [left: number, bottom: number, right: number, top: number];

export const LEFT_RECTANGLES: readonly Rectangle[] = [
  [0, 0, 10, 10],
  [1, 1, 2, 2],
  [4, 4, 5, 5]
];
export const RIGHT_RECTANGLES: readonly Rectangle[] = [[3, 3, 7, 7]];

export const CUT_LINES: readonly (readonly Position[])[] = [
  [
    [170, 0],
    [-160, 30],
    [170, 0]
  ],
  [],
  [[20, 10]],
  [
    [-170, -10],
    [180, 0],
    [-175, 10],
    [-180, 20],
    [160, 30]
  ],
  [
    [-180, 0],
    [-180, 10],
    [-170, 20]
  ],
  [
    [-180, 0],
    [0, 10]
  ]
];

/** Areal membership oracle for a known rectangular shell minus disjoint rectangular holes. */
export function rectangleMembershipOnCPU(
  shell: Rectangle,
  holes: readonly Rectangle[],
  sources: readonly Rectangle[]
): [number, number][] {
  const area = (first: Rectangle, second: Rectangle) =>
    Math.max(0, Math.min(first[2], second[2]) - Math.max(first[0], second[0])) *
    Math.max(0, Math.min(first[3], second[3]) - Math.max(first[1], second[1]));
  return sources.flatMap((source, row) =>
    area(shell, source) > holes.reduce((total, hole) => total + area(hole, source), 0)
      ? [[0, row] as [number, number]]
      : []
  );
}
