// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type ReferencePatches = {
  rows: readonly (readonly number[])[];
  validity?: readonly number[];
  complete?: number;
};

export type ReferenceWhitening = {
  matrix: readonly (readonly number[])[];
  mean: readonly number[];
};

export type ReferenceFrame = {
  frameIndex: number | bigint;
  timestampMicroseconds?: number | bigint;
  recentFrameWindow?: number;
  insertKeyframe?: boolean;
  power?: number;
};

function normalize(vector: number[]): number[] | undefined {
  const length = Math.hypot(...vector);
  return length > 0 && Number.isFinite(length) ? vector.map(value => value / length) : undefined;
}

/** Float64 log-sum-exp oracle, independent of the GPU's scaled powers and reduction tree. */
export function computePlaceDescriptorReference(
  {rows, validity}: ReferencePatches,
  power: number,
  whitening?: ReferenceWhitening
): number[] | undefined {
  if (!Number.isFinite(power) || power < 1 || power > 16) return undefined;
  const usable = rows.filter((_, index) => !validity || validity[index] !== 0);
  if (!usable.length || usable.some(row => !row.every(Number.isFinite))) return undefined;
  const pooled = usable[0].map((_, channel) => {
    const logPowers = usable.map(row => power * Math.log(Math.max(0, row[channel])));
    const maximum = Math.max(...logPowers);
    if (maximum === -Infinity) return 0;
    const scaledSum = logPowers.reduce((sum, value) => sum + Math.exp(value - maximum), 0);
    return Math.exp((maximum + Math.log(scaledSum / usable.length)) / power);
  });
  const normalized = normalize(pooled);
  if (!whitening || !normalized) return normalized;
  const centered = normalized.map((value, channel) => value - whitening.mean[channel]);
  // Neumaier compensation preserves the small summands in the wide-gap cancellation fixture.
  return normalize(
    whitening.matrix.map(row => {
      let sum = 0;
      let error = 0;
      for (const [channel, coefficient] of row.entries()) {
        const term = coefficient * centered[channel];
        const next = sum + term;
        error += Math.abs(sum) >= Math.abs(term) ? sum - next + term : term - next + sum;
        sum = next;
      }
      return sum + error;
    })
  );
}

/** Chronological list oracle. Sorting the full eligible list is independent of GPU top-k insertion. */
export class PlaceRecognitionReference {
  private readonly keyframes: {frameIndex: bigint; descriptor: number[]}[] = [];
  private power = 0;

  constructor(
    private readonly databaseCapacity: number,
    private readonly resultCapacity: number,
    private readonly whitening?: ReferenceWhitening
  ) {}

  reset(): void {
    this.keyframes.length = 0;
  }

  seed(keyframes: readonly {frameIndex: bigint; descriptor: number[]}[], power: number): void {
    this.keyframes.splice(0, this.keyframes.length, ...keyframes);
    this.power = power;
  }

  submit(
    patches: ReferencePatches,
    {frameIndex, recentFrameWindow = 0, insertKeyframe = true, power = 3}: ReferenceFrame
  ) {
    const encodedPower = Math.fround(power);
    const currentIndex = BigInt(frameIndex);
    const descriptor = computePlaceDescriptorReference(patches, encodedPower, this.whitening);
    const newest = this.keyframes.at(-1)?.frameIndex;
    const ready = Boolean(
      descriptor &&
        (newest === undefined ||
          (encodedPower === this.power && (!insertKeyframe || currentIndex > newest)))
    );
    const complete = ready && patches.complete === 1;
    const eligible =
      ready && descriptor
        ? this.keyframes
            .filter(keyframe => currentIndex - keyframe.frameIndex > BigInt(recentFrameWindow))
            .map(keyframe => ({
              frameIndex: keyframe.frameIndex,
              similarity:
                keyframe.descriptor.reduce(
                  (dot, value, channel) => dot + value * descriptor[channel],
                  0
                ) /
                (Math.hypot(...keyframe.descriptor) * Math.hypot(...descriptor))
            }))
            .sort(
              (left, right) =>
                right.similarity - left.similarity || (left.frameIndex < right.frameIndex ? -1 : 1)
            )
        : [];
    const top = eligible.slice(0, this.resultCapacity);
    if (complete && insertKeyframe && descriptor) {
      if (this.keyframes.length === this.databaseCapacity) this.keyframes.shift();
      this.keyframes.push({frameIndex: currentIndex, descriptor});
      this.power = encodedPower;
    }
    return {
      descriptor,
      ids: top.map(match => match.frameIndex),
      similarity: Array.from(
        {length: this.resultCapacity},
        (_, index) => top[index]?.similarity ?? -Infinity
      ),
      count: top.length,
      requiredCount: eligible.length,
      overflow: Number(eligible.length > this.resultCapacity),
      complete: Number(complete)
    };
  }
}
