// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Indexed min-heap over the current spill keys. One queue entry per live cell or graph vertex. */
export class TerrainDepressionQueue {
  private readonly entries: Uint32Array;
  private readonly positions: Uint32Array;
  private count = 0;

  constructor(private readonly keys: Uint32Array) {
    this.entries = new Uint32Array(keys.length + 1);
    this.positions = new Uint32Array(keys.length);
  }

  get empty(): boolean {
    return this.count === 0;
  }

  /** The caller has set a new key or lowered an existing one. Position zero means absent. */
  pushOrDecrease(vertex: number): void {
    let position = this.positions[vertex] || ++this.count;
    while (position > 1) {
      const parent = Math.floor(position / 2);
      const parentVertex = this.entries[parent];
      if (this.keys[parentVertex] <= this.keys[vertex]) break;
      this.entries[position] = parentVertex;
      this.positions[parentVertex] = position;
      position = parent;
    }
    this.entries[position] = vertex;
    this.positions[vertex] = position;
  }

  /** Removes the minimum-key entry. The caller checks `empty` first. */
  pop(): number {
    const minimum = this.entries[1];
    const last = this.entries[this.count--];
    this.positions[minimum] = 0;
    if (this.empty) return minimum;

    let position = 1;
    while (2 * position <= this.count) {
      let child = 2 * position;
      if (
        child < this.count &&
        this.keys[this.entries[child + 1]] < this.keys[this.entries[child]]
      ) {
        child++;
      }
      const childVertex = this.entries[child];
      if (this.keys[last] <= this.keys[childVertex]) break;
      this.entries[position] = childVertex;
      this.positions[childVertex] = position;
      position = child;
    }
    this.entries[position] = last;
    this.positions[last] = position;
    return minimum;
  }
}
