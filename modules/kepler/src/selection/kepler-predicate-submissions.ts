// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {CommandEncoder, Device} from '@luma.gl/core';

type Encoding = {
  revision: number;
  /** Undefined leaves the predicates alone; -1 represents a failed, possibly partial write. */
  predicateRevision?: number;
};

/** Tracks queue order for masks shared by independent encoders. */
export class KeplerPredicateSubmissions {
  private readonly encodings = new WeakMap<CommandEncoder, Encoding>();
  private readonly pendingWriters = new Map<number, number>();
  private submittedRevision = -1;
  private submittedPredicateRevision = -1;
  private submission = 0;

  canReuse(revision: number): boolean {
    // A pending write of a different revision could run ahead of an encoder reusing this mask.
    return (
      this.submittedPredicateRevision === revision &&
      (this.pendingWriters.size === 0 ||
        (this.pendingWriters.size === 1 && this.pendingWriters.has(revision)))
    );
  }

  record(commandEncoder: CommandEncoder, revision: number, writesPredicates: boolean): void {
    const previous = this.take(commandEncoder);
    const predicateRevision = writesPredicates ? revision : previous?.predicateRevision;
    this.encodings.set(commandEncoder, {revision, predicateRevision});
    if (predicateRevision !== undefined) {
      const pendingCount = this.pendingWriters.get(predicateRevision) ?? 0;
      this.pendingWriters.set(predicateRevision, pendingCount + 1);
    }
  }

  acknowledgeSubmission(commandEncoder: CommandEncoder): boolean {
    const encoding = this.take(commandEncoder);
    if (!encoding) return false;
    const predicateRevision = encoding.predicateRevision ?? this.submittedPredicateRevision;
    // Keep the token across equivalent replays, but change it when a stale writer or repair runs.
    if (
      encoding.revision !== this.submittedRevision ||
      predicateRevision !== this.submittedPredicateRevision
    )
      this.submission++;
    this.submittedPredicateRevision = predicateRevision;
    this.submittedRevision = encoding.revision;
    return true;
  }

  discard(commandEncoder?: CommandEncoder): void {
    if (!commandEncoder)
      throw new Error('Submission-aware discardEncoding requires the command encoder');
    this.take(commandEncoder);
  }

  /** Owns the encoder so a cache hit cannot be delayed past a later mask write. */
  submitFrame(
    device: Device,
    encode: (commandEncoder: CommandEncoder) => number,
    isCurrent: (revision: number) => boolean,
    encodeDependent?: (commandEncoder: CommandEncoder) => void
  ): number {
    const commandEncoder = device.createCommandEncoder();
    try {
      const revision = encode(commandEncoder);
      encodeDependent?.(commandEncoder);
      const encoding = this.encodings.get(commandEncoder);
      if (
        device.isLost ||
        !isCurrent(revision) ||
        encoding?.revision !== revision ||
        (encoding.predicateRevision !== revision && !this.canReuse(revision))
      )
        throw new Error('Submission-aware frame became stale before submission');
      device.submit(commandEncoder.finish());
      this.acknowledgeSubmission(commandEncoder);
      return revision;
    } finally {
      this.discard(commandEncoder);
      commandEncoder.destroy();
    }
  }

  isSubmitted(revision: number): boolean {
    return this.submittedRevision === revision && this.submittedPredicateRevision === revision;
  }

  getSubmission(revision: number): number | null {
    return this.isSubmitted(revision) ? this.submission : null;
  }

  private take(commandEncoder: CommandEncoder): Encoding | undefined {
    const encoding = this.encodings.get(commandEncoder);
    if (!encoding) return undefined;
    this.encodings.delete(commandEncoder);
    if (encoding.predicateRevision !== undefined) {
      const count = this.pendingWriters.get(encoding.predicateRevision)!;
      if (count === 1) this.pendingWriters.delete(encoding.predicateRevision);
      else this.pendingWriters.set(encoding.predicateRevision, count - 1);
    }
    return encoding;
  }
}
