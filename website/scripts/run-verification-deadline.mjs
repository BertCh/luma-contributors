// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export class VerificationTimeoutError extends Error {}

/** The timer runs in Node, independently of Playwright and the renderer's event loop. */
export async function withVerificationDeadline(milliseconds, describe, work) {
  const deadline = performance.now() + milliseconds;
  const controller = new AbortController();
  const timeoutError = () =>
    new VerificationTimeoutError(`${describe()} exceeded its ${milliseconds} ms wall-clock deadline`);
  const expire = () => {
    const error = timeoutError();
    controller.abort(error);
    return error;
  };
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(expire()), milliseconds);
  });
  try {
    const result = await Promise.race([
      timeout,
      Promise.resolve().then(() => work(
        controller.signal,
        () => Math.max(0, Math.floor(deadline - performance.now()))
      ))
    ]);
    // A completed operation may have won the race before Node could dispatch the timer.
    if (performance.now() >= deadline) throw expire();
    return result;
  } catch (error) {
    if (!controller.signal.aborted && performance.now() >= deadline) throw expire();
    throw error;
  } finally {
    clearTimeout(timer);
  }
}
