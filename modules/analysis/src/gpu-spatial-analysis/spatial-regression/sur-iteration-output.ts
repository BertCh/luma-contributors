// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Capture the optional output map and iteration status without cloning the graph view. @internal */
export function snapshotSURIterationOutput<Output extends {iteration?: {status: object}}>(
  output: Output
): Output {
  return Object.freeze({
    ...output,
    ...(output.iteration
      ? {iteration: Object.freeze({status: Object.freeze({...output.iteration.status})})}
      : {})
  });
}
