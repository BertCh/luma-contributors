// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Snapshot the declared fields of a Kepler adapter port before validating or forwarding it. */
export function captureKeplerConstructionFields<Source extends object, Key extends keyof Source>(
  source: Source,
  fields: readonly Key[]
): Readonly<Pick<Source, Key>> {
  return Object.freeze(
    Object.fromEntries(
      fields.flatMap(field => {
        const value = source[field];
        return value !== undefined || field in source ? [[field, value]] : [];
      })
    )
  ) as Readonly<Pick<Source, Key>>;
}
