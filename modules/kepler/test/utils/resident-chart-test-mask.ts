// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUVector} from '@luma.gl/graph/gpu-data';

/** Borrows the prepared uint32 chunks without transferring ownership to the mask. */
export function makeResidentChartTestMask(
  name: string,
  column: GPUVector | undefined
): GPUVector<'uint32'> {
  if (column?.format !== 'uint32') {
    throw new Error(`Expected a uint32 resident selection column named ${name}`);
  }
  const unsignedColumn = column as GPUVector<'uint32'>;
  return new GPUVector({
    name,
    type: 'data',
    format: 'uint32',
    data: unsignedColumn.data,
    ownsData: false
  });
}
