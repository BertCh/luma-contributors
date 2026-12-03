// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {LoadedDataset} from '../../data/catalog';
import {getProjectedGrid} from '../../data/remote/sentinel';

/** Checks the georeferenced Greenville teaching raster has its own 60 m grid. */
export function selectSpectralFocus(dataset: LoadedDataset) {
  const {width, height} = getProjectedGrid(dataset.manifest);
  return {
    width,
    height,
    crop<ValueArray extends Float32Array | Uint8Array>(values: ValueArray): ValueArray {
      if (values.length !== width * height) {
        throw new Error('Dixie spectral band and mask grids must have the same extent');
      }
      return values;
    }
  };
}

/** Reports display reconstruction of the second acquisition after the catalog loads the first. */
export function spectralLoadProgress(setStatus: (message: string) => void) {
  return (loaded: number, total: number | null): void => {
    if (total && loaded < total) {
      setStatus(`Loading September spectral data · ${Math.floor((100 * loaded) / total)}%`);
    }
  };
}
