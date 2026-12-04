// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type * as DisplayDelivery from '../src/data/remote/display-delivery.js';
import type * as DisplayPreviewSource from '../src/data/remote/display-preview-source.js';
import type {RemoteRecipeModule} from '../src/data/remote/recipes/index.js';

type PreparedAsset = {bytes: number; sha256: string};
type SentinelDisplayDelivery = {directory: string; assets: Record<string, PreparedAsset>};
type SentinelDisplayRecipes = typeof DisplayDelivery & Partial<typeof DisplayPreviewSource> & {
  rebuildRecipe: RemoteRecipeModule;
};

/** Compile and load the display recipe bundle for the given dataset. */
export function loadSentinelDisplayRecipe(dataset: string): Promise<{
  recipes: SentinelDisplayRecipes;
  contents: Uint8Array;
}>;

/** Builds or verifies the display downloads in the showcase display cache. */
export function prepareSentinelDisplay(options?: {
  datasets?: readonly string[];
  onDatasetError?: (dataset: string, error: Error) => void;
}): Promise<Record<string, SentinelDisplayDelivery>>;

export function readPreparedAsset(
  directory: string,
  route: string,
  expected: PreparedAsset
): Promise<Uint8Array>;
