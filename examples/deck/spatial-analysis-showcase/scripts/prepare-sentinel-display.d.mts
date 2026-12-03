// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type PreparedAsset = {bytes: number; sha256: string};
type SentinelDisplayDelivery = {directory: string; assets: Record<string, PreparedAsset>};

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
