// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Prepares the Gridlight display rasters (all sources by default) under `<publicDirectory>/data/display`. */
export function prepareDisplayRasters(sources?: string[], publicDirectory?: string): Promise<void>;

/** Throws when the built client output lacks a display raster or holds a corrupt one. */
export function verifyDisplayRasterOutput(clientDirectory: string): Promise<void>;
