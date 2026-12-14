// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneLoader, GpuSceneParameters} from '../../../../website/src/gpu/types';

export function getCatalogSceneStartup(
  scene: GpuSceneLoader,
  parameters: GpuSceneParameters,
  initialValues?: Readonly<Record<string, number>>
) {
  if (!initialValues || !Object.keys(initialValues).length) {
    return {scene, parameters, recallsValues: false};
  }
  return {
    parameters: parameters.map(parameter => {
      const value = initialValues[parameter.id];
      return value === undefined ? parameter : {...parameter, default: value};
    }),
    recallsValues: true,
    scene: async () => {
      const loaded = await scene();
      return {
        ...loaded,
        // The canvas supplies its current parameters, including later edits on restart.
        default: (context: Parameters<typeof loaded.default>[0]) =>
          loaded.default({...context, controlsEdited: true})
      };
    }
  };
}
