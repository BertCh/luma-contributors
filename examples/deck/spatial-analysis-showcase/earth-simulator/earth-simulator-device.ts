// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';

/** Reuse the current device while usable and reacquire one on the next run after loss. */
export async function getEarthSimulatorDevice<
  SimulationDevice extends Pick<Device, 'isLost' | 'destroy'>
>(
  current: SimulationDevice | undefined,
  createDevice: () => Promise<SimulationDevice>
): Promise<SimulationDevice> {
  if (current && !current.isLost) return current;
  current?.destroy();
  return createDevice();
}
