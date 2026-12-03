// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Registers every lens scenario (side-effect imports). Append-only: one line per entry.
// The array result view and shared core formulas that most scenarios render with.
import '../../computation-views/packs/gpu-core/index';
import './gpu-spatial-analysis/index';
import './gpu-network/index';
import './gpu-terrain/index';
import './gpu-raster/index';
import './gpu-dataframe/index';
import './splat-analysis/index';

export {getSplatViewPack, SPLAT_COMPUTATION_PACK_ID} from './splat-analysis/index';
export {
  SPLAT_COLLISION_QUERY_SCENARIO_ID,
  SPLAT_RELIGHT_SCENARIO_ID,
  SPLAT_TRAINING_REFUSAL_SCENARIO_ID,
  SPLAT_TRAINING_STEP_SCENARIO_ID,
  SPLAT_WALKABLE_SURFACE_SCENARIO_ID
} from './splat-analysis/index';
