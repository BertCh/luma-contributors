// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {registerDefaultViewPack} from '../../../../computation-views/registry/default-registry';
import {registerCubeLayoutTransposeScenario} from './cube-layout-transpose-scenario';
import {CUBE_LAYOUT_TRANSPOSE_VIEW_PACK} from './cube-layout-transpose-views';

registerCubeLayoutTransposeScenario();
registerDefaultViewPack(CUBE_LAYOUT_TRANSPOSE_VIEW_PACK);
