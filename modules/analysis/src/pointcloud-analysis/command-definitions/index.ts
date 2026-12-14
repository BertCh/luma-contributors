// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {defineAnalysisCommand} from '../../analysis-core/graph-support/recipe-builder';
import {addPointCloudRuleClassificationRecipe} from '../rule-classification/index';

export const gpuPointCloudRuleClassificationRecipe = defineAnalysisCommand(
  addPointCloudRuleClassificationRecipe
);
