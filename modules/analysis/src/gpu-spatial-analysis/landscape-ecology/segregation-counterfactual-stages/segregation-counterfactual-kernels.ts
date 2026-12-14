// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {createRecipeKernelNode, getRecipeView} from '../../recipes/expansion-recipe-utils';
import type {GPUSegregationCounterfactualTablesProps} from './gpu-segregation-counterfactual-tables';
import {SEGREGATION_COUNTERFACTUAL_SCRATCH_COMPONENTS} from './segregation-counterfactual-parameters';

/** Shared WGSL for the direct recipe and the mixed-graph operation. @internal */
export function getSegregationCounterfactualNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUSegregationCounterfactualTablesProps
): GPUCommandNode<Parameters>[] {
  const {baseline, final, method, output} = props;
  const {validity} = output;
  const count = baseline.length;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const shareNormalization =
    method === 'share'
      ? `let canNormalize=correction>vec2<f32>(0.0);
let safeCorrection=select(vec2<f32>(1.0),correction,canNormalize);
`
      : '';
  for (let scenario = 0; scenario < 2; scenario++) {
    const own = scenario === 0 ? baseline : final;
    const other = scenario === 0 ? final : baseline;
    const populationOutput = scenario === 0 ? output.compositionOnly : output.spatialOnly;
    const scratch = getRecipeView(
      graph,
      `${id}-scratch-${scenario}`,
      'float32',
      SEGREGATION_COUNTERFACTUAL_SCRATCH_COMPONENTS * count
    );
    nodes.push(
      createRecipeKernelNode(graph, {
        id: `${id}-quantile-${scenario}`,
        operation: id,
        // contract-allow: single-invocation — reference rank/quantile sweep over at most 2,048 units.
        invocationCount: 1,
        workgroupSize: 2,
        declarations:
          IS_FINITE_VALUE_WGSL +
          `
fn readOwn(unit:u32)->vec2<f32>{return vec2<f32>(scratch[scratchOffset+2u*unit],scratch[scratchOffset+2u*unit+1u]);}
fn readOther(unit:u32,group:u32)->f32{return scratch[scratchOffset+${2 * count}u+2u*unit+group];}
fn writeOther(unit:u32,group:u32,value:f32){scratch[scratchOffset+${2 * count}u+2u*unit+group]=value;}
fn readMapped(unit:u32)->vec2<f32>{return vec2<f32>(scratch[scratchOffset+${4 * count}u+2u*unit],scratch[scratchOffset+${4 * count}u+2u*unit+1u]);}
`,
        bindings: [
          {name: 'own', view: own, type: 'f32', access: 'read'},
          {name: 'other', view: other, type: 'f32', access: 'read'},
          {name: 'output', view: populationOutput, type: 'f32', access: 'read_write'},
          {name: 'scratch', view: scratch, type: 'f32', access: 'read_write'},
          ...(validity
            ? [{name: 'validity', view: validity, type: 'u32', access: 'read_write'} as const]
            : [])
        ],
        body: `var ownTotal=vec2<f32>(0.0);var otherTotal=vec2<f32>(0.0);var valid=true;
for(var unit=0u;unit<${count}u;unit++){let first=vec2<f32>(own[ownOffset+2u*unit],own[ownOffset+2u*unit+1u]);let second=vec2<f32>(other[otherOffset+2u*unit],other[otherOffset+2u*unit+1u]);valid=valid&&all(first>=vec2<f32>(0.0))&&all(second>=vec2<f32>(0.0))&&isFiniteValue(first.x)&&isFiniteValue(first.y)&&isFiniteValue(second.x)&&isFiniteValue(second.y);ownTotal+=first;otherTotal+=second;}
valid=valid&&all(ownTotal>vec2<f32>(0.0))&&all(otherTotal>vec2<f32>(0.0))&&isFiniteValue(ownTotal.x)&&isFiniteValue(ownTotal.y)&&isFiniteValue(otherTotal.x)&&isFiniteValue(otherTotal.y);
for(var unit=0u;unit<${count}u;unit++){let first=vec2<f32>(own[ownOffset+2u*unit],own[ownOffset+2u*unit+1u]);let second=vec2<f32>(other[otherOffset+2u*unit],other[otherOffset+2u*unit+1u]);
${method === 'share' ? 'let firstValue=first/ownTotal;let secondValue=second/otherTotal;' : 'let firstValue=select(vec2<f32>(0.0),first/(first.x+first.y),first.x+first.y>0.0);let secondValue=select(vec2<f32>(0.0),second/(second.x+second.y),second.x+second.y>0.0);'}
scratch[scratchOffset+2u*unit]=firstValue.x;scratch[scratchOffset+2u*unit+1u]=firstValue.y;writeOther(unit,0u,secondValue.x);writeOther(unit,1u,secondValue.y);
}
for(var group=0u;group<2u;group++){for(var unit=1u;unit<${count}u;unit++){let value=readOther(unit,group);var insertion=unit;loop{if(insertion==0u||readOther(insertion-1u,group)<=value){break;}writeOther(insertion,group,readOther(insertion-1u,group));insertion--;}writeOther(insertion,group,value);}}
var correction=vec2<f32>(0.0);
for(var unit=0u;unit<${count}u;unit++){for(var group=0u;group<2u;group++){var less=0.0;var equal=0.0;let value=readOwn(unit)[group];for(var candidate=0u;candidate<${count}u;candidate++){less+=f32(readOwn(candidate)[group]<value);equal+=f32(readOwn(candidate)[group]==value);}let rank=(less+0.5*(equal+1.0))/${count}.0;let position=rank*${count - 1}.0;let lower=u32(floor(position));let upper=min(lower+1u,${count - 1}u);scratch[scratchOffset+${4 * count}u+2u*unit+group]=mix(readOther(lower,group),readOther(upper,group),fract(position));}correction+=readMapped(unit);}
let missing=bitcast<f32>(0x7fc00000u | (index & 0u));
${shareNormalization}${validity ? `var finiteResult=valid${method === 'share' ? '&&all(canNormalize)' : ''};\n` : ''}for(var unit=0u;unit<${count}u;unit++){let total=own[ownOffset+2u*unit]+own[ownOffset+2u*unit+1u];var result=readMapped(unit)*total;
${method === 'composition' ? 'result.y=total-result.x;' : method === 'share' ? 'result=select(vec2<f32>(missing),readMapped(unit)/safeCorrection*ownTotal,canNormalize);' : ''}
${validity ? 'finiteResult=finiteResult&&all(result>=vec2<f32>(0.0))&&isFiniteValue(result.x)&&isFiniteValue(result.y);\n' : ''}output[outputOffset+2u*unit]=select(missing,result.x,valid);output[outputOffset+2u*unit+1u]=select(missing,result.y,valid);}${validity ? `\nvalidity[validityOffset+${scenario}u]=u32(finiteResult);` : ''}`
      })
    );
  }
  return nodes;
}
