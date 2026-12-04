import{l as e}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as t}from"./raster-storage-preflight-7PdhsIKy.js";import{s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as r,c as i,i as a,o,r as s,s as c}from"./raster-algebra-utils-Dg4-pR1C.js";import{a as l,i as u,o as d,r as f,s as p,t as m}from"./raster-algebra-input-BHpCKD9G.js";var h=`GPURasterConditional`,g=class{id;props;constructor(e){this.id=e.id??`raster-conditional`,this.props=e;let{id:t}=this,{cellCount:n,output:o}=e;if(r(t,`cellCount`,n,0,4294967295),c(t,e.noDataValue),!!e.mask==!!e.conditionValues)throw Error(`${t} needs exactly one of mask and conditionValues`);if(i(t,`mask`,e.mask,`uint32`,n),e.conditionValues&&d(t,`conditionValues`,e.conditionValues,e.grid,n),e.a&&d(t,`a`,e.a,e.grid,n),e.b&&d(t,`b`,e.b,e.grid,n),i(t,`parameters`,e.parameters,`float32`,8),!o?.values)throw Error(`${t} needs output.values`);i(t,`output.values`,o.values,`float32`,n),i(t,`output.conditionResult`,o.conditionResult,`uint32`,n),a(t,{"output.values":o.values,"output.conditionResult":o.conditionResult},{...m(e.conditionValues,`conditionValues`),...m(e.a,`a`),...m(e.b,`b`),mask:e.mask,parameters:e.parameters})}getCommandNodes(r){let i=this.props;p(r,this.id,[i.conditionValues,i.a,i.b],i.grid),t(r,this.id,[i.mask,i.parameters,...e(i.output)]);let{id:a,props:c}=this,{output:d}=c;o(a,r,[c.mask,...u(c.conditionValues),...u(c.a),...u(c.b),c.parameters,d.values,d.conditionResult]);let m=c.conditionValues?f(r,`${a}-condition`,c.conditionValues,c.grid):void 0,g=c.a?f(r,`${a}-a`,c.a,c.grid):void 0,_=c.b?f(r,`${a}-b`,c.b,c.grid):void 0,v=[{name:`params`,view:c.parameters,type:`f32`,access:`read`}];return c.mask&&v.push({name:`conditionMask`,view:c.mask,type:`u32`,access:`read`}),c.conditionValues&&v.push({name:`conditionValues`,view:m.values,type:`f32`,access:`read`}),c.a&&v.push({name:`aValues`,view:g.values,type:`f32`,access:`read`}),c.b&&v.push({name:`bValues`,view:_.values,type:`f32`,access:`read`}),v.push({name:`valuesOut`,view:d.values,type:`f32`,access:`read_write`}),d.conditionResult&&v.push({name:`maskOut`,view:d.conditionResult,type:`u32`,access:`read_write`}),[...m?.nodes??[],...g?.nodes??[],..._?.nodes??[],n(r,{id:`${a}-select`,operation:h,variant:`select`,bindings:v,invocationCount:c.cellCount,declarations:s(c.noDataValue),body:`var conditionDefined = true;
  var condition = false;
  ${c.mask?`condition = conditionMask[conditionMaskOffset + index] != 0u;`:`let conditionValue = conditionValues[conditionValuesOffset + index];
  conditionDefined = !${c.conditionValues&&l(c.conditionValues)?`isNaNValue`:`isNoDataValue`}(conditionValue);
  let comparison = u32(params[paramsOffset]);
  let threshold = params[paramsOffset + 1u];
  let upperThreshold = params[paramsOffset + 2u];
  switch comparison {
    case 0u: { condition = conditionValue < threshold; }
    case 1u: { condition = conditionValue <= threshold; }
    case 2u: { condition = conditionValue > threshold; }
    case 3u: { condition = conditionValue >= threshold; }
    case 4u: { condition = conditionValue == threshold; }
    case 5u: { condition = conditionValue != threshold; }
    default: { condition = conditionValue >= threshold && conditionValue <= upperThreshold; }
  }`}
  // The legacy sentinel marks bare raster cells only; each band resolves its own sentinel.
  // A per-frame constant that equals the sentinel is a value
  // (ArcGIS Con, numpy.where); a NaN constant still gives NaN through the select below.
  let aValue = ${c.a?`aValues[aValuesOffset + index]`:`params[paramsOffset + 3u]`};
  let bValue = ${c.b?`bValues[bValuesOffset + index]`:`params[paramsOffset + 4u]`};
  let aMissing = ${c.a&&!l(c.a)?`isNoDataValue(aValue)`:`isNaNValue(aValue)`};
  let bMissing = ${c.b&&!l(c.b)?`isNoDataValue(bValue)`:`isNaNValue(bValue)`};
  let chosen = select(bValue, aValue, condition);
  let isDefined = conditionDefined && !select(bMissing, aMissing, condition);
  valuesOut[valuesOutOffset + index] = select(getNaN(), chosen, isDefined);
  ${d.conditionResult?`maskOut[maskOutOffset + index] = select(0u, 1u, conditionDefined && condition);`:``}`})]}};export{g as t};