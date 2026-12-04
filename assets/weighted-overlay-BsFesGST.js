import{g as e,l as t}from"./raster-band-utils-CSuUYOxG.js";import{r as n}from"./analysis-validation-error-CvcPbFHS.js";import{s as r}from"./raster-algebra-input-BHpCKD9G.js";import{r as i}from"./raster-storage-preflight-7PdhsIKy.js";import{d as a}from"./construction-snapshot-DoJVhTks.js";import{s as o}from"./wgsl-kernel-nodes-fscJqtt3.js";import{l as s,v as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as l,i as u,n as d,o as f,r as p,t as m}from"./raster-algebra-stack-input-BPx2k8cY.js";import{a as h,c as g,i as _,o as v,r as y,s as b,t as x}from"./raster-algebra-utils-Dg4-pR1C.js";import{a as S,r as C,t as w}from"./wgsl-common-BKrfDSni.js";import{a as T}from"./pointer-overlay-BrluZLp7.js";import{n as E}from"./define-run-CmSjKmXo.js";import{a as D,p as O}from"./inputs-whB07slW.js";import{Hs as k}from"./entry-preview-BpX85BBF.js";import{t as A}from"./bands-B1XJ904f.js";var j=8,M=8,N=2**-126;function P(e){return j+M*e}function F(r,i=new Float32Array(P(r.layers.length)),a={}){let o=P(r.layers.length);t(`getGPUWeightedOverlayParameterValues`,i,o);let s=r.noDataPolicy??`propagate`;e(`getGPUWeightedOverlayParameterValues`,`noDataPolicy`,s,[`propagate`,`ignore`]);let c=new Float32Array(o);c[0]=+!!r.normalizeWeights,c[1]=+(s===`ignore`);for(let[t,i]of r.layers.entries()){e(`getGPUWeightedOverlayParameterValues`,`layer ${t} mode`,i.mode??`linear`,[`linear`,`table`]),e(`getGPUWeightedOverlayParameterValues`,`layer ${t} closed`,i.closed??`left`,[`left`,`right`]);let r=i.mode!==`table`,o=i.inputMinimum??0,s=i.inputMaximum??1,l=i.breakCount??0;for(let[e,a]of[[`weight`,i.weight],...r?[[`inputMinimum`,o],[`inputMaximum`,s]]:[]])n(`getGPUWeightedOverlayParameterValues`,Number.isFinite(a),`layer ${t} ${e} must be finite (got ${a})`);n(`getGPUWeightedOverlayParameterValues`,Number.isSafeInteger(l)&&l>=0,`layer ${t} breakCount must be a non-negative integer (got ${l})`),n(`getGPUWeightedOverlayParameterValues`,i.mode!==`table`||a.hasTables!==!1,`layer ${t} is a table layer but has no remap tables; provide remap tables or use mode linear`);let u=j+t*M,d=Math.fround(o),f=Math.fround(s);n(`getGPUWeightedOverlayParameterValues`,!r||Number.isFinite(d)&&Number.isFinite(f)&&(o===s||Math.sign(f-d)===Math.sign(s-o)),`layer ${t} inputMinimum/inputMaximum must preserve requested order in float32 (requested [${o}, ${s}], encoded [${d}, ${f}])`);let p=r?s===o:d===f,m=Math.fround(p?0:1/(f-d));c[u]=i.weight,c[u+1]=+(i.mode===`table`),c[u+2]=!r&&!Number.isFinite(d)?0:d,c[u+3]=!r&&!Number.isFinite(m)?0:m,c[u+4]=+!!i.invert,c[u+5]=l,c[u+6]=+(i.closed===`right`),c[u+7]=+!!p,n(`getGPUWeightedOverlayParameterValues`,c.subarray(u,u+M).every(Number.isFinite)&&(!r||p||Math.abs(c[u+3])>=N),`layer ${t} weight and breakCount must be finite float32; an active unequal linear ramp requires a normal float32 reciprocal scale (absolute scale >= ${N}; got weight ${i.weight}, breakCount ${l}, scale ${c[u+3]}); use table mode for a wider ramp`)}return i.set(c),i}var I=`GPUWeightedOverlay`,L=256,R=3,z=class{id;estimatedCommandNodeCount;props;maximumBreakCount;constructor(e){this.id=e.id??`weighted-overlay`,this.props=e;let{id:t}=this,{output:n,layerCount:r,cellCount:i}=e;if(h(t,`layerCount`,r,1,16),h(t,`cellCount`,i,0,4294967295),r*i>4294967295)throw Error(`${t} layerCount * cellCount must fit in uint32`);if(b(t,e.noDataValue),f(t,e.stack,e.grid,r,i),this.estimatedCommandNodeCount=R+d(e.stack),c(t,this.estimatedCommandNodeCount),g(t,`mask`,e.mask,`uint32`,i),g(t,`parameters`,e.parameters,`float32`,P(r)),!!e.remapBreaks!=!!e.remapValues)throw Error(`${t} remapBreaks and remapValues must be provided together`);if(this.maximumBreakCount=e.remapBreaks?e.maximumBreakCount??0:0,e.remapBreaks&&(h(t,`maximumBreakCount`,this.maximumBreakCount,1,65536),g(t,`remapBreaks`,e.remapBreaks,`float32`,r*this.maximumBreakCount),g(t,`remapValues`,e.remapValues,`float32`,r*(this.maximumBreakCount+1))),!n?.score)throw Error(`${t} needs output.score`);g(t,`output.score`,n.score,`float32`,i),g(t,`output.validity`,n.validity,`uint32`,i),g(t,`output.scoreRange`,n.scoreRange,`float32`,2),_(t,{"output.score":n.score,"output.validity":n.validity,"output.scoreRange":n.scoreRange},{...m(e.stack),mask:e.mask,parameters:e.parameters,remapBreaks:e.remapBreaks,remapValues:e.remapValues})}getCommandNodes(e){let t=this.props;r(e,this.id,l(t.stack)?t.stack:[t.stack],t.grid),i(e,this.id,[t.mask,t.parameters,t.remapBreaks,t.remapValues,...s(t.output)],{"packed band stack":l(t.stack)?t.layerCount*t.cellCount*4:0,"range keys":t.output.scoreRange?8:0});let{id:n,props:c,maximumBreakCount:d}=this,{output:f,layerCount:m,cellCount:h}=c;v(n,e,[...u(c.stack),c.mask,c.parameters,c.remapBreaks,c.remapValues,f.score,f.validity,f.scoreRange]);let g=p(e,n,c.stack,c.grid,h),_=[...g.nodes],b=f.scoreRange?a(e,`${n}-range-keys`,`uint32`,2):void 0;b&&_.push(o(e,{id:`${n}-clear-range`,operation:I,variant:`clear-range`,bindings:[{name:`keys`,view:b,type:`u32`,access:`read_write`}],invocationCount:1,body:`keys[keysOffset] = 0xffffffffu;
  keys[keysOffset + 1u] = 0u;`}));let T=!!c.remapBreaks,E=[{name:`stack`,view:g.values,type:`f32`,access:`read`},...c.mask?[{name:`mask`,view:c.mask,type:`u32`,access:`read`}]:[],{name:`params`,view:c.parameters,type:`f32`,access:`read`}];return T&&E.push({name:`remapBreaks`,view:c.remapBreaks,type:`f32`,access:`read`},{name:`remapValues`,view:c.remapValues,type:`f32`,access:`read`}),E.push({name:`scoreOut`,view:f.score,type:`f32`,access:`read_write`}),f.validity&&E.push({name:`validityOut`,view:f.validity,type:`u32`,access:`read_write`}),b&&E.push({name:`rangeKeys`,view:b,type:`atomic<u32>`,access:`read_write`}),_.push(o(e,{id:`${n}-score`,operation:I,variant:`score`,bindings:E,invocationCount:h,guardIndex:!b,workgroupSize:b?L:void 0,declarations:`const LAYER_COUNT: u32 = ${m}u;
const CELL_COUNT: u32 = ${h}u;
const MAXIMUM_BREAK_COUNT: u32 = ${d}u;
${b?`var<workgroup> tileMinimum: array<u32, ${L}>;
var<workgroup> tileMaximum: array<u32, ${L}>;`:``}
${y(l(c.stack)?void 0:c.noDataValue)}
${T?x(`countBreaksBelow`,`remapBreaks`):``}
${S}`,body:`${b?`var minimumKey = 0xffffffffu;
  var maximumKey = 0u;
  if (index < CELL_COUNT) {`:``}
  let normalizeWeights = params[paramsOffset] != 0.0;
  let ignoreNoData = params[paramsOffset + 1u] != 0.0;
  var sum = 0.0;
  var weightSum = 0.0;
  var usedCount = 0u;
  var isDefined = true;
  for (var layer = 0u; layer < LAYER_COUNT; layer++) {
    let base = paramsOffset + 8u + layer * 8u;
    let weight = params[base];
    let value = stack[stackOffset + layer * CELL_COUNT + index];
    if (isNoDataValue(value)) {
      if (!ignoreNoData) {
        isDefined = false;
      }
      continue;
    }
    var remapped = 0.0;
    if (params[base + 1u] == 0.0) {
      let inputMinimum = params[base + 2u];
      if (params[base + 7u] != 0.0) {
        remapped = select(0.0, 1.0, value >= inputMinimum);
      } else {
        remapped = clamp((value - inputMinimum) * params[base + 3u], 0.0, 1.0);
      }
      if (params[base + 4u] != 0.0) {
        remapped = 1.0 - remapped;
      }
    } else {
      ${T?`let breakCountValue = params[base + 5u];
      let breakCount = min(u32(clamp(select(0.0, breakCountValue, isFiniteValue(breakCountValue)), 0.0, 4294967040.0)), MAXIMUM_BREAK_COUNT);
      let classIndex = countBreaksBelow(layer * MAXIMUM_BREAK_COUNT, breakCount, value, params[base + 6u] != 0.0);
      remapped = remapValues[remapValuesOffset + layer * (MAXIMUM_BREAK_COUNT + 1u) + classIndex];`:`remapped = getNaN();`}
    }
    if (isNaNValue(remapped)) {
      // Restricted class: the cell is excluded whatever the nodata policy.
      isDefined = false;
    }
    sum = sum + weight * remapped;
    weightSum = weightSum + abs(weight);
    usedCount = usedCount + 1u;
  }
  isDefined = isDefined && usedCount > 0u${c.mask?` && mask[maskOffset + index] != 0u`:``};
  var score = sum;
  if (normalizeWeights) {
    isDefined = isDefined && weightSum > 0.0;
    score = sum / weightSum;
  }
  score = select(getNaN(), score, isDefined && !isNaNValue(score));
  let isScoreDefined = !isNaNValue(score);
  scoreOut[scoreOutOffset + index] = score;
  ${f.validity?`validityOut[validityOutOffset + index] = select(0u, 1u, isScoreDefined);`:``}
  ${b?`if (isScoreDefined) {
    let key = getOrderedKey(score);
    minimumKey = key;
    maximumKey = key;
  }
  }
  // Combine the workgroup's keys in a tree; one pair of global atomics per workgroup, not per cell.
  tileMinimum[localInvocationIndex] = minimumKey;
  tileMaximum[localInvocationIndex] = maximumKey;
  workgroupBarrier();
  for (var stride = ${L/2}u; stride > 0u; stride = stride >> 1u) {
    if (localInvocationIndex < stride) {
      tileMinimum[localInvocationIndex] = min(tileMinimum[localInvocationIndex], tileMinimum[localInvocationIndex + stride]);
      tileMaximum[localInvocationIndex] = max(tileMaximum[localInvocationIndex], tileMaximum[localInvocationIndex + stride]);
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u && tileMinimum[0] <= tileMaximum[0]) {
    atomicMin(&rangeKeys[rangeKeysOffset], tileMinimum[0]);
    atomicMax(&rangeKeys[rangeKeysOffset + 1u], tileMaximum[0]);
  }`:``}`})),b&&f.scoreRange&&_.push(o(e,{id:`${n}-decode-range`,operation:I,variant:`decode-range`,bindings:[{name:`keys`,view:b,type:`u32`,access:`read`},{name:`rangeOut`,view:f.scoreRange,type:`f32`,access:`read_write`}],invocationCount:1,declarations:`${C}
${w}`,body:`let minimumKey = keys[keysOffset];
  let maximumKey = keys[keysOffset + 1u];
  let isEmpty = minimumKey > maximumKey;
  rangeOut[rangeOutOffset] = select(decodeOrderedKey(minimumKey), getNaN(), isEmpty);
  rangeOut[rangeOutOffset + 1u] = select(decodeOrderedKey(maximumKey), getNaN(), isEmpty);`})),_}},B=3;function V(e){let t=Float32Array.from(e).sort();return[t[Math.floor(t.length*.05)],t[Math.floor(t.length*.95)]]}var H=T(k,{kind:`pad`,hint:`weight NIR and SWIR`,x:`nirWeight`,y:`shortwaveWeight`}),U=E({parameters:k,caption:`Three layers in; the weighted suitability score out.`,createInputs:async e=>{let t=await D(e.world,O(e,65536));return{...t,spreads:[V(t.green),V(t.shortwaveInfrared),V(t.nearInfrared)]}},build(e,t){let{spreads:n}=t,r=t.values.length,i=new Float32Array(r*B);i.set(t.green,0),i.set(t.shortwaveInfrared,r),i.set(t.nearInfrared,r*2);let a=e.upload(`stack`,`float32`,i),o=e.allocate(`parameters`,`float32`,P(B)),s=e.allocate(`score`,`float32`,r);return e.graph.add(new z({stack:a.view,layerCount:B,cellCount:r,parameters:o.view,output:{score:s.view}})),{outputs:{shortwave:e.upload(`shortwave`,`float32`,t.shortwaveInfrared),score:s},update:e=>o.write(F({layers:[{weight:e.greenWeight,inputMinimum:n[0][0],inputMaximum:n[0][1]},{weight:e.shortwaveWeight,inputMinimum:n[1][0],inputMaximum:n[1][1]},{weight:e.nirWeight,inputMinimum:n[2][0],inputMaximum:n[2][1]}],normalizeWeights:e.normalizeWeights===1}))}},interaction:{...H,resolve:(e,t)=>{let n=H.resolve(e,t),r={...t.values,...n.values};return{...n,glyphs:[{shape:`crosshair`,at:[e.x,e.y]}],readout:`NIR ${r.nirWeight.toFixed(2)} | SWIR ${r.shortwaveWeight.toFixed(2)}`}}},draw:({inputs:e,outputs:t})=>[A(e,t.shortwave,{context:!0}),A(e,t.score,{ramp:`sequential`,range:[-.5,1],smoothing:!0})]});export{U as default};