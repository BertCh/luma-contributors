import{rt as e}from"./dist-DkmyNt-b.js";import{f as t,o as n,r}from"./analysis-validation-error-CvcPbFHS.js";import{s as i,u as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as o,g as s,m as c,n as l,t as u}from"./construction-snapshot-DoJVhTks.js";import{i as d,t as f}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{t as p}from"./gpu-reduction-3lRYdrui.js";import{t as m}from"./gpu-grid-coordinate-DwQPYH7E.js";import{C as h,F as g,_,g as v,h as y,u as b}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as x,i as S}from"./graph-chunk-dispatch-DLy3DHz3.js";import{u as C}from"./wgsl-common-BKrfDSni.js";import{a as w,c as T,i as ee,r as E,s as D}from"./fixed-point-accumulator-UHrsJ1AF.js";import{t as O}from"./rectangular-grid-coordinate-Dl_1VbQY.js";import{t as te}from"./point-density-hexagon-CrGenq4Q.js";function ne(e,t,n,r){let i=t.map((e,t)=>({...e,received:n[t],satisfied:Number.isFinite(n[t])&&(e.minimum===void 0||n[t]>=e.minimum)&&(e.maximum===void 0||n[t]<=e.maximum)}));return{route:e,feasible:i.every(e=>e.satisfied),constraints:i,accuracyImplications:r}}function k(e,t){return t.every(e=>Number.isSafeInteger(e)&&e>=0)&&t.reduce((e,t)=>e+t,0)===e}var A={coordinateSpace:null,metric:null,units:null,sphereRadius:null,ellipsoid:{semiMajorAxis:null,flattening:null},edgeModel:null,datum:null,gridFamily:null,gridResolution:null,frame:{id:null,kind:null,origin:`tuple`,crs:null,signature:null,unit:{name:null,metersPerUnit:null,degreesPerUnit:null},axisOrder:null,areaOfUse:`tuple`,anchor:null,precision:null}},j={unit:null,epoch:null,encoding:null,timeZone:null,axis:{kind:null,step:{calendarUnit:null,interval:null}}},M={width:null,height:null,affine:`tuple`,pixelInterpretation:null,coordinateReferenceSystem:{authority:null,wellKnownText:null,projectionJson:null},level:null,levelZeroOrigin:`tuple`};function N(e){return Array.isArray(e)?Object.freeze([...e]):ArrayBuffer.isView(e)?structuredClone(e):e}function P(e,t){if(!e||typeof e!=`object`)return e;let n=u(e,Object.keys(t));return Object.freeze(Object.fromEntries(Object.entries(n).map(([e,n])=>{let r=t[e];return[e,r===`tuple`?N(n):r?P(n,r):n]})))}var F=[`indexBounds`,`indexGridSize`,`bounds`,`gridSize`];function I(e){return e.length>0}function L(e,t,n,r=[]){let i={...l(e,t)};for(let[e,t]of Object.entries({grid:M,spatialContext:A,temporalContext:j}))e in i&&(i[e]=P(i[e],t));for(let e of F)e in i&&(i[e]=N(i[e]));let a=i.smoothing;if(a&&typeof a==`object`){let e={...l(a,[`kernel`,`separableKernel`,`kernelWidth`,`kernelHeight`,`strategy`])},t=e.separableKernel;t&&typeof t==`object`&&(e.separableKernel=l(t,[`horizontal`,`vertical`])),i.smoothing=Object.freeze(e)}let o=i.output;if(o&&typeof o==`object`){let e={...l(o,n)},t=e.status;I(r)&&t&&typeof t==`object`&&!y(t)&&!v(t)&&(e.status=l(t,r)),i.output=Object.freeze(e)}let s=i.studyWindow;if(s&&typeof s==`object`){let e=l(s,[`kind`,`id`,`spatialContext`,`getViews`]);i.studyWindow=Object.freeze({...e,spatialContext:P(e.spatialContext,A),getViews:typeof e.getViews==`function`?e.getViews.bind(s):e.getViews})}return Object.freeze(i)}2*Math.sin(Math.PI/3);var R=`
fn getPointDensityD3HexagonCell(x: f32, y: f32, originX: f32, originY: f32, radius: f32) -> vec2<i32> {
  let normalizedY = (y - originY) / radius / 1.5;
  var row = floor(normalizedY + 0.5);
  let parity = f32(i32(row) & 1);
  let normalizedX = (x - originX) / radius / 1.7320508075688772 - parity * 0.5;
  var column = floor(normalizedX + 0.5);
  let deltaY = normalizedY - row;
  if (abs(deltaY) * 3.0 > 1.0) {
    let deltaX = normalizedX - column;
    let alternativeColumn = column + select(0.5, -0.5, normalizedX < column);
    let alternativeRow = row + select(1.0, -1.0, normalizedY < row);
    let alternativeDeltaX = normalizedX - alternativeColumn;
    let alternativeDeltaY = normalizedY - alternativeRow;
    if (deltaX * deltaX + deltaY * deltaY > alternativeDeltaX * alternativeDeltaX + alternativeDeltaY * alternativeDeltaY) {
      column = alternativeColumn + select(-0.5, 0.5, parity != 0.0);
      row = alternativeRow;
    }
  }
  return vec2<i32>(i32(column), i32(row));
}
`,z=16,B=4294967295,V=2147483648,H=4294967295;function U(e,n){let r=Object.values(n).flatMap(e=>e?[e.buffer.graph.createDataView(e.buffer,{format:`uint32`,length:e.length*e.rowByteLength/4,byteOffset:e.byteOffset})]:[]),i=r.reduce((e,t)=>e+t.length,0);S(e,{"output fields":new t({id:`${e}-output-fields`,name:`output fields`,format:`uint32`,length:i,valueLength:i,stride:1,byteStride:4,rowByteLength:4,data:r})})}function W(e,t,n,r,i={}){let a=e=>e.buffer.defaultBuffer?g(e.buffer.defaultBuffer):e.buffer,s=Object.entries(r),c=s.flatMap(([e,t])=>t&&s.some(([n,r])=>e!==n&&r&&a(t)===a(r))?[{name:e,view:t,length:i[e]??t.length}]:[]);c.length>0&&q(e,t,[]),G(e,t,c.map(({name:e,length:t})=>[`output.${e} staging scratch`,t*4]));let l={...r},u=[];for(let{name:r,view:i,length:a}of c){let s=o(e,`${t}-${r}-scratch`,i.format,a);l[r]=s,u.push(J(e,{id:`${t}-publish-${r}`,operation:n,variant:`publish-output`,invocationCount:a,bindings:[{name:`sourceWords`,view:s,type:`u32`,access:`read`},{name:`outputWords`,view:i,type:`u32`,access:`read_write`}],body:`outputWords[outputWordsOffset + index] = sourceWords[sourceWordsOffset + index];`}))}return{views:l,publishNodes:u}}function G(e,t,n){for(let[r,i]of n)h(e.device,t,r,i,`reduce ${r}`),_(t,`${r} byteLength`,i,0,e.device.limits.maxBufferSize)}function K(e,t,n,r){G(e,t,[[`index row and sort scratch`,Math.max(n,1)*4],[`index offset and scan scratch`,(r+1)*4]])}function q(e,t,n,i={}){i.dispatchMetadata!==!1&&(r(t,z*Uint32Array.BYTES_PER_ELEMENT<=e.device.limits.maxUniformBufferBindingSize,`density dispatch metadata must fit maxUniformBufferBindingSize`),_(t,`density dispatch metadata byteLength`,z*Uint32Array.BYTES_PER_ELEMENT,0,e.device.limits.maxBufferSize));for(let[r,a]of n){let n=(a?b(a):[]).filter(e=>!i.skipEmptyChunks||e.length>0);x(e,t,Object.fromEntries(n.map((e,t)=>[`${r} chunk ${t}`,e])));for(let i of n)_(t,`${r} buffer byteLength`,i.buffer.byteLength,0,e.device.limits.maxBufferSize)}}function J(t,i){let a=i.workgroupSize??64,o=Object.entries(i.runtimeConstants??{});r(i.id,i.bindings.length+o.length+1<=z,`density dispatch metadata must fit DENSITY_DISPATCH_WORD_COUNT`),r(i.id,i.bindings.length<=t.device.limits.maxStorageBuffersPerShaderStage,`density storage bindings must fit maxStorageBuffersPerShaderStage`),q(t,i.id,i.bindings.map(e=>[e.name,e.view]));let l=new Uint32Array(z);l[0]=i.invocationCount;let u=new Map([[`INVOCATION_COUNT`,`densityDispatch.words[0].x`]]),p=e=>`densityDispatch.words[${Math.floor(e/4)}][${e%4}]`;for(let[e,t]of i.bindings.entries())l[e+1]=s(t.view),u.set(`${t.name}Offset`,p(e+1));for(let[e,[t,n]]of o.entries()){let r=i.bindings.length+1+e;l[r]=n,u.set(t,p(r))}let m=e=>e.replace(/\b[A-Za-z_][A-Za-z_0-9]*\b/g,e=>u.get(e)??e),h=`struct DensityDispatch { words: array<vec4u, 4> };
@group(0) @binding(${i.bindings.length}) var<uniform> densityDispatch: DensityDispatch;
${i.bindings.map((e,t)=>`@group(0) @binding(${t}) var<storage, ${e.access}> ${e.name}: array<${e.type}>;`).join(`
`)}
${m(i.declarations??``)}
@compute @workgroup_size(${a})
fn main(@builtin(workgroup_id) workgroupId: vec3u,
        @builtin(num_workgroups) workgroupCount: vec3u,
        @builtin(local_invocation_index) localInvocationIndex: u32) {
  ${i.bindings.map(e=>`_ = &${e.name};`).join(`
  `)}
  let workgroupIndex = (workgroupId.z * workgroupCount.y + workgroupId.y) * workgroupCount.x + workgroupId.x;
  if (workgroupIndex > ${Math.floor(B/a)}u) { return; }
  let index = workgroupIndex * ${a}u + localInvocationIndex;
  ${i.guardIndex===!1?``:`if (index >= densityDispatch.words[0].x) { return; }`}
  ${m(i.body)}
}`,g=f(i.id,Math.max(1,i.invocationCount),a,t.device.limits.maxComputeWorkgroupsPerDimension),_=Object.freeze({entryPoint:`main`,workgroupSize:Object.freeze([a,1,1]),bindings:Object.freeze([...i.bindings.map((e,t)=>Object.freeze({name:e.name,group:0,location:t,type:e.access===`read`?`read-only-storage`:`storage`})),Object.freeze({name:`densityDispatch`,group:0,location:i.bindings.length,type:`uniform`})]),source:h});return n({id:i.id,condition:i.condition,kernel:_,resources:[...i.bindings.map(e=>({buffer:e.view,usage:e.access===`read`?`storage-read`:`storage-read-write`})),...i.extraResources??[]],workload:{operation:i.operation,...i.variant?{variant:i.variant}:{},commandCount:1,maximumInvocationCount:i.invocationCount,maximumWorkgroupCount:g.x*g.y*g.z},compile:({device:t})=>{let n=t.createBuffer({id:`${i.id}-dispatch`,data:l,usage:e.UNIFORM|e.COPY_DST}),r;try{r=new d(t,{id:i.id,source:_.source,constants:i.constants,shaderLayout:{bindings:[..._.bindings]}})}catch(e){throw n.destroy(),e}return{encode:({computePass:e,getBuffer:t})=>{let a={densityDispatch:{buffer:n,offset:0,size:l.byteLength}};for(let e of i.bindings)a[e.name]=c(e.view,t);r.dispatch(e,{bindings:a,...g})},destroy:()=>{try{r.destroy()}finally{n.destroy()}}}}})}var Y=`GPUPointDensity`;function X(e,t,n){return i(e,{id:t,operation:Y,variant:`clear-overflow`,bindings:[{name:`overflowFlags`,view:n,type:`u32`,access:`read_write`}],invocationCount:1,body:`overflowFlags[overflowFlagsOffset] = 0u;`})}function Z(e,t){let n=[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`keys`,view:t.keys,type:`u32`,access:`read_write`}];t.mask&&n.push({name:`rowMask`,view:t.mask,type:`u32`,access:`read`});let r=!Array.isArray(t.bounds);r&&n.push({name:`boundsValues`,view:t.bounds,type:`f32`,access:`read`}),typeof t.radius!=`number`&&n.push({name:`radiusValues`,view:t.radius,type:`f32`,access:`read`}),t.overflow&&n.push({name:`overflowFlags`,view:t.overflow,type:`atomic<u32>`,access:`read_write`});let i=r?void 0:t.bounds.map(a),o=i?`let minimumX = ${i[0]}; let minimumY = ${i[1]};
  let maximumX = ${i[2]}; let maximumY = ${i[3]};`:`let minimumX = boundsValues[boundsValuesOffset];
  let minimumY = boundsValues[boundsValuesOffset + 1u];
  let maximumX = boundsValues[boundsValuesOffset + 2u];
  let maximumY = boundsValues[boundsValuesOffset + 3u];`,s=typeof t.radius==`number`?`let radius = ${a(t.radius)};`:`let radius = radiusValues[radiusValuesOffset];`;return J(e,{id:t.id,operation:Y,variant:`hexagon-keys`,bindings:n,invocationCount:t.positions.length,runtimeConstants:{KEY_START:t.keyStart,MASK_START:t.maskStart??0},declarations:`const COLUMNS: u32 = ${t.gridSize[0]}u;
const ROWS: u32 = ${t.gridSize[1]}u;
const INVALID_KEY: u32 = 0xffffffffu;
const MAXIMUM_FLOAT: f32 = 3.402823466e+38;
${t.assignment===`d3`?R:te}`,body:`${o}
  ${s}
  let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  var key = INVALID_KEY;
  let included = ${t.mask?`rowMask[rowMaskOffset + MASK_START + index] != 0u`:`true`};
  let finite = included && abs(x) <= MAXIMUM_FLOAT && abs(y) <= MAXIMUM_FLOAT;
  let finiteBounds = abs(minimumX) <= MAXIMUM_FLOAT && abs(minimumY) <= MAXIMUM_FLOAT &&
    abs(maximumX) <= MAXIMUM_FLOAT && abs(maximumY) <= MAXIMUM_FLOAT;
  let orderedBounds = minimumX <= maximumX && minimumY <= maximumY;
  let inside = x >= minimumX && x <= maximumX && y >= minimumY && y <= maximumY;
  let validRadius = radius > 0.0 && radius <= MAXIMUM_FLOAT;
  if (finite && finiteBounds && orderedBounds && inside && validRadius) {
    let cell = ${t.assignment===`d3`?`getPointDensityD3HexagonCell`:`getPointDensityHexagonCell`}(x, y, minimumX, minimumY, radius);
    if (cell.x >= 0 && cell.y >= 0 && u32(cell.x) < COLUMNS && u32(cell.y) < ROWS) {
      key = u32(cell.y) * COLUMNS + u32(cell.x);
    } else {
      ${t.overflow?`atomicStore(&overflowFlags[overflowFlagsOffset], 1u);`:``}
    }
  }
  keys[keysOffset + KEY_START + index] = key;`})}function re(e,t){return J(e,{id:t.id,operation:Y,variant:`mask-positions`,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`rowMask`,view:t.mask,type:`u32`,access:`read`},{name:`maskedPositions`,view:t.maskedPositions,type:`f32`,access:`read_write`}],invocationCount:t.positions.length,runtimeConstants:{ROW_START:t.rowStart},body:`var nanBits = 0x7fc00000u;
  let nan = bitcast<f32>(nanBits);
  let included = rowMask[rowMaskOffset + ROW_START + index] != 0u;
  let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  let slot = maskedPositionsOffset + (ROW_START + index) * 2u;
  maskedPositions[slot] = select(nan, x, included);
  maskedPositions[slot + 1u] = select(nan, y, included);`})}function ie(e,t){let n=[{name:`counts`,view:t.counts,type:`u32`,access:`read`}];t.sums&&n.push({name:`sums`,view:t.sums,type:`f32`,access:`read`}),n.push({name:`values`,view:t.values,type:`f32`,access:`read_write`}),t.means&&n.push({name:`means`,view:t.means,type:`f32`,access:`read_write`});let r=t.statistic===`count`?`f32(count)`:t.statistic===`sum`?`sum`:`mean`;return i(e,{id:t.id,operation:Y,variant:`finalize`,bindings:n,invocationCount:t.values.length,body:`let count = counts[countsOffset + index];
  let sum = ${t.sums?`sums[sumsOffset + index]`:`f32(count)`};
  let mean = select(0.0, sum / f32(max(count, 1u)), count > 0u);
  values[valuesOffset + index] = ${r};
  ${t.means?`means[meansOffset + index] = mean;`:``}`})}function ae(e,t){let n=[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`keys`,view:t.keys,type:`u32`,access:`read_write`}],r=!Array.isArray(t.bounds);r&&n.push({name:`boundsValues`,view:t.bounds,type:`f32`,access:`read`});let i=r?void 0:t.bounds.map(a),o=i?`let minimumX = ${i[0]}; let minimumY = ${i[1]};
  let maximumX = ${i[2]}; let maximumY = ${i[3]};`:`let minimumX = boundsValues[boundsValuesOffset];
  let minimumY = boundsValues[boundsValuesOffset + 1u];
  let maximumX = boundsValues[boundsValuesOffset + 2u];
  let maximumY = boundsValues[boundsValuesOffset + 3u];`;return J(e,{id:t.id,operation:Y,variant:`grid-keys`,bindings:n,invocationCount:t.positions.length,runtimeConstants:{KEY_START:t.keyStart},declarations:`const COLUMNS: u32 = ${t.gridSize[0]}u;
const ROWS: u32 = ${t.gridSize[1]}u;
${C}
${m}
${O}`,body:`${o}
  let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  var key = 0xffffffffu;
  let finite = isFiniteBits(x) && isFiniteBits(y);
  let finiteBounds = isFiniteBits(minimumX) && isFiniteBits(minimumY) &&
    isFiniteBits(maximumX) && isFiniteBits(maximumY);
  let inX = x >= minimumX && x <= maximumX && (maximumX != minimumX || x == minimumX);
  let inY = y >= minimumY && y <= maximumY && (maximumY != minimumY || y == minimumY);
  if (finiteBounds && maximumX >= minimumX && maximumY >= minimumY && finite && inX && inY) {
    key = getRectangularGridCoordinate(y, minimumY, maximumY, ROWS) * COLUMNS +
      getRectangularGridCoordinate(x, minimumX, maximumX, COLUMNS);
  }
  keys[keysOffset + KEY_START + index] = key;`})}function oe(e,t){return J(e,{id:t.id,operation:Y,variant:`workgroup-sums`,bindings:[{name:`weights`,view:t.weights,type:`f32`,access:`read`},{name:`keys`,view:t.keys,type:`u32`,access:`read`},{name:`scale`,view:t.scale,type:`u32`,access:`read`},{name:`sums`,view:t.fixedPointSums,type:`atomic<u32>`,access:`read_write`}],workgroupSize:256,invocationCount:t.weights.length,guardIndex:!1,runtimeConstants:{KEY_START:t.keyStart},declarations:`const CELL_COUNT: u32 = ${t.fixedPointSums.length/3}u;
override HEADROOM_BITS: u32;
${C}
${E}
${D(`sums`)}
var<workgroup> sortKeys: array<u32, 256>;
var<workgroup> sortValues: array<vec3<u32>, 256>;`,constants:{HEADROOM_BITS:T(t.rowCount)},body:`let lane = localInvocationIndex;
  let unitExponent = getFixedPointUnitExponent(scale[scaleOffset], HEADROOM_BITS);
  var key = 0xffffffffu;
  var value = vec3<u32>(0u);
  if (index < INVOCATION_COUNT) {
    let weight = weights[weightsOffset + index];
    let rowKey = keys[keysOffset + KEY_START + index];
    if (isFiniteBits(weight) && rowKey < CELL_COUNT) {
      key = rowKey;
      value = quantizeFixedPoint(weight, unitExponent);
    }
  }
  sortKeys[lane] = key;
  sortValues[lane] = value;
  workgroupBarrier();
  // Every row sums the rows of its workgroup that share its key (exact integer adds). Only the
  // first row of each key issues the global add, so no sort or scan is needed.
  var runSum = vec3<u32>(0u);
  var isFirst = true;
  for (var other = 0u; other < 256u; other = other + 1u) {
    if (sortKeys[other] == key) {
      runSum = addFixedPoint(runSum, sortValues[other]);
      isFirst = isFirst && other >= lane;
    }
  }
  if (isFirst && key < CELL_COUNT) {
    addFixedPointToSums(key, runSum);
  }`})}function Q(e,t){let n=t.operation??Y;return[i(e,{id:`${t.id}-clear`,operation:n,variant:`fixed-point-scale-clear`,invocationCount:1,bindings:[{name:`fixedPointScale`,view:t.scale,type:`u32`,access:`read_write`}],body:`fixedPointScale[fixedPointScaleOffset] = 0u;`}),...b(t.values).flatMap((r,i)=>r.length===0?[]:[J(e,{id:`${t.id}-${i}`,operation:n,variant:`fixed-point-scale`,invocationCount:r.length,workgroupSize:256,guardIndex:!1,bindings:[{name:`fixedPointValues`,view:r,type:`f32`,access:`read`},{name:`fixedPointScale`,view:t.scale,type:`atomic<u32>`,access:`read_write`}],declarations:`${E}\nvar<workgroup> workgroupExponentBits: atomic<u32>;`,body:`if (localInvocationIndex == 0u) { atomicStore(&workgroupExponentBits, 0u); }
  workgroupBarrier();
  if (index < INVOCATION_COUNT) {
    let exponentBits = getFixedPointExponentBits(fixedPointValues[fixedPointValuesOffset + index]);
    if (exponentBits != 0u) { atomicMax(&workgroupExponentBits, exponentBits); }
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u) {
    let workgroupMaximum = atomicLoad(&workgroupExponentBits);
    if (workgroupMaximum != 0u) { atomicMax(&fixedPointScale[fixedPointScaleOffset], workgroupMaximum); }
  }`})])]}function $(e,n,r,i,a=!1){if(a||!v(r))return o(e,n,i,r.length);let s=r.data.map((t,r)=>o(e,`${n}-${r}`,i,t.length));return new t({id:n,name:n,format:i,length:r.length,valueLength:r.length,stride:1,byteStride:4,rowByteLength:4,data:s})}function se(e,t,n,r,a){if(!v(n))return[...new p({id:t,input:n,output:r,operation:a}).getCommandNodes(e)];let s=o(e,`${t}-ordered-key`,`uint32`,1),c=a===`min`?`0xffffffffu`:`0u`;return[i(e,{id:`${t}-clear`,operation:`GPUKernelDensity`,variant:`extremum-${a}-clear`,invocationCount:1,bindings:[{name:`extremum`,view:s,type:`u32`,access:`read_write`}],body:`extremum[extremumOffset] = ${c};`}),...b(n).flatMap((n,r)=>n.length===0?[]:[J(e,{id:`${t}-${r}`,operation:`GPUKernelDensity`,variant:`extremum-${a}`,invocationCount:n.length,workgroupSize:256,guardIndex:!1,bindings:[{name:`terms`,view:n,type:`f32`,access:`read`},{name:`extremum`,view:s,type:`atomic<u32>`,access:`read_write`}],declarations:`var<workgroup> extremumKeys: array<u32, 256>;`,body:`let lane = localInvocationIndex;
  var key = ${c};
  if (index < INVOCATION_COUNT) {
    let bits = bitcast<u32>(terms[termsOffset + index]);
    key = select(bits | 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
  }
  extremumKeys[lane] = key;
  workgroupBarrier();
  var stride = 128u;
  loop {
    if (lane < stride) { extremumKeys[lane] = ${a}(extremumKeys[lane], extremumKeys[lane + stride]); }
    workgroupBarrier();
    if (stride == 1u) { break; }
    stride /= 2u;
  }
  if (lane == 0u) { atomic${a===`min`?`Min`:`Max`}(&extremum[extremumOffset], extremumKeys[0]); }`})]),i(e,{id:`${t}-decode`,operation:`GPUKernelDensity`,variant:`extremum-decode`,invocationCount:1,bindings:[{name:`extremum`,view:s,type:`u32`,access:`read`},{name:`outputValue`,view:r,type:`f32`,access:`read_write`}],body:`let key = extremum[extremumOffset];
let bits = select(~key, key & 0x7fffffffu, (key & 0x80000000u) != 0u);
outputValue[outputValueOffset] = bitcast<f32>(bits);`})]}function ce(e,t,n,r){let i=b(n);for(let n of i){let i=Math.max(1,n.length)*r;h(e.device,t,`point scratch chunk`,i,`reduce the point chunk length`),_(t,`point scratch chunk byteLength`,i,0,e.device.limits.maxBufferSize)}}function le(e,t,n){let r=b(t).filter(e=>e.length>0),i=b(n).filter(e=>e.length>0),a=[],o=0,s=0;for(let t of r){let n=0;for(;n<t.length;){let r=i[o],c=Math.min(t.length-n,r.length-s);a.push({weights:e.createDataView(t.buffer,{format:`float32`,length:c,byteOffset:t.byteOffset+n*4}),keys:e.createDataView(r.buffer,{format:`uint32`,length:c,byteOffset:r.byteOffset+s*4})}),n+=c,s+=c,s===r.length&&(o++,s=0)}}return a}function ue(e,t,n,r){if(!v(n))return[...new p({id:t,input:n,output:r,operation:`sum`}).getCommandNodes(e)];let i=o(e,`${t}-scale`,`uint32`,1),a=o(e,`${t}-words`,`uint32`,3),s=o(e,`${t}-nonfinite`,`uint32`,1),c=[...Q(e,{id:`${t}-scale`,operation:`GPUKernelDensity`,values:n,scale:i}),ee(e,{id:`${t}-clear`,operation:`GPUKernelDensity`,words:a}),J(e,{id:`${t}-nonfinite-clear`,operation:`GPUKernelDensity`,invocationCount:1,bindings:[{name:`nonfinite`,view:s,type:`u32`,access:`read_write`}],body:`nonfinite[nonfiniteOffset] = 0u;`})];for(let[r,o]of b(n).entries())o.length!==0&&c.push(J(e,{id:`${t}-accumulate-${r}`,operation:`GPUKernelDensity`,invocationCount:o.length,guardIndex:!1,workgroupSize:256,bindings:[{name:`terms`,view:o,type:`f32`,access:`read`},{name:`scale`,view:i,type:`u32`,access:`read`},{name:`sums`,view:a,type:`atomic<u32>`,access:`read_write`},{name:`nonfinite`,view:s,type:`atomic<u32>`,access:`read_write`}],constants:{HEADROOM_BITS:T(n.length)},declarations:`override HEADROOM_BITS: u32;
${E}
${D(`sums`)}
var<workgroup> termSums: array<vec3u, 256>;
var<workgroup> nonfiniteFlags: atomic<u32>;`,body:`let lane = localInvocationIndex;
  if (lane == 0u) { atomicStore(&nonfiniteFlags, 0u); }
  workgroupBarrier();
  var contribution = vec3u(0u);
  if (index < INVOCATION_COUNT) {
    let value = terms[termsOffset + index];
    let bits = bitcast<u32>(value);
    if ((bits & 0x7fffffffu) < 0x7f800000u) {
      let unitExponent = getFixedPointUnitExponent(scale[scaleOffset], HEADROOM_BITS);
      contribution = quantizeFixedPoint(value, unitExponent);
    } else {
      let flags = select(select(2u, 4u, (bits >> 31u) != 0u), 1u, (bits & 0x7fffffu) != 0u);
      atomicOr(&nonfiniteFlags, flags);
    }
  }
  termSums[lane] = contribution;
  workgroupBarrier();
  var stride = 128u;
  loop {
    if (lane < stride) { termSums[lane] = addFixedPoint(termSums[lane], termSums[lane + stride]); }
    workgroupBarrier();
    if (stride == 1u) { break; }
    stride /= 2u;
  }
  if (lane == 0u) {
    addFixedPointToSums(0u, termSums[0]);
    atomicOr(&nonfinite[nonfiniteOffset], atomicLoad(&nonfiniteFlags));
  }`}));return c.push(w(e,{id:`${t}-decode`,operation:`GPUKernelDensity`,words:a,scale:i,maximumTermCount:n.length,output:r}),J(e,{id:`${t}-nonfinite-finish`,operation:`GPUKernelDensity`,invocationCount:1,bindings:[{name:`nonfinite`,view:s,type:`u32`,access:`read`},{name:`result`,view:r,type:`f32`,access:`read_write`}],body:`let flags = nonfinite[nonfiniteOffset];
  // Non-finite f32 constants are invalid WGSL, including bitcasts inside runtime branches.
  // Select integer bits from runtime flags, then bitcast the mutable local value once.
  var nonfiniteBits = 0u;
  if ((flags & 1u) != 0u || (flags & 6u) == 6u) {
    nonfiniteBits = 0x7fc00000u;
  } else if ((flags & 2u) != 0u) {
    nonfiniteBits = 0x7f800000u;
  } else if ((flags & 4u) != 0u) {
    nonfiniteBits = 0xff800000u;
  }
  if (nonfiniteBits != 0u) {
    result[resultOffset] = bitcast<f32>(nonfiniteBits);
  }`})),c}function de(e,t,n,r){return v(n)?[J(e,{id:`${t}-clear`,operation:`GPUKernelDensity`,invocationCount:1,bindings:[{name:`invalidCount`,view:r,type:`u32`,access:`read_write`}],body:`invalidCount[invalidCountOffset] = 0u;`}),...b(n).flatMap((n,i)=>n.length===0?[]:[J(e,{id:`${t}-${i}`,operation:`GPUKernelDensity`,invocationCount:n.length,guardIndex:!1,workgroupSize:256,bindings:[{name:`excluded`,view:n,type:`u32`,access:`read`},{name:`invalidCount`,view:r,type:`atomic<u32>`,access:`read_write`}],declarations:`var<workgroup> excludedTotal: atomic<u32>;`,body:`if (localInvocationIndex == 0u) { atomicStore(&excludedTotal, 0u); }
  workgroupBarrier();
  if (index < INVOCATION_COUNT && excluded[excludedOffset + index] != 0u) {
    atomicAdd(&excludedTotal, 1u);
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u) {
    atomicAdd(&invalidCount[invalidCountOffset], atomicLoad(&excludedTotal));
  }`})])]:[...new p({id:t,input:n,output:r,operation:`sum`}).getCommandNodes(e)]}function fe(e,t){let n=Math.max(1,t)*4;return n>e.device.limits.maxStorageBufferBindingSize||n>e.device.limits.maxBufferSize}export{L as C,U as S,ne as T,J as _,le as a,G as b,X as c,Z as d,re as f,V as g,H as h,ue as i,ie as l,oe as m,de as n,fe as o,Q as p,$ as r,ce as s,se as t,ae as u,W as v,k as w,q as x,K as y};