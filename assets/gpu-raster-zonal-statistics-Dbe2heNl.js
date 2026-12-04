import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,h as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{t as a}from"./common-BvC4CAOY.js";import{s as o,t as s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as c}from"./wgsl-common-BKrfDSni.js";import{t as l}from"./gpu-gather-B0Pk5qPs.js";import{t as u}from"./gpu-group-aggregation-DVEv2MBW.js";import{t as d}from"./gpu-sort-DJW-ayr2.js";import{a as f,n as p,o as m}from"./sorted-segment-sums-CXGMYNg_.js";import{t as h}from"./sorted-segment-offsets-CEdZBaHs.js";import{n as g,r as _}from"./raster-zonal-weight-denominators-CqKiavke.js";import{t as v}from"./earth-DODowzP2.js";import{r as y}from"./spherical-cell-area-C8ntpq_d.js";import{n as b,r as x,t as S}from"./raster-producer-completeness-Bys9kbvJ.js";import{D as C,O as w,_ as T,f as E,j as D,l as O,v as k}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as A,n as j}from"./raster-grid-metadata-DO6MhI3g.js";import{a as M}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as N,r as P}from"./raster-fractional-tile-kernel-D4_JaGbn.js";import{t as F}from"./binary-search-wgsl-KqEjkes6.js";import{c as I,d as L,i as R,r as z,v as B}from"./raster-band-utils-CSuUYOxG.js";var V=256;function H(e,t){let{id:n,zoneCapacity:r,cellCount:i}=t,s=[{name:`cellCounts`,view:t.cellCountView,initial:`0u`,merge:`atomicAdd`},{name:`valueCounts`,view:t.validCountView,initial:`0u`,merge:`atomicAdd`},{name:`minimums`,view:t.minimum,initial:`0xffffffffu`,merge:`atomicMin`},{name:`maximums`,view:t.maximum,initial:`0u`,merge:`atomicMax`}].filter(e=>e.view),l=!!(t.validCountView||t.minimum||t.maximum),u=a(Math.ceil(r/32),8,64),d=[];d.push(o(e,{id:`${n}-zone-reduce-init`,operation:`GPURasterZonalStatistics`,variant:`zone-reduce-init`,bindings:s.map(e=>({name:e.name,view:e.view,type:`u32`,access:`read_write`})),invocationCount:r,body:s.map(e=>`${e.name}[${e.name}Offset + index] = ${e.initial};`).join(`
  `)}));let f=[{name:`zones`,view:t.zones,type:`u32`,access:`read`}];l&&f.push({name:`values`,view:t.values,type:`f32`,access:`read`},{name:`validity`,view:t.validity,type:`u32`,access:`read`});for(let e of s)f.push({name:e.name,view:e.view,type:`atomic<u32>`,access:`read_write`});t.overflow&&f.push({name:`overflowFlag`,view:t.overflow,type:`atomic<u32>`,access:`read_write`});let p=s.map(e=>`var<workgroup> local_${e.name}: array<atomic<u32>, ${r}>;`).join(`
`),m=!!t.minimum,h=!!t.maximum;d.push(o(e,{id:`${n}-zone-reduce`,operation:`GPURasterZonalStatistics`,variant:`zone-reduce`,bindings:f,invocationCount:Math.ceil(i/u),guardIndex:!1,workgroupSize:V,declarations:`const CAPACITY: u32 = ${r}u;
const IGNORED: u32 = ${t.ignoredZone}u;
const CELL_COUNT: u32 = ${i}u;
const CELLS_PER_THREAD: u32 = ${u}u;
${p}
${c}
fn encodeOrderedFloat(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}`,body:`for (var slot = localInvocationIndex; slot < CAPACITY; slot += ${V}u) {
    ${s.map(e=>`atomicStore(&local_${e.name}[slot], ${e.initial});`).join(`
    `)}
  }
  workgroupBarrier();
  let tileStart = (index - localInvocationIndex) * CELLS_PER_THREAD;
  for (var step = 0u; step < CELLS_PER_THREAD; step++) {
    let cell = tileStart + step * ${V}u + localInvocationIndex;
    if (cell >= CELL_COUNT) {
      break;
    }
    let zone = zones[zonesOffset + cell];
    if (zone >= CAPACITY || zone == IGNORED) {
      ${t.overflow?`if (zone != IGNORED) {
        atomicStore(&overflowFlag[overflowFlagOffset], 1u);
      }`:``}
      continue;
    }
    ${t.cellCountView?`atomicAdd(&local_cellCounts[zone], 1u);`:``}
    ${l?`let value = values[valuesOffset + cell];
    if (validity[validityOffset + cell] != 0u && isFiniteValue(value)) {
      ${t.validCountView?`atomicAdd(&local_valueCounts[zone], 1u);`:``}
      ${m||h?`let key = encodeOrderedFloat(value);`:``}
      ${m?`atomicMin(&local_minimums[zone], key);`:``}
      ${h?`atomicMax(&local_maximums[zone], key);`:``}
    }`:``}
  }
  workgroupBarrier();
  for (var slot = localInvocationIndex; slot < CAPACITY; slot += ${V}u) {
    ${s.map(e=>`let partial_${e.name} = atomicLoad(&local_${e.name}[slot]);
    if (partial_${e.name} != ${e.initial}) {
      ${e.merge}(&${e.name}[${e.name}Offset + slot], partial_${e.name});
    }`).join(`
    `)}
  }`}));let g=s.filter(e=>e.name===`minimums`||e.name===`maximums`);return g.length>0&&d.push(o(e,{id:`${n}-zone-reduce-decode`,operation:`GPURasterZonalStatistics`,variant:`zone-reduce-decode`,bindings:g.map(e=>({name:e.name,view:e.view,type:`u32`,access:`read_write`})),invocationCount:r,declarations:`fn decodeOrderedKey(key: u32) -> u32 {
  return select(~key, key ^ 0x80000000u, (key & 0x80000000u) != 0u);
}`,body:g.map(e=>`let key_${e.name} = ${e.name}[${e.name}Offset + index];
  ${e.name}[${e.name}Offset + index] = select(decodeOrderedKey(key_${e.name}), 0x7fc00000u, key_${e.name} == ${e.initial});`).join(`
  `)})),d}function ee(e,t,n){return`const ZONAL_GRID_WIDTH: u32 = ${e}u;
const ZONAL_GRID_HEIGHT: f32 = ${t}.0;
const ZONAL_PARAMETER_LAYOUT_VERSION: u32 = ${n}u;
var<private> extent: array<f32, 4>;
const extentOffset: u32 = 0u;
${y(v)}
fn getCellWeight(cell: u32) -> f32 {
  if (ZONAL_PARAMETER_LAYOUT_VERSION == 2u) {
    let row = f32(cell / ZONAL_GRID_WIDTH);
    let rowStep = settings[settingsOffset + 4u];
    let originPoleDistance = settings[settingsOffset + 5u];
    let signedPoleStep = settings[settingsOffset + 6u] * rowStep;
    let rowDisplacement = row * signedPoleStep;
    let originPoleEdgeDistance = originPoleDistance - rowDisplacement;
    var middlePoleDistance = originPoleEdgeDistance - 0.5 * signedPoleStep;
    if (originPoleEdgeDistance > 90.0) {
      // Switch pole BEFORE adding the half-row. abs is also a magnitude gate: the compiler
      // cannot reassociate originPoleDistance into the 180-degree reference subtraction.
      // For valid latitude strips this reference distance is nonnegative.
      let oppositeReferenceDistance = abs(180.0 + rowDisplacement);
      let oppositeEdgeDistance = oppositeReferenceDistance - originPoleDistance;
      middlePoleDistance = oppositeEdgeDistance + 0.5 * signedPoleStep;
    }
    let area = abs(2.0 * SPHERE_RADIUS * SPHERE_RADIUS * settings[settingsOffset] * DEGREES_TO_RADIANS *
      sin(middlePoleDistance * DEGREES_TO_RADIANS) * sin(0.5 * rowStep * DEGREES_TO_RADIANS));
    return select(0.0, area, isFiniteValue(area) && area > 0.0);
  }
  let northEdge = settings[settingsOffset + 2u];
  // Signed row height: negative when rows advance south, which makes getCellArea negative.
  let rowHeight = (settings[settingsOffset + 3u] - northEdge) / ZONAL_GRID_HEIGHT;
  extent = array<f32, 4>(0.0, northEdge, settings[settingsOffset], rowHeight);
  let area = abs(getCellArea(cell / ZONAL_GRID_WIDTH));
  return select(0.0, area, isFiniteValue(area) && area > 0.0);
}`}var U=4294967295;function W(e,t){let{output:n}=t,r=t.cellSizeMode===`geographic`||!!(n?.sampleVariance||n?.populationVariance||n?.standardDeviation||n?.weightSum);return e===`sorted`&&(r||!!(n?.sum||n?.mean))}function te(e,t,n){let{output:r}=e,i=e.cellSizeMode===`geographic`,a=!!(r.sampleVariance||r.populationVariance||r.standardDeviation),o=i||a||!!r.weightSum,s=!!r.mean||a,c=!!r.weightSum||i&&s,l=W(t,e),u=!!r.validCount||l&&!!r.mean||o&&s,d=[r.cellCount,u,r.minimum,r.maximum].filter(Boolean).length,f=d*Math.ceil(e.zoneCapacity*4/16)*16;return{weighted:i,needsVariance:a,momentPath:o,needsMean:s,needsWeightSum:c,sortedSums:l,needsValidCount:u,fused:d>0&&f<=n}}function ne(e,n,r,i){let{zones:a,zoneCapacity:s,output:l}=r,{width:u,height:d}=r.grid,f=r.ignoredZone??U,{weighted:p,sortedSums:m}=i,h=[],_=m&&i.weightDenominatorPlan?G(e,`${n}-sorted`,i.sortRows,s):void 0;_&&h.push(..._.nodes);let v=(t,n,a)=>K(e,r,t,n,m,i,a,_),y=l.sum??(i.needsMean?t(e,`${n}-sorted-sums`,`float32`,s):void 0),b=l.weightSum??(i.needsWeightSum?t(e,`${n}-weight-sums`,`float32`,s):void 0),x=[...y?[{name:`sums`,contributions:i.contributions,output:y}]:[],...b?[{name:`weights`,contributions:i.weightContributions,output:b}]:[]];h.push(...v(`${n}-sorted`,`${n}-`,x));let S=l.mean??(i.needsVariance?t(e,`${n}-mean-values`,`float32`,s):void 0);if(S){let t=[{name:`sums`,view:y,type:`f32`,access:`read`},{name:`valueCounts`,view:i.validCount,type:`u32`,access:`read`}];p&&t.push({name:`weightSums`,view:b,type:`f32`,access:`read`}),t.push({name:`means`,view:S,type:`u32`,access:`read_write`}),h.push(o(e,{id:`${n}-means`,operation:`GPURasterZonalStatistics`,variant:p?`weighted-mean`:`sorted-mean`,bindings:t,invocationCount:s,body:p?`let count = valueCounts[valueCountsOffset + index];
  let weightSum = weightSums[weightSumsOffset + index];
  var mean = 0x7fc00000u;
  // A zone whose valid cells have no area has no weighted mean.
  if (count > 0u && weightSum > 0.0) {
    mean = bitcast<u32>(sums[sumsOffset + index] / weightSum);
  }
  means[meansOffset + index] = mean;`:`let count = valueCounts[valueCountsOffset + index];
  var mean = 0x7fc00000u;
  if (count > 0u) {
    mean = bitcast<u32>(sums[sumsOffset + index] / f32(count));
  }
  means[meansOffset + index] = mean;`}))}if(!i.needsVariance)return h;let C=u*d,w=(t,n,l)=>{let m=[{name:`zones`,view:a,type:`u32`,access:`read`},{name:`values`,view:i.canonicalValues,type:`f32`,access:`read`},{name:`validity`,view:i.canonicalValidity,type:`u32`,access:`read`},{name:`means`,view:n,type:`f32`,access:`read`}];for(let[e,t]of[[`squaredDeviations`,l.squared],[`linearDeviations`,l.linear],[`weightSquares`,l.weightSquares]])t&&m.push({name:e,view:t,type:`f32`,access:`read_write`});return p&&m.push({name:`settings`,view:r.parameters,type:`f32`,access:`read`}),o(e,{id:t,operation:`GPURasterZonalStatistics`,variant:[p?`weighted-deviations`:`deviations`,l.squared?`squared`:``,l.linear?`linear`:``,l.weightSquares?`weight-squares`:``].filter(Boolean).join(`-`),bindings:m,invocationCount:C,declarations:`const CAPACITY: u32 = ${s}u;
const IGNORED: u32 = ${f}u;
${c}
${p?ee(u,d,r.parameterLayoutVersion??2):``}`,body:`let zone = zones[zonesOffset + index];
  let value = values[valuesOffset + index];
  let isValid = zone < CAPACITY && zone != IGNORED && validity[validityOffset + index] != 0u &&
    isFiniteValue(value);
  let weight = ${p?`getCellWeight(index)`:`1.0`};
  var squaredDeviation = 0.0;
  var linearDeviation = 0.0;
  var weightSquare = 0.0;
  if (isValid && weight > 0.0) {
    let difference = value - means[meansOffset + zone];
    squaredDeviation = weight * difference * difference;
    linearDeviation = weight * difference;
    weightSquare = weight * weight;
  }
  ${l.squared?`squaredDeviations[squaredDeviationsOffset + index] = squaredDeviation;`:``}
  ${l.linear?`linearDeviations[linearDeviationsOffset + index] = linearDeviation;`:``}
  ${l.weightSquares?`weightSquares[weightSquaresOffset + index] = weightSquare;`:``}`})},T=t(e,`${n}-first-deviations`,`float32`,C),E=t(e,`${n}-first-deviation-sums`,`float32`,s),D=t(e,`${n}-refined-means`,`float32`,s);h.push(w(`${n}-first-deviations`,S,{linear:T}),...v(`${n}-first-deviation-sorted`,`${n}-first-deviation-`,[{name:`linear-deviations`,contributions:T,output:E}]),o(e,{id:`${n}-refined-means`,operation:`GPURasterZonalStatistics`,variant:p?`weighted-refined-means`:`refined-means`,bindings:[{name:`means`,view:S,type:`f32`,access:`read`},{name:`linearDeviationSums`,view:E,type:`f32`,access:`read`},p?{name:`weightSums`,view:b,type:`f32`,access:`read`}:{name:`valueCounts`,view:i.validCount,type:`u32`,access:`read`},{name:`refinedMeans`,view:D,type:`f32`,access:`read_write`}],invocationCount:s,declarations:c,body:`let mean = means[meansOffset + index];
  let total = ${p?`weightSums[weightSumsOffset + index]`:`f32(valueCounts[valueCountsOffset + index])`};
  var refined = mean;
  if (isFiniteValue(mean) && total > 0.0) {
    let candidate = mean + linearDeviationSums[linearDeviationSumsOffset + index] / total;
    refined = select(mean, candidate, isFiniteValue(candidate));
  }
  refinedMeans[refinedMeansOffset + index] = refined;`}));let O=t(e,`${n}-deviations`,`float32`,C),k=t(e,`${n}-linear-deviations`,`float32`,C),A=p&&(l.sampleVariance||l.standardDeviation)?t(e,`${n}-weight-squares`,`float32`,C):void 0;h.push(w(`${n}-deviations`,D,{squared:O,linear:k,weightSquares:A}));let j=t(e,`${n}-squared-deviation-sums`,`float32`,s),M=t(e,`${n}-linear-deviation-sums`,`float32`,s),N=A?t(e,`${n}-weight-square-sums`,`float32`,s):void 0;h.push(...v(`${n}-variance-sorted`,`${n}-variance-`,[{name:`deviations`,contributions:O,output:j},{name:`linear-deviations`,contributions:k,output:M},...A&&N?[{name:`weight-squares`,contributions:A,output:N}]:[]]));let P=N?t(e,`${n}-weight-denominators`,`float32`,s):void 0;N&&P&&h.push(...g(e,{id:n,zones:a,ordering:_,plan:i.weightDenominatorPlan,weights:i.weightContributions,validCount:i.validCount,weightSum:b,weightSquareSums:N,weightDenominators:P}));let F=[{name:`valueCounts`,view:i.validCount,type:`u32`,access:`read`},{name:`squaredDeviationSums`,view:j,type:`f32`,access:`read`},{name:`linearDeviationSums`,view:M,type:`f32`,access:`read`}];p&&F.push({name:`weightSums`,view:b,type:`f32`,access:`read`}),P&&F.push({name:`weightDenominators`,view:P,type:`f32`,access:`read`});for(let[e,t]of[[`sampleVariance`,`variances`],[`populationVariance`,`populationVariances`],[`standardDeviation`,`standardDeviations`]])l[e]&&F.push({name:t,view:l[e],type:`u32`,access:`read_write`});return h.push(o(e,{id:`${n}-variances`,operation:`GPURasterZonalStatistics`,variant:p?`weighted-corrected-variances`:`corrected-variances`,bindings:F,invocationCount:s,body:`let valueCount = valueCounts[valueCountsOffset + index];
  var variance = 0x7fc00000u;
  var populationVariance = 0x7fc00000u;
  var deviation = 0x7fc00000u;
  let denominator = ${P?`weightDenominators[weightDenominatorsOffset + index]`:`f32(valueCount) - 1.0`};
  let total = ${p?`weightSums[weightSumsOffset + index]`:`f32(valueCount)`};
  if (valueCount >= 1u && total > 0.0) {
    let linearDeviationSum = linearDeviationSums[linearDeviationSumsOffset + index];
    let squaredDeviationSum = squaredDeviationSums[squaredDeviationSumsOffset + index];
    let numerator = max(0.0, squaredDeviationSum - (linearDeviationSum / total) * linearDeviationSum);
    populationVariance = bitcast<u32>(numerator / total);
    if (valueCount >= 2u && denominator > 0.0) {
      let result = numerator / denominator;
      variance = bitcast<u32>(result);
      deviation = bitcast<u32>(sqrt(result));
    }
  }
  ${l.populationVariance?`populationVariances[populationVariancesOffset + index] = populationVariance;`:``}
  ${l.sampleVariance?`variances[variancesOffset + index] = variance;`:``}
  ${l.standardDeviation?`standardDeviations[standardDeviationsOffset + index] = deviation;`:``}`})),h}function G(e,n,r,i){let a=`GPURasterZonalStatistics`,s=r.length,c=t(e,`${n}-sort-indices`,`uint32`,s),l=t(e,`${n}-sorted-keys`,`uint32`,s),u=t(e,`${n}-sorted-indices`,`uint32`,s),p=t(e,`${n}-segment-offsets`,`uint32`,i+1);return{sortedRows:u,segmentOffsets:p,nodes:[o(e,{id:`${n}-sort-prepare`,operation:a,invocationCount:s,bindings:[{name:`cellRows`,view:c,type:`u32`,access:`read_write`}],body:`cellRows[cellRowsOffset + index] = index;`}),...new d({id:`${n}-sort`,keys:r,values:c,outputKeys:l,outputValues:u,keyBits:f(i)}).getCommandNodes(e),h(e,{id:`${n}-segment-offsets`,operation:a,segmentCount:i,sortedKeys:l,segmentOffsets:p})]}}function K(e,n,r,i,a,o,s,c){if(s.length===0)return[];if(c)return s.flatMap(({name:i,contributions:a,output:o})=>{let s=t(e,`${r}-reduction-${i}-sorted`,`float32`,a.length);return[...new l({id:`${r}-gather-${i}`,source:a,indices:c.sortedRows,output:s}).getCommandNodes(e),p(e,{id:`${r}-reduce-${i}`,operation:`GPURasterZonalStatistics`,segmentCount:n.zoneCapacity,input:s,segmentOffsets:c.segmentOffsets,output:o})]});if(a)return m(e,{id:r,operation:`GPURasterZonalStatistics`,segmentCount:n.zoneCapacity,segmentKeys:o.sortRows,reductions:s});let{maxBufferSize:d,maxStorageBufferBindingSize:f}=e.device.limits,h=Math.min(d,f);return s.flatMap(t=>new u({id:`${i}${t.name}`,keys:n.zones,mask:o.valueMask,values:t.contributions,output:t.output,operation:`sum`,maxReductionScratchBytes:h}).getCommandNodes(e))}function re(e,n){let{id:r,dictionary:i,invalidCount:a}=n,c=`GPURasterZonalStatistics`,l=i.length,u=t(e,`${r}-dictionary-invalid`,`uint32`,1),d=t(e,`${r}-dense-zones`,`uint32`,n.zones.length);return{zones:d,nodes:[s(e,{id:`${r}-dictionary-reset`,operation:c,view:u,type:`u32`,value:`0u`}),o(e,{id:`${r}-dictionary-validate`,operation:c,invocationCount:l,bindings:[{name:`dictionary`,view:i,type:`u32`,access:`read`},{name:`invalidDictionary`,view:u,type:`atomic<u32>`,access:`read_write`}],body:`if (index > 0u && dictionary[dictionaryOffset + index] <= dictionary[dictionaryOffset + index - 1u]) { atomicAdd(&invalidDictionary[invalidDictionaryOffset], 1u); }`}),o(e,{id:`${r}-dictionary-publish`,operation:c,invocationCount:l,bindings:[{name:`dictionary`,view:i,type:`u32`,access:`read`},{name:`invalidDictionary`,view:u,type:`u32`,access:`read`},{name:`sourceZoneIds`,view:n.sourceZoneIds,type:`u32`,access:`read_write`},{name:`denseZoneRows`,view:n.denseZoneRows,type:`u32`,access:`read_write`},{name:`invalidCount`,view:a,type:`u32`,access:`read_write`}],body:`sourceZoneIds[sourceZoneIdsOffset + index] = dictionary[dictionaryOffset + index];
  denseZoneRows[denseZoneRowsOffset + index] = select(index, 0xffffffffu, invalidDictionary[invalidDictionaryOffset] != 0u);
  if (index == 0u) { invalidCount[invalidCountOffset] = invalidDictionary[invalidDictionaryOffset]; }`}),o(e,{id:`${r}-dictionary-map`,operation:c,invocationCount:n.zones.length,bindings:[{name:`sourceZones`,view:n.zones,type:`u32`,access:`read`},{name:`dictionary`,view:i,type:`u32`,access:`read`},{name:`invalidDictionary`,view:u,type:`u32`,access:`read`},{name:`invalidCount`,view:a,type:`atomic<u32>`,access:`read_write`},{name:`denseZones`,view:d,type:`u32`,access:`read_write`}],declarations:F(`dictionary`),body:`let sourceZone = sourceZones[sourceZonesOffset + index];
  var denseZone = ${l}u;
  if (sourceZone != ${n.ignoredZone}u && invalidDictionary[invalidDictionaryOffset] == 0u) {
    let candidate = lowerBoundDictionary(0u, ${l}u, sourceZone);
    if (candidate < ${l}u && dictionary[dictionaryOffset + candidate] == sourceZone) { denseZone = candidate; }
    else { atomicAdd(&invalidCount[invalidCountOffset], 1u); }
  }
  denseZones[denseZonesOffset + index] = denseZone;`})]}}function ie(e){return E(e,4)}function ae(e){return Math.min(16777215,E(e,4,1))}var q=4294967295,J=4294967295,Y=128,oe=64,X=16777215,Z={cellCount:`cellCounts`,validCount:`valueCounts`,sum:`sums`,mean:`means`,minimum:`minimums`,maximum:`maximums`,weightSum:`weightSums`,sampleVariance:`variances`,populationVariance:`populationVariances`,standardDeviation:`standardDeviations`},Q=[[`cellCount`,`count`],[`validCount`,`count`],[`sum`,`sum`],[`mean`,`mean`],[`minimum`,`min`],[`maximum`,`max`]],$=[`weightSum`,`sampleVariance`,`populationVariance`,`standardDeviation`];function se(e,t){if([...Q.filter(([e])=>t.output[e]),...$.filter(e=>t.output[e])].length===0)throw Error(`${e} requires at least one output`)}var ce=class a{id;props;sumOrder;estimatedCommandNodeCount;weightDenominatorPlan;constructor(t){let n=r(t,[`id`,`grid`,`zones`,`values`,`zoneCapacity`,`ignoredZone`,`producerOverflow`,`incompleteSources`,`zoneDictionary`,`cellSizeMode`,`parameterLayoutVersion`,`parameters`,`sumOrder`,`output`]),a=r(n.output,[`cellCount`,`validCount`,`sum`,`mean`,`minimum`,`maximum`,`weightSum`,`sampleVariance`,`populationVariance`,`standardDeviation`,`sourceZoneIds`,`denseZoneRows`,`status`]),o=n.id??`raster-zonal-statistics`,s=Object.freeze({...n,grid:j(n.grid),values:Object.freeze(I(n.values)),incompleteSources:n.incompleteSources?Object.freeze([...n.incompleteSources]):void 0,output:Object.freeze({...a,...a.status?{status:i(o,a.status,[`incomplete`,`overflow`,`invalidCount`])}:{}})});if(this.id=o,this.sumOrder=s.sumOrder??`sorted`,this.sumOrder!==`atomic`&&this.sumOrder!==`sorted`)throw Error(`${o} sumOrder must be atomic or sorted`);let c=A(o,s.grid);if(D(s.zones,[`uint32`],`${o} zones`),s.zones.length!==c)throw Error(`${o} zones must contain one value per cell`);if(!Number.isSafeInteger(s.zoneCapacity)||s.zoneCapacity<1||s.zoneCapacity>4294967295)throw Error(`${o} zoneCapacity must be a positive integer that fits in uint32`);let l=s.ignoredZone??4294967295;if(!Number.isInteger(l)||l<0||l>4294967295)throw Error(`${o} ignoredZone must be a uint32 integer`);let u=s.cellSizeMode??`uniform`;if(e(o,s.parameterLayoutVersion===void 0||s.parameterLayoutVersion===1||s.parameterLayoutVersion===2,`parameterLayoutVersion must be 1 or 2`),u!==`uniform`&&u!==`geographic`)throw Error(`${o} cellSizeMode must be uniform or geographic`);if(u===`geographic`){if(e(o,s.grid.affine[1]===0&&s.grid.affine[3]===0,`geographic cell areas need an axis-aligned grid`),!s.parameters)throw Error(`${o} geographic cells need parameters`);e(o,s.parameterLayoutVersion!==void 0||s.parameters.length===7,`parameters must contain exactly 7 values (getGPURasterZonalStatisticsParameterValues) for the default parameterLayoutVersion 2, got ${s.parameters.length}; set parameterLayoutVersion: 1 for a legacy four-word view or parameterLayoutVersion: 2 for a padded one`),B(o,s.parameters,(s.parameterLayoutVersion??2)===2?7:4)}else if(s.parameters)throw Error(`${o} parameters need cellSizeMode geographic`);let{output:d}=s;if(e(o,!!s.zoneDictionary==!!(d.sourceZoneIds||d.denseZoneRows||d.status?.invalidCount),`zoneDictionary must be present exactly when dictionary outputs are requested`),s.zoneDictionary){D(s.zoneDictionary,[`uint32`],`${o} zoneDictionary`),e(o,s.zoneDictionary.length===s.zoneCapacity,`zoneDictionary must have zoneCapacity entries`);for(let[t,n]of[[`sourceZoneIds`,d.sourceZoneIds],[`denseZoneRows`,d.denseZoneRows]])e(o,!!n,`output.${t} is required with zoneDictionary`),D(n,[`uint32`],`${o} output.${t}`),e(o,n.length===s.zoneCapacity,`output.${t} must have zoneCapacity entries`);e(o,!!d.status?.invalidCount,`output.status.invalidCount is required with zoneDictionary`),D(d.status.invalidCount,[`uint32`],`${o} output.status.invalidCount`),e(o,d.status.invalidCount.length===1,`output.status.invalidCount must have one entry`),w(o,`zones.length + zoneCapacity`,c+s.zoneCapacity,J)}se(o,s),this.props=s;for(let[e,t]of Q){let n=d[e];if(n&&(t===`count`?D(n,[`uint32`],`${o} output.${e}`):D(n,[`float32`],`${o} output.${e}`),n.length!==s.zoneCapacity))throw Error(`${o} output.${e} must contain zoneCapacity rows`)}for(let e of $){let t=d[e];if(t&&(D(t,[`float32`],`${o} output.${e}`),t.length!==s.zoneCapacity))throw Error(`${o} output.${e} must contain zoneCapacity rows`)}let f=d.status?.overflow;if(f&&(D(f,[`uint32`],`${o} output.status.overflow`),f.length!==1))throw Error(`${o} output.status.overflow must contain one uint32 row`);let p=s.zones.buffer.graph,{weighted:m,needsVariance:h,momentPath:g,sortedSums:v,fused:y}=te(s,this.sumOrder,p.device.limits.maxComputeWorkgroupStorageSize),{maxBufferSize:b,maxStorageBufferBindingSize:C}=p.device.limits,T=Math.min(b,C);m&&(d.sampleVariance||d.standardDeviation)&&(this.weightDenominatorPlan=_(c,s.zoneCapacity,v,T),this.weightDenominatorPlan.partialByteLength>0&&N(p.device,o,`weight pair partial scratch`,this.weightDenominatorPlan.partialByteLength,`reduce grid dimensions or zoneCapacity`));let E=v?h&&!this.weightDenominatorPlan?3:1:0,M=Math.max(1,Math.min(X,Math.floor(T/8))),F=v?0:12*Math.ceil(s.zoneCapacity/M),L=y&&!le(d,g)?2+ +!!f+(s.zoneDictionary?4:0):oe+E*Y+F+(this.weightDenominatorPlan?.commandCount??0);this.estimatedCommandNodeCount=L+S(s.producerOverflow,d.status?.incomplete,d,s.incompleteSources),k(o,this.estimatedCommandNodeCount),x(o,s.producerOverflow,d.status?.incomplete,O(d),s.incompleteSources);let R=s.values,V=ue(R,d,c)?z(R):[],H=s.zoneDictionary?void 0:s.zones;P(o,d,[s.zones,s.producerOverflow,...s.incompleteSources??[],s.zoneDictionary,s.parameters,...z(R)],[...O(d).map(e=>({writes:[e],reads:[s.producerOverflow,...s.incompleteSources??[]]})),...y?[{writes:[d.cellCount,d.validCount,d.minimum,d.maximum,f],reads:[H,...V]}]:[],...Q.flatMap(([e])=>y&&e!==`sum`&&e!==`mean`||(v||g)&&(e===`sum`||e===`mean`)?[]:[{writes:[d[e]],reads:[H,...e===`cellCount`?[]:V]}]),...v||g?[{writes:[d.sum],reads:v?[]:[H]},{writes:[d.weightSum],reads:v?[]:[H]},{writes:[d.mean],reads:[d.sum,d.validCount,m?d.weightSum:void 0]},{writes:[d.sampleVariance,d.populationVariance,d.standardDeviation],reads:[d.validCount,m?d.weightSum:void 0]}]:[],{writes:[d.sourceZoneIds,d.denseZoneRows,d.status?.invalidCount],reads:[s.zoneDictionary]},{writes:[d.status?.invalidCount],reads:[s.zones,s.zoneDictionary]},...y?[]:[{writes:[f],reads:[H,s.parameters,...V]}]])}getCommandNodes(e){let{id:n,props:r}=this;if(this.validateBindings(e),r.zoneDictionary){let t=re(e,{id:n,zones:r.zones,dictionary:r.zoneDictionary,ignoredZone:r.ignoredZone??4294967295,sourceZoneIds:r.output.sourceZoneIds,denseZoneRows:r.output.denseZoneRows,invalidCount:r.output.status.invalidCount}),{sourceZoneIds:i,denseZoneRows:o,status:s,...c}=r.output;return[...t.nodes,...new a({...r,id:`${n}-dense`,zones:t.zones,zoneDictionary:void 0,producerOverflow:void 0,incompleteSources:void 0,ignoredZone:r.zoneCapacity,output:{...c,status:s?.overflow?{overflow:s.overflow}:void 0}}).getCommandNodes(e),...b(e,n,r.producerOverflow,r.output.status?.incomplete,r.output,r.incompleteSources,Z)]}let{zones:i,zoneCapacity:l,output:d}=r,f=d.status?.overflow,{width:p,height:m}=r.grid,h=r.ignoredZone??4294967295;L(n,e,r.values,[]),C(n,e,[i,f,r.parameters,...Q.map(([e])=>d[e]),...$.map(e=>d[e])]),T(n,`zoneCapacity`,l,1,W(this.sumOrder,r)?ae(e.device):ie(e.device));let g=p*m,{weighted:_,needsVariance:v,momentPath:y,needsMean:x,needsWeightSum:S,sortedSums:w,needsValidCount:E,fused:D}=te(r,this.sumOrder,e.device.limits.maxComputeWorkgroupStorageSize),O=le(d,y),k=!D&&!!d.cellCount,A=D?!w&&(y||!!(d.sum||d.mean)):y||Q.some(([e])=>e!==`cellCount`&&d[e]),j=[],M,N;if(O){if(ue(r.values,d,g))M=r.values.storage.values,N=r.values.validity,N||(N=t(e,`${n}-values-validity`,`uint32`,g),j.push(s(e,{id:`${n}-values-validity`,operation:`GPURasterZonalStatistics`,view:N,type:`u32`,value:`1u`})));else{let t=R(e,`${n}-values`,r.values,r.grid,`reuse-canonical`);j.push(...t.nodes),M=t.band.storage.values,N=t.band.validity}}f&&j.push(s(e,{id:`${n}-overflow-reset`,operation:`GPURasterZonalStatistics`,view:f,type:`u32`,value:`0u`}));let P=k?t(e,`${n}-zone-mask`,`uint32`,g):void 0,F=A?t(e,`${n}-value-mask`,`uint32`,g):void 0,I=w?t(e,`${n}-sort-rows`,`uint32`,g):void 0,z=w||y?t(e,`${n}-contributions`,`float32`,g):void 0,B=y&&S?t(e,`${n}-weight-contributions`,`float32`,g):void 0,V=D?void 0:f,U=(t,n)=>{let{needsValues:a}=n,s=[{name:`zones`,view:i,type:`u32`,access:`read`}];a&&s.push({name:`values`,view:M,type:`f32`,access:`read`},{name:`validity`,view:N,type:`u32`,access:`read`}),n.valueMask&&s.push({name:`valueMask`,view:n.valueMask,type:`u32`,access:`read_write`}),n.zoneMask&&s.push({name:`zoneMask`,view:n.zoneMask,type:`u32`,access:`read_write`}),n.sortRows&&s.push({name:`sortRows`,view:n.sortRows,type:`u32`,access:`read_write`}),n.contributions&&s.push({name:`contributions`,view:n.contributions,type:`f32`,access:`read_write`}),n.weightContributions&&s.push({name:`weightContributions`,view:n.weightContributions,type:`f32`,access:`read_write`}),_&&n.contributions&&s.push({name:`settings`,view:r.parameters,type:`f32`,access:`read`}),n.maskOverflow&&s.push({name:`overflowFlag`,view:n.maskOverflow,type:`atomic<u32>`,access:`read_write`}),j.push(o(e,{id:t,operation:`GPURasterZonalStatistics`,variant:`mask`,bindings:s,invocationCount:g,declarations:`const CAPACITY: u32 = ${l}u;
const IGNORED: u32 = ${h}u;
${c}
${_&&n.contributions?ee(p,m,r.parameterLayoutVersion??2):``}`,body:`let zone = zones[zonesOffset + index];
  let inZone = zone < CAPACITY && zone != IGNORED;
  ${n.zoneMask?`zoneMask[zoneMaskOffset + index] = select(0u, 1u, inZone);`:``}
  ${a?`let value = values[valuesOffset + index];
  let isValid = inZone && validity[validityOffset + index] != 0u && isFiniteValue(value);`:``}
  ${n.valueMask?`valueMask[valueMaskOffset + index] = select(0u, 1u, isValid);`:``}
  ${n.sortRows?`sortRows[sortRowsOffset + index] = select(CAPACITY, zone, inZone);`:``}
  ${n.contributions?_?`let weight = getCellWeight(index);
  contributions[contributionsOffset + index] = select(0.0, weight * value, isValid);`:`contributions[contributionsOffset + index] = select(0.0, value, isValid);`:``}
  ${n.weightContributions?`weightContributions[weightContributionsOffset + index] = select(0.0, ${_?`weight`:`1.0`}, isValid);`:``}
  ${n.maskOverflow?`if (zone >= CAPACITY && zone != IGNORED) {
    atomicStore(&overflowFlag[overflowFlagOffset], 1u);
  }`:``}`}))},G={zoneMask:P,valueMask:F,sortRows:I,contributions:z,weightContributions:B,maskOverflow:V,needsValues:!!(F||I||z)};1+(G.needsValues?2:0)+[P,F,I,z,B,V].filter(Boolean).length+(_&&z?1:0)>8?(U(`${n}-mask-zones`,{zoneMask:P,sortRows:I,maskOverflow:V,needsValues:!1}),U(`${n}-mask`,{valueMask:F,contributions:z,weightContributions:B,needsValues:!0})):(P||F||I||z||V)&&U(`${n}-mask`,G);let K=d.cellCount,q=d.validCount??(E?t(e,`${n}-value-counts`,`uint32`,l):void 0),J={cellCount:K,validCount:q};if(D)j.push(...H(e,{id:n,zones:i,values:M,validity:N,zoneCapacity:l,ignoredZone:h,cellCount:g,cellCountView:K,validCountView:q,minimum:d.minimum,maximum:d.maximum,overflow:f}));else if(w||y)for(let t of[`cellCount`,`validCount`])!d[t]&&J[t]&&j.push(...new u({id:`${n}-${Z[t]}`,keys:i,mask:t===`cellCount`?P:F,output:J[t],operation:`count`}).getCommandNodes(e));let{maxBufferSize:Y,maxStorageBufferBindingSize:oe}=e.device.limits,X=Math.min(Y,oe);for(let[t,r]of Q){let a=d[t];if(!a||(w||y)&&(t===`sum`||t===`mean`)||D&&t!==`sum`&&t!==`mean`)continue;let o={id:`${n}-${Z[t]}`,keys:i,mask:t===`cellCount`?P:F},s=r===`count`?new u({...o,output:a,operation:r}):new u({...o,values:M,output:a,operation:r,maxReductionScratchBytes:r===`mean`?2*X:r===`sum`?X:void 0});j.push(...s.getCommandNodes(e))}return(w||y)&&j.push(...ne(e,n,r,{weighted:_,needsMean:x,needsVariance:v,needsWeightSum:S,sortedSums:w,canonicalValues:M,canonicalValidity:N,valueMask:F,sortRows:I,contributions:z,weightContributions:B,validCount:q,weightDenominatorPlan:this.weightDenominatorPlan})),j.push(...b(e,n,r.producerOverflow,d.status?.incomplete,d,r.incompleteSources,Z)),j}validateBindings(e){let{id:t,props:r}=this,i=W(this.sumOrder,r);T(t,`zoneCapacity`,r.zoneCapacity,1,i?ae(e.device):ie(e.device));let a=[r.zones,r.zoneDictionary,r.producerOverflow,...r.incompleteSources??[],r.parameters,...z(r.values),...O(r.output)];C(t,e,a),M(e,t,Object.fromEntries(a.map((e,t)=>[`view.${t}`,e]))),L(t,e,r.values,[]);for(let r of a)r&&N(e.device,t,r.buffer.id,n(r).size,`reduce the packed raster or zone capacity`,r.buffer.byteLength);for(let[n,a]of[[`per-cell planes and sort scratch`,r.grid.width*r.grid.height*4],[`zone scratch`,r.zoneCapacity*4],[`sorted segment offsets`,i?(r.zoneCapacity+1)*4:0],[`dictionary validation`,r.zoneDictionary?4:0]])N(e.device,t,n,a,`reduce grid dimensions or zoneCapacity`)}};function le(e,t){return t||!!(e.validCount||e.sum||e.mean||e.minimum||e.maximum)}function ue(e,t,n){if(e.storage.kind!==`buffer`||e.format!==`float32`||e.scale!==void 0||e.offset!==void 0||e.noDataValue!==void 0)return!1;if(e.validity)return!0;let r=e.storage.values;return r.format!==`float32`||r.byteStride!==4||r.length<n?!1:O(t).every(e=>e.buffer!==r.buffer)}export{q as n,ce as t};