import{R as e}from"./dist-DkmyNt-b.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{t as n}from"./gpu-raster-DyQ7IG51.js";import{d as r,n as i,r as a}from"./construction-snapshot-DoJVhTks.js";import{a as o}from"./graph-chunk-dispatch-DLy3DHz3.js";import{D as s,N as c,O as l,_ as u,f as d,j as f,l as p,o as m,v as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as g,d as _,i as v,r as y}from"./raster-band-utils-CSuUYOxG.js";import{t as b}from"./raster-view-validation-CV1Y_wvR.js";import{n as x,r as S,t as C}from"./raster-producer-completeness-Bys9kbvJ.js";import{t as w}from"./gpu-group-aggregation-DVEv2MBW.js";import{t as T}from"./gpu-segmented-reduction-CKOHljCl.js";import{t as E}from"./gpu-sort-DJW-ayr2.js";import{t as D}from"./binary-search-wgsl-KqEjkes6.js";import{t as O}from"./sorted-segment-offsets-CEdZBaHs.js";import{a as k}from"./sorted-segment-sums-CXGMYNg_.js";import{a as A,n as j}from"./raster-grid-metadata-DO6MhI3g.js";import{a as M,p as N,t as P}from"./wgsl-common-BKrfDSni.js";import{s as F,t as I}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as L,t as R}from"./gpu-group-statistics-Dv3VaXRj.js";var z=`raster-zonal-distribution`,B=4294967295;function V(e=B){return u(z,`ignoredZone`,e,0,B),Uint32Array.of(e)}function H(e){return e.storage.kind!==`buffer`||e.format!==`float32`||e.noDataValue!==void 0||e.scale!==void 0||e.offset!==void 0}var U=m(4),W=m(4,1),G=m(4,1),K=m(4),q=8192,J=`${M}
fn getDistributionKey(value: f32) -> u32 {
  let magnitudeBits = bitcast<u32>(value) & 0x7fffffffu;
  return select(getOrderedKey(value), 0x80000000u, magnitudeBits == 0u);
}
`;function Y(e,t,n,i,a){let{grid:o,values:s,zones:c,parameters:l,zoneCapacity:u,histogramEdges:d,output:f}=n,{complete:p,overflow:m,inputIncomplete:h,invalidInput:g}=f.status??{},_=!!f.majority&&u<=L(e.device)&&e.device.limits.maxUniformBufferBindingSize>=64,y=!!(f.median||f.majority&&!_),b=H(s)?v(e,`${t}-values`,s,o,!0):{band:s,nodes:[]},S=b.band,C=[...b.nodes],T=m??(p?r(e,`${t}-overflow`,`uint32`,1):void 0);T&&C.push(I(e,{id:`${t}-overflow-reset`,operation:z,view:T,type:`u32`,value:`0u`})),C.push(...x(e,t,n.producerOverflow,h,{},n.incompleteSources));let E=r(e,`${t}-zone-keys`,`uint32`,i),D=y?r(e,`${t}-value-keys`,`uint32`,i):void 0,O=[{name:`values`,view:S.storage.values,type:`f32`,access:`read`},{name:`zones`,view:c,type:`u32`,access:`read`},{name:`zoneKeys`,view:E,type:`u32`,access:`read_write`}];D&&O.push({name:`valueKeys`,view:D,type:`u32`,access:`read_write`}),l&&O.push({name:`parameters`,view:l,type:`u32`,access:`read`}),S.validity&&O.push({name:`sourceValidity`,view:S.validity,type:`u32`,access:`read`}),T&&O.push({name:`overflowFlag`,view:T,type:`atomic<u32>`,access:`read_write`}),C.push(F(e,{id:`${t}-prepare`,operation:z,variant:`prepare`,bindings:O,invocationCount:i,declarations:`${N}
${D?J:``}
const ZONE_COUNT: u32 = ${u}u;`,body:`let zone = zones[zonesOffset + index];
  let ignoredZone = ${l?`parameters[parametersOffset]`:`${B}u`};
  let assigned = zone != ignoredZone;
  let value = values[valuesOffset + index];
  let includeValue = assigned && zone < ZONE_COUNT && isFiniteValue(value)${S.validity?` && sourceValidity[sourceValidityOffset + index] != 0u`:``};
  zoneKeys[zoneKeysOffset + index] = select(ZONE_COUNT, zone, includeValue);
  ${D?`valueKeys[valueKeysOffset + index] = select(0u, getDistributionKey(value), includeValue);`:``}
  ${T?`if (assigned && zone >= ZONE_COUNT) { atomicStore(&overflowFlag[overflowFlagOffset], 1u); }`:``}`})),d&&C.push(...Z(e,t,{edges:d,histogram:f.histogram,invalidInput:g,inputIncomplete:h,values:S.storage.values,zoneKeys:E,zoneCapacity:u,binCount:a}));let k=D?X(e,t,E,D,u):void 0;k&&C.push(...k.nodes);let A,j,M;if(_?(A=r(e,`${t}-grouped-counts`,`uint32`,u),j=r(e,`${t}-grouped-majority`,`float32`,u),C.push(...new R({id:`${t}-grouped`,keys:E,keyCount:u,columns:[{values:S.storage.values,statistics:[`mode`],output:{modes:j}}],output:{keys:r(e,`${t}-grouped-keys`,`uint32`,u),rowCount:A,status:{count:r(e,`${t}-grouped-count`,`uint32`,1),overflow:r(e,`${t}-grouped-overflow`,`uint32`,1)}}}).getCommandNodes(e))):f.majority&&k&&(M=r(e,`${t}-majority-keys`,`uint32`,u),C.push(...Q(e,t,{cellCount:i,zoneCapacity:u,sortedZones:k.sortedZones,sortedValues:k.sortedValues,segmentOffsets:k.segmentOffsets,majorityKeys:M}))),f.median||f.majority||f.validCount||f.validity){let n=k?void 0:A;!k&&!n&&(n=r(e,`${t}-accepted-counts`,`uint32`,u),C.push(...new w({id:`${t}-count-accepted`,keys:E,output:n,operation:`count`}).getCommandNodes(e))),C.push($(e,t,u,{output:f,counts:n,segmentOffsets:k?.segmentOffsets,sortedValues:k?.sortedValues,majorityKeys:M,groupedMajority:j}))}if(p){let n=[{name:`overflowFlag`,view:T,type:`u32`,access:`read`}];h&&n.push({name:`inputIncomplete`,view:h,type:`u32`,access:`read`}),g&&n.push({name:`invalidInput`,view:g,type:`u32`,access:`read`}),C.push(F(e,{id:`${t}-complete`,operation:z,variant:`complete`,bindings:[...n,{name:`complete`,view:p,type:`u32`,access:`read_write`}],invocationCount:1,body:`complete[completeOffset] = u32(${n.map(({name:e})=>`${e}[${e}Offset] == 0u`).join(` && `)});`}))}return C}function X(e,t,n,i,a){let o=n.length,s=r(e,`${t}-value-order`,`uint32`,o),c=r(e,`${t}-zones-in-value-order`,`uint32`,o),l=r(e,`${t}-sorted-zones`,`uint32`,o),u=r(e,`${t}-sorted-values`,`uint32`,o),d=r(e,`${t}-segment-offsets`,`uint32`,a+1);return{nodes:[...new E({id:`${t}-sort-value`,keys:i,values:n,outputKeys:s,outputValues:c}).getCommandNodes(e),...new E({id:`${t}-sort-zone`,keys:c,values:s,outputKeys:l,outputValues:u,keyBits:k(a)}).getCommandNodes(e),O(e,{id:`${t}-find-segment-offsets`,operation:z,segmentCount:a,sortedKeys:l,segmentOffsets:d})],sortedZones:l,sortedValues:u,segmentOffsets:d}}function Z(e,t,n){let{edges:i,histogram:a,invalidInput:o,inputIncomplete:s,values:c,zoneKeys:l,zoneCapacity:u,binCount:d}=n,f=r(e,`${t}-edge-keys`,`uint32`,i.length),p=r(e,`${t}-bin-keys`,`uint32`,l.length),m=[{name:`invalidEdges`,view:o,type:`u32`,access:`read`},{name:`histogram`,view:a,type:`u32`,access:`read_write`}];return s&&m.push({name:`inputIncomplete`,view:s,type:`u32`,access:`read`}),[I(e,{id:`${t}-invalid-edges-reset`,operation:z,view:o,type:`u32`,value:`0u`}),F(e,{id:`${t}-check-edges`,operation:z,variant:`check-edges`,bindings:[{name:`edges`,view:i,type:`f32`,access:`read`},{name:`edgeKeys`,view:f,type:`u32`,access:`read_write`},{name:`invalidEdges`,view:o,type:`atomic<u32>`,access:`read_write`}],invocationCount:i.length,declarations:`${N}
${J}`,body:`let edge = edges[edgesOffset + index];
  let key = getDistributionKey(edge);
  edgeKeys[edgeKeysOffset + index] = key;
  if (!isFiniteValue(edge) || (index > 0u && getDistributionKey(edges[edgesOffset + index - 1u]) >= key)) {
    atomicStore(&invalidEdges[invalidEdgesOffset], 1u);
  }`}),F(e,{id:`${t}-bin-keys`,operation:z,variant:`bin-keys`,bindings:[{name:`invalidEdges`,view:o,type:`u32`,access:`read`},{name:`edgeKeys`,view:f,type:`u32`,access:`read`},{name:`zoneKeys`,view:l,type:`u32`,access:`read`},{name:`values`,view:c,type:`f32`,access:`read`},{name:`binKeys`,view:p,type:`u32`,access:`read_write`}],invocationCount:l.length,declarations:`const ZONE_COUNT: u32 = ${u}u;
const BIN_COUNT: u32 = ${d}u;
${J}
${D(`edgeKeys`)}`,body:`let zone = zoneKeys[zoneKeysOffset + index];
  var binKey = 0xffffffffu;
  if (zone < ZONE_COUNT && invalidEdges[invalidEdgesOffset] == 0u) {
    let key = getDistributionKey(values[valuesOffset + index]);
    if (key >= edgeKeys[edgeKeysOffset] && key <= edgeKeys[edgeKeysOffset + BIN_COUNT]) {
      // Upper bound puts an interior edge in the next bin. Only the final edge is clamped back.
      let bin = min(upperBoundEdgeKeys(1u, BIN_COUNT + 1u, key) - 1u, BIN_COUNT - 1u);
      binKey = zone * BIN_COUNT + bin;
    }
  }
  binKeys[binKeysOffset + index] = binKey;`}),...new w({id:`${t}-histogram-counts`,keys:p,output:a,operation:`count`}).getCommandNodes(e),F(e,{id:`${t}-histogram-guard`,operation:z,variant:`histogram-guard`,bindings:m,invocationCount:a.length,body:`if (invalidEdges[invalidEdgesOffset] != 0u${s?` || inputIncomplete[inputIncompleteOffset] != 0u`:``}) {
    histogram[histogramOffset + index] = 0xffffffffu;
  }`})]}function Q(e,t,n){let{cellCount:i,zoneCapacity:a,sortedZones:o,sortedValues:s,segmentOffsets:c,majorityKeys:l}=n,u=r(e,`${t}-run-frequencies`,`uint32`,i),d=r(e,`${t}-majority-candidates`,`uint32`,i),f=r(e,`${t}-maximum-frequency`,`uint32`,a),p={name:`sortedZones`,view:o,type:`u32`,access:`read`},m={name:`sortedValues`,view:s,type:`u32`,access:`read`},h=`const ZONE_COUNT: u32 = ${a}u;`;return[F(e,{id:`${t}-run-frequencies`,operation:z,variant:`run-frequencies`,invocationCount:i,bindings:[p,m,{name:`segmentOffsets`,view:c,type:`u32`,access:`read`},{name:`frequencies`,view:u,type:`u32`,access:`read_write`}],declarations:`${h}
${D(`sortedValues`)}`,body:`let zone = sortedZones[sortedZonesOffset + index];
  var frequency = 0u;
  if (zone < ZONE_COUNT) {
    let key = sortedValues[sortedValuesOffset + index];
    let first = segmentOffsets[segmentOffsetsOffset + zone];
    if (index == first || sortedValues[sortedValuesOffset + index - 1u] != key) {
      let last = segmentOffsets[segmentOffsetsOffset + zone + 1u];
      frequency = upperBoundSortedValues(index + 1u, last, key) - index;
    }
  }
  frequencies[frequenciesOffset + index] = frequency;`}),...new T({id:`${t}-maximum-frequency`,input:u,segmentOffsets:c,output:f,operation:`max`}).getCommandNodes(e),F(e,{id:`${t}-majority-candidates`,operation:z,variant:`majority-candidates`,invocationCount:i,bindings:[p,m,{name:`frequencies`,view:u,type:`u32`,access:`read`},{name:`maximumFrequency`,view:f,type:`u32`,access:`read`},{name:`candidates`,view:d,type:`u32`,access:`read_write`}],declarations:h,body:`let zone = sortedZones[sortedZonesOffset + index];
  let frequency = frequencies[frequenciesOffset + index];
  var key = 0xffffffffu;
  if (zone < ZONE_COUNT && frequency == maximumFrequency[maximumFrequencyOffset + zone]) {
    key = sortedValues[sortedValuesOffset + index];
  }
  candidates[candidatesOffset + index] = key;`}),...new T({id:`${t}-majority-tie-break`,input:d,segmentOffsets:c,output:l,operation:`min`}).getCommandNodes(e)]}function $(e,t,n,r){let{output:i,counts:a,segmentOffsets:o,sortedValues:s,majorityKeys:c,groupedMajority:l}=r,{median:u,majority:d,validity:f,validCount:p}=i,m=i.status?.inputIncomplete,h=o?[{name:`segmentOffsets`,view:o,type:`u32`,access:`read`}]:[{name:`counts`,view:a,type:`u32`,access:`read`}];u&&h.push({name:`sortedValues`,view:s,type:`u32`,access:`read`}),l?h.push({name:`groupedMajority`,view:l,type:`u32`,access:`read`}):c&&h.push({name:`majorityKeys`,view:c,type:`u32`,access:`read`}),m&&h.push({name:`inputIncomplete`,view:m,type:`u32`,access:`read`});for(let[e,t]of Object.entries({median:u,majority:d,validity:f,validCount:p}))t&&h.push({name:e,view:t,type:`u32`,access:`read_write`});return F(e,{id:`${t}-summary`,operation:z,variant:`summary`,bindings:h,invocationCount:n,declarations:`${u||c?P:``}
${u?`
fn halveLargeMidpointOperand(bits: u32) -> f32 {
  // Only used for a large same-sign midpoint. An operand whose half is subnormal
  // is too small to affect that result.
  if ((bits & 0x7fffffffu) < 0x01000000u) {
    return 0.0;
  }
  // Halve a normal f32 by decrementing its exponent. An integer operation
  // keeps the backend from moving the division after the addition.
  return bitcast<f32>(bits - 0x00800000u);
}

fn middleAverage(lower: f32, upper: f32) -> f32 {
  let lowerBits = bitcast<u32>(lower);
  let upperBits = bitcast<u32>(upper);
  let sameSign = ((lowerBits ^ upperBits) & 0x80000000u) == 0u;
  let maximumMagnitude = max(lowerBits & 0x7fffffffu, upperBits & 0x7fffffffu);
  // 0x7effffff is half the largest finite f32.
  if (sameSign && maximumMagnitude > 0x7effffffu) {
    return halveLargeMidpointOperand(lowerBits) + halveLargeMidpointOperand(upperBits);
  }
  // Add first for ordinary values and for opposite-sign cancellation.
  return (lower + upper) * 0.5;
}`:``}`,body:`${o?`let first = segmentOffsets[segmentOffsetsOffset + index];
  let last = segmentOffsets[segmentOffsetsOffset + index + 1u];
  let acceptedCount = last - first;`:`let acceptedCount = counts[countsOffset + index];`}
  let incomplete = ${m?`inputIncomplete[inputIncompleteOffset] != 0u`:`false`};
  let usable = acceptedCount != 0u && !incomplete;
  ${f?`validity[validityOffset + index] = u32(usable);`:``}
  ${p?`validCount[validCountOffset + index] = select(acceptedCount, 0xffffffffu, incomplete);`:``}
  ${d?`var majorityBits = 0x7fc00000u;
  if (usable) {
    majorityBits = ${l?`groupedMajority[groupedMajorityOffset + index]`:`bitcast<u32>(decodeOrderedKey(majorityKeys[majorityKeysOffset + index]))`};
  }
  majority[majorityOffset + index] = majorityBits;`:``}
  ${u?`var medianBits = 0x7fc00000u;
  if (usable) {
    let lower = sortedValues[sortedValuesOffset + first + (acceptedCount - 1u) / 2u];
    let upper = sortedValues[sortedValuesOffset + first + acceptedCount / 2u];
    if (lower == upper) {
      medianBits = bitcast<u32>(decodeOrderedKey(lower));
    } else {
      medianBits = bitcast<u32>(middleAverage(decodeOrderedKey(lower), decodeOrderedKey(upper)));
    }
  }
  median[medianOffset + index] = select(medianBits, 0u, (medianBits & 0x7fffffffu) == 0u);`:``}`})}var ee=class{id;estimatedCommandNodeCount;props;cellCount;binCount;constructor(r){let o=i(r,[`id`,`grid`,`zones`,`values`,`zoneCapacity`,`parameters`,`histogramEdges`,`producerOverflow`,`incompleteSources`,`output`]),s=o.id??`raster-zonal-distribution`,l=i(o.output,[`histogram`,`median`,`majority`,`validCount`,`validity`,`status`]),d=Object.freeze({...l,status:l.status?a(s,l.status,[`complete`,`overflow`,`invalidInput`,`inputIncomplete`]):void 0}),m=Object.freeze({...o,grid:j(o.grid),values:Object.freeze(g(o.values)),incompleteSources:o.incompleteSources?Object.freeze([...o.incompleteSources]):void 0,output:d}),{grid:_,values:v,zones:x,zoneCapacity:w,parameters:T,histogramEdges:E}=m,D=A(s,_);u(s,`grid cell count`,D,1,U),u(s,`zoneCapacity`,w,1,W),f(x,[`uint32`],`${s} zones`),c(s,`zones`,x,D),T&&(f(T,[`uint32`],`${s} parameters`),c(s,`parameters`,T,1)),new n({id:`${s} values`,metadata:_,bands:[v]});for(let e of[`scale`,`offset`]){let n=v[e];t(s,n===void 0||Number.isFinite(Math.fround(n)),`values.${e} must fit in finite float32`)}t(s,v.storage.kind!==`texture`||!!(v.storage.view.texture.usage&e.SAMPLE),`values.storage.view.texture.usage must include Texture.SAMPLE`),t(s,!!(d.histogram||d.median||d.majority),`output must select at least one of histogram, median or majority`),t(s,!!d.histogram==!!E,`histogramEdges and output.histogram must be supplied together`),t(s,!!d.status?.invalidInput==!!E,`output.status.invalidInput is required with histogramEdges and only supported with histogramEdges`);let O=E?E.length-1:0;if(E){f(E,[`float32`],`${s} histogramEdges`),u(s,`histogramEdges bin count`,O,1,G);let e=w*O;u(s,`output.histogram row count`,e,1,K),f(d.histogram,[`uint32`],`${s} output.histogram`),c(s,`output.histogram`,d.histogram,e)}for(let e of[`median`,`majority`,`validity`,`validCount`]){let t=d[e];t&&(f(t,[e===`median`||e===`majority`?`float32`:`uint32`],`${s} output.${e}`),c(s,`output.${e}`,t,w))}for(let e of[`complete`,`overflow`,`invalidInput`,`inputIncomplete`]){let t=d.status?.[e];t&&(f(t,[`uint32`],`${s} output.status.${e}`),c(s,`output.status.${e}`,t,1))}let k=p(d);S(s,m.producerOverflow,d.status?.inputIncomplete,k,m.incompleteSources),b(s,[x,...y(v),...T?[T]:[],...E?[E]:[],...m.producerOverflow?[m.producerOverflow]:[],...m.incompleteSources??[]],k),this.id=s,this.props=m,this.cellCount=D,this.binCount=O,this.estimatedCommandNodeCount=24+(d.median||d.majority?256:0)+(d.majority?q:0)+C(m.producerOverflow,d.status?.inputIncomplete,{},m.incompleteSources),h(s,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n,cellCount:r,binCount:i}=this,{values:a,zones:c,zoneCapacity:f,histogramEdges:m,output:h}=n,g=[c,...y(a),n.parameters,m,n.producerOverflow,...n.incompleteSources??[],...p(h)];s(t,e,g),_(t,e,a,[]),o(e,t,Object.fromEntries(g.map((e,t)=>[`view.${t}`,e])));let v=Math.floor(e.device.limits.maxBufferSize/4);if(u(t,`grid cell count`,r,1,Math.min(v,d(e.device,4))),u(t,`zoneCapacity`,f,1,Math.min(v-1,d(e.device,4,1))),H(a)){let{limits:r}=e.device,i=8*r.maxComputeWorkgroupsPerDimension;l(t,`grid.width for raster band conversion`,n.grid.width,i),l(t,`grid.height for raster band conversion`,n.grid.height,i),l(t,`raster band conversion workgroup width`,8,r.maxComputeWorkgroupSizeX),l(t,`raster band conversion workgroup height`,8,r.maxComputeWorkgroupSizeY),l(t,`raster band conversion workgroup invocations`,64,r.maxComputeInvocationsPerWorkgroup),a.storage.kind===`buffer`?l(t,`raster band conversion workgroup storage bytes`,512,r.maxComputeWorkgroupStorageSize):l(t,`raster band conversion sampled textures`,1,r.maxSampledTexturesPerShaderStage),l(t,`raster band conversion storage bindings`,(a.storage.kind===`buffer`?3:2)+Number(!!a.validity),r.maxStorageBuffersPerShaderStage)}return Y(e,t,n,r,i)}};export{V as n,ee as t};