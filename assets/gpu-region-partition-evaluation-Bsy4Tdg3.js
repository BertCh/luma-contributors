import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./spatial-output-validation-j0DABPkV.js";import{a as n}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as r,D as i,O as a,_ as o,f as s,j as c,l,w as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{d,n as f}from"./construction-snapshot-DoJVhTks.js";import{t as p}from"./gpu-reduction-3lRYdrui.js";import{t as m}from"./gpu-sort-DJW-ayr2.js";import{n as h}from"./load-balanced-for-each-CnGbwNEl.js";import{s as g}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as _,c as v,o as y,t as b}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{d as ee,r as x}from"./wgsl-common-BKrfDSni.js";import{n as te,r as S,t as C}from"./regional-moment-wgsl-BUdJYT1Y.js";import{o as w}from"./weights-construction-snapshot-BSTQgOz3.js";import{n as T}from"./status-MPS6789t.js";import{t as ne}from"./rounded-difference-wgsl-DgXXQtNj.js";function re(e,t){let{id:n,operation:r,values:i,sortedRows:a,sortedKeys:o,offsets:s,origins:c,columnCount:l}=t,u=a.length,f=s.length-1,p=u*l,m=d(e,`${n}-high`,`float32`,p),h=d(e,`${n}-low`,`float32`,p),_=d(e,`${n}-next-high`,`float32`,p),v=d(e,`${n}-next-low`,`float32`,p),y=`${C}
const COLUMNS: u32 = ${l}u;
const LABELS: u32 = ${f}u;`,b=[g(e,{id:`${n}-prepare`,operation:r,invocationCount:p,declarations:y,bindings:[{name:`values`,view:i,type:`f32`,access:`read`},{name:`sortedRows`,view:a,type:`u32`,access:`read`},{name:`sortedKeys`,view:o,type:`u32`,access:`read`},{name:`origins`,view:c,type:`f32`,access:`read`},{name:`offsets`,view:s,type:`u32`,access:`read`},{name:`high`,view:m,type:`f32`,access:`read_write`},{name:`low`,view:h,type:`f32`,access:`read_write`}],body:`let row = index / COLUMNS;
  var moment = vec2<f32>(0.0);
  if (sortedKeys[sortedKeysOffset + row] < LABELS) {
    moment = subtractRegionalValue(values[valuesOffset + sortedRows[sortedRowsOffset + row] * COLUMNS + index % COLUMNS],
      origins[originsOffset + sortedKeys[sortedKeysOffset + row] * COLUMNS + index % COLUMNS], offsets[offsetsOffset]);
  }
  high[highOffset + index] = moment.x;
  low[lowOffset + index] = moment.y;`})];for(let t=1;t<u;t*=2)b.push(g(e,{id:`${n}-stage-${t}`,operation:r,invocationCount:p,declarations:`${y}\noverride MOMENT_STRIDE: u32;`,constants:{MOMENT_STRIDE:t},bindings:[{name:`keys`,view:o,type:`u32`,access:`read`},{name:`offsets`,view:s,type:`u32`,access:`read`},{name:`high`,view:m,type:`f32`,access:`read`},{name:`low`,view:h,type:`f32`,access:`read`},{name:`nextHigh`,view:_,type:`f32`,access:`read_write`},{name:`nextLow`,view:v,type:`f32`,access:`read_write`}],body:`let row = index / COLUMNS;
  var moment = vec2<f32>(high[highOffset + index], low[lowOffset + index]);
  if (row >= MOMENT_STRIDE && keys[keysOffset + row] == keys[keysOffset + row - MOMENT_STRIDE]) {
    let previous = index - MOMENT_STRIDE * COLUMNS;
    moment = addRegionalMoment(vec2<f32>(high[highOffset + previous], low[lowOffset + previous]), moment, offsets[offsetsOffset]);
  }
  nextHigh[nextHighOffset + index] = moment.x;
  nextLow[nextLowOffset + index] = moment.y;`})),[m,_]=[_,m],[h,v]=[v,h];return b.push(g(e,{id:`${n}-finish`,operation:r,invocationCount:f*l,declarations:y,bindings:[{name:`offsets`,view:s,type:`u32`,access:`read`},{name:`high`,view:m,type:`f32`,access:`read`},{name:`low`,view:h,type:`f32`,access:`read`},{name:`sums`,view:t.high,type:`f32`,access:`read_write`},{name:`residuals`,view:t.low,type:`f32`,access:`read_write`}],body:`let label = index / COLUMNS;
  let begin = offsets[offsetsOffset + label];
  let end = offsets[offsetsOffset + label + 1u];
  var moment = vec2<f32>(0.0);
  if (end > begin) {
    let source = (end - 1u) * COLUMNS + index % COLUMNS;
    moment = vec2<f32>(high[highOffset + source], low[lowOffset + source]);
  }
  sums[sumsOffset + index] = moment.x;
  residuals[residualsOffset + index] = moment.y;`})),b}var E=`GPURegionPartitionEvaluation`,D=256;function ie(e){return s(e,8)}function ae(e){return s(e,4,1)}function oe(e){return s(e,4)}var O={regionCount:0,withinSumOfSquares:1,betweenSumOfSquares:2,totalSumOfSquares:3,minimumSize:4,maximumSize:5,crossLinkFraction:6,ignoredRows:7,pseudoF:8,length:9},k=class{id;props;constructor(n){let r=f(n,[`id`,`values`,`columnCount`,`labels`,`labelCapacity`,`labelsComplete`,`weights`,`output`]);n=Object.freeze({...r,weights:r.weights?w(r.weights):void 0,output:f(r.output,[`summary`,`regionSizes`,`regionWithinSumOfSquares`,`regionMeans`,`labelsComplete`,`invalidRowCount`])});let i=n.id??`region-partition-evaluation`;this.id=i,this.props=n;let a=n.columnCount??1,{output:s}=n;o(i,`columnCount`,a,1,32),c(n.values,[`float32`],`${i} values`),c(n.labels,[`uint32`],`${i} labels`),e(i,n.labelsComplete===void 0||s.labelsComplete!==void 0,`output.labelsComplete is required when labelsComplete is supplied`,{code:`MISSING_PROP`,path:`output.labelsComplete`,received:s.labelsComplete,expected:`a uint32 provenance output`});for(let[e,t]of[[`labelsComplete`,n.labelsComplete],[`output.labelsComplete`,s.labelsComplete]])t&&(c(t,[`uint32`],`${i} ${e}`),o(i,`${e}.length`,t.length,1));let d=n.labels.length;(d<1||n.values.length!==d*a)&&e(i,!1,`values length must equal labels.length * columnCount; received props.values.length=${n.values.length}`);let p=n.labelCapacity??d;if(o(i,`labelCapacity`,p),n.weights&&y(n.weights)&&n.weights.status&&T(`${i} weights.status`,n.weights.status),n.weights){S(i,n.weights);let e=[{name:`weights.status`,status:n.weights.status},...y(n.weights)?n.weights.chunks.map((e,t)=>({name:`weights.chunks[${t}].weights.status`,status:e.weights.status})):[]];for(let t of e)for(let[e,n]of Object.entries(t.status??{}))n&&c(n,[`uint32`],`${i} ${t.name}.${e}`)}n.weights&&v(i,n.weights)!==d&&e(i,!1,`weights row count must equal labels.length; received rows=${d}`),c(s.summary,[`float32`],`${i} output.summary`),s.summary.length<O.length&&e(i,!1,`output.summary must hold ${O.length} words; received output.summary.length=${s.summary.length}, GPU_REGION_PARTITION_EVALUATION_LAYOUT.length=${O.length}`),s.regionSizes&&(c(s.regionSizes,[`uint32`],`${i} output.regionSizes`),s.regionSizes.length<p&&e(i,!1,`output.regionSizes must hold labelCapacity entries; received output.regionSizes.length=${s.regionSizes.length}`)),s.regionWithinSumOfSquares&&(c(s.regionWithinSumOfSquares,[`float32`],`${i} output.regionWithinSumOfSquares`),s.regionWithinSumOfSquares.length<p&&e(i,!1,`output.regionWithinSumOfSquares must hold labelCapacity entries; received output.regionWithinSumOfSquares.length=${s.regionWithinSumOfSquares.length}`)),s.regionMeans&&(c(s.regionMeans,[`float32`],`${i} output.regionMeans`),s.regionMeans.length<p*a&&e(i,!1,`output.regionMeans must hold labelCapacity * columnCount entries; received output.regionMeans.length=${s.regionMeans.length}`)),s.invalidRowCount&&(c(s.invalidRowCount,[`uint32`],`${i} output.invalidRowCount`),e(i,s.invalidRowCount.length>=1,`output.invalidRowCount must hold one row`)),t(this.id,Object.fromEntries(l(n.output).map((e,t)=>[`output[${t}]`,e])),[[s.regionSizes,s.regionMeans],[s.summary,s.invalidRowCount]]),u(i,[s.summary,s.regionSizes,s.regionWithinSumOfSquares,s.regionMeans,s.invalidRowCount,s.labelsComplete],[n.values,n.labels,n.labelsComplete,...n.weights?_(n.weights):[]])}getCommandNodes(e){let{id:t,props:s}=this,{values:c,labels:u,weights:f,output:v}=s;i(t,e,[c,u,v.summary,v.regionSizes,v.regionWithinSumOfSquares,v.regionMeans,v.invalidRowCount,v.labelsComplete,s.labelsComplete,...f?_(f):[]]),n(e,t,{values:c,labels:u,labelsComplete:s.labelsComplete,...Object.fromEntries(l(v).map((e,t)=>[`output[${t}]`,e])),...Object.fromEntries((f?_(f):[]).map((e,t)=>[`weights[${t}]`,e]))});let y=u.length,S=s.columnCount??1,w=s.labelCapacity??y,T=Math.max(1,Math.ceil(e.device.limits.minStorageBufferOffsetAlignment/4));a(t,`labels rows`,y,ie(e.device)),o(t,`labelCapacity`,w,1,ae(e.device)),a(t,`labelCapacity x columnCount`,w*S,oe(e.device));for(let[n,i]of[[`region table scratch`,w*S*4],[`region origin modes`,w*S*4],[`region centroid scratch`,w*S*4],[`global coordinate scratch`,S*4],[`label offsets`,(w+1)*4],[`row scratch`,y*4],[`link counts`,f?y*8:0],[`row tile counts`,Math.ceil(y/D)*20],[`row tile sums`,Math.ceil(y/D)*S*8],[`label tile counts`,Math.ceil(w/D)*12],[`summary integer result slots`,7*T*4],[`summary square result slots`,3*T*4]])r(e.device,t,n,i,`reduce rows, labelCapacity or columnCount`);let k=v.regionSizes??d(e,`${t}-sizes`,`uint32`,w),A=v.regionWithinSumOfSquares??d(e,`${t}-within`,`float32`,w),j=f?d(e,`${t}-link-counts`,`uint32`,2*y):void 0,M=d(e,`${t}-label-offsets`,`uint32`,w+1),N=d(e,`${t}-region-column-sums`,`float32`,w*S),P=d(e,`${t}-region-residuals`,`float32`,w*S),se=d(e,`${t}-centroid-residuals`,`float32`,w*S),F=d(e,`${t}-global-origins`,`float32`,S),I=d(e,`${t}-region-origins`,`float32`,w*S),L=d(e,`${t}-region-origin-modes`,`uint32`,w*S),R=d(e,`${t}-global-origin-modes`,`uint32`,S),z=d(e,`${t}-region-centroids`,`float32`,w*S),B=d(e,`${t}-region-column-deviations`,`float32`,w*S),V=`const ROWS: u32 = ${y}u;
const COLUMNS: u32 = ${S}u;
const LABELS: u32 = ${w}u;`,ce=d(e,`${t}-sort-keys`,`uint32`,y),le=d(e,`${t}-row-ids`,`uint32`,y),H=d(e,`${t}-sorted-keys`,`uint32`,y),U=d(e,`${t}-sorted-rows`,`uint32`,y),W=d(e,`${t}-used-labels`,`uint32`,y),ue=Math.max(1,Math.ceil(Math.log2(w+1))),G=[g(e,{id:`${t}-sort-keys`,operation:E,variant:`sort-keys`,bindings:[{name:`labels`,view:u,type:`u32`,access:`read`},{name:`values`,view:c,type:`f32`,access:`read`},{name:`sortKeys`,view:ce,type:`u32`,access:`read_write`},{name:`usedLabels`,view:W,type:`u32`,access:`read_write`},{name:`rowIds`,view:le,type:`u32`,access:`read_write`}],invocationCount:y,declarations:`${V}
${ee}`,body:`let label = labels[labelsOffset + index];
  var isUsed = label < LABELS;
  for (var column = 0u; column < COLUMNS; column++) {
    isUsed = isUsed && isFiniteFloat(values[valuesOffset + index * COLUMNS + column]);
  }
  sortKeys[sortKeysOffset + index] = select(LABELS, label, isUsed);
  usedLabels[usedLabelsOffset + index] = select(0xffffffffu, label, isUsed);
  rowIds[rowIdsOffset + index] = index;`}),...new m({id:`${t}-sort`,keys:ce,values:le,outputKeys:H,outputValues:U,keyBits:ue}).getCommandNodes(e),g(e,{id:`${t}-label-offsets`,operation:E,variant:`label-offsets`,bindings:[{name:`sortedKeys`,view:H,type:`u32`,access:`read`},{name:`labelOffsets`,view:M,type:`u32`,access:`read_write`},{name:`sizes`,view:k,type:`u32`,access:`read_write`}],invocationCount:w,declarations:`${V}
fn getLowerBound(key: u32) -> u32 {
  var low = 0u;
  var high = ROWS;
  while (low < high) {
    let middle = low + (high - low) / 2u;
    if (sortedKeys[sortedKeysOffset + middle] < key) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  return low;
}`,body:`let first = getLowerBound(index);
  let end = getLowerBound(index + 1u);
  labelOffsets[labelOffsetsOffset + index] = first;
  sizes[sizesOffset + index] = end - first;
  if (index + 1u == LABELS) {
    labelOffsets[labelOffsetsOffset + LABELS] = end;
  }`}),g(e,{id:`${t}-region-origins`,operation:E,variant:`region-origins`,invocationCount:w*S,declarations:V,bindings:[{name:`values`,view:c,type:`f32`,access:`read`},{name:`sortedRows`,view:U,type:`u32`,access:`read`},{name:`labelOffsets`,view:M,type:`u32`,access:`read`},{name:`origins`,view:I,type:`f32`,access:`read_write`},{name:`regionModes`,view:L,type:`u32`,access:`read_write`},{name:`sortedKeys`,view:H,type:`u32`,access:`read`},{name:`globalOrigins`,view:F,type:`f32`,access:`read_write`},{name:`globalModes`,view:R,type:`u32`,access:`read_write`}],body:`let label = index / COLUMNS;
  let begin = labelOffsets[labelOffsetsOffset + label];
  var origin = 0.0;
  if (begin < labelOffsets[labelOffsetsOffset + label + 1u]) {
    origin = values[valuesOffset + sortedRows[sortedRowsOffset + begin] * COLUMNS + index % COLUMNS];
  }
  origins[originsOffset + index] = origin;
  regionModes[regionModesOffset + index] = 0u;
  if (index < COLUMNS) {
    var globalOrigin = 0.0;
    if (sortedKeys[sortedKeysOffset] < LABELS) {
      globalOrigin = values[valuesOffset + sortedRows[sortedRowsOffset] * COLUMNS + index];
    }
    globalOrigins[globalOriginsOffset + index] = globalOrigin;
    globalModes[globalModesOffset + index] = labelOffsets[labelOffsetsOffset];
  }`}),g(e,{id:`${t}-origin-signs`,operation:E,invocationCount:y*S,declarations:V,bindings:[{name:`values`,view:c,type:`f32`,access:`read`},{name:`labels`,view:W,type:`u32`,access:`read`},{name:`origins`,view:I,type:`f32`,access:`read`},{name:`regionModes`,view:L,type:`atomic<u32>`,access:`read_write`},{name:`globalOrigins`,view:F,type:`f32`,access:`read`},{name:`globalModes`,view:R,type:`atomic<u32>`,access:`read_write`}],body:`let label = labels[labelsOffset + index / COLUMNS];
  if (label >= LABELS) { return; }
  let column = index % COLUMNS;
  let value = values[valuesOffset + index];
  let origin = origins[originsOffset + label * COLUMNS + column];
  if ((value < 0.0 && origin > 0.0) || (value > 0.0 && origin < 0.0)) {
    atomicOr(&regionModes[regionModesOffset + label * COLUMNS + column], 1u);
  }
  let globalOrigin = globalOrigins[globalOriginsOffset + column];
  if ((value < 0.0 && globalOrigin > 0.0) || (value > 0.0 && globalOrigin < 0.0)) {
    atomicOr(&globalModes[globalModesOffset + column], 1u);
  }`}),g(e,{id:`${t}-select-origins`,operation:E,invocationCount:w*S,declarations:V,bindings:[{name:`origins`,view:I,type:`f32`,access:`read_write`},{name:`regionModes`,view:L,type:`u32`,access:`read`},{name:`globalOrigins`,view:F,type:`f32`,access:`read_write`},{name:`globalModes`,view:R,type:`u32`,access:`read`}],body:`if (regionModes[regionModesOffset + index] != 0u) { origins[originsOffset + index] = 0.0; }
  if (index < COLUMNS && globalModes[globalModesOffset + index] != 0u) {
    globalOrigins[globalOriginsOffset + index] = 0.0;
  }`}),...re(e,{id:`${t}-region-sums`,operation:E,values:c,sortedRows:U,sortedKeys:H,offsets:M,origins:I,columnCount:S,high:N,low:P}),...h(e,{id:`${t}-region-deviations`,operation:E,offsets:M,itemCapacity:y,laneCount:S,accumulatorType:`f32`,output:B,bindings:[{name:`values`,view:c,type:`f32`,access:`read`},{name:`sortedRows`,view:U,type:`u32`,access:`read`},{name:`regionSums`,view:N,type:`f32`,access:`read`},{name:`residuals`,view:P,type:`f32`,access:`read`},{name:`origins`,view:I,type:`f32`,access:`read`}],declarations:`${V}
${C}
fn getLoadBalancedContribution(label: u32, item: u32, column: u32) -> f32 {
  // A visited label has at least one row, so the count is positive.
  let size = loadBalancedOffsets[loadBalancedOffsetsOffset + label + 1u] - loadBalancedOffsets[loadBalancedOffsetsOffset + label];
  let zero = loadBalancedOffsets[loadBalancedOffsetsOffset];
  let cell = label * COLUMNS + column;
  let mean = divideRegionalMoment(vec2<f32>(regionSums[regionSumsOffset + cell], residuals[residualsOffset + cell]), f32(size), zero);
  let centered = subtractRegionalValue(values[valuesOffset + sortedRows[sortedRowsOffset + item] * COLUMNS + column], origins[originsOffset + cell], zero);
  let difference = addRegionalMoment(centered, -mean, zero);
  let delta = difference.x + difference.y;
  return delta * delta;
}`}),g(e,{id:`${t}-region-centroids`,operation:E,variant:`region-means`,bindings:[{name:`regionSums`,view:N,type:`f32`,access:`read`},{name:`residuals`,view:P,type:`f32`,access:`read`},{name:`origins`,view:I,type:`f32`,access:`read`},{name:`globalOrigins`,view:F,type:`f32`,access:`read`},{name:`labelOffsets`,view:M,type:`u32`,access:`read`},{name:`centroids`,view:z,type:`f32`,access:`read_write`},{name:`centroidResiduals`,view:se,type:`f32`,access:`read_write`},...v.regionMeans?[{name:`regionMeans`,view:v.regionMeans,type:`f32`,access:`read_write`}]:[]],invocationCount:w*S,declarations:`${V}
${x}
${C}`,body:`let label = index / COLUMNS;
  let size = labelOffsets[labelOffsetsOffset + label + 1u] - labelOffsets[labelOffsetsOffset + label];
  var globalFrameSum = 0.0;
  var globalFrameResidual = 0.0;
  var absoluteMean = getNaN();
  if (size > 0u) {
    let zero = labelOffsets[labelOffsetsOffset];
    let mean = divideRegionalMoment(vec2<f32>(regionSums[regionSumsOffset + index], residuals[residualsOffset + index]), f32(size), zero);
    // The regional sum in the global frame: local sum plus size times the origin offset, kept
    // as a split sum so the between-region contrast can be formed before any division.
    let relativeOrigin = subtractRegionalValue(origins[originsOffset + index], globalOrigins[globalOriginsOffset + index % COLUMNS], zero);
    let relative = addRegionalMoment(vec2<f32>(regionSums[regionSumsOffset + index], residuals[residualsOffset + index]),
      multiplyRegionalMoment(relativeOrigin, f32(size), zero), zero);
    globalFrameSum = relative.x;
    globalFrameResidual = relative.y;
    let absolute = addRegionalMoment(vec2<f32>(origins[originsOffset + index], 0.0), mean, zero);
    absoluteMean = absolute.x + absolute.y;
  }
  centroids[centroidsOffset + index] = globalFrameSum;
  centroidResiduals[centroidResidualsOffset + index] = globalFrameResidual;
  ${v.regionMeans?`regionMeans[regionMeansOffset + index] = absoluteMean;`:``}`}),g(e,{id:`${t}-region-within`,operation:E,variant:`region-within`,bindings:[{name:`regionDeviations`,view:B,type:`f32`,access:`read`},{name:`within`,view:A,type:`f32`,access:`read_write`}],invocationCount:w,declarations:V,body:`var ssd = 0.0;
  for (var column = 0u; column < COLUMNS; column++) {
    ssd += regionDeviations[regionDeviationsOffset + index * COLUMNS + column];
  }
  within[withinOffset + index] = ssd;`})];if(f&&j)for(let n of b(f)){let r=n.isWhole?j:d(e,`${t}-link-counts${n.idSuffix}`,`uint32`,2*n.rowCount);G.push(...h(e,{id:`${t}-links${n.idSuffix}`,operation:E,offsets:n.weights.offsets,itemCapacity:n.weights.neighbors.length,accumulatorType:`vec2<u32>`,output:r,bindings:[{name:`neighbors`,view:n.weights.neighbors,type:`u32`,access:`read`},{name:`labels`,view:W,type:`u32`,access:`read`}],declarations:`${V}${n.constantsWGSL?`\n${n.constantsWGSL}`:``}
fn getLoadBalancedContribution(row: u32, item: u32, lane: u32) -> vec2<u32> {
  let own = labels[labelsOffset + ${n.isWhole?`row`:`WEIGHTS_ROW_START + row`}];
  let other = labels[labelsOffset + neighbors[neighborsOffset + item]];
  if (own >= LABELS || other >= LABELS) {
    return vec2<u32>();
  }
  return vec2<u32>(1u, select(0u, 1u, other != own));
}`})),n.isWhole||G.push(g(e,{id:`${t}-link-counts-copy${n.idSuffix}`,operation:E,variant:`link-counts-copy`,bindings:[{name:`chunkLinks`,view:r,type:`u32`,access:`read`},{name:`links`,view:j,type:`u32`,access:`read_write`}],invocationCount:2*n.rowCount,declarations:n.constantsWGSL,body:`links[linksOffset + 2u * WEIGHTS_ROW_START + index] = chunkLinks[chunkLinksOffset + index];`}))}let K=Math.ceil(y/D),q=Math.ceil(w/D),J=d(e,`${t}-row-counts`,`uint32`,K*5),de=d(e,`${t}-row-sums`,`float32`,K*S*2),fe=d(e,`${t}-label-counts`,`uint32`,q*3),pe=d(e,`${t}-label-within`,`float32`,q),me=d(e,`${t}-label-between`,`float32`,q),he=d(e,`${t}-means`,`float32`,S),ge=d(e,`${t}-mean-residuals`,`float32`,S),_e=d(e,`${t}-deviations`,`float32`,K*S),ve=Array.from({length:4},(n,r)=>d(e,`${t}-summary-row-channel-${r}`,`uint32`,K)),ye=Array.from({length:3},(n,r)=>d(e,`${t}-summary-label-channel-${r}`,`uint32`,q)),be=d(e,`${t}-summary-total-squares`,`float32`,K),xe=d(e,`${t}-summary-count-totals`,`uint32`,7*T),Se=d(e,`${t}-summary-square-totals`,`float32`,3*T),Y=`${V}
const SUMMARY_TILE: u32 = ${D}u;
const ROW_TILES: u32 = ${K}u;
const LABEL_TILES: u32 = ${q}u;`,X=J,Z=de,Ce=[],Q=K,$=0;for(;Q>1;){let n=Math.ceil(Q/D),r=d(e,`${t}-mean-rows-${$}`,`uint32`,n*5),i=d(e,`${t}-mean-sums-${$}`,`float32`,n*S*2);Ce.push(g(e,{id:`${t}-mean-stage-${$++}`,operation:E,invocationCount:n*S,bindings:[{name:`rows`,view:X,type:`u32`,access:`read`},{name:`sums`,view:Z,type:`f32`,access:`read`},{name:`labelOffsets`,view:M,type:`u32`,access:`read`},{name:`nextRows`,view:r,type:`u32`,access:`read_write`},{name:`nextSums`,view:i,type:`f32`,access:`read_write`}],declarations:`${V}\n${C}`,body:`let group = index / COLUMNS;
  let column = index % COLUMNS;
  var count = 0u;
  var sum = vec2<f32>(0.0);
  for (var tile = group * ${D}u; tile < min((group + 1u) * ${D}u, ${Q}u); tile++) {
    count += rows[rowsOffset + 5u * tile];
    let source = 2u * (tile * COLUMNS + column);
    sum = addRegionalMoment(sum, vec2<f32>(sums[sumsOffset + source], sums[sumsOffset + source + 1u]), labelOffsets[labelOffsetsOffset]);
  }
  if (column == 0u) { nextRows[nextRowsOffset + 5u * group] = count; }
  nextSums[nextSumsOffset + 2u * index] = sum.x;
  nextSums[nextSumsOffset + 2u * index + 1u] = sum.y;`})),X=r,Z=i,Q=n}return G.push(g(e,{id:`${t}-row-tiles`,operation:E,variant:`row-tiles`,bindings:[{name:`values`,view:c,type:`f32`,access:`read`},{name:`labels`,view:W,type:`u32`,access:`read`},{name:`sourceLabels`,view:u,type:`u32`,access:`read`},{name:`globalOrigins`,view:F,type:`f32`,access:`read`},{name:`labelOffsets`,view:M,type:`u32`,access:`read`},...j?[{name:`links`,view:j,type:`u32`,access:`read`}]:[],{name:`rowCounts`,view:J,type:`u32`,access:`read_write`},{name:`rowSums`,view:de,type:`f32`,access:`read_write`}],invocationCount:K,declarations:`${Y}\n${C}`,body:`var labelled = 0u;
  var ignored = 0u;
  var invalid = 0u;
  var cross = 0u;
  var total = 0u;
  var sums: array<vec2<f32>, ${S}>;
  let firstRow = index * SUMMARY_TILE;
  for (var row = firstRow; row < min(firstRow + SUMMARY_TILE, ROWS); row++) {
    if (labels[labelsOffset + row] < LABELS) {
      labelled += 1u;
      ${j?`total += links[linksOffset + 2u * row]; cross += links[linksOffset + 2u * row + 1u];`:``}
      for (var column = 0u; column < COLUMNS; column++) {
        let zero = labelOffsets[labelOffsetsOffset];
        sums[column] = addRegionalMoment(sums[column], subtractRegionalValue(values[valuesOffset + row * COLUMNS + column], globalOrigins[globalOriginsOffset + column], zero), zero);
      }
    } else {
      ignored += 1u;
      // Labelled in the input, so it was left out for a non-finite value.
      invalid += select(0u, 1u, sourceLabels[sourceLabelsOffset + row] < LABELS);
    }
  }
  rowCounts[rowCountsOffset + 5u * index] = labelled;
  rowCounts[rowCountsOffset + 5u * index + 1u] = ignored;
  rowCounts[rowCountsOffset + 5u * index + 2u] = cross;
  rowCounts[rowCountsOffset + 5u * index + 3u] = total;
  rowCounts[rowCountsOffset + 5u * index + 4u] = invalid;
  for (var column = 0u; column < COLUMNS; column++) {
    rowSums[rowSumsOffset + 2u * (index * COLUMNS + column)] = sums[column].x;
    rowSums[rowSumsOffset + 2u * (index * COLUMNS + column) + 1u] = sums[column].y;
  }`}),...Ce,g(e,{id:`${t}-means`,operation:E,variant:`means`,bindings:[{name:`rowCounts`,view:X,type:`u32`,access:`read`},{name:`rowSums`,view:Z,type:`f32`,access:`read`},{name:`labelOffsets`,view:M,type:`u32`,access:`read`},{name:`means`,view:he,type:`f32`,access:`read_write`},{name:`meanResiduals`,view:ge,type:`f32`,access:`read_write`}],invocationCount:S,declarations:`${Y}\n${C}`,body:`let labelled = rowCounts[rowCountsOffset];
  let mean = divideRegionalMoment(vec2<f32>(rowSums[rowSumsOffset + 2u * index], rowSums[rowSumsOffset + 2u * index + 1u]), max(f32(labelled), 1.0), labelOffsets[labelOffsetsOffset]);
  means[meansOffset + index] = mean.x;
  meanResiduals[meanResidualsOffset + index] = mean.y;`}),g(e,{id:`${t}-label-tiles`,operation:E,variant:`label-tiles`,bindings:[{name:`sizes`,view:k,type:`u32`,access:`read`},{name:`within`,view:A,type:`f32`,access:`read`},{name:`labelCounts`,view:fe,type:`u32`,access:`read_write`},{name:`labelWithin`,view:pe,type:`f32`,access:`read_write`}],invocationCount:q,declarations:Y,body:`var regionCount = 0u;
  var withinSsd = 0.0;
  var minimumSize = 0xffffffffu;
  var maximumSize = 0u;
  let firstLabel = index * SUMMARY_TILE;
  for (var label = firstLabel; label < min(firstLabel + SUMMARY_TILE, LABELS); label++) {
    let size = sizes[sizesOffset + label];
    if (size > 0u) {
      regionCount += 1u;
      withinSsd += within[withinOffset + label];
      minimumSize = min(minimumSize, size);
      maximumSize = max(maximumSize, size);
    }
  }
  labelCounts[labelCountsOffset + 3u * index] = regionCount;
  labelCounts[labelCountsOffset + 3u * index + 1u] = minimumSize;
  labelCounts[labelCountsOffset + 3u * index + 2u] = maximumSize;
  labelWithin[labelWithinOffset + index] = withinSsd;`}),g(e,{id:`${t}-between-tiles`,operation:E,invocationCount:q,declarations:`${Y}\n${C}`,bindings:[{name:`sizes`,view:k,type:`u32`,access:`read`},{name:`centroids`,view:z,type:`f32`,access:`read`},{name:`centroidResiduals`,view:se,type:`f32`,access:`read`},{name:`grandCounts`,view:X,type:`u32`,access:`read`},{name:`grandSums`,view:Z,type:`f32`,access:`read`},{name:`labelOffsets`,view:M,type:`u32`,access:`read`},{name:`labelBetween`,view:me,type:`f32`,access:`read_write`}],body:`var betweenSsd = 0.0;
  let zero = labelOffsets[labelOffsetsOffset];
  let labelled = max(grandCounts[grandCountsOffset], 1u);
  let countScale = ldexp(1.0, -i32(firstLeadingBit(labelled)) - 1);
  let scaledTotal = f32(labelled) * countScale;
  for (var label = index * SUMMARY_TILE; label < min((index + 1u) * SUMMARY_TILE, LABELS); label++) {
    let size = sizes[sizesOffset + label];
    if (size > 0u) {
      var squaredDistance = 0.0;
      let scaledSize = f32(size) * countScale;
      for (var column = 0u; column < COLUMNS; column++) {
        let cell = label * COLUMNS + column;
        let regional = vec2<f32>(centroids[centroidsOffset + cell], centroidResiduals[centroidResidualsOffset + cell]);
        let global = vec2<f32>(grandSums[grandSumsOffset + 2u * column], grandSums[grandSumsOffset + 2u * column + 1u]);
        let difference = addRegionalMoment(multiplyRegionalMoment(regional, scaledTotal, zero),
          -multiplyRegionalMoment(global, scaledSize, zero), zero);
        let delta = (difference.x + difference.y) / (f32(size) * scaledTotal);
        squaredDistance += delta * delta;
      }
      betweenSsd += f32(size) * squaredDistance;
    }
  }
  labelBetween[labelBetweenOffset + index] = betweenSsd;`}),g(e,{id:`${t}-deviation-tiles`,operation:E,variant:`deviation-tiles`,bindings:[{name:`values`,view:c,type:`f32`,access:`read`},{name:`labels`,view:W,type:`u32`,access:`read`},{name:`means`,view:he,type:`f32`,access:`read`},{name:`meanResiduals`,view:ge,type:`f32`,access:`read`},{name:`deviations`,view:_e,type:`f32`,access:`read_write`},{name:`globalOrigins`,view:F,type:`f32`,access:`read`},{name:`labelOffsets`,view:M,type:`u32`,access:`read`}],invocationCount:K,declarations:`${Y}\n${C}`,body:`var squares: array<f32, ${S}>;
  let firstRow = index * SUMMARY_TILE;
  for (var row = firstRow; row < min(firstRow + SUMMARY_TILE, ROWS); row++) {
    if (labels[labelsOffset + row] < LABELS) {
      for (var column = 0u; column < COLUMNS; column++) {
        let zero = labelOffsets[labelOffsetsOffset];
        let centered = subtractRegionalValue(values[valuesOffset + row * COLUMNS + column], globalOrigins[globalOriginsOffset + column], zero);
        let difference = addRegionalMoment(centered, -vec2<f32>(means[meansOffset + column], meanResiduals[meanResidualsOffset + column]), zero);
        let delta = difference.x + difference.y;
        squares[column] += delta * delta;
      }
    }
  }
  for (var column = 0u; column < COLUMNS; column++) {
    deviations[deviationsOffset + index * COLUMNS + column] = squares[column];
  }`}),g(e,{id:`${t}-summary-row-channels`,operation:E,invocationCount:K,declarations:Y,bindings:[{name:`rowCounts`,view:J,type:`u32`,access:`read`},{name:`deviations`,view:_e,type:`f32`,access:`read`},...ve.map((e,t)=>({name:`channel${t}`,view:e,type:`u32`,access:`read_write`})),{name:`totalSquares`,view:be,type:`f32`,access:`read_write`}],body:`channel0[channel0Offset + index] = rowCounts[rowCountsOffset + 5u * index + 1u];
  channel1[channel1Offset + index] = rowCounts[rowCountsOffset + 5u * index + 2u];
  channel2[channel2Offset + index] = rowCounts[rowCountsOffset + 5u * index + 3u];
  channel3[channel3Offset + index] = rowCounts[rowCountsOffset + 5u * index + 4u];
  var sum = 0.0;
  // Only the construction-validated attribute count (at most 32), never rows or tiles.
  for (var column = 0u; column < COLUMNS; column++) {
    sum += deviations[deviationsOffset + index * COLUMNS + column];
  }
  totalSquares[totalSquaresOffset + index] = sum;`}),g(e,{id:`${t}-summary-label-channels`,operation:E,invocationCount:q,bindings:[{name:`labelCounts`,view:fe,type:`u32`,access:`read`},...ye.map((e,t)=>({name:`channel${t}`,view:e,type:`u32`,access:`read_write`}))],body:`channel0[channel0Offset + index] = labelCounts[labelCountsOffset + 3u * index];
  channel1[channel1Offset + index] = labelCounts[labelCountsOffset + 3u * index + 1u];
  channel2[channel2Offset + index] = labelCounts[labelCountsOffset + 3u * index + 2u];`}),...[...ye,...ve].flatMap((n,r)=>new p({id:`${t}-summary-count-${r}`,input:n,operation:r===1?`min`:r===2?`max`:`sum`,output:e.createDataView(xe.buffer,{format:`uint32`,length:1,byteOffset:r*T*4})}).getCommandNodes(e)),...[pe,me,be].flatMap((n,r)=>new p({id:`${t}-summary-squares-${r}`,input:n,operation:`sum`,output:e.createDataView(Se.buffer,{format:`float32`,length:1,byteOffset:r*T*4})}).getCommandNodes(e)),g(e,{id:`${t}-summary`,operation:E,variant:`summary`,bindings:[{name:`countTotals`,view:xe,type:`u32`,access:`read`},{name:`squareTotals`,view:Se,type:`f32`,access:`read`},{name:`summary`,view:v.summary,type:`f32`,access:`read_write`},{name:`labelOffsets`,view:M,type:`u32`,access:`read`},...v.invalidRowCount?[{name:`invalidRowCount`,view:v.invalidRowCount,type:`u32`,access:`read_write`}]:[]],invocationCount:1,declarations:`${V}
const RESULT_STRIDE: u32 = ${T}u;
${x}
${ne}`,body:`let regionCount = countTotals[countTotalsOffset];
  let minimumSize = countTotals[countTotalsOffset + RESULT_STRIDE];
  let maximumSize = countTotals[countTotalsOffset + 2u * RESULT_STRIDE];
  let ignored = countTotals[countTotalsOffset + 3u * RESULT_STRIDE];
  let cross = countTotals[countTotalsOffset + 4u * RESULT_STRIDE];
  let total = countTotals[countTotalsOffset + 5u * RESULT_STRIDE];
  let invalid = countTotals[countTotalsOffset + 6u * RESULT_STRIDE];
  let withinSsd = squareTotals[squareTotalsOffset];
  let between = squareTotals[squareTotalsOffset + RESULT_STRIDE];
  let totalSsd = squareTotals[squareTotalsOffset + 2u * RESULT_STRIDE];
  ${v.invalidRowCount?`invalidRowCount[invalidRowCountOffset] = invalid;`:``}
  summary[summaryOffset + 0u] = f32(regionCount);
  summary[summaryOffset + 1u] = withinSsd;
  summary[summaryOffset + 2u] = between;
  summary[summaryOffset + 3u] = totalSsd;
  summary[summaryOffset + 4u] = f32(select(minimumSize, 0u, regionCount == 0u));
  summary[summaryOffset + 5u] = f32(maximumSize);
  summary[summaryOffset + 6u] = select(0.0, f32(cross) / f32(total), total > 0u);
  summary[summaryOffset + 7u] = f32(ignored);
  // Calinski-Harabasz: undefined below two regions or without more rows than regions.
  let labelledRows = f32(ROWS - ignored);
  let regions = f32(regionCount);
  var pseudoF = getNaN();
  if (regionCount >= 2u && labelledRows > regions) {
    if (withinSsd == 0.0) {
      pseudoF = 1.0;
    } else if (between == 0.0) {
      pseudoF = 0.0;
    } else {
      // Form the SSD ratio from normal mantissas. Neither between*(n-k) nor within/(n-k)
      // is formed, avoiding the overflowing product and the underflowing mean square.
      let betweenParts = frexp(between);
      let withinParts = frexp(withinSsd);
      let zero = labelOffsets[labelOffsetsOffset];
      let ratio = getRoundedDifference(betweenParts.fract / withinParts.fract, 0.0, zero);
      let degreesRatio = getRoundedDifference((labelledRows - regions) / (regions - 1.0), 0.0, zero);
      let mantissa = getRoundedDifference(ratio * degreesRatio, 0.0, zero);
      let exponentDifference = betweenParts.exp - withinParts.exp;
      // Each ldexp exponent stays in its WGSL-defined range. All powers have the same sign,
      // so an intermediate cannot overflow/underflow when the final result is representable.
      let firstPower = clamp(exponentDifference, -126i, 126i);
      let remainingPower = exponentDifference - firstPower;
      let secondPower = clamp(remainingPower, -126i, 126i);
      let scaled = ldexp(ldexp(mantissa, firstPower), secondPower);
      pseudoF = ldexp(scaled, remainingPower - secondPower);
    }
  }
  summary[summaryOffset + 8u] = pseudoF;`})),f&&G.push(...te(e,t,E,f,[{view:v.summary,length:1,wordOffset:O.crossLinkFraction,value:`nan`}])),v.labelsComplete&&G.push(g(e,{id:`${t}-labels-complete`,operation:E,invocationCount:1,bindings:[...s.labelsComplete?[{name:`input`,view:s.labelsComplete,type:`u32`,access:`read`}]:[],{name:`complete`,view:v.labelsComplete,type:`u32`,access:`read_write`}],body:`complete[completeOffset] = ${s.labelsComplete?`select(0u, 1u, input[inputOffset] != 0u)`:`1u`};`})),G}};export{O as n,ie as r,k as t};