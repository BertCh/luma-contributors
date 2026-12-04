import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./local-variability-centering-8ayXowrJ.js";import{t as n}from"./rounded-difference-wgsl-DgXXQtNj.js";import{t as r}from"./scaled-quotient-wgsl-UDyhQag6.js";import{i,s as a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as o}from"./spatial-statistics-bindings-Du05cp3H.js";import{a as s,i as c}from"./weights-construction-snapshot-BSTQgOz3.js";import{i as l,u}from"./spatial-weights-loss-CW3ZOBX8.js";import{d,h as f}from"./construction-snapshot-DoJVhTks.js";import{t as p}from"./gpu-reduction-3lRYdrui.js";import{s as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as h,D as g,_,j as v,v as y,w as b}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as x}from"./permutation-parameters-BP900sLl.js";import{r as S,u as C}from"./wgsl-common-BKrfDSni.js";import{t as w}from"./philox-random-CF1QEW4n.js";import{t as T}from"./permutation-random-DeOcgHca.js";import{r as E,t as D}from"./gpu-multiple-testing-adjustment-Bdt7ypnU.js";import{a as O,c as k,r as A,t as j}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{t as M}from"./gpu-compaction-By9Qv3eQ.js";import{t as N}from"./spatial-statistics-collective-node-CzcacNSu.js";import{t as P}from"./spatial-statistics-counts-wgsl-Dz-SZIk5.js";import{n as F}from"./define-run-CmSjKmXo.js";import{h as I}from"./inputs-whB07slW.js";import{a as L,g as R,o as z,r as B,s as V}from"./point-field-B6LCH9wV.js";import{jr as H}from"./entry-preview-BpX85BBF.js";function U(t,n){typeof n.seed==`number`&&e(t,Number.isSafeInteger(n.seed)&&n.seed>=0,`seed must be a nonnegative safe integer or 2 uint32 words; received ${n.seed}`);let r=typeof n.seed==`number`?x(n.seed):n.seed??[0,0];e(t,r.length===2,`seed must contain exactly 2 uint32 words`),_(t,`seed[0]`,r[0],0,4294967295),_(t,`seed[1]`,r[1],0,4294967295),_(t,`permutationCount`,n.permutationCount??999,1);let i=n.significanceLevel??.05;return e(t,Math.fround(i)>0&&Math.fround(i)<1,`significanceLevel must remain in (0, 1) after float32 packing; received ${i}`),{seed:[r[0],r[1]],significanceLevel:i,permutationCount:n.permutationCount??999}}function W(e={},t=new Uint32Array(3)){let n=`getGPUMultivariateLocalGearyPermutationTestParameterValues`;_(n,`target.length`,t.length,3);let{seed:r,significanceLevel:i}=U(n,e),a=new Uint32Array(new Float32Array([i]).buffer)[0];return t.set([r[0],r[1],a]),t}var G=4096;function K(e,i){let{id:a,rows:o,columns:s,permutations:c,maximumNeighbors:l}=i,u=Math.ceil(o/G),f=d(e,`${a}-valid`,`uint32`,o),p=d(e,`${a}-row-ids`,`uint32`,o),m=d(e,`${a}-valid-rows`,`uint32`,o),h=d(e,`${a}-inference-state`,`uint32`,4),g=e.createDataView(h.buffer,{format:`uint32`,length:1}),_=d(e,`${a}-standardized`,`float32`,o*s+s+1),v=d(e,`${a}-moment-partials`,`float32`,3*s*u),y=d(e,`${a}-moments`,`float32`,2*s),b=d(e,`${a}-accumulators`,`float32`,4*o),x=(e,t,n=`read`,r=`f32`)=>({name:e,view:t,access:n,type:r}),E=(t,n,r,i,o=``,s)=>N(e,{id:`${a}-${t}`,operation:`GPUMultivariateLocalGearyPermutationTest`,variant:t,invocationCount:n,bindings:r,declarations:`${S}\n${C}
var<private> TILE_ROW_BASE: u32;
var<private> REPLICATE_BASE: u32;
var<private> REPLICATE_COUNT: u32;
var<private> WEIGHTS_ROW_START: u32;
var<private> CAPACITY: u32;
${o}`,parameterValues:[s?.TILE_ROW_BASE??0,s?.REPLICATE_BASE??0,s?.REPLICATE_COUNT??0,s?.WEIGHTS_ROW_START??0],body:`if (index >= INVOCATION_COUNT) { return; }
TILE_ROW_BASE = getChunkParameter(36u); REPLICATE_BASE = getChunkParameter(37u); REPLICATE_COUNT = getChunkParameter(38u); WEIGHTS_ROW_START = getChunkParameter(39u);
${r.some(e=>e.name===`neighbors`)?`CAPACITY = arrayLength(&neighbors) - neighborsOffset;`:``}
${i}`}),D=i.weights.status?.overflow?[x(`overflow`,i.weights.status.overflow,`read`,`u32`)]:[],O=j(i.weights),k=t(e,{id:a,rows:o,columns:s,values:i.values,bindings:[x(`valid`,f,`read`,`u32`)],declarations:`fn included(row: u32) -> bool { return valid[validOffset + row] != 0u; }`}),A=e=>`(row - WEIGHTS_ROW_START)`,F=[E(`parameters`,1,[x(`parameters`,i.parameters,`read`,`u32`),x(`inferenceState`,h,`read_write`,`u32`)],`inferenceState[inferenceStateOffset + 1u] = parameters[parametersOffset];
       inferenceState[inferenceStateOffset + 2u] = parameters[parametersOffset + 1u];
       inferenceState[inferenceStateOffset + 3u] = parameters[parametersOffset + 2u];`),E(`complete`,o,[x(`values`,i.values),...i.mask?[x(`mask`,i.mask,`read`,`u32`)]:[],x(`valid`,f,`read_write`,`u32`),x(`rowIdentifiers`,p,`read_write`,`u32`),...D],`var included = ${i.mask?`mask[maskOffset + index] != 0u`:`true`} ${i.weights.status?.overflow?`&& overflow[overflowOffset] == 0u`:``};
for (var column = 0u; column < ${s}u; column++) { included = included && isFiniteBits(values[valuesOffset + index * ${s}u + column]); }
valid[validOffset + index] = select(0u, 1u, included);
rowIdentifiers[rowIdentifiersOffset + index] = index;`),...new M({id:`${a}-compaction`,input:p,flags:f,output:m,count:g}).getCommandNodes(e),...k.nodes,E(`moment-chunks`,s*u,[x(`values`,k.values),x(`valid`,f,`read`,`u32`),x(`partials`,v,`read_write`)],`let column = index / ${u}u; let chunk = index % ${u}u;
var count = 0.0; var mean = 0.0; var squares = 0.0;
let chunkStart = chunk * ${G}u; let chunkEnd = min(chunkStart + ${G}u, ${o}u);
for (var row = chunkStart; row < chunkEnd; row++) { if (valid[validOffset + row] != 0u) { count += 1.0; let value = values[valuesOffset + row * ${s}u + column]; let difference = value - mean; mean += difference / count; squares += difference * (value - mean); } }
let base = (column * ${u}u + chunk) * 3u;
partials[partialsOffset + base] = count; partials[partialsOffset + base + 1u] = mean; partials[partialsOffset + base + 2u] = squares;`),E(`moment-merge`,s,[x(`partials`,v),x(`moments`,y,`read_write`)],`var count = 0u; var mean = 0.0; var squares = 0.0;
for (var chunk = 0u; chunk < ${u}u; chunk++) {
 let base = (index * ${u}u + chunk) * 3u;
 let chunkCountValue = u32(partials[partialsOffset + base]);
 if (chunkCountValue > 0u) {
  let chunkMean = partials[partialsOffset + base + 1u]; let chunkSquares = partials[partialsOffset + base + 2u];
  if (count == 0u) { count = chunkCountValue; mean = chunkMean; squares = chunkSquares; continue; }
  let combined = count + chunkCountValue; let delta = chunkMean - mean;
  squares += chunkSquares + multiplyBySpatialCount(delta * delta * divideSpatialCounts(chunkCountValue, combined), count);
  mean += delta * divideSpatialCounts(chunkCountValue, combined); count = combined;
 }
}
var scale = getNaN();
if (count > 1u && squares > 0.0 && isFiniteBits(squares) && isFiniteBits(mean)) { scale = sqrt(divideBySpatialCount(squares, count)); }
moments[momentsOffset + index * 2u] = mean; moments[momentsOffset + index * 2u + 1u] = scale;`,P),E(`standardize`,o*s,[x(`values`,i.values),x(`valid`,f,`read`,`u32`),x(`moments`,y),x(`standardized`,_,`read_write`)],`let row = index / ${s}u; let column = index % ${s}u;
var value = getNaN();
let deviation = moments[momentsOffset + column * 2u + 1u];
if (valid[validOffset + row] != 0u && deviation > 0.0 && isFiniteBits(deviation)) { value = values[valuesOffset + index]; }
if (row == 0u) { standardized[standardizedOffset + ${o*s}u + column] = deviation; }
if (index == 0u) { standardized[standardizedOffset + ${o*s+s}u] = 0.0; }
standardized[standardizedOffset + index] = value;`)],I=`${T}\n${n}\n${r}
const ROWS: u32 = ${o}u;
const COLUMNS: u32 = ${s}u;
const MAXIMUM_NEIGHBORS: u32 = ${l}u;
const PAIR_CAPACITY: u32 = ${2*l}u;

fn isRowValid(row: u32) -> bool { return isFiniteBits(standardized[standardizedOffset + row * COLUMNS]); }
fn getVectorDistance(row: u32, candidate: u32) -> f32 {
 var distance = 0.0;
 for (var column = 0u; column < COLUMNS; column++) { let difference = getRoundedDifference(standardized[standardizedOffset + row * COLUMNS + column], standardized[standardizedOffset + candidate * COLUMNS + column], bitcast<u32>(standardized[standardizedOffset + ROWS*COLUMNS+COLUMNS])); let deviation = standardized[standardizedOffset + ROWS*COLUMNS + column]; var normalized = getNaN(); if (deviation > 0.0 && isFiniteBits(deviation)) { normalized = getScaledQuotient(difference, deviation, 1.0, 0); } distance += normalized * normalized; }
 return distance;
}`,L=e=>I;F.push(...O.flatMap(e=>q(e.rowCount,i.rowTileSize).map(t=>{let n=e.rowStart+t;return E(`observed-${n}`,Math.min(i.rowTileSize,e.rowCount-t),[x(`standardized`,_),x(`validCount`,h,`read`,`u32`),x(`offsets`,e.weights.offsets,`read`,`u32`),x(`neighbors`,e.weights.neighbors,`read`,`u32`),x(`weights`,e.weights.weights),x(`observed`,i.output.statistic,`read_write`),x(`accumulators`,b,`read_write`)],`{ let row = index + TILE_ROW_BASE;
for (var slotField = 0u; slotField < 4u; slotField++) { accumulators[accumulatorsOffset + slotField * ROWS + row] = 0.0; }
var value = getNaN();
if (isRowValid(row) && validCount[validCountOffset] > 1u) {
 var total = 0.0; var weightSum = 0.0;
 for (var slot = offsets[offsetsOffset + ${A(e)}]; slot < min(offsets[offsetsOffset + ${A(e)} + 1u], CAPACITY); slot++) {
  let neighbor = neighbors[neighborsOffset + slot]; let weight = weights[weightsOffset + slot];
  if (neighbor >= ROWS || neighbor == row || !(weight > 0.0)) { continue; }
  if (!isRowValid(neighbor)) { continue; }
  total += weight * getVectorDistance(row, neighbor) / ${s}.0; weightSum += weight;
 }
 if (weightSum > 0.0) { value = total / weightSum; }
}
observed[observedOffset + row] = value; }`,L(e),{TILE_ROW_BASE:n,WEIGHTS_ROW_START:e.rowStart})})));let R=`${I}

var<private> pairPositions: array<u32, PAIR_CAPACITY>;
var<private> pairValues: array<u32, PAIR_CAPACITY>;
var<private> pairCount: u32;
fn getVirtualCandidate(position: u32, rank: u32) -> u32 {
 for (var pair = 0u; pair < pairCount; pair++) { if (pairPositions[pair] == position) { return pairValues[pair]; } }
 return validRows[validRowsOffset + select(position + 1u, position, position < rank)];
}
fn setVirtualCandidate(position: u32, value: u32) {
 for (var pair = 0u; pair < pairCount; pair++) { if (pairPositions[pair] == position) { pairValues[pair] = value; return; } }
 pairPositions[pairCount] = position; pairValues[pairCount] = value; pairCount++;
}`;for(let e of O)for(let t of q(e.rowCount,i.rowTileSize)){let n=e.rowStart+t;for(let r of q(c,i.permutationTileSize))F.push(E(`simulate-${n}-${r}`,Math.min(i.rowTileSize,e.rowCount-t),[x(`standardized`,_),x(`validRows`,m,`read`,`u32`),x(`validCount`,h,`read`,`u32`),x(`offsets`,e.weights.offsets,`read`,`u32`),x(`neighbors`,e.weights.neighbors,`read`,`u32`),x(`weights`,e.weights.weights),x(`observed`,i.output.statistic),x(`accumulators`,b,`read_write`)],`{ let row = index + TILE_ROW_BASE;
if (isRowValid(row) && validCount[validCountOffset] > 1u) {
 let observedValue = observed[observedOffset + row];
 let othersCount = validCount[validCountOffset] - 1u;
 var rankLow = 0u; var rankHigh = validCount[validCountOffset];
 while (rankLow < rankHigh) { let middle = (rankLow + rankHigh) / 2u; if (validRows[validRowsOffset + middle] < row) { rankLow = middle + 1u; } else { rankHigh = middle; } }
 let rank = rankLow;
 var lower = accumulators[accumulatorsOffset + row]; var upper = accumulators[accumulatorsOffset + ROWS + row];
 var invalid = accumulators[accumulatorsOffset + 2u * ROWS + row]; var differenceAverage = accumulators[accumulatorsOffset + 3u * ROWS + row];
 for (var tileStep = 0u; tileStep < REPLICATE_COUNT; tileStep++) {
  let replicate = REPLICATE_BASE + tileStep + 1u;
  var stream = createPhiloxStream(vec2<u32>(validCount[validCountOffset + 1u], validCount[validCountOffset + 2u]), row, replicate, ${w.localPermutationTest.id}u);
  pairCount = 0u;
  var chosen = 0u; var total = 0.0; var weightSum = 0.0; var overflowed = false;
  for (var slot = offsets[offsetsOffset + ${A(e)}]; slot < min(offsets[offsetsOffset + ${A(e)} + 1u], CAPACITY); slot++) {
   let neighbor = neighbors[neighborsOffset + slot]; let weight = weights[weightsOffset + slot];
   if (neighbor >= ROWS || neighbor == row || !(weight > 0.0)) { continue; }
   if (!isRowValid(neighbor)) { continue; }
   if (chosen >= MAXIMUM_NEIGHBORS || chosen >= othersCount) { overflowed = true; break; }
   let selection = chosen + nextPhiloxBelow(&stream, othersCount - chosen);
   let candidate = getVirtualCandidate(selection, rank);
   setVirtualCandidate(selection, getVirtualCandidate(chosen, rank));
   setVirtualCandidate(chosen, candidate);
   chosen++;
   total += weight * getVectorDistance(row, candidate) / ${s}.0; weightSum += weight;
  }
  var value = getNaN();
  if (!overflowed && weightSum > 0.0) { value = total / weightSum; }
  invalid += select(0.0, 1.0, !isFiniteBits(value));
  lower += select(0.0, 1.0, value <= observedValue); upper += select(0.0, 1.0, value >= observedValue);
  if (value != observedValue) { differenceAverage += (value - observedValue) / ${c}.0; }
 }
 accumulators[accumulatorsOffset + row] = lower; accumulators[accumulatorsOffset + ROWS + row] = upper;
 accumulators[accumulatorsOffset + 2u * ROWS + row] = invalid; accumulators[accumulatorsOffset + 3u * ROWS + row] = differenceAverage;
}
}`,R,{TILE_ROW_BASE:n,WEIGHTS_ROW_START:e.rowStart,REPLICATE_BASE:r,REPLICATE_COUNT:Math.min(i.permutationTileSize,c-r)}))}return F.push(E(`inference`,o,[x(`observed`,i.output.statistic),x(`accumulators`,b),x(`validCount`,h,`read`,`u32`),x(`pValues`,i.output.pValues,`read_write`),x(`classes`,i.output.classes,`read_write`,`u32`)],`let observedValue = observed[observedOffset + index];
let lower = u32(accumulators[accumulatorsOffset + index]); let upper = u32(accumulators[accumulatorsOffset + ${o}u + index]);
let differenceAverage = accumulators[accumulatorsOffset + 3u * ${o}u + index];
let finite = isFiniteBits(observedValue) && accumulators[accumulatorsOffset + 2u * ${o}u + index] == 0.0;
var probability = getNaN(); var classification = 0xffffffffu;
if (finite) { probability = ${i.tail===`esda-min-tail`?`f32(min(upper, ${c}u - upper) + 1u) / ${c+1}.0`:`min(1.0, 2.0 * f32(min(lower, upper) + 1u) / ${c+1}.0)`};
classification = 0u;
if (probability <= ${i.classifyDirections?`0.999999`:`bitcast<f32>(validCount[validCountOffset + 3u])`}) { classification = select(2u, 1u, differenceAverage > 0.0); }
}
pValues[pValuesOffset + index] = probability; classes[classesOffset + index] = classification;`)),F}function q(e,t){let n=[];for(let r=0;r<e;r+=Math.max(1,t))n.push(r);return n}var J=2**24-1,Y=9999,X=7,Z=class x{props;id;estimatedCommandNodeCount;parameterValues;constructor(t){this.props=t;let n=s(t,[`id`,`weights`,`values`,`variableCount`,`mask`,`permutationCount`,`seed`,`significanceLevel`,`parameters`,`correction`,`family`,`multipleTesting`,`tail`,`strategy`,`rowTileSize`,`permutationTileSize`,`maximumNeighbors`,`output`]),r=n.id??`multivariate-local-geary-permutation-test`,a=U(r,n);t=Object.freeze({...n,weights:c(n.weights),permutationCount:a.permutationCount,significanceLevel:a.significanceLevel,seed:Object.freeze(a.seed),output:s(n.output,[`statistic`,`pseudoPValues`,`adjustedPValues`,`classes`,`simulations`])}),this.props=t,this.id=r,u(this.id,[t.weights],!0);for(let e of this.getWeightsCompletenessViews())v(e,[`uint32`],`${this.id} weights.status.complete`),_(this.id,`weights.status.complete.length`,e.length,1);e(this.id,t.strategy===void 0||t.strategy===`exact`||t.strategy===`tiled`,`strategy must be exact or tiled`),t.parameters?(v(t.parameters,[`uint32`],`${this.id} parameters`),_(this.id,`parameters.length`,t.parameters.length,3)):this.parameterValues=W(t);let o=k(this.id,t.weights),l=this.getStrategy(o)===`tiled`;if(_(this.id,`rows`,o,2,l?J:256),_(this.id,`variableCount`,t.variableCount,1,16),_(this.id,`permutationCount`,t.permutationCount??999,1,l?Y:4096),l){if(t.output.simulations)throw Error(`${this.id} output.simulations requires strategy exact because tiled inference does not retain the draw matrix; use exact within 256 rows and 4096 permutations or omit output.simulations`);_(this.id,`maximumNeighbors`,t.maximumNeighbors??64,1,128),_(this.id,`rowTileSize`,t.rowTileSize??262144),_(this.id,`permutationTileSize`,t.permutationTileSize??128)}let d=j(t.weights),f=Math.ceil((t.permutationCount??999)/(t.permutationTileSize??128)),p=l?d.reduce((e,n)=>e+Math.ceil(n.rowCount/(t.rowTileSize??262144))*f,0):d.length,m=192+(l?d.reduce((e,n)=>e+Math.ceil(n.rowCount/(t.rowTileSize??262144)),0):d.length),h=2*A(t.weights,this.id).loss.length+this.getWeightsCompletenessViews().length+9,g=E(this.id,t.multipleTesting),x=t.correction===`bonferroni`||g===`bonferroni`?X:g===`none`?t.output.adjustedPValues?2:0:1024;if(this.estimatedCommandNodeCount=p+m+h+x,y(this.id,this.estimatedCommandNodeCount),g!==`none`&&t.correction===`bonferroni`)throw Error(`${this.id}: use either correction or multipleTesting`);e(this.id,t.tail===void 0||[`equal-tail`,`esda-min-tail`].includes(t.tail),`tail must be equal-tail or esda-min-tail; received ${t.tail}`),e(this.id,[`none`,`bonferroni`].includes(t.correction??`none`),`correction must be none or bonferroni`),e(this.id,t.family===void 0||[`tested`,`complete`].includes(t.family),`family must be tested or complete; received ${t.family}`),e(this.id,t.family===void 0||t.correction===`bonferroni`||t.multipleTesting===`bonferroni`,`family requires correction or multipleTesting bonferroni`);for(let[e,n,r]of[[t.values,`float32`,o*t.variableCount],[t.mask,`uint32`,o],[t.output.statistic,`float32`,o],[t.output.pseudoPValues,`float32`,o],[t.output.adjustedPValues,`float32`,o],[t.output.classes,`uint32`,o],[t.output.simulations,`float32`,o*(t.permutationCount??999)]])if(e&&(v(e,[n],this.id),e.length!==r))throw Error(`${this.id}: shape mismatch`);i(this.id,t.output),b(this.id,Object.values(t.output),[t.values,t.mask,t.parameters,...this.getWeightsCompletenessViews(),...O(t.weights,!0),t.weights.status?.overflow])}getInferenceMetadata(t){e(this.id,!!(this.parameterValues||t),`getInferenceMetadata requires current settings or packed words for resident parameters`);let n=this.parameterValues??(t instanceof Uint32Array?t:W(t));_(this.id,`metadata packed words.length`,n.length,3);let r=new Float32Array(n.buffer,n.byteOffset,n.length)[2];return U(this.id,{seed:[n[0],n[1]],significanceLevel:r}),{seed:[n[0],n[1]],permutationCount:this.props.permutationCount??999,significanceLevel:r,tail:this.props.tail??`equal-tail`,includeObserved:!0,correction:this.props.correction??`none`,family:this.props.family??(this.props.correction===`bonferroni`?`complete`:`tested`),multipleTesting:this.props.multipleTesting??`none`}}_getRowCount(){let{weights:e}=this.props;return`chunks`in e?e.rowCount:e.offsets.length-1}getStrategy(e=this._getRowCount()){return this.props.strategy??(e>256||(this.props.permutationCount??999)>4096?`tiled`:`exact`)}getCommandNodes(e){o(e,this.id,this.props,{"row scratch":this.props.values.length*4,"values and column scales":(this.props.values.length+this.props.variableCount+1)*4,"tiled accumulators":this._getRowCount()*16,"moment partials":Math.ceil(this._getRowCount()/4096)*this.props.variableCount*12});let{props:t,id:n}=this,r=this._getRowCount();g(n,e,[t.values,t.mask,t.parameters,...this.getWeightsCompletenessViews(),...O(t.weights,!0),t.weights.status?.overflow,...Object.values(t.output)]),t.parameters&&h(e.device,n,`parameters binding`,f(t.parameters).size,`use a smaller packed parameter view`);let i=a(e,`${n}-parameters`,this.parameterValues??t.parameters);if(E(n,t.multipleTesting)!==`none`||t.correction===`bonferroni`||t.output.adjustedPValues)return[...i.nodes,...this.getStableProbabilityNodes(e,i.parameters)];let s=t.output.pseudoPValues??d(e,`${n}-raw`,`float32`,r);return[...i.nodes,...this.getInferenceNodes(e,i.parameters,s)]}getStableProbabilityNodes(e,t){let{id:n,props:r}=this,i=this._getRowCount(),a=E(n,r.multipleTesting),o=r.correction===`bonferroni`||a===`bonferroni`,s=r.family??(r.correction===`bonferroni`?`complete`:`tested`),c=r.output.pseudoPValues??d(e,`${n}-raw`,`float32`,i),l=r.output.adjustedPValues??d(e,`${n}-adjusted`,`float32`,i),u=d(e,`${n}-directions`,`uint32`,i),f=[...new x({...r,id:`${n}-uncorrected`,correction:`none`,multipleTesting:`none`,family:void 0,output:{statistic:r.output.statistic,pseudoPValues:c,classes:u,simulations:r.output.simulations}}).getInferenceNodes(e,t,c,!0)];if(o){let t=d(e,`${n}-family-flags`,`uint32`,i),a=d(e,`${n}-family-count`,`uint32`,1);f.push(m(e,{id:`${n}-family-flags`,operation:`GPUMultivariateLocalGearyPermutationTest`,variant:`family-${s}`,invocationCount:i,bindings:s===`tested`?[{name:`raw`,view:c,type:`f32`,access:`read`},{name:`flags`,view:t,type:`u32`,access:`read_write`}]:[{name:`values`,view:r.values,type:`f32`,access:`read`},...r.mask?[{name:`mask`,view:r.mask,type:`u32`,access:`read`}]:[],{name:`flags`,view:t,type:`u32`,access:`read_write`}],declarations:C,body:s===`tested`?`flags[flagsOffset + index] = u32(isFiniteBits(raw[rawOffset + index]));`:`var included = ${r.mask?`mask[maskOffset + index] != 0u`:`true`};
for (var column = 0u; column < ${r.variableCount}u; column++) {
  included = included && isFiniteBits(values[valuesOffset + index * ${r.variableCount}u + column]);
}
flags[flagsOffset + index] = u32(included);`})),f.push(...new p({id:`${n}-family-count`,input:t,output:a,operation:`sum`}).getCommandNodes(e)),f.push(m(e,{id:`${n}-bonferroni`,operation:`GPUMultivariateLocalGearyPermutationTest`,variant:`bonferroni`,invocationCount:i,bindings:[{name:`raw`,view:c,type:`f32`,access:`read`},{name:`count`,view:a,type:`u32`,access:`read`},{name:`adjusted`,view:l,type:`f32`,access:`read_write`}],declarations:C,body:`let probability = raw[rawOffset + index];
adjusted[adjustedOffset + index] = select(probability, min(1.0, probability * f32(count[countOffset])), isFiniteBits(probability));`}))}else f.push(...new D({id:`${n}-multiple-testing`,pValues:c,method:a,output:{adjustedPValues:l}}).getCommandNodes(e));return f.push(m(e,{id:`${n}-publish-probabilities`,operation:`GPUMultivariateLocalGearyPermutationTest`,variant:`publish-probabilities`,invocationCount:i,bindings:[{name:`adjusted`,view:l,type:`f32`,access:`read`},{name:`directions`,view:u,type:`u32`,access:`read`},{name:`classes`,view:r.output.classes,type:`u32`,access:`read_write`},{name:`parameters`,view:t,type:`u32`,access:`read`}],body:`let probability = adjusted[adjustedOffset + index];
let direction = directions[directionsOffset + index];
classes[classesOffset + index] = select(select(0u, direction, probability <= bitcast<f32>(parameters[parametersOffset + 2u])), 0xffffffffu, direction == 0xffffffffu);`})),f}getWeightsCompletenessViews(){return A(this.props.weights,this.id).complete}getInferenceNodes(e,i,a,o=!1){let{id:s}=this,c=l(e,s,[this.props.weights]),u={...this.props,weights:{...this.props.weights,status:{overflow:c.view}}},f=this._getRowCount(),p=u.variableCount,h=u.permutationCount??999;if(this.getStrategy(f)===`tiled`)return g(s,e,[u.values,u.mask,i,...O(u.weights,!0),u.weights.status?.overflow,a,...Object.values(u.output)]),[...c.nodes,...K(e,{id:s,rows:f,columns:p,permutations:h,parameters:i,classifyDirections:o,tail:u.tail??`equal-tail`,rowTileSize:Math.min(u.rowTileSize??262144,f),permutationTileSize:Math.min(u.permutationTileSize??128,h),maximumNeighbors:u.maximumNeighbors??64,weights:u.weights,values:u.values,mask:u.mask,output:{...u.output,pValues:a}})];let _=d(e,`${s}-valid`,`uint32`,f),v=d(e,`${s}-standardized`,`float32`,f*p+p+1),y=u.output.simulations??d(e,`${s}-simulations`,`float32`,f*h),b=(e,t,n=`read`,r=`f32`)=>({name:e,view:t,access:n,type:r}),x=(t,n,r,i,a=``)=>m(e,{id:`${s}-${t}`,operation:`GPUMultivariateLocalGearyPermutationTest`,variant:t,invocationCount:n,bindings:r,declarations:`${S}\n${C}\n${a}`,body:i});g(s,e,[u.values,u.mask,i,...O(u.weights,!0),u.weights.status?.overflow,...Object.values(u.output)]);let E=j(u.weights),D=e=>e.isWhole?`row`:`(row - WEIGHTS_ROW_START)`,k=t(e,{id:s,rows:f,columns:p,values:u.values,bindings:[b(`valid`,_,`read`,`u32`)],declarations:`fn included(row: u32) -> bool { return valid[validOffset + row] != 0u; }`});return[...c.nodes,x(`complete`,f,[b(`values`,u.values),...u.mask?[b(`mask`,u.mask,`read`,`u32`)]:[],b(`valid`,_,`read_write`,`u32`),...u.weights.status?.overflow?[b(`overflow`,u.weights.status.overflow,`read`,`u32`)]:[]],`var included = ${u.mask?`mask[maskOffset + index] != 0u`:`true`} ${u.weights.status?.overflow?`&& overflow[overflowOffset] == 0u`:``};
for (var column = 0u; column < ${p}u; column++) { included = included && isFiniteBits(values[valuesOffset + index * ${p}u + column]); }
valid[validOffset + index] = select(0u, 1u, included);`),...k.nodes,x(`standardize`,p,[b(`values`,k.values),b(`rawValues`,u.values),b(`valid`,_,`read`,`u32`),b(`standardized`,v,`read_write`)],`var count = 0u; var mean = 0.0; var squares = 0.0;
for (var row = 0u; row < ${f}u; row++) { if (valid[validOffset + row] != 0u) { count++; let value = values[valuesOffset + row * ${p}u + index]; let difference = value - mean; mean += difference / f32(count); squares += difference * (value - mean); } }
var deviation = getNaN(); if (count > 1u && squares > 0.0 && isFiniteBits(squares)) { deviation = sqrt(squares / f32(count)); }
standardized[standardizedOffset + ${f*p}u + index] = deviation;
if (index == 0u) { standardized[standardizedOffset + ${f*p+p}u] = 0.0; }
for (var row = 0u; row < ${f}u; row++) { var value = getNaN(); if (deviation > 0.0 && isFiniteBits(deviation) && valid[validOffset + row] != 0u) { value = rawValues[rawValuesOffset + row * ${p}u + index]; } standardized[standardizedOffset + row * ${p}u + index] = value; }`),...E.map(e=>x(`draws${e.idSuffix}`,e.rowCount*(h+1),[b(`standardized`,v),b(`valid`,_,`read`,`u32`),b(`offsets`,e.weights.offsets,`read`,`u32`),b(`neighbors`,e.weights.neighbors,`read`,`u32`),b(`weights`,e.weights.weights),b(`observed`,u.output.statistic,`read_write`),b(`simulations`,y,`read_write`),b(`parameters`,i,`read`,`u32`)],`let row = index / ${h+1}u${e.isWhole?``:` + WEIGHTS_ROW_START`}; let replicate = index % ${h+1}u;
var candidates: array<u32, ${f}>; var count = 0u;
for (var other = 0u; other < ${f}u; other++) { if (other != row && valid[validOffset + other] != 0u) { candidates[count] = other; count++; } }
var value = getNaN();
if (valid[validOffset + row] != 0u && count > 0u) {
 var total = 0.0; var weightSum = 0.0; var chosen = 0u;
 var stream = createPhiloxStream(vec2<u32>(parameters[parametersOffset], parameters[parametersOffset + 1u]), row, replicate, ${w.localPermutationTest.id}u);
 for (var slot = offsets[offsetsOffset + ${D(e)}]; slot < offsets[offsetsOffset + ${D(e)} + 1u]; slot++) {
  let neighbor = neighbors[neighborsOffset + slot]; let weight = weights[weightsOffset + slot];
  if (neighbor >= ${f}u || neighbor == row || !(weight > 0.0)) { continue; }
  if (valid[validOffset + neighbor] == 0u) { continue; }
  var candidate = neighbor;
  if (replicate > 0u) { let selection = chosen + nextPhiloxBelow(&stream, count - chosen); candidate = candidates[selection]; candidates[selection] = candidates[chosen]; candidates[chosen] = candidate; chosen++; }
  var distance = 0.0;
  for (var column = 0u; column < ${p}u; column++) { let difference = getRoundedDifference(standardized[standardizedOffset + row * ${p}u + column], standardized[standardizedOffset + candidate * ${p}u + column], bitcast<u32>(standardized[standardizedOffset + ${f*p+p}u])); let deviation = standardized[standardizedOffset + ${f*p}u + column]; var normalized = getNaN(); if (deviation > 0.0 && isFiniteBits(deviation)) { normalized = getScaledQuotient(difference, deviation, 1.0, 0); } distance += normalized * normalized; }
  total += weight * distance / ${p}.0; weightSum += weight;
 }
 if (weightSum > 0.0) { value = total / weightSum; }
}
if (replicate == 0u) { observed[observedOffset + row] = value; } else { simulations[simulationsOffset + row * ${h}u + replicate - 1u] = value; }`,`${T}\n${n}\n${r}${e.isWhole?``:`\n${e.constantsWGSL}`}`)),x(`inference`,f,[b(`observed`,u.output.statistic),b(`simulations`,y),b(`pValues`,a,`read_write`),b(`classes`,u.output.classes,`read_write`,`u32`),b(`parameters`,i,`read`,`u32`)],`let observed = observed[observedOffset + index]; var lower = 0u; var upper = 0u; var differenceAverage = 0.0; var finite = isFiniteBits(observed);
for (var replicate = 0u; replicate < ${h}u; replicate++) { let value = simulations[simulationsOffset + index * ${h}u + replicate]; finite = finite && isFiniteBits(value); lower += select(0u, 1u, value <= observed); upper += select(0u, 1u, value >= observed); if (value != observed) { differenceAverage += (value - observed) / ${h}.0; } }
var probability = getNaN(); var classification = 0xffffffffu;
if (finite) { probability = ${u.tail===`esda-min-tail`?`f32(min(upper, ${h}u - upper) + 1u) / ${h+1}.0`:`min(1.0, 2.0 * f32(min(lower, upper) + 1u) / ${h+1}.0)`};
classification = 0u;
if (probability <= ${o?`0.999999`:`bitcast<f32>(parameters[parametersOffset + 2u])`}) { classification = select(2u, 1u, differenceAverage > 0.0); }
}
pValues[pValuesOffset + index] = probability; classes[classesOffset + index] = classification;`)]}},Q=[`not significant`,`cluster`,`negative association`],$=[`equal-tail`,`esda-min-tail`],ee=F({parameters:H,caption:`Multivariate local Geary classes: cluster, negative association, not significant.`,createInputs:({random:e,world:t})=>{let n=z(e,t,240,0);return{...V(n),graph:L(n.positions,6)}},build(e,t,n){let{graph:r}=t,i=n.variableCount,a=e.allocate(`values`,`float32`,t.count*i),o=e.allocate(`statistic`,`float32`,t.count),s=e.allocate(`p-values`,`float32`,t.count),c=e.allocate(`classes`,`uint32`,t.count);return e.graph.add(new Z({weights:I(e,r.weights),values:a.view,variableCount:i,permutationCount:n.permutationCount,seed:[1,2],tail:$[n.tail],output:{statistic:o.view,pseudoPValues:s.view,classes:c.view}})),{outputs:{classes:c,statistic:o,pValues:s,positions:e.upload(`positions`,`float32x2`,t.positions)},update:e=>a.write(B(t.field,i,e.noise))}},rebuildOn:[`variableCount`,`tail`,`permutationCount`],interaction:{kind:`probe`,hint:`hover a point`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=R(t,e,t.graph.weights);if(a.row<0)return{};let o=i(n.pValues)?.[a.row],s=i(n.classes)?.[a.row];return{glyphs:a.glyphs,readout:`${s===void 0?`…`:Q[s]??`class ${s}`} · p ${o===void 0?`…`:o.toFixed(3)} · ${r.variableCount} variables`}}},draw:({outputs:e,theme:t})=>[{layer:`dots`,context:!0,positions:e.positions,radius:2},{layer:`dots`,positions:e.positions,values:e.classes,ramp:`categorical`,categories:[t.muted,t.categories[1],t.categories[0]],radius:6}]});export{ee as default};