import{a as e,c as t,i as n,n as r,o as i,r as a,t as o}from"./categorical-permutation-wgsl-DTYwSgju.js";import{d as s}from"./construction-snapshot-DoJVhTks.js";import{r as c}from"./analysis-validation-error-CvcPbFHS.js";import{s as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as u,i as d}from"./weights-construction-snapshot-BSTQgOz3.js";import{r as f}from"./wgsl-common-BKrfDSni.js";import{n as p}from"./philox-random-CF1QEW4n.js";import{c as m,r as h}from"./fixed-point-accumulator-UHrsJ1AF.js";import{t as g}from"./colocation-weight-scale-wgsl-ChylDCry.js";import{n as _}from"./define-run-CmSjKmXo.js";import{h as v,t as y}from"./inputs-whB07slW.js";import{B as b,V as x}from"./pointer-overlay-BrluZLp7.js";import{y_ as S}from"./entry-preview-BpX85BBF.js";function C(e){return e+3*e**2}function w(e,t,n,r){return{declarations:`
${o(e,t)}
${g}
const DRAWS: u32 = ${n+1}u;
${r===`global`?`
const GLOBAL_STRIDE: u32 = ${C(t)}u;
const SHARE_WORDS: u32 = 3u;
${h}`:``}

struct Shares {
  values: array<f32, ${t}>,
  valid: bool,
}
fn getShares(
  row: u32,
  labels: ptr<function, array<u32, ${e}>>
) -> Shares {
  var result: Shares;
  if ((*labels)[row] >= CATEGORIES) { return result; }
  let first = offsets[offsetsOffset + row];
  let last = offsets[offsetsOffset + row + 1u];
  var maximumWeightBits = 0u;
  for (var slot = first; slot < last; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    let bits = bitcast<u32>(weights[weightsOffset + slot]);
    if (neighbor != row && (*labels)[neighbor] < CATEGORIES && bits > 0u && bits < 0x7f800000u) {
      maximumWeightBits = max(maximumWeightBits, bits);
    }
  }
  if (maximumWeightBits == 0u) { return result; }
  let scaleDown = maximumWeightBits >= 0x5f800000u;
  let scaleUp = maximumWeightBits < 0x1f800000u;
  var total = 0.0;
  for (var slot = first; slot < last; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    let label = (*labels)[neighbor];
    let weight = weights[weightsOffset + slot];
    let bits = bitcast<u32>(weight);
    if (neighbor == row || label >= CATEGORIES || bits == 0u || bits >= 0x7f800000u) { continue; }
    var scaled = weight;
    if (scaleDown) { scaled = getScaledColocationWeight(weight); }
    if (scaleUp) { scaled = getRaisedColocationWeight(weight); }
    result.values[label] += scaled;
    total += scaled;
  }
  for (var other = 0u; other < CATEGORIES; other++) { result.values[other] /= total; }
  result.valid = true;
  return result;
}`,body:`
  if (inputState[inputStateOffset] != 0u) { return; }
  ${r===`global`?`
  let replicate = index;
  let cell = 0x80000000u;
  let focal = MISSING;
  `:`
  let replicate = index % DRAWS;
  let focal = index / DRAWS;
  let cell = 0x80000100u + focal;
  `}
  var sequence: array<u32, ${e}>;
  var labels: array<u32, ${e}>;
  var eligible = 0u;
  for (var row = 0u; row < ROWS; row++) {
    let label = categories[categoriesOffset + row];
    labels[row] = MISSING;
    if (label < CATEGORIES) {
      labels[row] = label;
      if (row != focal) {
        sequence[eligible] = label;
        eligible++;
      }
    }
  }
  if (replicate != 0u) {
    shuffleCategories(&sequence, eligible, cell, replicate);
    var position = 0u;
    for (var row = 0u; row < ROWS; row++) {
      if (row != focal && labels[row] != MISSING) {
        labels[row] = sequence[position];
        position++;
      }
    }
  }

  ${r===`global`?`
  var focalCounts: array<u32, ${t}>;
  var shareSums: array<vec3<u32>, ${t**2}>;
  // Use the same unit as GPUColocationQuotient for row shares bounded by one.
  let unitExponent = getFixedPointUnitExponent(
    127u, ${m(e)}u);
  for (var row = 0u; row < ROWS; row++) {
    var shares = getShares(row, &labels);
    if (!shares.valid) { continue; }
    let own = labels[row];
    focalCounts[own]++;
    for (var other = 0u; other < CATEGORIES; other++) {
      let pair = own * CATEGORIES + other;
      let share = quantizeFixedPoint(shares.values[other], unitExponent);
      shareSums[pair] = addFixedPoint(shareSums[pair], share);
    }
  }
  let base = scoresOffset + replicate * GLOBAL_STRIDE;
  for (var category = 0u; category < CATEGORIES; category++) {
    scores[base + category] = focalCounts[category];
  }
  for (var pair = 0u; pair < CATEGORIES * CATEGORIES; pair++) {
    let start = base + CATEGORIES + SHARE_WORDS * pair;
    let sum = shareSums[pair];
    scores[start] = sum.x;
    scores[start + 1u] = sum.y;
    scores[start + 2u] = sum.z;
  }
  `:`
  var shares = getShares(focal, &labels);
  let base = scoresOffset + index * CATEGORIES;
  for (var other = 0u; other < CATEGORIES; other++) {
    scores[base + other] = select(MISSING, bitcast<u32>(shares.values[other]), shares.valid);
  }
  `}`}}function T(e,t,n,r){return{declarations:`
const ROWS: u32 = ${e}u;
const CATEGORIES: u32 = ${t}u;
const DRAWS: u32 = ${n+1}u;
${f}
${r===`global`?`
const GLOBAL_STRIDE: u32 = ${C(t)}u;
const SHARE_WORDS: u32 = 3u;
${p}
fn readShareSum(base: u32, pair: u32) -> vec3<u32> {
  let start = base + CATEGORIES + SHARE_WORDS * pair;
  return vec3<u32>(scores[start], scores[start + 1u], scores[start + 2u]);
}
// Products are unsigned: a share sum is nonnegative and a linked focal count is at most 64.
// Keep the fourth word, since a product need not fit the accumulator's three words.
fn multiplyShareByCount(sum: vec3<u32>, count: u32) -> vec4<u32> {
  let lowProduct = philoxMulHiLo(sum.x, count);
  let middleProduct = philoxMulHiLo(sum.y, count);
  let highProduct = philoxMulHiLo(sum.z, count);
  let middleWord = middleProduct.y + lowProduct.x;
  let middleCarry = select(0u, 1u, middleWord < middleProduct.y);
  let highWord = highProduct.y + middleProduct.x + middleCarry;
  let highCarry = select(0u, 1u, highWord < highProduct.y);
  return vec4<u32>(lowProduct.y, middleWord, highWord, highProduct.x + highCarry);
}
fn isShareProductLess(left: vec4<u32>, right: vec4<u32>) -> bool {
  if (left.w != right.w) { return left.w < right.w; }
  if (left.z != right.z) { return left.z < right.z; }
  if (left.y != right.y) { return left.y < right.y; }
  return left.x < right.x;
}`:``}`,body:`
  ${r===`global`?`
  let outputStart = resultOffset + 2u * index;
  result[outputStart] = bitcast<u32>(getNaN());
  result[outputStart + 1u] = 0u;
  let own = index / CATEGORIES;
  let other = index % CATEGORIES;
  `:`
  result[resultOffset + index] = getNaN();
  let row = index / CATEGORIES;
  let own = categories[categoriesOffset + row];
  let other = index % CATEGORIES;
  `}
  if (inputState[inputStateOffset] != 0u || own >= CATEGORIES) { return; }

  var markCount = 0u;
  for (var rowIndex = 0u; rowIndex < ROWS; rowIndex++) {
    markCount += select(0u, 1u, categories[categoriesOffset + rowIndex] == other);
  }
  // The positive chance denominator is constant across these fixed-histogram permutations.
  if (markCount <= select(0u, 1u, own == other)) { return; }
  var greater = 0u;
  var lesser = 0u;
  var validCount = 0u;
  ${r===`global`?`
  let observedCount = scores[scoresOffset + own];
  if (observedCount == 0u) { return; }
  let observed = readShareSum(scoresOffset, index);
  for (var replicate = 1u; replicate < DRAWS; replicate++) {
    let base = scoresOffset + replicate * GLOBAL_STRIDE;
    let count = scores[base + own];
    if (count == 0u) { continue; }
    let draw = readShareSum(base, index);
    // Compare the integer rational means by full-width cross products.
    let left = multiplyShareByCount(draw, observedCount);
    let right = multiplyShareByCount(observed, count);
    greater += select(0u, 1u, !isShareProductLess(left, right));
    lesser += select(0u, 1u, !isShareProductLess(right, left));
    validCount++;
  }
  `:`
  let base = scoresOffset + row * DRAWS * CATEGORIES + other;
  let observed = scores[base];
  if (observed == 0xffffffffu) { return; }
  for (var replicate = 1u; replicate < DRAWS; replicate++) {
    let draw = scores[base + replicate * CATEGORIES];
    greater += select(0u, 1u, draw >= observed);
    lesser += select(0u, 1u, draw <= observed);
    validCount++;
  }
  `}
  if (validCount == 0u) { return; }
  let probability = min(1.0, 2.0 * f32(1u + min(greater, lesser)) / f32(1u + validCount));
  ${r===`global`?`
  result[outputStart] = bitcast<u32>(probability);
  result[outputStart + 1u] = validCount;
  `:`result[resultOffset + index] = probability;`}`}}var E=class{id;props;rowCount;constructor(t){let r=u(t,[`id`,`weights`,`categories`,`categoryCount`,`permutationCount`,`parameters`,`output`]),i=u(r.output,[`globalPValues`,`localPValues`,`globalValidPermutationCounts`]),a=Object.freeze({...r,weights:d(r.weights),output:i}),o=a.id??`GPUColocationQuotientInference`;this.id=o,this.props=a,this.rowCount=n(o,a,64),c(o,!!(i.globalPValues||i.localPValues),`output must supply at least one of globalPValues and localPValues`),c(o,!i.globalValidPermutationCounts||!!i.globalPValues,`output.globalValidPermutationCounts requires output.globalPValues`),e(o,a,{"output.globalPValues":[i.globalPValues,`float32`,a.categoryCount**2],"output.localPValues":[i.localPValues,`float32`,this.rowCount*a.categoryCount],"output.globalValidPermutationCounts":[i.globalValidPermutationCounts,`uint32`,a.categoryCount**2]})}getCommandNodes(e){let{props:t,id:n,rowCount:o}=this,{categoryCount:c,permutationCount:u,weights:d,output:f}=t,p=u+1,m=o*p*c,h=p*C(c),g=c**2;a(e,n,t,Object.values(f),{"global permutation scores":f.globalPValues?h*4:0,"local permutation scores":f.localPValues?m*4:0,"global permutation tails":f.globalPValues?g*8:0});let{inputState:_,node:v}=r(e,n,i,d,o),y=[v],b={name:`inputState`,view:_,type:`u32`,access:`read`},x={name:`categories`,view:t.categories,type:`u32`,access:`read`};for(let r of[`global`,`local`]){let a=r===`global`?f.globalPValues:f.localPValues;if(!a)continue;let _=r===`global`,v=s(e,`${n}-${r}-scores`,`uint32`,_?h:m),S=_?s(e,`${n}-global-tails`,`uint32`,g*2):a,C={name:`scores`,view:v,type:`u32`,access:`read`};if(y.push(l(e,{id:`${n}-${r}-draws`,operation:i,variant:`${r}-draws`,invocationCount:_?p:o*p,bindings:[b,x,{name:`parameters`,view:t.parameters,type:`u32`,access:`read`},{name:`offsets`,view:d.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:d.neighbors,type:`u32`,access:`read`},{name:`weights`,view:d.weights,type:`f32`,access:`read`},{...C,access:`read_write`}],...w(o,c,u,r)}),l(e,{id:`${n}-${r}-tails`,operation:i,variant:`${r}-tails`,invocationCount:_?g:o*c,bindings:[b,x,C,{name:`result`,view:S,type:_?`u32`:`f32`,access:`read_write`}],...T(o,c,u,r)})),_)for(let[t,r,o,s]of[[`p-values`,a,`f32`,`bitcast<f32>(packed[packedOffset + 2u * index])`],[`valid-draws`,f.globalValidPermutationCounts,`u32`,`packed[packedOffset + 2u * index + 1u]`]])r&&y.push(l(e,{id:`${n}-global-${t}`,operation:i,variant:`publish-global-${t}`,invocationCount:g,bindings:[{name:`packed`,view:S,type:`u32`,access:`read`},{name:`output`,view:r,type:o,access:`read_write`}],body:`output[outputOffset + index] = ${s};`}))}return y}},D=3,O=3,k=9,A=[`A`,`B`,`C`],j=_({parameters:S,caption:`Global two-sided p-values for three synthetic marks. Rows are sources and columns are neighbors.`,createInputs(){let e=Uint32Array.from({length:k},(e,t)=>Math.floor(t/O)),t=y(k,t=>{let n=e[t]*O,r=t%O;return[[n+(r+1)%O,4],[n+(r+2)%O,2],[(t+O)%k,1]]});return t.weights.set(t.distances),{categories:e,weights:t}},build(e,n,r){let i=e.allocate(`parameters`,`uint32`,2),a=e.allocate(`global-p-values`,`float32`,D**2),o=e.allocate(`valid-draws`,`uint32`,D**2);return e.graph.add(new E({weights:v(e,n.weights),categories:e.upload(`categories`,`uint32`,n.categories).view,categoryCount:D,permutationCount:r.permutationCount,parameters:i.view,output:{globalPValues:a.view,globalValidPermutationCounts:o.view}})),{outputs:{globalPValues:a,validDraws:o},update:e=>i.write(t(e.seed,17))}},rebuildOn:[`permutationCount`],buildCache:3,interaction:{kind:`probe`,hint:`inspect ordered pairs`,rest:[.5,.5],resolve(e,{world:t,outputs:n,peek:r}){let i=[0,0,t.width,t.height],{row:a,column:o,index:s}=b(D,D,i,e.x,e.y),c=x(D,D,i,o,a),l=.46*t.width/D,u=.46*t.height/D,d=r(n.globalPValues)?.[s],f=r(n.validDraws)?.[s];return{glyphs:[{shape:`box`,minimum:[c[0]-l,c[1]-u],maximum:[c[0]+l,c[1]+u]}],spotlight:null,readout:`${A[a]} → ${A[o]} · p ${d?.toPrecision(2)??`…`} · ${f??`…`} valid draws`}}},draw:({outputs:e})=>[{layer:`raster`,values:e.globalPValues,columns:D,rows:D,range:[0,1]}]});export{j as default};