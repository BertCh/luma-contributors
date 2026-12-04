import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{c as t,d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{s as i,u as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{m as o,p as s,r as c,u as l}from"./wgsl-common-BKrfDSni.js";import{C as u,_ as d,j as f,v as p,w as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as h}from"./spatial-weights-PUAK1p6Y.js";import{n as g}from"./spatial-regression-solve-BI7Ti-Za.js";import{n as _}from"./local-weighted-least-squares-wgsl-D6BGfOce.js";import{n as v}from"./incomplete-gamma-wgsl-viF5CiZB.js";import{n as y,r as b}from"./dense-solve-wgsl-TACaV1qx.js";import{a as ee,s as te}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as ne}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as re}from"./rounded-difference-wgsl-DgXXQtNj.js";import{t as x}from"./regression-output-dispatches-BS2cuspK.js";import{n as S,t as C}from"./spatial-exact-log-determinant-DrkXVybU.js";import{i as w,t as T}from"./regression-row-tiles-DVPh92kO.js";import{t as E}from"./pairwise-sum-wgsl-iErcC5Or.js";import{n as ie,r as D,t as O}from"./panel-QDPTG8ZH.js";import{i as k}from"./spatial-likelihood-allocations-tqj8KK4u.js";import{n as A}from"./exact-orientation-wgsl-Dp1z44NC.js";import{ji as j}from"./entry-preview-BpX85BBF.js";import{s as M}from"./regression-Dh9q1Z7f.js";var ae=`
fn getPanelLagProfileLogVariance(rho: f32, direct: vec4<f32>, rows: f32, runtimeZero: u32) -> f32 {
  let offset = getRoundedDifference(rho, direct.z, runtimeZero) - direct.w;
  let increment = direct.y * offset * offset;
  let variance = (direct.x + increment) / rows;
  if (direct.x > 0.0) {
    let relativeIncrement = increment / direct.x;
    if (isFiniteBits(relativeIncrement)) {
      if (relativeIncrement < 0.01) {
        return relativeIncrement * (1.0 + relativeIncrement * (-0.5 + relativeIncrement * (1.0 / 3.0 - relativeIncrement * 0.25)));
      }
      return log(1.0 + relativeIncrement);
    }
    return log(variance) - (log(direct.x) - log(rows));
  }
  return log(variance);
}
`,oe=`
fn getPanelLagProfileScore(rho: f32, direct: vec4f, spatialTrace: vec2f,
  rows: f32, periods: f32, runtimeZero: u32) -> vec2f {
  if (spatialTrace.y == 0.0) { return vec2f(0.0); }
  let offset = getRoundedDifference(rho, direct.z, runtimeZero) - direct.w;
  var residualScore = 0.0;
  if (direct.y > 0.0) {
    let denominator = direct.x / direct.y + offset * offset;
    if (!(denominator > 0.0) || !isFiniteBits(denominator)) { return vec2f(0.0); }
    residualScore = rows * (offset / denominator);
  } else if (!(direct.x > 0.0)) { return vec2f(0.0); }
  let score = residualScore + periods * spatialTrace.x;
  if (!isFiniteBits(score)) { return vec2f(0.0); }
  return vec2f(score, 1.0);
}
`;function se(e,t){let{tileCount:n}=w(e),r=t===1?97:48;return{"pole candidates":r*(t+2),"pole partials":r*n,"pole witnesses":r+1,...t===1?{"pole proportional pivots":n+1,"pole pivot reduction":n>1?Math.ceil(n/2):0}:{}}}var N=`${A}
fn includePoleTerm(first: u32, second: u32, third: u32, bounds: ptr<function, vec2i>) -> bool {
  let values = array<u32, 3>(first & 0x7fffffffu, second & 0x7fffffffu, third & 0x7fffffffu);
  var exponent = 0i;
  var zero = false;
  for (var item = 0u; item < 3u; item++) {
    let value = values[item]; let encoded = value >> 23u;
    if (encoded == 255u || (encoded == 0u && value != 0u)) { return false; }
    zero = zero || value == 0u; exponent += i32(encoded) - 150i;
  }
  if (!zero) { (*bounds).x = min((*bounds).x, exponent); (*bounds).y = max((*bounds).y, exponent); }
  return true;
}
fn accumulatePoleTerm(first: u32, second: u32, third: u32, subtract: bool, minimumExponent: i32,
  positive: ptr<function, array<u32, 8>>, negative: ptr<function, array<u32, 8>>) {
  let firstMagnitude = first & 0x7fffffffu; let secondMagnitude = second & 0x7fffffffu; let thirdMagnitude = third & 0x7fffffffu;
  if (firstMagnitude == 0u || secondMagnitude == 0u || thirdMagnitude == 0u) { return; }
  let pair = multiply24((firstMagnitude & 0x7fffffu) | 0x800000u, (secondMagnitude & 0x7fffffu) | 0x800000u);
  let significand = (thirdMagnitude & 0x7fffffu) | 0x800000u;
  let lower = multiply24(pair.x & 0xffffffu, significand);
  let upper = multiply24((pair.x >> 24u) | (pair.y << 8u), significand);
  let low = lower.x + (upper.x << 24u); let carry = select(0u, 1u, low < lower.x);
  let middlePartial = lower.y + (upper.x >> 8u);
  let middleNext = middlePartial + (upper.y << 24u);
  let middle = middleNext + carry;
  let high = (upper.y >> 8u) + select(0u, 1u, middleNext < middlePartial) + select(0u, 1u, middle < middleNext);
  let exponent = i32(firstMagnitude >> 23u) + i32(secondMagnitude >> 23u) + i32(thirdMagnitude >> 23u) - 450i;
  let shift = u32(exponent - minimumExponent);
  let isNegative = (((first ^ second ^ third) >> 31u) != 0u) != subtract;
  if (isNegative) { accumulateShifted(negative, low, middle, shift); accumulateShifted(negative, high, 0u, shift + 64u); }
  else { accumulateShifted(positive, low, middle, shift); accumulateShifted(positive, high, 0u, shift + 64u); }
}
fn includePoleQuadTerm(first:u32,second:u32,third:u32,fourth:u32,bounds:ptr<function,vec2i>)->bool {
 let values=array<u32,4>(first&0x7fffffffu,second&0x7fffffffu,third&0x7fffffffu,fourth&0x7fffffffu);
 var exponent=0i;var zero=false;
 for(var item=0u;item<4u;item++){let value=values[item];let encoded=value>>23u;
  if(encoded==255u || (encoded==0u && value!=0u)){return false;}
  zero=zero || value==0u;exponent+=i32(encoded)-150i;
 }
 if(!zero){(*bounds).x=min((*bounds).x,exponent);(*bounds).y=max((*bounds).y,exponent);}
 return true;
}
fn accumulatePoleQuadTerm(first:u32,second:u32,third:u32,fourth:u32,subtract:bool,minimumExponent:i32,
 positive:ptr<function,array<u32,8>>,negative:ptr<function,array<u32,8>>) {
 let values=array<u32,4>(first&0x7fffffffu,second&0x7fffffffu,third&0x7fffffffu,fourth&0x7fffffffu);
 var product:array<u32,8>;product[0]=1u;var exponent=0i;
 // Eight base-2^12 limbs hold the exact 96-bit four-significand product. Each carry
 // step sums at most two 12x12-bit products plus a carry, well below u32 overflow.
 for(var item=0u;item<4u;item++){
  let magnitude=values[item];if(magnitude==0u){return;}
  let significand=(magnitude&0x7fffffu)|0x800000u;
  let lower=significand&4095u;let upper=significand>>12u;
  var next:array<u32,8>;var carry=0u;
  for(var limb=0u;limb<8u;limb++){
   var total=product[limb]*lower+carry;
   if(limb>0u){total+=product[limb-1u]*upper;}
   next[limb]=total&4095u;carry=total>>12u;
  }
  product=next;exponent+=i32(magnitude>>23u)-150i;
 }
 let shift=u32(exponent-minimumExponent);
 let isNegative=(((first^second^third^fourth)>>31u)!=0u)!=subtract;
 for(var limb=0u;limb<8u;limb++){
  if(isNegative){accumulateShifted(negative,product[limb],0u,shift+12u*limb);}
  else{accumulateShifted(positive,product[limb],0u,shift+12u*limb);}
 }
}
`;function P(e,t){let n=[[`rowResponse`,`pivotPredictor`,`one`,`one`,!1],[`rowResponse`,`pivotReferencePredictor`,`one`,`one`,!0],[`rowReferenceResponse`,`pivotPredictor`,`one`,`one`,!0],[`rowReferenceResponse`,`pivotReferencePredictor`,`one`,`one`,!1],[`rowPredictor`,`pivotResponse`,`one`,`one`,!0],[`rowPredictor`,`pivotReferenceResponse`,`one`,`one`,!1],[`rowReferencePredictor`,`pivotResponse`,`one`,`one`,!1],[`rowReferencePredictor`,`pivotReferenceResponse`,`one`,`one`,!0]],r=[[`rho`,`weightBits`,`lagCurrent`,`pivotPredictor`,!0],[`rho`,`weightBits`,`lagCurrent`,`pivotReferencePredictor`,!1],[`rho`,`weightBits`,`lagReference`,`pivotPredictor`,!1],[`rho`,`weightBits`,`lagReference`,`pivotReferencePredictor`,!0]],i=[[`rho`,`weightBits`,`lagCurrent`,`rowPredictor`,!1],[`rho`,`weightBits`,`lagReference`,`rowPredictor`,!0],[`rho`,`weightBits`,`lagCurrent`,`rowReferencePredictor`,!0],[`rho`,`weightBits`,`lagReference`,`rowReferencePredictor`,!1]],a=(e,t)=>e.map(([e,n,r,i,a])=>t?`accumulatePoleQuadTerm(${e},${n},${r},${i},${a},bounds.x,&positive,&negative);`:`if(!includePoleQuadTerm(${e},${n},${r},${i},&bounds)){return;}`).join(`
`),o=(n,o)=>`{
let begin=offsets[offsetsOffset+${n===`row`?`entity`:`pivotEntity`}];let end=offsets[offsetsOffset+${n===`row`?`entity`:`pivotEntity`}+1u];
if(end<begin || end>${t}u){return;}
for(var slot=begin;slot<end;slot++){
 let neighbor=neighbors[neighborsOffset+slot];if(neighbor>=${e}u){return;}
 let weightBits=weights[weightsOffset+slot];
 let lagCurrent=response[responseOffset+${n===`row`?`row-entity`:`pivot-pivotEntity`}+neighbor];let lagReference=response[responseOffset+neighbor];
 ${a(n===`row`?r:i,o)}
}}`;return`
  var bounds=vec2i(10000i,-10000i);let one=0x3f800000u;
  ${a(n,!1)}${o(`row`,!1)}${o(`pivot`,!1)}
  if(bounds.y-bounds.x>140i){return;}
  var positive:array<u32,8>;var negative:array<u32,8>;
  ${a(n,!0)}${o(`row`,!0)}${o(`pivot`,!0)}
  for(var word=0u;word<8u;word++){if(positive[word]!=negative[word]){return;}}
`}function ce(e,t,r){let a=r.response.length,o=r.weights.offsets.length-1,s=r.predictorCount,{tileCount:l,tileRowCount:u}=w(a),d=s===1?97:48,f=s+2,p=n(e,`${t}-pole-candidates`,`uint32`,d*f),m=n(e,`${t}-pole-partials`,`uint32`,d*l),h=n(e,`${t}-pole-witnesses`,`uint32`,d+1),g=s===1?n(e,`${t}-pole-proportional-pivots`,`uint32`,l+1):void 0,_=s===1&&l>1?n(e,`${t}-pole-pivot-reduction`,`uint32`,Math.ceil(l/2)):void 0,v=[],y=(n,r,a,o,s=``)=>v.push(i(e,{id:`${t}-pole-${n}`,operation:`GPUSpatialPanelLagMaximumLikelihood`,variant:`pole-${n}`,invocationCount:r,workgroupSize:64,bindings:a,body:o,declarations:s}));if(g){y(`proportional-pivots`,l,[{name:`predictors`,view:r.predictors,type:`f32`,access:`read`},{name:`pivots`,view:g,type:`u32`,access:`read_write`}],`var pivot=${a}u;
for(var row=max(${o}u,index*${u}u);row<min((index+1u)*${u}u,${a}u);row++){
 if(predictors[predictorsOffset+row]!=predictors[predictorsOffset+row%${o}u]){pivot=row;break;}
}pivots[pivotsOffset+index]=pivot;`);let e=l,t=g,n=_??g,i=0;do{let r=Math.ceil(e/2),a=r===1,o=a?g:n,s=t===o;y(`proportional-pivot-${i}`,r,s?[{name:`pivots`,view:t,type:`u32`,access:`read_write`}]:[{name:`pivots`,view:t,type:`u32`,access:`read`},{name:`output`,view:o,type:`u32`,access:`read_write`}],`let first=index*2u;
var pivot=pivots[pivotsOffset+first];
if(first+1u<${e}u){pivot=min(pivot,pivots[pivotsOffset+first+1u]);}
${s?`pivots[pivotsOffset`:`output[outputOffset`}+${a?`${l}u`:`index`}]=pivot;`),e=r,t=o,n=o===g?_:g,i++}while(e>1)}y(`candidates`,d,[{name:`coefficients`,view:r.output.coefficients,type:`u32`,access:`read`},{name:`status`,view:r.output.status,type:`u32`,access:`read`},{name:`candidates`,view:p,type:`u32`,access:`read_write`}],`let base = candidatesOffset + index * ${f}u;
candidates[base] = 0u;
if (status[statusOffset] == 1u || status[statusOffset] > 3u) { return; }
${s===1?`if(index==96u){candidates[base]=1u;return;}`:``}
for (var column = 0u; column <= ${s}u; column++) { let magnitude = coefficients[coefficientsOffset + column + 1u] & 0x7fffffffu; if (magnitude >= 0x7f800000u) { return; } }
let keep = index % 24u + 1u; let drop = 24u - keep;
for (var column = 0u; column <= ${s}u; column++) {
  let original = coefficients[coefficientsOffset + column + 1u]; var magnitude = original & 0x7fffffffu;
  if (index % 48u >= 24u && bitcast<f32>(magnitude) < exp2(-f32(keep))) { magnitude = 0u; }
  else if (drop > 0u) { magnitude = (magnitude + (1u << (drop - 1u))) & ~((1u << drop) - 1u); }
  candidates[base + column + 1u] = magnitude | (original & 0x80000000u);
}
let rho = bitcast<f32>(candidates[base + ${s+1}u]);
candidates[base] = select(0u, 1u, abs(rho) < 0.999);`);let b=[{name:`offsets`,view:r.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:r.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:r.weights.weights,type:`u32`,access:`read`},{name:`predictors`,view:r.predictors,type:`u32`,access:`read`},{name:`response`,view:r.response,type:`u32`,access:`read`},{name:`candidates`,view:p,type:`u32`,access:`read`},{name:`partials`,view:m,type:`u32`,access:`read_write`}];g&&b.push({name:`pivots`,view:g,type:`u32`,access:`read`}),y(`proof-tiles`,d*l,b,`partials[partialsOffset + index] = 0u;
let candidate = index / ${l}u; let tile = index % ${l}u; let base = candidatesOffset + candidate * ${f}u;
if (candidates[base] == 0u) { return; }
${g?`if(candidate>=48u){
let rho=select(candidates[base+2u],0u,candidate==96u);
let pivot=pivots[pivotsOffset+${l}u];if(pivot>=${a}u){return;}let pivotEntity=pivot%${o}u;
let pivotResponse=response[responseOffset+pivot];let pivotReferenceResponse=response[responseOffset+pivotEntity];
let pivotPredictor=predictors[predictorsOffset+pivot];let pivotReferencePredictor=predictors[predictorsOffset+pivotEntity];
for(var row=max(${o}u,tile*${u}u);row<min((tile+1u)*${u}u,${a}u);row++){
let entity=row%${o}u;
let rowResponse=response[responseOffset+row];let rowReferenceResponse=response[responseOffset+entity];
let rowPredictor=predictors[predictorsOffset+row];let rowReferencePredictor=predictors[predictorsOffset+entity];
${P(o,r.weights.neighbors.length)}
}partials[partialsOffset+index]=1u;return;}`:``}
let rho = candidates[base + ${s+1}u]; let one = 0x3f800000u;
for (var row = tile * ${u}u; row < min((tile + 1u) * ${u}u, ${a}u); row++) {
  let entity = row % ${o}u; let periodStart = row - entity;
  let begin = offsets[offsetsOffset + entity]; let end = offsets[offsetsOffset + entity + 1u];
  if (end < begin || end > ${r.weights.neighbors.length}u) { return; }
  var bounds = vec2i(10000i, -10000i);
  if (!includePoleTerm(response[responseOffset + row], one, one, &bounds) || !includePoleTerm(response[responseOffset + entity], one, one, &bounds)) { return; }
  for (var column = 0u; column < ${s}u; column++) {
    let coefficient = candidates[base + column + 1u];
    if (!includePoleTerm(coefficient, predictors[predictorsOffset + row * ${s}u + column], one, &bounds) || !includePoleTerm(coefficient, predictors[predictorsOffset + entity * ${s}u + column], one, &bounds)) { return; }
  }
  for (var slot = begin; slot < end; slot++) {
    let neighbor = neighbors[neighborsOffset + slot]; if (neighbor >= ${o}u) { return; }
    if (!includePoleTerm(rho, weights[weightsOffset + slot], response[responseOffset + periodStart + neighbor], &bounds) || !includePoleTerm(rho, weights[weightsOffset + slot], response[responseOffset + neighbor], &bounds)) { return; }
  }
  if (bounds.y - bounds.x > 168i) { return; }
  var positive: array<u32, 8>; var negative: array<u32, 8>;
  accumulatePoleTerm(response[responseOffset + row], one, one, false, bounds.x, &positive, &negative);
  accumulatePoleTerm(response[responseOffset + entity], one, one, true, bounds.x, &positive, &negative);
  for (var column = 0u; column < ${s}u; column++) {
    let coefficient = candidates[base + column + 1u];
    accumulatePoleTerm(coefficient, predictors[predictorsOffset + row * ${s}u + column], one, true, bounds.x, &positive, &negative);
    accumulatePoleTerm(coefficient, predictors[predictorsOffset + entity * ${s}u + column], one, false, bounds.x, &positive, &negative);
  }
  for (var slot = begin; slot < end; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    accumulatePoleTerm(rho, weights[weightsOffset + slot], response[responseOffset + periodStart + neighbor], true, bounds.x, &positive, &negative);
    accumulatePoleTerm(rho, weights[weightsOffset + slot], response[responseOffset + neighbor], false, bounds.x, &positive, &negative);
  }
  for (var word = 0u; word < 8u; word++) { if (positive[word] != negative[word]) { return; } }
}
partials[partialsOffset + index] = 1u;`,N),y(`merge`,d,[{name:`partials`,view:m,type:`u32`,access:`read`},{name:`witnesses`,view:h,type:`u32`,access:`read_write`}],`var certified = 1u;
for (var tile = 0u; tile < ${l}u; tile++) { certified &= partials[partialsOffset + index * ${l}u + tile]; }
witnesses[witnessesOffset + index] = certified;`),y(`fold`,1,[{name:`witnesses`,view:h,type:`u32`,access:`read_write`}],`var certified = 0u;
for (var candidate = 0u; candidate < ${d}u; candidate++) { certified |= witnesses[witnessesOffset + candidate]; }
witnesses[witnessesOffset + ${d}u] = certified;`);for(let[e,t]of Object.entries(r.output))e!==`status`&&y(`clear-${e}`,t.length,[{name:`witnesses`,view:h,type:`u32`,access:`read`},{name:`output`,view:t,type:`f32`,access:`read_write`}],`if (witnesses[witnessesOffset + ${d}u] != 0u) { output[outputOffset + index] = getNaN(); }`,c);return y(`status`,1,[{name:`witnesses`,view:h,type:`u32`,access:`read`},{name:`status`,view:r.output.status,type:`u32`,access:`read_write`}],`if (witnesses[witnessesOffset + ${d}u] != 0u) { status[statusOffset] = 2u; }`),r.hausman&&(y(`hausman`,3,[{name:`witnesses`,view:h,type:`u32`,access:`read`},{name:`tests`,view:r.hausman.tests,type:`f32`,access:`read_write`}],`if (witnesses[witnessesOffset + ${d}u] != 0u) { tests[testsOffset + index] = getNaN(); }`,c),y(`hausman-status`,1,[{name:`witnesses`,view:h,type:`u32`,access:`read`},{name:`status`,view:r.hausman.status,type:`u32`,access:`read_write`}],`if (witnesses[witnessesOffset + ${d}u] != 0u) { status[statusOffset] = 1u; }`)),v}var F=64;function I(e,t,r){let o=r.weights.offsets.length-1,u=r.response.length,f=r.predictorCount,p=f+1,{tileRowCount:m,tileCount:h}=w(u),g=f*(f+2),_=p*p,v=Math.max(g,_,4),b=8+f,ne=b+f,x=ne+f,C=x+f*f,T=C+_,O=D(o,r.periodCount,f);ee(e,t,{predictors:r.predictors,response:r.response,offsets:r.weights.offsets,neighbors:r.weights.neighbors,weights:r.weights.weights,count:r.weights.status?.count,complete:r.weights.status?.complete,requiredCount:r.weights.status?.requiredCount,overflow:r.weights.status?.overflow,candidateOverflow:r.weights.status?.candidateOverflow,eigenvalues:r.eigenvalues,...r.output}),k(e.device,t,{...se(u,f),"within predictors":u*f,"within response/lag":u,"panel mean partials":O.partialLength,"panel means":O.meanLength,"panel model":T,"panel row partials":h*v,"entity matrix/inverse":o*o,"entity pivot factors":o,"entity validation":o,"pivot selection":1,"pivot parameter slot":1}),d(t,`pivot parameters byteLength`,o*F*4,1,e.device.limits.maxBufferSize);let A=(r,i)=>n(e,`${t}-${r}`,`float32`,i),j=A(`within-predictors`,u*f),M=A(`within-response`,u),N=A(`within-lag`,u),P=A(`model`,T),I=A(`row-partials`,h*v),L=A(`entity-validity`,o),R=[A(`matrix-a`,o*o),A(`matrix-b`,o*o)],z=[A(`inverse-a`,o*o),A(`inverse-b`,o*o)],B=A(`pivot-factors`,o),V=n(e,`${t}-pivot-row`,`uint32`,1),H=new Uint32Array(o*F);for(let e=0;e<o;e++)H[e*F]=e;let U=te(e,`${t}-pivot-parameters`,H),W=[...U.nodes,...ie(e,{id:`${t}-within`,entityCount:o,periodCount:r.periodCount,predictorCount:f,predictors:r.predictors,response:r.response,overflow:r.weights.status?.overflow,output:{predictors:j,response:M}})],G=(e,t,n=`read`)=>({name:e,view:t,type:t.format===`uint32`?`u32`:`f32`,access:n}),K=G(`model`,P),q=G(`model`,P,`read_write`),J=G(`partial`,I),Y=G(`partial`,I,`read_write`),X=[G(`offsets`,r.weights.offsets),G(`neighbors`,r.weights.neighbors),G(`weights`,r.weights.weights)],le=`${c}\n${l}\n${s}\n${re}
const FIRST_BETA: u32 = 8u;
const LAG_BETA: u32 = ${b}u;
const BETA: u32 = ${ne}u;
const GRAM: u32 = ${x}u;
const COVARIANCE: u32 = ${C}u;`,Z=(e,t=`sum`)=>E({count:`${h}u`,name:t,term:`partial[partialOffset + ${t}Item * ${v}u + ${e}]`}),ue=`fn residualPair(row: u32) -> vec2<f32> {
  var first = response[responseOffset + row]; var second = lag[lagOffset + row];
  for (var column = 0u; column < ${f}u; column++) {
    let value = predictors[predictorsOffset + row * ${f}u + column];
    first -= value * model[modelOffset + FIRST_BETA + column];
    second -= value * model[modelOffset + LAG_BETA + column];
  }
  return vec2<f32>(first, second);
}`,Q=[G(`predictors`,j),G(`response`,M),G(`lag`,N),K],$=(n,r,a,o,s=``)=>W.push(i(e,{id:`${t}-${n}`,operation:`GPUSpatialPanelLagMaximumLikelihood`,variant:n.replace(/-\d+/g,`-pivot`),invocationCount:r,workgroupSize:64,bindings:a,declarations:`${le}\n${s}`,body:o}));$(`initialize`,1,[q,G(`chosen`,V,`read_write`)],`for (var slot = 0u; slot < ${T}u; slot++) { model[modelOffset + slot] = getNaN(); } model[modelOffset] = 0.0; model[modelOffset + 7u] = 0.0; chosen[chosenOffset] = 0u;`),$(`validate-entities`,o,[...X,G(`eigenvalues`,r.eigenvalues),G(`validity`,L,`read_write`),...r.weights.status?.overflow?[G(`overflow`,r.weights.status.overflow)]:[],...r.weights.status?.candidateOverflow?[G(`candidateOverflow`,r.weights.status.candidateOverflow)]:[]],`var valid = ${r.weights.status?.overflow?`overflow[overflowOffset] == 0u`:`true`} && ${r.weights.status?.candidateOverflow?`candidateOverflow[candidateOverflowOffset] == 0u`:`true`};
let begin = offsets[offsetsOffset + index]; let end = offsets[offsetsOffset + index + 1u]; var total = 0.0;
if (end < begin || end > ${r.weights.neighbors.length}u) { valid = false; }
else { for (var slot = begin; slot < end; slot++) { let neighbor = neighbors[neighborsOffset + slot]; let weight = weights[weightsOffset + slot];
if (neighbor >= ${o}u || neighbor == index || !isFiniteBits(weight) || weight < 0.0 || (slot > begin && neighbors[neighborsOffset + slot - 1u] >= neighbor)) { valid = false; } total += weight; } }
let eigenvalue = eigenvalues[eigenvaluesOffset + index];
validity[validityOffset + index] = select(1.0, 0.0, valid && abs(total - 1.0) <= 1e-5 && isFiniteBits(eigenvalue) && abs(eigenvalue) <= 1.00001);`),(r.weights.status?.count||r.weights.status?.requiredCount||r.weights.status?.complete)&&$(`validate-counts`,o,[G(`offsets`,r.weights.offsets),G(`validity`,L,`read_write`),...[`count`,`requiredCount`,`complete`].flatMap(e=>r.weights.status?.[e]?[G(e===`complete`?`completeCertificate`:e,r.weights.status[e])]:[])],`var complete=${r.weights.status.complete?`completeCertificate[completeCertificateOffset] != 0u`:`true`};
${r.weights.status.count?`complete=complete && count[countOffset]==offsets[offsetsOffset+${o}u]-offsets[offsetsOffset] && count[countOffset]<=${r.weights.neighbors.length}u;`:``}
${r.weights.status.requiredCount?`complete=complete && requiredCount[requiredCountOffset]<=min(offsets[offsetsOffset+${o}u]-offsets[offsetsOffset],${r.weights.neighbors.length}u);`:``}
if(!complete){validity[validityOffset+index]=1.0;}`),$(`lag-response`,u,[...X,G(`response`,M),G(`lag`,N,`read_write`)],`let entity = index % ${o}u; let periodStart = index - entity; var value = 0.0;
let begin = offsets[offsetsOffset + entity]; let end = offsets[offsetsOffset + entity + 1u];
if (end < begin || end > ${r.weights.neighbors.length}u) { lag[lagOffset + index] = getNaN(); return; }
for (var slot = begin; slot < end; slot++) { let neighbor = neighbors[neighborsOffset + slot]; if (neighbor >= ${o}u) { value = getNaN(); break; } value += weights[weightsOffset + slot] * response[responseOffset + periodStart + neighbor]; }
lag[lagOffset + index] = value;`),$(`moment-tiles`,h,[...Q.slice(0,3),G(`validity`,L),Y],`var terms: array<f32, ${g}>; var invalid = 0.0;
for (var row = index * ${m}u; row < min((index + 1u) * ${m}u, ${u}u); row++) {
let observed = response[responseOffset + row]; let lagged = lag[lagOffset + row];
if (!isFiniteBits(observed) || !isFiniteBits(lagged) || validity[validityOffset + row % ${o}u] != 0.0) { invalid = 1.0; }
for (var column = 0u; column < ${f}u; column++) { if (!isFiniteBits(predictors[predictorsOffset + row * ${f}u + column])) { invalid = 1.0; } } }
// Pairwise within each tile as well as between tiles: merging partials cannot recover small
// squares already lost by a serial per-tile normal-equation sum.
for (var column = 0u; column < ${f}u; column++) {
 for (var other = 0u; other < ${f+2}u; other++) {
  ${E({count:`min(${m}u, ${u}u - index * ${m}u)`,setup:`let row = index * ${m}u + sumItem;
var otherValue = response[responseOffset + row];
if (other < ${f}u) { otherValue = predictors[predictorsOffset + row * ${f}u + other]; }
else if (other == ${f+1}u) { otherValue = lag[lagOffset + row]; }`,term:`predictors[predictorsOffset + row * ${f}u + column] * otherValue`})}
  terms[column * ${f+2}u + other] = sum;
 }
}
for (var slot = 0u; slot < ${g}u; slot++) { partial[partialOffset + index * ${v}u + slot] = select(terms[slot], getNaN(), invalid != 0.0); }`),$(`solve-moments`,1,[J,q],`var normal: array<f32, ${f*f}>; var first: array<f32, ${f}>; var second: array<f32, ${f}>;
for (var column = 0u; column < ${f}u; column++) {
for (var other = 0u; other < ${f}u; other++) { ${Z(`column * ${f+2}u + other`)} normal[column * ${f}u + other] = sum; model[modelOffset + GRAM + column * ${f}u + other] = sum; }
{ ${Z(`column * ${f+2}u + ${f}u`)} first[column] = sum; }
{ ${Z(`column * ${f+2}u + ${f+1}u`)} second[column] = sum; }
}
var factorization = factorDenseCholesky_${f}(&normal, ${f}u, true, 1e-6);
if (factorization.status != 0u) { model[modelOffset] = select(2.0, 1.0, factorization.status == 1u); return; }
if (!solveDenseCholesky_${f}(&normal, &factorization, &first) || !solveDenseCholesky_${f}(&normal, &factorization, &second)) { model[modelOffset] = 2.0; return; }
for (var column = 0u; column < ${f}u; column++) { model[modelOffset + FIRST_BETA + column] = first[column]; model[modelOffset + LAG_BETA + column] = second[column]; }`,y(f)),$(`residual-pair-tiles`,h,[...Q,Y],`if (model[modelOffset] != 0.0) { return; } var cross = 0.0; var squares = 0.0;
for (var row = index * ${m}u; row < min((index + 1u) * ${m}u, ${u}u); row++) { let pair = residualPair(row); cross += pair.x * pair.y; squares += pair.y * pair.y; }
partial[partialOffset + index * ${v}u] = cross; partial[partialOffset + index * ${v}u + 1u] = squares;`,ue),$(`residual-pair-merge`,1,[J,q],`if (model[modelOffset] != 0.0) { return; } { ${Z(`0u`)} model[modelOffset + 1u] = sum; } { ${Z(`1u`)} model[modelOffset + 2u] = sum; } model[modelOffset + 1u] = select(0.0, model[modelOffset + 1u] / model[modelOffset + 2u], model[modelOffset + 2u] > 0.0);`),$(`direct-tiles`,h,[...Q,Y],`if (model[modelOffset] != 0.0) { return; } var squares = 0.0; var cross = 0.0;
for (var row = index * ${m}u; row < min((index + 1u) * ${m}u, ${u}u); row++) { let pair = residualPair(row); let remainder = getRoundedDifference(pair.x, model[modelOffset + 1u] * pair.y, bitcast<u32>(model[modelOffset + 7u])); squares += remainder * remainder; cross += remainder * pair.y; }
partial[partialOffset + index * ${v}u] = squares; partial[partialOffset + index * ${v}u + 1u] = cross;`,ue),$(`profile-rho`,1,[J,q,G(`eigenvalues`,r.eigenvalues)],`if (model[modelOffset] != 0.0) { return; }
${Z(`0u`,`squares`)}
${Z(`1u`,`cross`)}
let lagSquares = model[modelOffset + 2u]; let correction = select(0.0, cross / lagSquares, lagSquares > 0.0);
let direct = vec4<f32>(squares - cross * correction, lagSquares, model[modelOffset + 1u], correction);
// A nonpositive numerical residual minimum cannot certify a finite fit. This can be
// an exact pole or squared-moment underflow; either case withholds numerical inference.
if (direct.x <= 0.0 && abs(direct.z + direct.w) <= 0.999) { model[modelOffset] = 2.0; return; }
var lower = -0.999; var upper = 0.999; var left = lower + 0.38196601125 * (upper - lower); var right = lower + 0.61803398875 * (upper - lower); var leftScore = profileObjective(left, direct); var rightScore = profileObjective(right, direct);
for (var step = 0u; step < ${r.maximumSearchIterations??32}u; step++) {
var takeLeft = leftScore <= rightScore;
if (step >= 8u) { let midpoint = lower + 0.5 * (upper - lower); let score = getPanelLagProfileScore(midpoint, direct, getPanelLagTrace(midpoint), ${u}.0, ${r.periodCount}.0, bitcast<u32>(model[modelOffset + 7u])); if (score.y != 0.0) { takeLeft = score.x >= 0.0; } }
if (takeLeft) { upper = right; right = left; rightScore = leftScore; left = lower + 0.38196601125 * (upper - lower); leftScore = profileObjective(left, direct); } else { lower = left; left = right; leftScore = rightScore; right = lower + 0.61803398875 * (upper - lower); rightScore = profileObjective(right, direct); } }
let rho = select(right, left, leftScore <= rightScore); let width = upper - lower; let offset = getRoundedDifference(rho, direct.z, bitcast<u32>(model[modelOffset + 7u])) - direct.w;
let variance = (direct.x + direct.y * offset * offset) / ${u}.0;
model[modelOffset] = select(0.0, 3.0, width > ${a(r.tolerance??1e-5)});
if (!(variance > 0.0) || !isFiniteBits(variance)) { model[modelOffset] = 2.0; }
model[modelOffset + 1u] = rho; model[modelOffset + 2u] = variance;
model[modelOffset + 3u] = -objective(rho, direct) - ${a(u/2)} * (1.0 + 1.8378770664093453 + log(${u}.0));
model[modelOffset + 4u] = width; model[modelOffset + 5u] = select(0.0, 1.0, abs(rho) > 0.9989);
model[modelOffset + 6u] = getTraceTwo(rho) * ${r.periodCount}.0;
for (var column = 0u; column < ${f}u; column++) { model[modelOffset + BETA + column] = model[modelOffset + FIRST_BETA + column] - rho * model[modelOffset + LAG_BETA + column]; }`,`${S(`eigenvalues`,o)}\n${ae}\n${oe}
fn getPanelLagTrace(rho: f32) -> vec2f { var trace = 0.0; for (var entity = 0u; entity < ${o}u; entity++) { let eigenvalue = eigenvalues[eigenvaluesOffset + entity]; let denominator = 1.0-rho*eigenvalue; if (!(denominator > 0.0)) { return vec2f(0.0); } trace += eigenvalue/denominator; } return vec2f(trace,1.0); }
fn evaluatePanelObjective(rho: f32, direct: vec4<f32>, centered: bool) -> f32 { let runtimeZero = bitcast<u32>(model[modelOffset + 7u]); let offset = getRoundedDifference(rho, direct.z, runtimeZero) - direct.w; let variance = (direct.x + direct.y * offset * offset) / ${u}.0; if (!(variance > 0.0)) { return 3.402823e38; } let logarithm = select(log(variance), getPanelLagProfileLogVariance(rho, direct, ${u}.0, runtimeZero), centered); return ${a(u/2)} * logarithm - ${r.periodCount}.0 * getSpatialLogDeterminant(rho); }
fn objective(rho: f32, direct: vec4<f32>) -> f32 { return evaluatePanelObjective(rho, direct, false); }
fn profileObjective(rho: f32, direct: vec4<f32>) -> f32 { return evaluatePanelObjective(rho, direct, true); }`),$(`matrix-initialize`,o*o,[...X,K,G(`matrix`,R[0],`read_write`),G(`inverse`,z[0],`read_write`)],`let row = index / ${o}u; let column = index % ${o}u; var weight = 0.0;
for (var slot = offsets[offsetsOffset + row]; slot < min(offsets[offsetsOffset + row + 1u], ${r.weights.neighbors.length}u); slot++) { if (neighbors[neighborsOffset + slot] == column) { weight = weights[weightsOffset + slot]; } }
matrix[matrixOffset + index] = select(0.0, 1.0, row == column) - model[modelOffset + 1u] * weight; inverse[inverseOffset + index] = select(0.0, 1.0, row == column);`);for(let t=0;t<o;t++){let n=R[t%2],r=R[(t+1)%2],i=z[t%2],a=z[(t+1)%2],s=G(`parameters`,e.createDataView(U.parameters.buffer,{format:`uint32`,byteOffset:t*F*4,length:1}));$(`pivot-select-${t}`,1,[s,G(`matrix`,n),G(`chosen`,V,`read_write`),q],`if (model[modelOffset] != 0.0) { return; } let pivot = parameters[parametersOffset]; var selected = pivot; for (var row = pivot + 1u; row < ${o}u; row++) { if (abs(matrix[matrixOffset + row * ${o}u + pivot]) > abs(matrix[matrixOffset + selected * ${o}u + pivot])) { selected = row; } } let diagonal = matrix[matrixOffset + selected * ${o}u + pivot]; if (!(abs(diagonal) > 1e-10) || !isFiniteBits(diagonal)) { model[modelOffset] = 2.0; } chosen[chosenOffset] = selected;`),$(`pivot-swap-${t}`,o*o,[s,G(`chosen`,V),G(`sourceMatrix`,n),G(`sourceInverse`,i),G(`matrix`,r,`read_write`),G(`inverse`,a,`read_write`)],`let pivot = parameters[parametersOffset]; let selected = chosen[chosenOffset]; let row = index / ${o}u; let column = index % ${o}u; var sourceRow = row; if (row == pivot) { sourceRow = selected; } else if (row == selected) { sourceRow = pivot; } matrix[matrixOffset + index] = sourceMatrix[sourceMatrixOffset + sourceRow * ${o}u + column]; inverse[inverseOffset + index] = sourceInverse[sourceInverseOffset + sourceRow * ${o}u + column];`),$(`pivot-factors-${t}`,o,[s,G(`matrix`,r),G(`factors`,B,`read_write`)],`factors[factorsOffset + index] = matrix[matrixOffset + index * ${o}u + parameters[parametersOffset]];`),$(`pivot-normalize-${t}`,o,[s,G(`factors`,B),K,G(`matrix`,r,`read_write`),G(`inverse`,a,`read_write`)],`if (model[modelOffset] != 0.0) { return; } let pivot = parameters[parametersOffset]; let diagonal = factors[factorsOffset + pivot]; matrix[matrixOffset + pivot * ${o}u + index] /= diagonal; inverse[inverseOffset + pivot * ${o}u + index] /= diagonal;`),$(`pivot-eliminate-${t}`,o*o,[s,G(`factors`,B),K,G(`matrix`,r,`read_write`),G(`inverse`,a,`read_write`)],`if (model[modelOffset] != 0.0) { return; } let pivot = parameters[parametersOffset]; let row = index / ${o}u; let column = index % ${o}u; if (row == pivot) { return; } let factor = factors[factorsOffset + row]; matrix[matrixOffset + index] -= factor * matrix[matrixOffset + pivot * ${o}u + column]; inverse[inverseOffset + index] -= factor * inverse[inverseOffset + pivot * ${o}u + column];`)}let de=z[o%2],fe=R[0];return $(`spatial-product`,o*o,[...X,G(`inverse`,de),G(`product`,fe,`read_write`)],`let row = index / ${o}u; let column = index % ${o}u; var total = 0.0; for (var slot = offsets[offsetsOffset + row]; slot < min(offsets[offsetsOffset + row + 1u], ${r.weights.neighbors.length}u); slot++) { let neighbor = neighbors[neighborsOffset + slot]; if (neighbor < ${o}u) { total += weights[weightsOffset + slot] * inverse[inverseOffset + neighbor * ${o}u + column]; } } product[productOffset + index] = total;`),$(`information-tiles`,h,[G(`predictors`,j),G(`product`,fe),K,Y],`var terms: array<f32, ${_}>;
for (var row = index * ${m}u; row < min((index + 1u) * ${m}u, ${u}u); row++) { let entity = row % ${o}u; let start = row - entity; var lagPrediction = 0.0;
for (var neighbor = 0u; neighbor < ${o}u; neighbor++) { var prediction = 0.0; for (var column = 0u; column < ${f}u; column++) { prediction += predictors[predictorsOffset + (start + neighbor) * ${f}u + column] * model[modelOffset + BETA + column]; } lagPrediction += product[productOffset + entity * ${o}u + neighbor] * prediction; }
for (var column = 0u; column < ${f}u; column++) { terms[${f*p}u + column] += predictors[predictorsOffset + row * ${f}u + column] * lagPrediction / model[modelOffset + 2u]; }
var frobenius = 0.0; for (var neighbor = 0u; neighbor < ${o}u; neighbor++) { let value = product[productOffset + entity * ${o}u + neighbor]; frobenius += value * value; }
terms[${_-1}u] += lagPrediction * lagPrediction / model[modelOffset + 2u] + frobenius;
}
for (var slot = 0u; slot < ${_}u; slot++) { partial[partialOffset + index * ${v}u + slot] = terms[slot]; }`),$(`information-solve`,1,[J,q],`if (model[modelOffset] != 0.0) { return; } var information: array<f32, ${_}>;
for (var row = 0u; row < ${f}u; row++) { for (var column = 0u; column <= row; column++) { information[row * ${p}u + column] = model[modelOffset + GRAM + row * ${f}u + column] / model[modelOffset + 2u]; } }
for (var column = 0u; column < ${f}u; column++) { ${Z(`${f*p}u + column`)} information[${f*p}u + column] = sum; }
{ ${Z(`${_-1}u`)} information[${_-1}u] = sum + model[modelOffset + 6u]; }
var factorization = factorDenseCholesky_${p}(&information, ${p}u, true, 1e-6); var covariance: array<f32, ${_}>;
if (factorization.status != 0u || !invertDenseCholesky_${p}(&information, &factorization, &covariance)) { model[modelOffset] = 2.0; return; }
for (var slot = 0u; slot < ${_}u; slot++) { model[modelOffset + COVARIANCE + slot] = covariance[slot]; }`,y(p)),$(`publish`,1,[K,G(`coefficients`,r.output.coefficients,`read_write`),G(`covariance`,r.output.covariance,`read_write`),G(`summary`,r.output.summary,`read_write`),G(`status`,r.output.status,`read_write`)],`let state = u32(model[modelOffset]); status[statusOffset] = state;
for (var slot = 0u; slot < ${f+3}u; slot++) { coefficients[coefficientsOffset + slot] = getNaN(); }
for (var slot = 0u; slot < ${(f+2)**2}u; slot++) { covariance[covarianceOffset + slot] = getNaN(); }
for (var slot = 0u; slot < 6u; slot++) { summary[summaryOffset + slot] = getNaN(); }
if (state != 0u && state != 3u) { return; }
for (var column = 0u; column < ${f}u; column++) { coefficients[coefficientsOffset + column + 1u] = model[modelOffset + BETA + column]; }
coefficients[coefficientsOffset + ${f+1}u] = model[modelOffset + 1u]; coefficients[coefficientsOffset + ${f+2}u] = 0.0;
summary[summaryOffset] = model[modelOffset + 2u]; summary[summaryOffset + 1u] = model[modelOffset + 3u]; summary[summaryOffset + 2u] = 1.0; summary[summaryOffset + 3u] = 0.0; summary[summaryOffset + 4u] = model[modelOffset + 4u]; summary[summaryOffset + 5u] = model[modelOffset + 5u];
if (state == 0u) { for (var row = 0u; row < ${p}u; row++) { for (var column = 0u; column < ${p}u; column++) { covariance[covarianceOffset + (row + 1u) * ${f+2}u + column + 1u] = model[modelOffset + COVARIANCE + row * ${p}u + column]; } } }`),$(`predictions`,u,[...Q,G(`fitted`,r.output.fitted,`read_write`),G(`residuals`,r.output.residuals,`read_write`)],`var fittedValue = getNaN(); var residual = getNaN(); if (model[modelOffset] == 0.0 || model[modelOffset] == 3.0) { fittedValue = model[modelOffset + 1u] * lag[lagOffset + index]; for (var column = 0u; column < ${f}u; column++) { fittedValue += predictors[predictorsOffset + index * ${f}u + column] * model[modelOffset + BETA + column]; } residual = response[responseOffset + index] - fittedValue; } fitted[fittedOffset + index] = fittedValue; residuals[residualsOffset + index] = residual;`),[...W,...ce(e,t,r)]}var L=[`offsets`,`neighbors`,`weights`,`distances`,`status`,`information`,`spatialContext`],R=[`complete`,`count`,`requiredCount`,`overflow`,`candidateOverflow`,`uncertainCount`,`invalidCount`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`];function z(e){let n=r(e,L),i=n.information?r(n.information,[`rowCount`,`transform`,`symmetric`,`hasSelfWeights`,`provenance`]):void 0;return Object.freeze({...n,status:n.status?r(n.status,R):void 0,information:i?Object.freeze({...i,provenance:i.provenance?r(i.provenance,[`source`,`criterion`,`neighborCount`,`radius`,`order`]):void 0}):void 0,spatialContext:n.spatialContext?t(n.spatialContext):void 0})}var B=C,V=T,H=1e-8,U=.01,W=7,G=128,K=64,q=class{id;fitMode;estimatedCommandNodeCount;props;constructor(t){let n=r(t,[`id`,`fitMode`,`eigenvalues`,`weights`,`periodCount`,`predictors`,`predictorCount`,`response`,`effects`,`maximumIterations`,`maximumSearchIterations`,`tolerance`,`output`,`hausman`]);t=Object.freeze({...n,weights:z(n.weights),output:r(n.output,[`coefficients`,`covariance`,`summary`,`status`,`fitted`,`residuals`]),hausman:n.hausman?r(n.hausman,[`tests`,`status`]):void 0}),this.props=t,this.id=t.id??`spatial-panel-lag-maximum-likelihood`;let i=h(this.id,t.weights),a=i*t.periodCount,o=t.predictorCount+1;e(this.id,t.fitMode===void 0||[`auto`,`reference`,`tiled`].includes(t.fitMode),`fitMode must be 'auto', 'reference' or 'tiled'`),this.fitMode=t.fitMode===`reference`?`reference`:t.fitMode===`tiled`||t.eigenvalues?`tiled`:`reference`,e(this.id,this.fitMode!==`tiled`||t.effects===`unit`&&!!t.eigenvalues,`tiled fitMode requires effects 'unit' and entity eigenvalues`),e(this.id,this.fitMode!==`reference`||!t.eigenvalues,`eigenvalues require tiled fitMode`),d(this.id,`entities`,i,2,this.fitMode===`tiled`?B:32),d(this.id,`periodCount`,t.periodCount,2,this.fitMode===`tiled`?V:32),this.fitMode===`tiled`&&d(this.id,`entities * periodCount`,a,1,V),t.eigenvalues&&(f(t.eigenvalues,[`float32`],`${this.id} eigenvalues`),e(this.id,t.eigenvalues.length===i,`eigenvalues must hold one value per entity`));let s=t.predictorCount===1?Math.max(1,Math.ceil(Math.log2(w(a).tileCount))):1;if(this.estimatedCommandNodeCount=this.fitMode===`tiled`?5*i+78+Number(!!(t.weights.status?.count||t.weights.status?.requiredCount||t.weights.status?.complete)):34+Number(!!t.weights.status?.complete),this.estimatedCommandNodeCount+=s-1,p(this.id,this.estimatedCommandNodeCount),d(this.id,`predictorCount`,t.predictorCount,1,W),d(this.id,`maximumIterations`,t.maximumIterations??64,1,G),d(this.id,`maximumSearchIterations`,t.maximumSearchIterations??32,1,K),e(this.id,Math.fround(t.tolerance??1e-5)>0&&Number.isFinite(Math.fround(t.tolerance??1e-5)),`tolerance must be positive and finite when represented as float32`),![`random`,`unit`].includes(t.effects??`random`)||!(Number.isFinite(t.tolerance??1e-5)&&(t.tolerance??1e-5)>0)||t.hausman&&t.effects===`unit`)throw Error(`${this.id}: invalid estimator settings`);for(let[e,n,r]of[[t.predictors,`float32`,a*t.predictorCount],[t.response,`float32`,a],[t.output.coefficients,`float32`,o+2],[t.output.covariance,`float32`,(o+1)**2],[t.output.summary,`float32`,6],[t.output.status,`uint32`,1],[t.output.fitted,`float32`,a],[t.output.residuals,`float32`,a],[t.hausman?.tests,`float32`,3],[t.hausman?.status,`uint32`,1]])if(e&&(f(e,[n],this.id),e.length!==r))throw Error(`${this.id}: shape mismatch`);x(this.id,{...t.output,hausmanTests:t.hausman?.tests,hausmanStatus:t.hausman?.status},[[`coefficients`,`covariance`,`summary`,`status`],[`fitted`,`residuals`],[`hausmanTests`,`hausmanStatus`]]),m(this.id,[...Object.values(t.output),...Object.values(t.hausman??{})],[t.predictors,t.response,t.eigenvalues,t.weights.offsets,t.weights.neighbors,t.weights.weights,t.weights.status?.complete,t.weights.status?.count,t.weights.status?.requiredCount,t.weights.status?.overflow,t.weights.status?.candidateOverflow])}getCommandNodes(e){let{id:t,props:r}=this;if(this.fitMode===`tiled`)return I(e,t,r);let d=r.weights.offsets.length-1,f=r.response.length,p=r.predictorCount+1,m=p+2,h=m,y=m+(p+1)**2,b=y+6,te=b+1,x=b+2;ee(e,t,{predictors:r.predictors,response:r.response,offsets:r.weights.offsets,neighbors:r.weights.neighbors,weights:r.weights.weights,count:r.weights.status?.count,complete:r.weights.status?.complete,requiredCount:r.weights.status?.requiredCount,overflow:r.weights.status?.overflow,candidateOverflow:r.weights.status?.candidateOverflow,...r.output,hausmanTests:r.hausman?.tests,hausmanStatus:r.hausman?.status});for(let[n,i]of[[`packed panel`,f*m*2],[`dense weights`,d*d],[`model results`,x*(r.hausman?2:1)],[`spatial product`,d*d*(r.hausman?2:1)],[`pooled means`,p+1],[`within predictors`,r.predictors.length],[`within response`,f],[`split entity means`,D(d,r.periodCount,r.predictorCount).meanLength],...Object.entries(se(f,r.predictorCount))])u(e.device,t,n,i*4,`reduce panel dimensions`);let S=n(e,`${t}-packed-panel`,`float32`,f*m*2),C=n(e,`${t}-dense-weights`,`float32`,d*d),w=n(e,`${t}-model-results`,`float32`,x*(r.hausman?2:1)),T=n(e,`${t}-spatial-product`,`float32`,d*d*(r.hausman?2:1)),O=n(e,`${t}-pooled-means`,`float32`,p+1),k=n(e,`${t}-within-predictors`,`float32`,r.predictors.length),A=n(e,`${t}-within-response`,`float32`,f),j=n(e,`${t}-entity-centers`,`float32`,D(d,r.periodCount,r.predictorCount).meanLength),M=`bitcast<u32>(centers[centersOffset + ${p}u])`,N=[i(e,{id:`${t}-pooled-means`,operation:`GPUSpatialPanelLagMaximumLikelihood`,variant:`pooled-means`,invocationCount:p,bindings:[{name:`predictors`,view:r.predictors,type:`f32`,access:`read`},{name:`response`,view:r.response,type:`f32`,access:`read`},{name:`centers`,view:O,type:`f32`,access:`read_write`}],declarations:l,body:`var reference = response[responseOffset]; if (index > 0u) { reference = predictors[predictorsOffset + index - 1u]; }
var total = 0.0; for (var row = 0u; row < ${f}u; row++) { var value = response[responseOffset + row]; if (index > 0u) { value = predictors[predictorsOffset + row * ${p-1}u + index - 1u]; } total += value - reference; }
let center = reference + total / ${f}.0; centers[centersOffset + index] = select(0.0, center, isFiniteBits(center));
// A zero the compiler cannot see: the runtime zero of getRoundedDifference.
if (index == 0u) { centers[centersOffset + ${p}u] = 0.0; }`}),i(e,{id:`${t}-dense-weights`,operation:`GPUSpatialPanelLagMaximumLikelihood`,variant:`validate-weights`,invocationCount:d,bindings:[{name:`offsets`,view:r.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:r.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:r.weights.weights,type:`f32`,access:`read`},{name:`dense`,view:C,type:`f32`,access:`read_write`},...[`count`,`requiredCount`].flatMap(e=>r.weights.status?.[e]?[{name:e,view:r.weights.status[e],type:`u32`,access:`read`}]:[]),...r.weights.status?.overflow?[{name:`overflow`,view:r.weights.status.overflow,type:`u32`,access:`read`}]:[],...r.weights.status?.candidateOverflow?[{name:`candidateOverflow`,view:r.weights.status.candidateOverflow,type:`u32`,access:`read`}]:[]],declarations:`${c}\n${l}`,body:`for (var column = 0u; column < ${d}u; column++) { dense[denseOffset + index * ${d}u + column] = 0.0; } var valid = ${r.weights.status?.overflow?`overflow[overflowOffset] == 0u`:`true`} && ${r.weights.status?.candidateOverflow?`candidateOverflow[candidateOverflowOffset] == 0u`:`true`};
${r.weights.status?.count?`valid=valid && count[countOffset]==offsets[offsetsOffset+${d}u]-offsets[offsetsOffset] && count[countOffset]<=${r.weights.neighbors.length}u;`:``}
${r.weights.status?.requiredCount?`valid=valid && requiredCount[requiredCountOffset]<=min(offsets[offsetsOffset+${d}u]-offsets[offsetsOffset],${r.weights.neighbors.length}u);`:``}
var total = 0.0; let begin = offsets[offsetsOffset + index]; let end = offsets[offsetsOffset + index + 1u]; if (end < begin || end > ${r.weights.neighbors.length}u) { valid = false; } else { for (var slot = begin; slot < end; slot++) { let neighbor = neighbors[neighborsOffset + slot]; let weight = weights[weightsOffset + slot]; if (neighbor >= ${d}u || neighbor == index || !(weight >= 0.0) || !isFiniteBits(weight) || (slot > begin && neighbors[neighborsOffset + slot - 1u] >= neighbor)) { valid = false; } else { dense[denseOffset + index * ${d}u + neighbor] = weight; total += weight; } } } if (!valid || abs(total-1.0) > 1.0e-5) { dense[denseOffset + index * ${d}u] = getNaN(); }`}),...r.weights.status?.complete?[i(e,{id:`${t}-validate-complete`,operation:`GPUSpatialPanelLagMaximumLikelihood`,invocationCount:d,bindings:[{name:`complete`,view:r.weights.status.complete,type:`u32`,access:`read`},{name:`dense`,view:C,type:`f32`,access:`read_write`}],declarations:c,body:`if(complete[completeOffset]==0u){dense[denseOffset+index*${d}u]=getNaN();}`})]:[],...ie(e,{id:`${t}-within-pack`,entityCount:d,periodCount:r.periodCount,predictorCount:r.predictorCount,predictors:r.predictors,response:r.response,output:{predictors:k,response:A,means:j}}),i(e,{id:`${t}-pack`,operation:`GPUSpatialPanelLagMaximumLikelihood`,variant:`pack-panel-means`,invocationCount:f,bindings:[{name:`withinPredictors`,view:k,type:`f32`,access:`read`},{name:`withinResponse`,view:A,type:`f32`,access:`read`},{name:`entityCenters`,view:j,type:`f32`,access:`read`},{name:`dense`,view:C,type:`f32`,access:`read`},{name:`centers`,view:O,type:`f32`,access:`read`},{name:`data`,view:S,type:`f32`,access:`read_write`}],declarations:`${re}\n${ne}
fn getPanelCenteredEntityMean(entity:u32,component:u32,center:f32,runtimeZero:u32)->f32 {
 let start=entityCentersOffset+2u*(entity*${p}u+component);
 return getRoundedDifference(entityCenters[start],center,runtimeZero)+entityCenters[start+1u];
}`,body:`let entity = index % ${d}u; let period = index / ${d}u; let base = dataOffset + index * ${m*2}u;
let runtimeZero = ${M};
data[base]=0.0;data[base+${m}u]=1.0;
for (var column = 1u; column < ${p}u; column++) {
 data[base+column]=withinPredictors[withinPredictorsOffset+index*${p-1}u+column-1u];
 data[base+${m}u+column]=getPanelCenteredEntityMean(entity,column,centers[centersOffset+column],runtimeZero);
}
let responseCenter = centers[centersOffset]; var rowSum = 0.0; var rowSumError = 0.0;
for (var neighbor = 0u; neighbor < ${d}u; neighbor++) { let weight = dense[denseOffset + entity * ${d}u + neighbor]; let nextRowSum = rowSum + weight; rowSumError += getAdditionRoundingError(rowSum, weight, nextRowSum); rowSum = nextRowSum; }
let lagShift = responseCenter * (getRoundedDifference(rowSum, 1.0, runtimeZero) + rowSumError);
let meanResponse=getPanelCenteredEntityMean(entity,0u,responseCenter,runtimeZero);
var meanLag=lagShift;var lagDeviation=0.0;
for(var neighbor=0u;neighbor<${d}u;neighbor++){
 let weight=dense[denseOffset+entity*${d}u+neighbor];
 let neighborMean=getPanelCenteredEntityMean(neighbor,0u,responseCenter,runtimeZero);
 let neighborDeviation=withinResponse[withinResponseOffset+period*${d}u+neighbor];
 lagDeviation+=weight*neighborDeviation;meanLag+=weight*neighborMean;
}
data[base + ${p}u] = withinResponse[withinResponseOffset+index]; data[base + ${p+1}u] = lagDeviation; data[base + ${m+p}u] = meanResponse; data[base + ${m+p+1}u] = meanLag;`})],P=(n,o)=>{let u=n?p-1:p,v=u+1;N.push(i(e,{id:`${t}-${n?`unit`:`random`}-fit`,operation:`GPUSpatialPanelLagMaximumLikelihood`,variant:n?`unit-ml`:`random-ml`,invocationCount:1,bindings:[{name:`data`,view:S,type:`f32`,access:`read`},{name:`dense`,view:C,type:`f32`,access:`read`},{name:`centers`,view:O,type:`f32`,access:`read`},{name:`results`,view:w,type:`f32`,access:`read_write`},{name:`spatialProduct`,view:T,type:`f32`,access:`read_write`}],declarations:`${c}\n${l}\n${s}\n${re}\n${ae}\n${oe}\n${g(u)}\n${_(u)}\n${g(v)}\n${_(v)}\n${J(d)}
// The quasi-demeaned value, value - (1 - phi) mean, as the within deviation plus phi times the
// entity mean. The pack node stores the deviation, value - mean, rounded as written
// (getRoundedDifference). Entity effects survive the pooled centering, so for large effects of
// opposing sign value and mean are both large and their difference small: formed here as
// value - (1 - phi) mean, the compiler regrouped (value - mean) - fitted as
// value - (mean + fitted), and every residual was a multiple of the float32 step of the entity
// effect. The two terms of this sum do not cancel.
fn datum(row:u32,column:u32,phi:f32)->f32 {let base=dataOffset+row*${m*2}u;return data[base+column]+phi*data[base+${m}u+column];}
// The moment of two quasi-demeaned columns from the three sums of their deviations and means.
fn getQuasiMoment(deviationMoment:f32,crossMoment:f32,meanMoment:f32,phi:f32)->f32 {return deviationMoment+phi*(crossMoment+phi*meanMoment);}
// Residuals of the quasi-demeaned response (x) and of its lag (y) on the predictors, one row.
fn getRowResiduals(row:u32,phi:f32,firstBeta:ptr<function,array<f32,${u}>>,lagBeta:ptr<function,array<f32,${u}>>)->vec2<f32> {
 var residual=datum(row,${p}u,phi);var lagResidual=datum(row,${p+1}u,phi);
 for(var column=0u;column<${u}u;column++){let value=datum(row,column+${+!!n}u,phi);residual-=value*(*firstBeta)[column];lagResidual-=value*(*lagBeta)[column];}
 return vec2<f32>(residual,lagResidual);
}
// The concentrated variance u(rho)'u(rho) / rows in its direct form. direct = [S, e1'e1, rho0,
// correction]: S is the residual sum of squares at its minimizer rho* = rho0 + correction, so
// u'u = S + e1'e1 (rho - rho*)^2, a sum of two non-negative terms. The former
// e0'e0 - 2 rho e0'e1 + rho^2 e1'e1 of three float32 sums is rounding once the model fits
// well: at u'u = 3e-7 e0'e0 the published sigma2 was 36% low or 96% high, at 3e-9 it was
// tens to hundreds of times too large, or negative.
fn getVariance(rho:f32,direct:vec4<f32>)->f32 {
 let offset=getRoundedDifference(rho,direct.z,${M})-direct.w;
 return (direct.x+direct.y*offset*offset)/${f}.0;
}
// Trace from LU solves, one inverse column at a time: no second dense local matrix.
fn getPanelLagTrace(rho:f32)->vec2f {
 var matrix:array<f32,${d*d}>;
 for(var row=0u;row<${d}u;row++){for(var column=0u;column<${d}u;column++){matrix[row*${d}u+column]=select(0.0,1.0,row==column)-rho*dense[denseOffset+row*${d}u+column];}}
 var factorization=factorDenseLU_${d}(&matrix,${d}u,0u,1.0e-10,0.0);
 if(factorization.status!=0u){return vec2f(0.0);}
 var trace=0.0;
 for(var column=0u;column<${d}u;column++){
  var inverseColumn:array<f32,${d}>;inverseColumn[column]=1.0;
  if(!solveDenseLU_${d}(&matrix,&factorization,&inverseColumn)){return vec2f(0.0);}
  for(var other=0u;other<${d}u;other++){trace+=dense[denseOffset+column*${d}u+other]*inverseColumn[other];}
 }
 return vec2f(trace,1.0);
}
fn evaluatePanelObjective(rho:f32,direct:vec4<f32>,centered:bool)->f32 {
 let variance=getVariance(rho,direct); if (!(variance > 0.0)) {return 3.402823e38;}
 var matrix:array<f32,${d*d}>;for(var row=0u;row<${d}u;row++){for(var column=0u;column<${d}u;column++){matrix[row*${d}u+column]=select(0.0,1.0,row==column)-rho*dense[denseOffset+row*${d}u+column];}}
 let factorization=factorDenseLU_${d}(&matrix,${d}u,0u,1.0e-10,0.0);
 if(factorization.status!=0u){return 3.402823e38;}
 let determinant=factorization.logAbsDeterminant;
 let logarithm=select(log(variance),getPanelLagProfileLogVariance(rho,direct,${f}.0,${M}),centered);
 return ${a(f/2)}*logarithm-${r.periodCount}.0*determinant;
}
fn objective(rho:f32,direct:vec4<f32>)->f32 {return evaluatePanelObjective(rho,direct,false);}
fn profileObjective(rho:f32,direct:vec4<f32>)->f32 {return evaluatePanelObjective(rho,direct,true);
}`,body:`let base=resultsOffset+${o*x}u;for(var slot=0u;slot<${x}u;slot++){results[base+slot]=getNaN();}results[base+${b}u]=1.0;
for(var slot=0u;slot<${f*m*2}u;slot++){if(!isFiniteBits(data[dataOffset+slot])){return;}}for(var slot=0u;slot<${d*d}u;slot++){if(!isFiniteBits(dense[denseOffset+slot])){return;}}
var beta:array<f32,${u}>;var pooled:array<f32,${u*u}>;
// The moments of the normal equations, summed once from the within deviations d and the entity means m of every column: sum d d', sum (d m' + m d') and sum m m' for each predictor against each predictor, the response and its lag. At any phi the moment of two quasi-demeaned columns is their polynomial in phi (getQuasiMoment), so the normal equations are a smooth function of phi and the alternation settles; per-row values rounded afresh at every phi made the solve of nearly collinear predictors jitter (it did not settle below 1e-4 in phi for a squared cosine of 1 - 4e-6).
var deviationMoments:array<f32,${u*(u+2)}>;var crossMoments:array<f32,${u*(u+2)}>;var meanMoments:array<f32,${u*(u+2)}>;
// Serial row sums lose small squares after large ones, biasing the conditional slope even when
// rho is accurate. Fixed pairwise reductions bound this error by the tree depth. Float Kahan
// compensation is not safe under Metal reassociation; use the shared explicit reduction order.
for(var column=0u;column<${u}u;column++){
 for(var other=0u;other<${u+2}u;other++){
  var otherColumn=other+${+!!n}u;if(other>=${u}u){otherColumn=other+${p-u}u;}
  let slot=column*${u+2}u+other;
  ${[[`deviation`,`data[rowBase+column+${+!!n}u]*data[rowBase+otherColumn]`],[`cross`,`data[rowBase+column+${+!!n}u]*data[rowBase+${m}u+otherColumn]+data[rowBase+${m}u+column+${+!!n}u]*data[rowBase+otherColumn]`],[`mean`,`data[rowBase+${m}u+column+${+!!n}u]*data[rowBase+${m}u+otherColumn]`]].map(([e,t])=>`{${E({count:`${f}u`,name:e,setup:`let rowBase=dataOffset+${e}Item*${m*2}u;`,term:t})}\n${e}Moments[slot]=${e};}`).join(`
`)}
 }}
var scale:array<f32,${u}>;results[base+${b}u]=2.0;
${n?``:`// Only random effects need a pooled beta to initialize their first phi update.
for(var column=0u;column<${u}u;column++){beta[column]=getQuasiMoment(deviationMoments[column*${u+2}u+${u}u],crossMoments[column*${u+2}u+${u}u],meanMoments[column*${u+2}u+${u}u],1.0);for(var other=0u;other<=column;other++){let slot=column*${u+2}u+other;pooled[column*${u}u+other]=getQuasiMoment(deviationMoments[slot],crossMoments[slot],meanMoments[slot],1.0);}}
if(!factorEquilibrated_${u}(&pooled,&scale)){return;}solveEquilibrated_${u}(&pooled,&scale,&beta);`}
var rho=0.1;var phi=${n?`0.0`:`0.1`};var belowLimit=false;var state=3u;var completed=0u;var change=0.0;var bracketWidth=2.0;var first=0.0;var cross=0.0;var last=0.0;var direct=vec4<f32>(0.0,0.0,0.0,0.0);var gram:array<f32,${u*u}>;
let runtimeZero=${M};
for(var iteration=0u;iteration<${n?1:r.maximumIterations??64}u;iteration++){
 ${n?``:`let oldPhi=phi;var within=0.0;var between=0.0;for(var row=0u;row<${f}u;row++){let rowBase=dataOffset+row*${m*2}u;var deviation=data[rowBase+${p}u]-rho*data[rowBase+${p+1}u];var mean=data[rowBase+${m+p}u]-rho*data[rowBase+${m+p+1}u];for(var column=0u;column<${u}u;column++){deviation-=beta[column]*data[rowBase+column];mean-=beta[column]*data[rowBase+${m}u+column];}within+=deviation*deviation;between+=mean*mean;}phi=1.0;belowLimit=false;if(between>0.0){let estimate=sqrt(within/(${r.periodCount-1}.0*between));belowLimit=estimate<${a(H)};phi=clamp(estimate,${a(H)},1.0);}change=abs(phi-oldPhi);`}
 var firstBeta:array<f32,${u}>;var lagBeta:array<f32,${u}>;for(var slot=0u;slot<${u*u}u;slot++){gram[slot]=0.0;}
 for(var column=0u;column<${u}u;column++){let responseSlot=column*${u+2}u+${u}u;firstBeta[column]=getQuasiMoment(deviationMoments[responseSlot],crossMoments[responseSlot],meanMoments[responseSlot],phi);lagBeta[column]=getQuasiMoment(deviationMoments[responseSlot+1u],crossMoments[responseSlot+1u],meanMoments[responseSlot+1u],phi);for(var other=0u;other<=column;other++){let slot=column*${u+2}u+other;gram[column*${u}u+other]=getQuasiMoment(deviationMoments[slot],crossMoments[slot],meanMoments[slot],phi);}}
 var factor=gram;if(!factorEquilibrated_${u}(&factor,&scale)){state=2u;break;}solveEquilibrated_${u}(&factor,&scale,&firstBeta);solveEquilibrated_${u}(&factor,&scale,&lagBeta);first=0.0;cross=0.0;last=0.0;
 for(var row=0u;row<${f}u;row++){let pair=getRowResiduals(row,phi,&firstBeta,&lagBeta);first+=pair.x*pair.x;cross+=pair.x*pair.y;last+=pair.y*pair.y;}
 // The direct form: r = e0 - rho0 e1 per row at rho0 = e0'e1 / e1'e1 (rounded as written, so the
 // sums stay sums of the small differences), then S = r'r - (r'e1)^2 / e1'e1 and the
 // correction r'e1 / e1'e1 of rho0. Without a lag residual the variance does not depend on rho.
 direct=vec4<f32>(first,0.0,0.0,0.0);
 if(last>0.0){let parameterZero=cross/last;var remainderSquares=0.0;var remainderCross=0.0;
  for(var row=0u;row<${f}u;row++){let pair=getRowResiduals(row,phi,&firstBeta,&lagBeta);let remainder=getRoundedDifference(pair.x,parameterZero*pair.y,runtimeZero);remainderSquares+=remainder*remainder;remainderCross+=remainder*pair.y;}
  let correction=remainderCross/last;direct=vec4<f32>(remainderSquares-remainderCross*correction,last,parameterZero,correction);}
 // A nonpositive numerical minimum includes exact poles and squared-moment underflow.
 if(direct.x<=0.0&&abs(direct.z+direct.w)<=0.999){results[base+${b}u]=2.0;return;}
 var lower=-0.999;var upper=0.999;var left=lower+0.38196601125*(upper-lower);var right=lower+0.61803398875*(upper-lower);var leftScore=profileObjective(left,direct);var rightScore=profileObjective(right,direct);
 for(var step=0u;step<${r.maximumSearchIterations??32}u;step++){
  var takeLeft=leftScore<=rightScore;
  if(step>=8u){let midpoint=lower+0.5*(upper-lower);let score=getPanelLagProfileScore(midpoint,direct,getPanelLagTrace(midpoint),${f}.0,${r.periodCount}.0,runtimeZero);if(score.y!=0.0){takeLeft=score.x>=0.0;}}
  if(takeLeft){upper=right;right=left;rightScore=leftScore;left=lower+0.38196601125*(upper-lower);leftScore=profileObjective(left,direct);}else{lower=left;left=right;leftScore=rightScore;right=lower+0.61803398875*(upper-lower);rightScore=profileObjective(right,direct);}
 }
 rho=select(right,left,leftScore<=rightScore);bracketWidth=upper-lower;for(var column=0u;column<${u}u;column++){beta[column]=firstBeta[column]-rho*lagBeta[column];}completed=iteration+1u;
 if(${n?`true`:`change <= ${a(r.tolerance??1e-5)} * min(1.0, phi / ${a(U)})`}){state=0u;break;}
}
if((state==0u||state==3u)&&bracketWidth>${a(r.tolerance??1e-5)}){state=3u;}
// A phi below the lowest supported value is held at it: the fit is that of the constrained problem, not the maximum. Not converged (status 3), with its own boundary bit.
if(state==0u&&belowLimit){state=3u;}
for(var column=0u;column<${u}u;column++){results[base+column+${+!!n}u]=beta[column];}results[base+${p}u]=rho;results[base+${p+1}u]=phi;
${n?``:`// Back to the uncentered data: intercept = centered intercept + (1 - rho) mean(y) - slopes' mean(x).
results[base+${te}u]=beta[0];var intercept=beta[0]+(1.0-rho)*centers[centersOffset];for(var column=1u;column<${u}u;column++){intercept-=centers[centersOffset+column]*beta[column];}results[base]=intercept;`}
let variance=getVariance(rho,direct);if(!(variance>0.0)||!isFiniteBits(variance)){state=2u;}results[base+${y}u]=variance;results[base+${y+1}u]=-objective(rho,direct)-${a(f/2)}*(1.0+1.8378770664093453)${n?`-${a(f/2)}*log(${a(f)})`:``};results[base+${y+2}u]=f32(completed);results[base+${y+3}u]=change;results[base+${y+4}u]=bracketWidth;results[base+${y+5}u]=select(0.0,1.0,abs(rho)>.9989)+select(0.0,2.0,(phi>=.99999||belowLimit) && ${n?`false`:`true`})+select(0.0,4.0,belowLimit);results[base+${b}u]=f32(state);if(state!=0u||!(variance>0.0)){return;}
var spatialInverse:array<f32,${d*d}>;for(var row=0u;row<${d}u;row++){for(var column=0u;column<${d}u;column++){spatialInverse[row*${d}u+column]=select(0.0,1.0,row==column)-rho*dense[denseOffset+row*${d}u+column];}}
if(!inverse_${d}(&spatialInverse)){results[base+${b}u]=2.0;return;}
for(var row=0u;row<${d}u;row++){for(var column=0u;column<${d}u;column++){spatialProduct[spatialProductOffset+${o*d*d}u+row*${d}u+column]=0.0;for(var other=0u;other<${d}u;other++){spatialProduct[spatialProductOffset+${o*d*d}u+row*${d}u+column]+=dense[denseOffset+row*${d}u+other]*spatialInverse[other*${d}u+column];}}}
var traceSquare=0.0;var traceProduct=0.0;for(var row=0u;row<${d}u;row++){for(var column=0u;column<${d}u;column++){let value=spatialProduct[spatialProductOffset+${o*d*d}u+row*${d}u+column];traceSquare+=value*spatialProduct[spatialProductOffset+${o*d*d}u+column*${d}u+row];traceProduct+=value*value;}}
var information:array<f32,${v*v}>;for(var column=0u;column<${u}u;column++){for(var other=0u;other<=column;other++){information[column*${v}u+other]=gram[column*${u}u+other]/variance;}}
var predictionSquares=0.0;for(var row=0u;row<${f}u;row++){let entity=row%${d}u;let periodStart=row-entity;var lagPrediction=0.0;for(var neighbor=0u;neighbor<${d}u;neighbor++){var prediction=0.0;for(var column=0u;column<${u}u;column++){prediction+=datum(periodStart+neighbor,column+${+!!n}u,phi)*beta[column];}lagPrediction+=spatialProduct[spatialProductOffset+${o*d*d}u+entity*${d}u+neighbor]*prediction;}predictionSquares+=lagPrediction*lagPrediction;for(var column=0u;column<${u}u;column++){information[${u*v}u+column]+=datum(row,column+${+!!n}u,phi)*lagPrediction/variance;}}
information[${v*v-1}u]=${r.periodCount}.0*(traceSquare+traceProduct)+predictionSquares/variance;var informationScale:array<f32,${v}>;if(!factorEquilibrated_${v}(&information,&informationScale)){results[base+${b}u]=2.0;return;}
var centered:array<f32,${v*v}>;for(var column=0u;column<${v}u;column++){var inverseColumn:array<f32,${v}>;inverseColumn[column]=1.0;solveEquilibrated_${v}(&information,&informationScale,&inverseColumn);for(var row=0u;row<${v}u;row++){centered[row*${v}u+column]=inverseColumn[row];}}
${n?``:`// Covariance of the uncentered parameters: the intercept row of the map from centered to raw
// parameters is [1, -mean(x), -mean(y)] (see the intercept above); the other rows are unchanged.
var transform:array<f32,${v}>;transform[0]=1.0;transform[${v-1}u]=-centers[centersOffset];
for(var column=1u;column<${u}u;column++){transform[column]=-centers[centersOffset+column];}
var mixed:array<f32,${v}>;var corner=0.0;for(var column=0u;column<${v}u;column++){for(var other=0u;other<${v}u;other++){mixed[column]+=transform[other]*centered[other*${v}u+column];}}
for(var column=0u;column<${v}u;column++){corner+=mixed[column]*transform[column];}
for(var column=1u;column<${v}u;column++){centered[column]=mixed[column];centered[column*${v}u]=mixed[column];}centered[0]=corner;`}
for(var column=0u;column<${v}u;column++){for(var row=0u;row<${v}u;row++){results[base+${h}u+(row+${+!!n}u)*${p+1}u+column+${+!!n}u]=centered[row*${v}u+column];}}`}))};return P(r.effects===`unit`,0),r.hausman&&P(!0,1),N.push(i(e,{id:`${t}-publish`,operation:`GPUSpatialPanelLagMaximumLikelihood`,variant:`publish`,invocationCount:1,bindings:[{name:`results`,view:w,type:`f32`,access:`read`},{name:`coefficients`,view:r.output.coefficients,type:`f32`,access:`read_write`},{name:`covariance`,view:r.output.covariance,type:`f32`,access:`read_write`},{name:`summary`,view:r.output.summary,type:`f32`,access:`read_write`},{name:`status`,view:r.output.status,type:`u32`,access:`read_write`}],body:`for(var slot=0u;slot<${m}u;slot++){coefficients[coefficientsOffset+slot]=results[resultsOffset+slot];}for(var slot=0u;slot<${(p+1)**2}u;slot++){covariance[covarianceOffset+slot]=results[resultsOffset+${h}u+slot];}for(var slot=0u;slot<6u;slot++){summary[summaryOffset+slot]=results[resultsOffset+${y}u+slot];}status[statusOffset]=u32(results[resultsOffset+${b}u]);`})),N.push(i(e,{id:`${t}-residuals`,operation:`GPUSpatialPanelLagMaximumLikelihood`,variant:`quasi-demeaned-predictions`,invocationCount:f,bindings:[{name:`data`,view:S,type:`f32`,access:`read`},{name:`results`,view:w,type:`f32`,access:`read`},{name:`centers`,view:O,type:`f32`,access:`read`},{name:`fitted`,view:r.output.fitted,type:`f32`,access:`read_write`},{name:`residuals`,view:r.output.residuals,type:`f32`,access:`read_write`}],declarations:c,body:`fitted[fittedOffset+index]=getNaN();residuals[residualsOffset+index]=getNaN();let state=u32(results[resultsOffset+${b}u]);if(state!=0u&&state!=3u){return;}let base=dataOffset+index*${m*2}u;let phi=results[resultsOffset+${p+1}u];var predicted=results[resultsOffset+${p}u]*(data[base+${p+1}u]+phi*data[base+${m+p+1}u]);for(var column=${+(r.effects===`unit`)}u;column<${p}u;column++){var coefficient=results[resultsOffset+column];if(column==0u){coefficient=results[resultsOffset+${te}u];}predicted+=coefficient*(data[base+column]+phi*data[base+${m}u+column]);}fitted[fittedOffset+index]=predicted+phi*centers[centersOffset];residuals[residualsOffset+index]=(data[base+${p}u]+phi*data[base+${m+p}u])-predicted;`})),r.hausman&&N.push(i(e,{id:`${t}-hausman`,operation:`GPUSpatialPanelLagMaximumLikelihood`,variant:`hausman`,invocationCount:1,bindings:[{name:`results`,view:w,type:`f32`,access:`read`},{name:`tests`,view:r.hausman.tests,type:`f32`,access:`read_write`},{name:`status`,view:r.hausman.status,type:`u32`,access:`read_write`}],declarations:`${c}\n${l}\n${o}\n${v}\n${J(p)}\n${s}\n${g(p)}`,body:`status[statusOffset]=1u;for(var slot=0u;slot<3u;slot++){tests[testsOffset+slot]=getNaN();}if(results[resultsOffset+${b}u]!=0.0||results[resultsOffset+${x+b}u]!=0.0){return;}var difference:array<f32,${p*p}>;var contrast:array<f32,${p}>;for(var row=0u;row<${p}u;row++){contrast[row]=results[resultsOffset+${x+1}u+row]-results[resultsOffset+1u+row];for(var column=0u;column<${p}u;column++){let offset=${h}u+(row+1u)*${p+1}u+column+1u;difference[row*${p}u+column]=results[resultsOffset+offset]-results[resultsOffset+${x}u+offset];}}status[statusOffset]=2u;var factor=difference;if(!choleskyFactor_${p}(&factor)){return;}if(!inverse_${p}(&difference)){return;}var statistic=0.0;for(var row=0u;row<${p}u;row++){for(var column=0u;column<${p}u;column++){statistic+=contrast[row]*difference[row*${p}u+column]*contrast[column];}}tests[testsOffset]=statistic;tests[testsOffset+1u]=${p+1}.0;if(!(statistic>=0.0)||!isFiniteBits(statistic)){return;}tests[testsOffset+2u]=getChiSquareSurvivalValue(statistic,${p+1}.0);status[statusOffset]=0u;`})),[...N,...ce(e,t,r)]}};function J(e){return`${b(e)}
fn inverse_${e}(matrix:ptr<function,array<f32,${e*e}>>)->bool {
  var factorization=factorDenseLU_${e}(matrix,${e}u,0u,0.0,0.0);
  if(factorization.status!=0u){return false;}
  var inverse:array<f32,${e*e}>;
  if(!invertDenseLU_${e}(matrix,&factorization,&inverse)){return false;}
  (*matrix)=inverse;
  return true;
}`}var Y=O({parameters:j,caption:`Panel lag model by maximum likelihood: estimates (bars) against the truth (dots).`,process:`lag`,rebuildOn:[`effects`,`maximumIterations`],addOperation:({builder:e,values:t,weights:n,predictors:r,response:i,periodCount:a,residuals:o})=>{let s=i.length,c=e.allocate(`coefficients`,`float32`,5);return e.graph.add(new q({weights:n,periodCount:a,predictors:r.view,predictorCount:2,response:i.view,effects:t.effects===0?`random`:`unit`,maximumIterations:t.maximumIterations,output:{coefficients:c.view,covariance:e.allocate(`covariance`,`float32`,16).view,summary:e.allocate(`summary`,`float32`,6).view,status:e.allocate(`status`,`uint32`,1).view,fitted:e.allocate(`fitted`,`float32`,s).view,residuals:o.view}})),{source:c,columnCount:1,truthOf:e=>[...M,e,.5]}}});export{Y as default};