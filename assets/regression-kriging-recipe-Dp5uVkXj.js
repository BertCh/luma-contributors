import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,t as n}from"./gpu-variogram-CBEuUw16.js";import{d as r,n as i,r as a}from"./construction-snapshot-DoJVhTks.js";import{t as o}from"./gpu-reduction-3lRYdrui.js";import{t as s}from"./prepared-recipe-BXtVhXfU.js";import{t as c}from"./recipe-builder-1vyvzFhJ.js";import{a as l}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as u,D as d,N as f,_ as p,j as m,w as ee}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as te}from"./gpu-variogram-model-fit-BKxJrcV8.js";import{t as ne}from"./gpu-ordinary-least-squares-SArEMDw9.js";import{t as re}from"./gpu-local-kriging-Bf116M9X.js";import{t as ie}from"./interpolation-view-validation-C5WhSIZb.js";import{s as ae}from"./prediction-covariance-DcPzDAd4.js";import{n as h}from"./exact-orientation-wgsl-Dp1z44NC.js";import{d as g,s as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as v,r as y}from"./wgsl-common-BKrfDSni.js";import{t as b}from"./binary-search-wgsl-KqEjkes6.js";import{t as x}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{n as S}from"./define-run-CmSjKmXo.js";import{B as C,V as w}from"./pointer-overlay-BrluZLp7.js";import{La as T}from"./entry-preview-BpX85BBF.js";var E=`addRegressionKrigingRecipe`;function oe(e,t,n){let i=n.response.length,a=r(e,`${t}-row-scratch`,`uint32`,i),s=r(e,`${t}-first-row`,`uint32`,1),c=r(e,`${t}-second-row`,`uint32`,1),l={name:`residualBits`,view:n.residuals,type:`u32`,access:`read`},u={name:`predictorBits`,view:n.predictors,type:`u32`,access:`read`},d={name:`candidates`,view:a,type:`u32`,access:`read_write`},f={name:`firstRow`,view:s,type:`u32`,access:`read`},p=`(residualBits[residualBitsOffset + index] & 0x7f800000u) != 0x7f800000u`;return[_(e,{id:`${t}-first-candidates`,operation:E,variant:`first-affine-anchor-candidates`,invocationCount:i,bindings:[l,d],body:`candidates[candidatesOffset + index] = select(0xffffffffu, index, ${p});`}),...new o({id:`${t}-select-first-row`,input:a,output:s,operation:`min`}).getCommandNodes(e),_(e,{id:`${t}-second-candidates`,operation:E,variant:`second-affine-anchor-candidates`,invocationCount:i,bindings:[l,u,f,d],declarations:`fn canonicalPredictor(bits: u32) -> u32 {
  return select(bits, 0u, (bits & 0x7fffffffu) == 0u);
}`,body:`candidates[candidatesOffset + index] = 0xffffffffu;
let anchor = firstRow[firstRowOffset];
if (anchor >= ${i}u || !(${p})) { return; }
let firstValue = canonicalPredictor(predictorBits[predictorBitsOffset + anchor]);
let currentValue = canonicalPredictor(predictorBits[predictorBitsOffset + index]);
if (firstValue != currentValue) { candidates[candidatesOffset + index] = index; }`}),...new o({id:`${t}-select-second-row`,input:a,output:c,operation:`min`}).getCommandNodes(e),_(e,{id:`${t}-certify-rows`,operation:E,variant:`certify-affine-trend-rows`,invocationCount:i,bindings:[l,u,{name:`responseBits`,view:n.response,type:`u32`,access:`read`},f,{name:`secondRow`,view:c,type:`u32`,access:`read`},d],declarations:`${h}
fn supportedAffineWord(bits: u32) -> bool {
  let magnitude = bits & 0x7fffffffu;
  return magnitude == 0u || (magnitude >= 0x00800000u && magnitude < 0x7f800000u);
}
fn affinePointBits(row: u32) -> vec2u {
  return vec2u(predictorBits[predictorBitsOffset + row], responseBits[responseBitsOffset + row]);
}
fn supportedAffinePoint(point: vec2u) -> bool {
  return supportedAffineWord(point.x) && supportedAffineWord(point.y);
}`,body:`candidates[candidatesOffset + index] = 0u;
let firstIndex = firstRow[firstRowOffset];
let secondIndex = secondRow[secondRowOffset];
if (firstIndex >= ${i}u || secondIndex >= ${i}u || !(${p})) { return; }
let first = affinePointBits(firstIndex);
let second = affinePointBits(secondIndex);
let point = affinePointBits(index);
if (!supportedAffinePoint(first) || !supportedAffinePoint(second) || !supportedAffinePoint(point)) { return; }
// The shared exact predicate returns 2 if its integer accumulator cannot certify the sign.
let orientation = orientExact(bitcast<vec2f>(first), bitcast<vec2f>(second), bitcast<vec2f>(point));
candidates[candidatesOffset + index] = u32(orientation == 0);`}),...new o({id:`${t}-count-certified-rows`,input:a,output:n.certifiedCount,operation:`sum`}).getCommandNodes(e)]}var D={success:0,trendFailure:1,variogramOverflow:2,invalidResidualModel:3},O=`addRegressionKrigingRecipe`,k=0,A=1,j=2;function M(e,t,n,r,i,a,o,s){return _(e,{id:t,operation:O,variant:s?`pack-training-rows`:`pack-query-rows`,invocationCount:i.length,bindings:[g(`positions`,i),g(`predictors`,a),...s?[g(`response`,s.response)]:[],...s?.mask?[g(`rowMask`,s.mask)]:[],g(`designOut`,o.predictors,`read_write`),g(`responseOut`,o.response,`read_write`),g(`maskOut`,o.mask,`read_write`)],declarations:`${y}${v}`,body:`let row = ${r}u + index;
let positionStart = positionsOffset + 2u * index;
let finitePosition = isFiniteValue(positions[positionStart]) &&
  isFiniteValue(positions[positionStart + 1u]);
responseOut[responseOutOffset + row] = ${s?`response[responseOffset + index]`:`0.0`};
maskOut[maskOutOffset + row] = ${s?`u32(finitePosition${s.mask?` && rowMask[rowMaskOffset + index] != 0u`:``})`:`0u`};
for (var column = 0u; column < ${n}u; column++) {
  let value = predictors[predictorsOffset + index * ${n}u + column];
  designOut[designOutOffset + row * ${n}u + column] =
    ${s?`value`:`select(getNaN(), value, finitePosition)`};
}`})}function se(e,t,n){return _(e,{id:t,operation:O,variant:`pack-residual-observations`,invocationCount:n.residuals.length,bindings:[g(`residuals`,n.residuals),g(`observations`,n.observations,`read_write`),g(`zeroFlags`,n.zeroFlags,`read_write`)],declarations:v,body:`let residual = residuals[residualsOffset + index];
let base = observationsOffset + 4u * index;
let finiteResidual = isFiniteValue(residual);
let exactZero = (bitcast<u32>(residual) & 0x7fffffffu) == 0u;
observations[base] = residual;
observations[base + 1u] = 0.0;
observations[base + 2u] = 0.0;
observations[base + 3u] = f32(u32(finiteResidual));
zeroFlags[zeroFlagsOffset + index] = u32(exactZero);`})}function ce(e,t,n){return _(e,{id:t,operation:O,variant:`classify-training-residuals`,invocationCount:1,bindings:[g(`trendCode`,n.trendCode),g(`trendSummary`,n.trendSummary),g(`zeroCount`,n.zeroCount),...n.affineCount?[g(`affineCount`,n.affineCount)]:[],g(`trendEvidence`,n.trendEvidence,`read_write`)],body:`let trainingCount = trendSummary[trendSummaryOffset + 0u];
var residualClass = ${k}u;
if (trainingCount > 0.0) {
  if (f32(zeroCount[zeroCountOffset]) == trainingCount) {
    residualClass = ${A}u;
  }${n.affineCount?` else if (f32(affineCount[affineCountOffset]) == trainingCount) {
    residualClass = ${j}u;
  }`:``}
}
trendEvidence[trendEvidenceOffset] = trendCode[trendCodeOffset];
trendEvidence[trendEvidenceOffset + 1u] = residualClass;`})}function le(e,t,n,r){let{trendFailure:i,variogramOverflow:a,invalidResidualModel:o}=D;return _(e,{id:t,operation:O,variant:`adapt-residual-model`,invocationCount:1,bindings:[g(`trendEvidence`,r.trendEvidence),g(`empiricalOverflow`,r.empiricalOverflow),g(`fitCode`,r.fitCode),g(`fittedVariogram`,r.fittedVariogram),g(`localParameters`,r.localParameters,`read_write`),g(`outputCode`,r.residualModelCode,`read_write`),g(`approximation`,r.approximation,`read_write`)],declarations:v,body:`// Match the single-structure layout of getGPULocalKrigingParameterValues.
// An unwritten/zero normalizer makes GPULocalKriging decline the solve on this frame.
localParameters[localParametersOffset] = 0.0;
localParameters[localParametersOffset + 1u] = 0.0;
localParameters[localParametersOffset + 2u] = 0.0;
localParameters[localParametersOffset + 3u] = 0.0;
localParameters[localParametersOffset + 4u] = f32(${n}u);
localParameters[localParametersOffset + 5u] = 0.0;
localParameters[localParametersOffset + 6u] = 0.0;
localParameters[localParametersOffset + 7u] = 0.0;
outputCode[outputCodeOffset] = 0u;
approximation[approximationOffset] = 0u;
if (trendEvidence[trendEvidenceOffset] != 0u) {
  outputCode[outputCodeOffset] = ${i}u;
  return;
}
if (empiricalOverflow[empiricalOverflowOffset] != 0u) {
  outputCode[outputCodeOffset] = ${a}u;
  return;
}
let residualClass = trendEvidence[trendEvidenceOffset + 1u];
if (residualClass == ${A}u) { return; }
let fitStatus = fitCode[fitCodeOffset];
let nugget = fittedVariogram[fittedVariogramOffset];
let partialSill = fittedVariogram[fittedVariogramOffset + 1u];
let effectiveRange = fittedVariogram[fittedVariogramOffset + 2u];
let totalSill = nugget + partialSill;
// A normal positive normalizer keeps the spatial path distinct from the zero process
// even on devices that flush subnormals.
if ((fitStatus != 0u && fitStatus != 3u) ||
    !(nugget >= 0.0 && partialSill >= 0.0 && totalSill >= 1.17549435e-38 && effectiveRange > 0.0) ||
    !isFiniteValue(totalSill) || !isFiniteValue(effectiveRange)) {
  if (residualClass == ${j}u) {
    approximation[approximationOffset] = 1u;
  } else {
    outputCode[outputCodeOffset] = ${o}u;
  }
  return;
}
localParameters[localParametersOffset] = totalSill;
localParameters[localParametersOffset + 5u] = nugget;
localParameters[localParametersOffset + 6u] = partialSill;
localParameters[localParametersOffset + 7u] = effectiveRange;`})}function ue(e,t,n,r){return _(e,{id:t,operation:O,variant:`publish-prediction`,invocationCount:n.trend.length,bindings:[g(`trend`,n.trend),g(`kriging`,n.kriging),g(`krigingCode`,n.krigingCode),g(`localParameters`,n.localParameters),g(`residualModelCode`,n.residualModelCode),g(`predictionOut`,r.values,`read_write`),g(`varianceOut`,r.variance,`read_write`),g(`validityOut`,r.validity,`read_write`)],declarations:`${y}${v}`,body:`let missing = getNaN();
predictionOut[predictionOutOffset + index] = missing;
varianceOut[varianceOutOffset + index] = missing;
validityOut[validityOutOffset + index] = 0u;
let trendBase = trendOffset + 2u * index;
let trendValue = trend[trendBase];
if (residualModelCode[residualModelCodeOffset] != 0u || !isFiniteValue(trendValue)) { return; }
let exactResponse = trend[trendBase + 1u];
let hasExactResponse = isFiniteValue(exactResponse);
var prediction = select(trendValue, exactResponse, hasExactResponse);
var variance = 0.0;
if (localParameters[localParametersOffset] > 0.0) {
  if (krigingCode[krigingCodeOffset + index] != 0u) { return; }
  if (!hasExactResponse) {
    let krigingStart = krigingOffset + 4u * index;
    prediction += kriging[krigingStart];
    variance = kriging[krigingStart + 1u];
    if (!isFiniteValue(prediction) || !isFiniteValue(variance) || variance < 0.0) { return; }
  }
}
predictionOut[predictionOutOffset + index] = prediction;
varianceOut[varianceOutOffset + index] = variance;
validityOut[validityOutOffset + index] = 1u;`})}var N=`addRegressionKrigingRecipe`,P=`
fn canonicalWord(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits, 0u, (bits & 0x7fffffffu) == 0u);
}`;function de(e,t,n,i,a){let o=a.positions.length,s=r(e,`${t}-east`,`uint32`,o),c=r(e,`${t}-north`,`uint32`,o),l=r(e,`${t}-rows`,`uint32`,o),u=_(e,{id:`${t}-pack`,operation:N,variant:`encode-sample-site-keys`,invocationCount:o,bindings:[g(`positions`,a.positions),g(`residuals`,a.residuals),g(`east`,s,`read_write`),g(`north`,c,`read_write`),g(`rows`,l,`read_write`)],declarations:`${v}${P}`,body:`let base = positionsOffset + 2u * index;
let usable = isFiniteValue(residuals[residualsOffset + index]);
east[eastOffset + index] = select(0xffffffffu, canonicalWord(positions[base]), usable);
north[northOffset + index] = select(0xffffffffu, canonicalWord(positions[base + 1u]), usable);
rows[rowsOffset + index] = index;`}),d=x(e,{id:`${t}-sort`,operation:N,indices:l,indicesAreIdentity:!0,keys:[{view:s},{view:c}]}),f=r(e,`${t}-sorted-sites`,`uint32x2`,o),p=_(e,{id:`${t}-pack-sorted`,operation:N,variant:`pack-sorted-sample-sites`,invocationCount:o,bindings:[g(`east`,d.sortedPrimaryKeys),g(`north`,c),g(`rows`,d.sortedIndices),g(`sortedKeys`,f,`read_write`)],body:`let base = sortedKeysOffset + 2u * index;
sortedKeys[base] = north[northOffset + rows[rowsOffset + index]];
sortedKeys[base + 1u] = east[eastOffset + index];`}),m=_(e,{id:`${t}-lookup`,operation:N,variant:`lookup-exact-sample-response`,invocationCount:a.queries.length,bindings:[g(`queries`,a.queries),g(`sortedKeys`,f),g(`rows`,d.sortedIndices),g(`predictors`,a.predictors),g(`queryPredictors`,a.queryPredictors),g(`response`,a.response),g(`trend`,a.trend),g(`pairedTrend`,a.output,`read_write`)],declarations:`${y}${v}${P}
${b(`sortedKeys`,`u64`)}`,body:`let outputBase = pairedTrendOffset + 2u * index;
let trendValue = trend[trendOffset + index];
pairedTrend[outputBase] = trendValue;
pairedTrend[outputBase + 1u] = getNaN();
if (!isFiniteValue(trendValue)) { return; }
let queryBase = queriesOffset + 2u * index;
let site = vec2u(canonicalWord(queries[queryBase]), canonicalWord(queries[queryBase + 1u]));
let first = lowerBoundSortedKeys(0u, ${o}u, site);
let end = upperBoundSortedKeys(first, ${o}u, site);
if (end == first${i===1?``:` || end - first != 1u`}) { return; }
// A one-neighbor solve breaks coincident ties by original row. The stable index does the same.
let sampleRow = rows[rowsOffset + first];
for (var column = 0u; column < ${n}u; column++) {
  let sampleDrift = predictors[predictorsOffset + sampleRow * ${n}u + column];
  let queryDrift = queryPredictors[queryPredictorsOffset + index * ${n}u + column];
  if (canonicalWord(sampleDrift) != canonicalWord(queryDrift)) { return; }
}
pairedTrend[outputBase + 1u] = response[responseOffset + sampleRow];`});return[u,...d.nodes,p,m]}var F=2**24-1;function I(e,t){return s(e,t,L)}function L(t,s){let h=s.id??`regression-kriging`,{positions:g,queries:_,predictors:v,queryPredictors:y,observations:b,mask:x,covariance:S}=s,{predictorCount:C,spatialContext:w,lagCount:T,neighborCount:E}=s;e(h,!!s.output,`output must supply values, variance and validity`);let D=i(s.output,[`values`,`variance`,`validity`,`fittedVariogram`,`status`]),O=D.status?a(h,D.status,[`code`]):void 0;for(let[e,t,n]of[[`positions`,g,`float32x2`],[`queries`,_,`float32x2`],[`predictors`,v,`float32`],[`queryPredictors`,y,`float32`],[`observations`,b,`float32`],[`covariance`,S,`float32`],[`output.values`,D.values,`float32`],[`output.variance`,D.variance,`float32`],[`output.validity`,D.validity,`uint32`]])m(t,[n],`${h} ${e}`);let k=g.length,A=_.length,j=k+A;p(h,`predictorCount`,C,1,15),p(h,`positions.length`,k,C+2,F-1),p(h,`queries.length`,A,1,F-k),p(h,`lagCount`,T,1,512),e(h,Array.isArray(s.gridSize)&&s.gridSize.length===2,`gridSize must supply exactly two dimensions`),f(h,`predictors`,v,k*C),f(h,`queryPredictors`,y,A*C),f(h,`observations`,b,k),p(h,`covariance.length`,S.length,8),x!==void 0&&(m(x,[`uint32`],`${h} mask`),f(h,`mask`,x,k));for(let[e,t]of[[`output.values`,D.values],[`output.variance`,D.variance],[`output.validity`,D.validity]])p(h,`${e}.length`,t.length,A);D.fittedVariogram!==void 0&&(m(D.fittedVariogram,[`float32x4`],`${h} output.fittedVariogram`),p(h,`output.fittedVariogram.length`,D.fittedVariogram.length,1)),O!==void 0&&(e(h,!!O.code,`output.status must supply code`),m(O.code,[`uint32`],`${h} output.status.code`),f(h,`output.status.code`,O.code,1));let N={positions:g,queries:_,predictors:v,queryPredictors:y,observations:b,mask:x,covariance:S},P={"output.values":D.values,"output.variance":D.variance,"output.validity":D.validity,"output.fittedVariogram":D.fittedVariogram,"output.status.code":O?.code};d(h,t,[...Object.values(N),...Object.values(P)]),ee(h,P,N),ie(h,P,[{read:{"output.fittedVariogram":P[`output.fittedVariogram`]},write:{"output.status.code":P[`output.status.code`]}},{read:{"output.status.code":P[`output.status.code`]},write:{"output.values":P[`output.values`],"output.variance":P[`output.variance`],"output.validity":P[`output.validity`]}}]),l(t,h,{...N,...P});for(let[e,n]of[[`combined predictors`,j*C],[`residual observations`,k*4],[`kriging results`,A*4]])u(t.device,h,e,n*4,`reduce the row counts`);let I=(e,n,i)=>r(t,`${h}-internal-${e}`,n,i),L=new c(t),R={predictors:I(`design`,`float32`,j*C),response:I(`response`,`float32`,j),mask:I(`mask`,`uint32`,j)};L.addGlue(`trend-design`,[M(t,`${h}-pack-samples`,C,0,g,v,R,{response:b,mask:x}),M(t,`${h}-pack-queries`,C,k,_,y,R)]);let z={coefficients:I(`coefficients`,`float32`,C+1),standardErrors:I(`standard-errors`,`float32`,C+1),tStatistics:I(`t-statistics`,`float32`,C+1),summary:I(`trend-summary`,`float32`,22),status:{code:I(`trend-code`,`uint32`,1)},residuals:I(`residuals`,`float32`,j),predictions:I(`trend-predictions`,`float32`,j)};L.add(new ne({id:`${h}-trend`,...R,predictorCount:C,output:z}));let B=t.createDataView(z.residuals.buffer,{format:`float32`,length:k}),V=t.createDataView(z.predictions.buffer,{format:`float32`,length:A,byteOffset:k*4}),H=I(`residual-observations`,`float32x4`,k),U=I(`zero-residual-flags`,`uint32`,k),W=I(`zero-residual-count`,`uint32`,1);L.addGlue(`residual-observations`,se(t,`${h}-pack-residuals`,{residuals:B,observations:H,zeroFlags:U})),L.add(new o({id:`${h}-count-zero-residuals`,input:U,output:W,operation:`sum`}));let G=C===1?I(`affine-row-count`,`uint32`,1):void 0;G&&L.addGlue(`affine-trend-certificate`,oe(t,`${h}-internal-affine`,{predictors:v,response:b,residuals:B,certifiedCount:G}));let K=I(`trend-evidence`,`uint32x2`,1);L.addGlue(`trend-evidence`,ce(t,`${h}-trend-evidence`,{trendCode:z.status.code,trendSummary:z.summary,zeroCount:W,affineCount:G,trendEvidence:K}));let q={semivariances:I(`semivariances`,`float32`,T),pairCounts:I(`pair-counts`,`uint32`,T),meanDistances:I(`mean-distances`,`float32`,T),status:{overflow:I(`empirical-overflow`,`uint32`,1)}};L.add(new n({id:`${h}-empirical-variogram`,spatialContext:w,positions:g,values:B,parameters:S,gridSize:s.gridSize,lagCount:T,output:q}));let J=D.fittedVariogram??I(`fitted-variogram`,`float32x4`,1),Y=I(`variogram-fit-code`,`uint32`,1),fe=s.model??`spherical`;L.add(new te({id:`${h}-variogram-model-fit`,distances:q.meanDistances,semivariances:q.semivariances,pairCounts:q.pairCounts,models:[fe],weighting:s.weighting??`pairs`,rangeSteps:s.rangeSteps,maximumIterations:s.maximumIterations,output:{parameters:J,diagnostics:I(`variogram-fit-diagnostics`,`float32x4`,1),status:Y}}));let X=O?.code??I(`residual-model-code`,`uint32`,1),pe=I(`residual-model-approximation`,`uint32`,1),Z=I(`local-kriging-parameters`,`float32`,8);L.addGlue(`residual-model`,le(t,`${h}-adapt-model`,ae({model:fe,sill:1,range:1}),{trendEvidence:K,empiricalOverflow:q.status.overflow,fitCode:Y,fittedVariogram:J,localParameters:Z,residualModelCode:X,approximation:pe}));let Q=I(`residual-kriging`,`float32x4`,A),$=I(`residual-kriging-code`,`uint32`,A),me=L.add(new re({id:`${h}-residual-kriging`,spatialContext:w,positions:g,observations:H,supports:_,mode:`simple`,parameters:Z,neighborCount:E,output:{values:Q,status:$}})),he=I(`paired-trend`,`float32x2`,A);L.addGlue(`exact-sample-response`,de(t,`${h}-internal-sample-sites`,C,me.neighborCount,{positions:g,queries:_,predictors:v,queryPredictors:y,response:b,residuals:B,trend:V,output:he}));let ge={values:D.values,variance:D.variance,validity:D.validity,fittedVariogram:J,status:{code:X}};return L.addGlue(`prediction`,ue(t,`${h}-publish`,{trend:he,kriging:Q,krigingCode:$,localParameters:Z,residualModelCode:X},ge)),{contributors:L.contributors,outputs:ge,intermediates:{coefficients:z.coefficients,sampleResiduals:B,queryTrend:V,kriging:Q,krigingCode:$},status:{stages:[{stage:`ordinary-least-squares`,status:{},code:z.status.code},{stage:`empirical-variogram`,status:q.status},{stage:`variogram-model-fit`,status:{},code:Y},{stage:`residual-model`,status:{approximation:pe},code:X}]}}}var R=40,z=24,B=[-.25,-1.25,3.75,1.25],V=[`spherical`,`exponential`,`gaussian`],H=S({parameters:T,rebuildOn:[`neighborCount`,`model`],caption:`Four synthetic samples. Color shows the prediction and hover reads residual variance.`,createInputs({world:e}){let t=new Float32Array([0,0,2,0,3,0,1,0]),n=new Float32Array([1,1,1,-1,-1,1,-1,-1]),r=new Float32Array([7,11,1,9]),i=[0,0,e.width,e.height],a=B[2]-B[0],o=Float32Array.from(t,(t,n)=>n%2==0?(t-B[0])/a*e.width:e.height/2),s=new Float32Array(1920),c=new Float32Array(s.length);for(let e=0;e<960;e++){let[t,n]=w(R,z,B,e%R,Math.floor(e/R));s.set([t,n],e*2),c.set([Math.cos(Math.PI*t),(t-1.5)**2-1.25],e*2)}return{samplePositions:t,predictors:n,response:r,bounds:i,displayPositions:o,queries:s,queryPredictors:c}},build(e,n,r){let i=e.upload(`response`,`float32`,n.response),a=e.allocate(`prediction`,`float32`,960),o=e.allocate(`variance`,`float32`,960),s=e.allocate(`validity`,`uint32`,960);return I(e.graph,{positions:e.upload(`sample-positions`,`float32x2`,n.samplePositions).view,queries:e.upload(`queries`,`float32x2`,n.queries).view,predictors:e.upload(`predictors`,`float32`,n.predictors).view,queryPredictors:e.upload(`query-predictors`,`float32`,n.queryPredictors).view,observations:i.view,predictorCount:2,covariance:e.upload(`variogram-parameters`,`float32`,t({bounds:[-1,-1,4,1],maximumDistance:3.5})).view,gridSize:[2,2],lagCount:3,weighting:`none`,rangeSteps:3,maximumIterations:0,model:V[r.model],neighborCount:r.neighborCount,output:{values:a.view,variance:o.view,validity:s.view}}),{outputs:{prediction:a,variance:o,validity:s,positions:e.upload(`display-positions`,`float32x2`,n.displayPositions),response:i}}},interaction:{kind:`probe`,hint:`probe a prediction`,rest:[.52,.42],resolve(e,{inputs:t,outputs:n,peek:r}){let{index:i,column:a,row:o}=C(R,z,t.bounds,e.x,e.y),s=w(R,z,t.bounds,a,o),c=r(n.prediction)?.[i],l=r(n.variance)?.[i],u=r(n.validity)?.[i];return{glyphs:[{shape:`crosshair`,at:s}],readout:u===0?`Invalid prediction`:c!==void 0&&l!==void 0&&u===1?`Prediction ${c.toFixed(2)} · Var ${l.toFixed(2)}`:`Reading prediction and variance`}}},draw:({outputs:e})=>[{layer:`raster`,values:e.prediction,columns:R,rows:z,range:[0,14],smoothing:!0},{layer:`dots`,context:!0,positions:e.positions,values:e.response,range:[0,14],radius:5}]});export{H as default};