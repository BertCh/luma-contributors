import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,r as n}from"./construction-snapshot-DoJVhTks.js";import{b as r,s as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as a,D as o,M as s,_ as c,j as l,w as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as d,i as f}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as p}from"./gpu-spatial-lag-impacts-DXk3oUyc.js";import{t as m}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as h}from"./multiplication-rounding-error-wgsl-P721A62W.js";import{t as g}from"./rounded-difference-wgsl-DgXXQtNj.js";import{h as _,p as v,r as y}from"./wgsl-common-BKrfDSni.js";import{t as b}from"./gpu-spatial-weights-traces-BNGh1HIm.js";import{n as x}from"./define-run-CmSjKmXo.js";import{h as S}from"./inputs-whB07slW.js";import{R as C,z as w}from"./pointer-overlay-BrluZLp7.js";import{c as T,n as E,o as D}from"./text-fVlFSh6m.js";import{t as O}from"./labels-BymUYkjU.js";import{p as k}from"./regression-Dh9q1Z7f.js";import{Vi as A}from"./entry-preview-BpX85BBF.js";function j(e){let{rowCount:t,maximumPower:n,rhoIndex:r,laggedCoefficientRows:i,hasApproximation:a}=e;return{declarations:`
${y}
${v}
${_}
${m}
${h}
${g}
const TABLE_STRIDE = 4u;
const IMPACT_STRIDE = 3u;
const CANCELLATION_FRACTION = 0.125;
const LAGGED_ROWS = array<u32, ${i.length}>(
  ${i.map(e=>`${e}u`).join(`, `)});

fn getPowerMoments(power: u32) -> vec3f {
  let diagonal = powerTraces[powerTracesOffset + power - 1u];
  let total = powerSums[powerSumsOffset + power - 1u];
  return vec3f(diagonal, total - diagonal, total);
}

fn getDurbinCoefficientWords(rho: f32, beta: f32, theta: f32, roundingMask: u32) -> vec2f {
  let lagCoefficient = bitcast<f32>(bitcast<u32>(rho * beta) ^ roundingMask);
  let coefficient = getRoundedDifference(lagCoefficient, -theta, roundingMask);
  let residual = getMultiplicationRoundingError(rho, beta, lagCoefficient) +
    getAdditionRoundingError(lagCoefficient, theta, coefficient);
  return vec2f(coefficient, residual);
}

fn refineDurbinImpact(beta: f32, moment: f32, coefficient: f32, coefficientError: f32,
    roundingMask: u32, ordinary: f32) -> f32 {
  let correction = bitcast<f32>(bitcast<u32>(coefficient * moment) ^ roundingMask);
  let leading = getRoundedDifference(beta, -correction, roundingMask);
  if (!isFiniteValue(leading)) { return ordinary; }
  let publicationError = getMultiplicationRoundingError(coefficient, moment, correction) +
    getAdditionRoundingError(beta, correction, leading);
  return leading + fma(coefficientError, moment, publicationError);
}

fn getDurbinImpacts(beta: f32, theta: f32, rho: f32, infinityNormValue: f32) -> vec3f {
  let constantImpacts = vec3f(beta, 0.0, beta);
  if (infinityNormValue == 0.0) { return constantImpacts; }

  // The coefficient of W^q is (rho * beta + theta) * rho^(q - 1) for q >= 1.
  // Evaluate it without dividing by rho or subtracting the published full impacts.
  var powerCoefficient = fma(rho, beta, theta);
  // Valid nonzero norms are positive. Their run-time sign bit keeps the high words
  // rounded before the integer residual helpers read them, as in the lag impacts pass.
  let roundingMask = bitcast<u32>(infinityNormValue) & 0x80000000u;
  if (powerCoefficient == 0.0) {
    // An unfused multiply-add can round rho * beta to -theta. Recover its residual
    // before deciding whether the coefficient is zero and scaling the indirect effect.
    let coefficientWords = getDurbinCoefficientWords(rho, beta, theta, roundingMask);
    powerCoefficient = coefficientWords.x + coefficientWords.y;
  }
  if (powerCoefficient == 0.0) { return constantImpacts; }
  if (!isFiniteValue(powerCoefficient)) { return vec3f(getNaN()); }
  let scaledRho = rho * infinityNormValue;
  var moments = getPowerMoments(1u);
  if (rho != 0.0) {
    moments = getPowerMoments(${n}u);
    // At most 256 stored moments; there is no scan over weight rows or edges.
    for (var power = ${n}u; power > 1u; power--) {
      moments = moments * scaledRho + getPowerMoments(power - 1u);
    }
  }
  let meanMoments = (moments / f32(${t}u)) * infinityNormValue;
  var result = fma(vec3f(powerCoefficient), meanMoments, constantImpacts);
  let cancellationThreshold = CANCELLATION_FRACTION * abs(beta);
  let refineDirect = abs(result.x) < cancellationThreshold;
  let refineTotal = abs(result.z) < cancellationThreshold;
  if (refineDirect || refineTotal) {
    let coefficientWords = getDurbinCoefficientWords(rho, beta, theta, roundingMask);
    let coefficient = coefficientWords.x;
    if (isFiniteValue(coefficient)) {
      let coefficientError = coefficientWords.y;
      if (refineDirect) {
        result.x = refineDurbinImpact(beta, meanMoments.x, coefficient, coefficientError,
          roundingMask, result.x);
      }
      if (refineTotal) {
        result.z = refineDurbinImpact(beta, meanMoments.z, coefficient, coefficientError,
          roundingMask, result.z);
      }
    }
  }
  return result;
}
`,body:`
  let impactBase = index * IMPACT_STRIDE;
  let ordinaryBase = ordinaryImpactsOffset + impactBase;
  let ordinary = vec3f(ordinaryImpacts[ordinaryBase], ordinaryImpacts[ordinaryBase + 1u],
    ordinaryImpacts[ordinaryBase + 2u]);
  let beta = table[tableOffset + (index + 1u) * TABLE_STRIDE];
  var theta = 0.0;
  let laggedRow = LAGGED_ROWS[index];
  if (laggedRow != 0u) { theta = table[tableOffset + laggedRow * TABLE_STRIDE]; }
  var result = vec3f(getNaN());
  // A rejected lag fit writes NaN to direct, including at the exclusive norm bound.
  let usable = !isNanValue(ordinary.x) && isFiniteValue(beta) && isFiniteValue(theta);
  if (usable) {
    result = ordinary;
    if (theta != 0.0) {
      result = getDurbinImpacts(beta, theta, table[tableOffset + ${r}u * TABLE_STRIDE],
        infinityNorm[infinityNormOffset]);
    }
  }
  impacts[impactsOffset + impactBase] = result.x;
  impacts[impactsOffset + impactBase + 1u] = result.y;
  impacts[impactsOffset + impactBase + 2u] = result.z;
  ${a?`if (index == 0u) { approximation[approximationOffset] = 1u; }`:``}`}}var M=`GPUSpatialDurbinImpacts`,N=class{id;estimatedCommandNodeCount=2;fit;laggedCoefficientRows;maximumPower;rhoIndex;rowCount;output;constructor(r){let i=t(r,[`id`,`fit`,`predictorCount`,`laggedPredictorColumns`,`rowCount`,`maximumPower`,`output`]),a=i.id??`spatial-durbin-impacts`;this.id=a;let o={id:a,contributor:M},{predictorCount:d,rowCount:p,maximumPower:m}=i;c(a,`predictorCount`,d,1,13),c(a,`rowCount`,p),c(a,`maximumPower`,m,1,256),this.rowCount=p,this.maximumPower=m;let h=i.laggedPredictorColumns;e(a,h===void 0||Array.isArray(h),`laggedPredictorColumns must be an array of predictor indices`);let g=h===void 0?Array.from({length:d},(e,t)=>t):Array.from(h);c(a,`laggedPredictorColumns.length`,g.length,1,Math.min(d,14-d));let _=Array(d).fill(0);for(let[t,n]of g.entries())c(a,`laggedPredictorColumns entry`,n,0,d-1),e(a,_[n]===0,`laggedPredictorColumns must contain unique indices`),_[n]=1+d+t;this.laggedCoefficientRows=Object.freeze(_),this.rhoIndex=1+d+g.length,e(a,typeof i.fit==`object`&&i.fit!==null,`fit must supply the Durbin table, moments and solver status`);let v=t(i.fit,[`table`,`powerTraces`,`powerSums`,`infinityNorm`,`status`]);e(a,typeof v.status==`object`&&v.status!==null,`fit.status must supply a one-word code view`),s(a,v.status,[`code`,`converged`],e=>`fit.status.${String(e)} is unsupported; use code and optional converged`);let y=t(v.status,[`code`,`converged`]);l(y.code,[`uint32`],o,`fit.status.code`),c(a,`fit.status.code.length`,y.code.length,1,1),y.converged!==void 0&&(l(y.converged,[`uint32`],o,`fit.status.converged`),c(a,`fit.status.converged.length`,y.converged.length,1,1)),this.fit={...v,status:y},l(v.table,[`float32`],o,`fit.table`);let b=(this.rhoIndex+1)*4;e(a,v.table.length>=b,`fit.table must hold at least ${b} float32 values`);for(let t of[`powerTraces`,`powerSums`]){let n=v[t];l(n,[`float32`],o,`fit.${t}`),e(a,n.length>=m,`fit.${t} must hold maximumPower (${m}) float32 values`)}l(v.infinityNorm,[`float32`],o,`fit.infinityNorm`),c(a,`fit.infinityNorm.length`,v.infinityNorm.length),e(a,typeof i.output==`object`&&i.output!==null,`output must supply an impacts view`);let x=t(i.output,[`impacts`,`status`]);e(a,x.status===void 0||typeof x.status==`object`&&x.status!==null,`output.status must be a record of approximation views when supplied`);let S=x.status===void 0?void 0:n(a,x.status,[`approximation`]),{impacts:C}=x,w=S?.approximation;l(C,[`float32`],o,`output.impacts`),e(a,C.length>=d*3,`output.impacts must hold predictorCount * 3 float32 values`),w!==void 0&&(l(w,[`uint32`],o,`output.status.approximation`),c(a,`output.status.approximation.length`,w.length,1,1)),f(a,{"output.impacts":C,"output.status.approximation":w}),u(a,{"output.impacts":C,"output.status.approximation":w},{"fit.table":v.table,"fit.powerTraces":v.powerTraces,"fit.powerSums":v.powerSums,"fit.infinityNorm":v.infinityNorm,"fit.status.code":y.code,"fit.status.converged":y.converged}),this.output={impacts:C,status:S}}getCommandNodes(e){let{id:t,fit:n,output:s,maximumPower:c,rowCount:l,rhoIndex:u,laggedCoefficientRows:f}=this,{table:m,powerTraces:h,powerSums:g,infinityNorm:_}=n,{code:v}=n.status,{impacts:y}=s,b=s.status?.approximation,x={table:m,powerTraces:h,powerSums:g,infinityNorm:_,code:v,impacts:y,approximation:b};o(t,e,Object.values(x)),d(e,t,x);let S=f.length,C=S*3;a(e.device,t,`lag impact scratch`,C*Float32Array.BYTES_PER_ELEMENT,`reduce predictorCount`);let w=r(e,`${t}-internal-lag-impacts`,`float32`,C);return[...new p({id:`${t}-lag`,coefficients:m,coefficientStride:4,rhoIndex:u,predictorCount:S,rowCount:l,maximumPower:c,traces:{powerTraces:h,powerSums:g,infinityNorm:_},status:v,output:{impacts:w}}).getCommandNodes(e),i(e,{id:`${t}-impacts`,operation:M,variant:`impacts`,invocationCount:S,bindings:[{name:`table`,view:m,type:`f32`,access:`read`},{name:`powerTraces`,view:h,type:`f32`,access:`read`},{name:`powerSums`,view:g,type:`f32`,access:`read`},{name:`infinityNorm`,view:_,type:`f32`,access:`read`},{name:`ordinaryImpacts`,view:w,type:`f32`,access:`read`},{name:`impacts`,view:y,type:`f32`,access:`read_write`},...b?[{name:`approximation`,view:b,type:`u32`,access:`read_write`}]:[]],...j({rowCount:l,maximumPower:c,rhoIndex:u,laggedCoefficientRows:f,hasApproximation:b!==void 0})})]}},P=[2,-3,.75],F=[-.75,0,1.25],I=[[2,0],[0],[2]],L=[`direct`,`indirect`,`total`],R=P.flatMap((e,t)=>[`D`,`I`,`T`].map(e=>`X${t+1} ${e}`)),z=[.09,.18,.96,.94],B=6,V=x({parameters:A,caption:`Direct (D), indirect (I) and total (T) effects from illustrative fit coefficients.`,createInputs:()=>({rowCount:3,offsets:Uint32Array.of(0,1,3,3),neighbors:Uint32Array.of(1,0,2),weights:Float32Array.of(2,.5,.5),distances:new Float32Array(3)}),build(e,t,n){let r=I[n.laggedPredictorColumns],i=n.maximumPower,a=[99,...P,...r.map(e=>F[e]),.4375],o=new Float32Array(a.length*4).fill(NaN);a.forEach((e,t)=>{o[t*4]=e});let s=e.upload(`fit-table`,`float32`,o),c=e.upload(`fit-code`,`uint32`,Uint32Array.of(0)),l={powerTraces:e.allocate(`power-traces`,`float32`,i).view,powerSums:e.allocate(`power-sums`,`float32`,i).view,infinityNorm:e.allocate(`infinity-norm`,`float32`,1).view};e.graph.add(new b({weights:S(e,t),maximumPower:i,mode:`exact`,output:l}));let u=e.allocate(`impacts`,`float32`,R.length);return e.graph.add(new N({fit:{table:s.view,status:{code:c.view},...l},predictorCount:P.length,laggedPredictorColumns:r,rowCount:t.rowCount,maximumPower:i,output:{impacts:u.view}})),{outputs:{impacts:u}}},rebuildOn:[`maximumPower`,`laggedPredictorColumns`],interaction:{kind:`probe`,hint:`inspect an effect`,rest:[.24,.5],resolve(e,{outputs:t,world:n,peek:r}){let{u:i}=C(z,n,e.x,e.y),a=Math.min(R.length-1,Math.floor(i*R.length)),o=w(z,n,(a+.5)/R.length),s=r(t.impacts)?.[a],c=L[a%L.length];return{glyphs:[{shape:`line`,from:[o,z[1]*n.height],to:[o,z[3]*n.height]}],readout:`X${Math.floor(a/L.length)+1} ${c} ${s?.toFixed(3)??`—`}`}}},draw:({outputs:e,world:t})=>{let n=D(t,z),r=E({rectangle:n,y:{range:[-6,B]},references:[{value:0}]});return[{layer:`text`,...r.grid},...k(e.impacts,z,B),{layer:`text`,...T(r,O(n,R,`top`))}]}});export{V as default};