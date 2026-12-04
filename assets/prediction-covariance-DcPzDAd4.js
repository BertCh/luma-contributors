import{_ as e}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as t,r as n}from"./analysis-validation-error-CvcPbFHS.js";import{u as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as i,t as a}from"./variogram-model-DN5u-RtI.js";function o(e,t){return 3/e**(2*t)}function s(e,t,n){return(Math.exp(3/n)-1)/e**(2*t)}function c(e,t){let n=Math.fround(e+t);return Number.isFinite(n)&&n>0}var l=.1;function u(e){switch(e.model){case`spherical`:return 0;case`exponential`:return 1;case`gaussian`:return 2;case`matern-3/2`:return 3;case`matern-5/2`:return 4;case`matern`:switch(e.smoothness){case .5:return 1;case 1.5:return 3;case 2.5:return 4;default:throw Error(`getPredictionCovarianceModelCode covariance.smoothness must be 0.5, 1.5 or 2.5 for matern`)}default:throw Error(`getPredictionCovarianceModelCode covariance.model must be a supported covariance family`)}}function d(e,t=`PredictionCovariance`,r=`covariance`){n(t,[`spherical`,`exponential`,`gaussian`,`matern-3/2`,`matern-5/2`,`matern`].includes(e.model),`${r}.model must be spherical, exponential, gaussian, matern-3/2, matern-5/2 or matern`),n(t,e.model!==`matern`||[.5,1.5,2.5].includes(e.smoothness??-1),`${r}.smoothness must be 0.5, 1.5 or 2.5 for matern`),n(t,Number.isFinite(e.range)&&Number.isFinite(Math.fround(e.range))&&Math.fround(e.range)>0,`${r}.range must be finite and positive after float32 encoding; received ${e.range}`),n(t,Number.isFinite(e.sill)&&Number.isFinite(Math.fround(e.sill))&&e.sill>=0,`${r}.sill must be finite and nonnegative after float32 encoding; received ${e.sill}`),n(t,Number.isFinite(e.nugget??0)&&Number.isFinite(Math.fround(e.nugget??0))&&(e.nugget??0)>=0,`${r}.nugget must be finite and nonnegative after float32 encoding; received ${e.nugget??0}`),n(t,e.sill+(e.nugget??0)>0,`${r}.sill plus ${r}.nugget must be positive`)}function f(e,t,n){return{statements:`let maternArgument = ${r(e)} * scaled;`,expression:`select(${n}, ${t}, maternArgument < ${r(l)})`}}function p(e){switch(e){case 0:return{statements:`let gap = max(0.0, 1.0 - scaled);`,expression:`gap * gap * (1.0 + 0.5 * min(scaled, 1.0))`};case 1:return{statements:``,expression:`exp(-3.0 * scaled)`};case 2:return{statements:``,expression:`exp(-3.0 * scaled * scaled)`};case 3:return f(a,`1.0 - maternArgument * maternArgument * (${r(1/2)} - maternArgument * (${r(1/3)} - maternArgument * (${r(1/8)} - maternArgument * (${r(1/30)} - maternArgument * ${r(1/144)}))))`,`(1.0 + maternArgument) * exp(-maternArgument)`);case 4:return f(i,`1.0 - maternArgument * maternArgument * (${r(1/6)} - maternArgument * maternArgument * (${r(1/24)} - maternArgument * (${r(1/45)} - maternArgument * ${r(1/144)})))`,`(1.0 + maternArgument + maternArgument * maternArgument * ${r(1/3)}) * exp(-maternArgument)`);default:throw Error(`getCorrelationWGSL modelCode must be an integer in [0, 4]`)}}function m(e){let{statements:t,expression:n}=p(u(e));return`fn covariance(first: vec2<f32>, second: vec2<f32>) -> f32 {
    let scaled = distance(first, second) / ${r(e.range)};
    ${t}
    return ${r(e.sill)} * (${n}) + select(0.0, ${r(e.nugget??0)}, all(first == second));
  }`}var h=[`standard`,`extended`];function g(e=1,t=1){return 4+4*e+(t>1?e*t**2:0)}function _(r,i){let a=`getGPULocalKrigingParameterValues`,o=r.layout??`standard`;t(a,`layout`,o,h);let s=r.coregionalizationModels??(r.coregionalization&&r.covariance?[{covariance:r.covariance,loadings:r.coregionalization}]:r.covariance?[{covariance:r.covariance,loadings:[1]}]:[]);n(`getGPULocalKrigingParameterValues`,s.length>0,`supply covariance or coregionalizationModels`);let l=!!(r.coregionalizationModels||r.coregionalization),f=r.variableCount??(l?2:1);o===`extended`?(n(a,l,`layout 'extended' requires coregionalization or coregionalizationModels`),e(a,`coregionalizationModels.length`,s.length,1,8),e(a,`variableCount`,f,2,8)):n(a,!(s.length<1||s.length>4||!Number.isInteger(f)||f<(l?2:1)||f>(l?4:1)),`coregionalizationModels must contain 1..4 structures; variableCount must be an integer in [2,4] with loadings, or 1 without`);let p=g(s.length,f),m=new Float32Array(p),_=i??m;n(`getGPULocalKrigingParameterValues`,!(_.length<p),`Local kriging parameter target must hold ${p} elements`);let y=0;s.forEach(({covariance:e,loadings:t},i)=>{d(e,`getGPULocalKrigingParameterValues`,r.coregionalizationModels?`coregionalizationModels[${i}].covariance`:`covariance`),n(`getGPULocalKrigingParameterValues`,!(t.length!==f**2||!t.every(Number.isFinite)),`coregionalizationModels.loadings must contain variableCount squared finite entries`);let l=4+i*4;m[l]=u(e),m[l+1]=e.nugget??0,m[l+2]=e.sill,m[l+3]=e.range,o===`extended`&&n(a,c(m[l+1],m[l+2]),`coregionalizationModels[${i}] nugget plus sill must be positive and finite in float32`);let p=f>1?0:1;if(f>1){let e=4+4*s.length+i*f**2;for(let r=0;r<f**2;r++){let a=Math.fround(v(t,f,r));n(`getGPULocalKrigingParameterValues`,Number.isFinite(a),`coregionalizationModels[${i}] coefficient[${r}] must be finite after float32 encoding; received ${a}`),m[e+r]=a,p=Math.max(p,Math.abs(a))}}y=Math.max(y,(e.sill+(e.nugget??0))*p)});let b=Math.fround(y);return n(`getGPULocalKrigingParameterValues`,Number.isFinite(b),`normalizationScale must be finite after float32 encoding; received ${y}`),m[0]=b===0?1:b,_.set(m),_}function v(e,t,n){let r=Math.floor(n/t),i=n%t,a=0;for(let n=0;n<t;n++)a+=e[r*t+n]*e[i*t+n];return a}function y(){return`fn covarianceCorrelation(modelCode: u32, scaled: f32) -> f32 {
  switch modelCode {
${[0,1,2,3,4].map(e=>{let{statements:t,expression:n}=p(e);return`    ${e===4?`default`:`case ${e}u`} { ${t} return ${n}; }`}).join(`
`)}
  }
}`}function b(e,t,n={}){let r=e*t*t,i=t>1,a=i&&!n.readCoefficientsFromStorage,o=4+4*e,s=`structure * ${t*t}u + firstVariable * ${t}u + secondVariable`,c=a?`crossCoefficients[${s}]`:`params[paramsOffset + ${o}u + ${s}]`;return`var<private> covarianceStructures: array<vec4<f32>, ${e}>;
${a?`var<private> crossCoefficients: array<f32, ${r}>;`:``}
${y()}
fn structureCovariance(structure: u32, first: vec2<f32>, second: vec2<f32>) -> f32 {
  let values = covarianceStructures[structure];
  let scaled = distance(first, second) / values.w;
  return values.z * covarianceCorrelation(u32(values.x), scaled) + select(0.0, values.y, all(first == second));
}
fn loadCovarianceParameters() -> bool {
  if (!(params[paramsOffset] > 0.0)) { return false; }
  for (var structure = 0u; structure < ${e}u; structure++) {
    let base = paramsOffset + 4u + structure * 4u;
    let values = vec4<f32>(params[base], params[base + 1u], params[base + 2u], params[base + 3u]);
    if (!(values.x >= 0.0 && values.x <= 4.0) || !(values.y >= 0.0) || !(values.z >= 0.0) || !(values.w > 0.0)) { return false; }
${n.extended?`    let totalSill = values.y + values.z;
    if (floor(values.x) != values.x || !(totalSill > 0.0) || !isFiniteValue(totalSill) ||
        !isFiniteValue(values.w)) { return false; }
`:``}    covarianceStructures[structure] = values;
  }
${a?`  for (var coefficient = 0u; coefficient < ${r}u; coefficient++) { crossCoefficients[coefficient] = params[paramsOffset + ${o}u + coefficient]; }`:``}
  return true;
}
fn crossCovariance(first: vec2<f32>, second: vec2<f32>, firstVariable: u32, secondVariable: u32) -> f32 {
  ${i?`var total = 0.0;\n  for (var structure = 0u; structure < ${e}u; structure++) { total += structureCovariance(structure, first, second) * ${c}; }\n  return total;`:`return structureCovariance(0u, first, second);`}
}`}var x={separable:0,"product-sum":1,metric:2,"sum-metric":3,gneiting:4};function S(e,t,n){d({model:e.model,nugget:e.nugget,sill:e.sill,range:e.range},t,n)}function C(e){return e.nugget+e.sill}function w(e,t,r){n(e,Number.isFinite(r)&&r>0,`${t} must be positive and finite`)}function T(e){switch(e.type){case`separable`:return e.sill;case`product-sum`:{let t=C(e.spatial),n=C(e.temporal);return e.k*t*n+t+n}case`metric`:return C(e.joint);case`sum-metric`:return C(e.spatial)+C(e.temporal)+C(e.joint);case`gneiting`:return e.nugget+e.sill;default:throw Error(`getSpaceTimeCovarianceScale covariance.type must be separable, product-sum, metric, sum-metric or gneiting`)}}function E(e,t,n){e[t]=u({model:n.model,range:n.range,sill:n.sill}),e[t+1]=n.nugget,e[t+2]=n.sill,e[t+3]=n.range}function D(e,t=new Float32Array(28)){let r=`getGPUSpaceTimeKrigingParameterValues`;n(r,!(t.length<28),`Space-time kriging parameter target must hold 28 elements`);let{covariance:i}=e,a=t;t=new Float32Array(28),t[1]=x[i.type];let c;switch(i.type){case`separable`:S(i.spatial,r,`covariance.spatial`),S(i.temporal,r,`covariance.temporal`),n(r,!(Math.abs(C(i.spatial)-1)>1e-6||Math.abs(C(i.temporal)-1)>1e-6),`Separable space-time structures must be standardized to a total of 1`),w(r,`covariance.sill`,i.sill),t[3]=i.sill,E(t,4,i.spatial),E(t,8,i.temporal);break;case`product-sum`:S(i.spatial,r,`covariance.spatial`),S(i.temporal,r,`covariance.temporal`),n(r,!(!Number.isFinite(i.k)||!(i.k>=0)),`Space-time covariance k must be non-negative and finite`),t[3]=i.k,E(t,4,i.spatial),E(t,8,i.temporal);break;case`metric`:S(i.joint,r,`covariance.joint`),w(r,`covariance.anisotropy`,i.anisotropy),c=i.anisotropy,E(t,12,i.joint);break;case`sum-metric`:S(i.spatial,r,`covariance.spatial`),S(i.temporal,r,`covariance.temporal`),S(i.joint,r,`covariance.joint`),w(r,`covariance.anisotropy`,i.anisotropy),c=i.anisotropy,E(t,4,i.spatial),E(t,8,i.temporal),E(t,12,i.joint);break;case`gneiting`:w(r,`covariance.sill`,i.sill),w(r,`covariance.spatialRange`,i.spatialRange),w(r,`covariance.temporalRange`,i.temporalRange),n(r,!(!(i.nugget>=0)||!(i.alpha>0&&i.alpha<=1)||!(i.gamma>0&&i.gamma<=1)||!(i.beta>=0&&i.beta<=1)||!(i.tau>=i.beta)||!Number.isFinite(i.tau)),`Gneiting covariance parameters require finite nugget >= 0, sill > 0, alpha/gamma in (0,1], beta in [0,1], finite tau >= beta`),t[16]=i.sill,t[17]=i.nugget,t[18]=s(i.temporalRange,i.alpha,i.tau),t[19]=o(i.spatialRange,i.gamma),t[20]=i.alpha,t[21]=i.gamma,t[22]=i.beta,t[23]=i.tau;for(let[e,i]of[[`temporal coefficient a`,18],[`spatial coefficient c`,19],[`alpha`,20],[`gamma`,21],[`tau`,23]])n(r,Number.isFinite(t[i])&&t[i]>0,`Gneiting ${e} must be finite and positive after float32 encoding; received ${t[i]}`);n(r,Number.isFinite(t[16])&&Number.isFinite(t[17])&&Number.isFinite(t[22])&&t[22]>=0&&t[22]<=1&&t[23]>=t[22],`Gneiting sill, nugget, beta and tau must remain finite and in their domains after float32 encoding`);break;default:throw Error(`getGPUSpaceTimeKrigingParameterValues covariance.type must be separable, product-sum, metric, sum-metric or gneiting`)}let l=e.searchAnisotropy??c;n(r,l!==void 0,`searchAnisotropy is required for a model without an anisotropy`),w(r,`searchAnisotropy`,l);let u=T(i);return w(r,`covariance total variance`,u),t[0]=u,t[2]=c??0,c!==void 0&&n(r,Number.isFinite(t[2])&&t[2]>0,`covariance.anisotropy must remain finite and positive after float32 encoding; received ${c}`),t[24]=e.searchRadius??1/0,t[25]=e.maximumTimeLag??1/0,t[26]=l,t[27]=e.mean??0,n(r,Number.isFinite(t[0])&&t[0]>0&&Number.isFinite(t[26])&&t[26]>0,`covariance normalization scale and searchAnisotropy must remain finite and positive after float32 encoding; received ${u}, ${l}`),a.set(t),a}function O(){return`var<private> stHeader: vec4<f32>;
var<private> stStructures: array<vec4<f32>, 3>;
var<private> stGneiting: array<f32, 8>;
${y()}
fn stRead(offset: u32) -> f32 { return params[paramsOffset + offset]; }
fn stStructureCovariance(slot: u32, lag: f32, coincident: bool) -> f32 {
  let values = stStructures[slot];
  return values.z * covarianceCorrelation(u32(values.x), lag / values.w) + select(0.0, values.y, coincident);
}
fn loadSpaceTimeCovariance() -> bool {
  stHeader = vec4<f32>(stRead(0u), stRead(1u), stRead(2u), stRead(3u));
  if (!(stHeader.x > 0.0) || !(stHeader.y >= 0.0 && stHeader.y <= 4.0)) { return false; }
  for (var slot = 0u; slot < 3u; slot++) {
    let base = 4u + slot * 4u;
    stStructures[slot] = vec4<f32>(stRead(base), stRead(base + 1u), stRead(base + 2u), stRead(base + 3u));
  }
  for (var entry = 0u; entry < 8u; entry++) { stGneiting[entry] = stRead(16u + entry); }
  return true;
}
fn spaceTimeCovariance(spatialLag: f32, timeLag: f32, samePlace: bool, sameTime: bool) -> f32 {
  let typeCode = u32(stHeader.y);
  if (typeCode == 2u || typeCode == 3u) {
    let metricLag = sqrt(spatialLag * spatialLag + stHeader.z * stHeader.z * timeLag * timeLag);
    let joint = stStructureCovariance(2u, metricLag, samePlace && sameTime);
    if (typeCode == 2u) { return joint; }
    return stStructureCovariance(0u, spatialLag, samePlace) + stStructureCovariance(1u, timeLag, sameTime) + joint;
  }
  if (typeCode == 4u) {
    let sill = stGneiting[0];
    let nugget = stGneiting[1];
    let a = stGneiting[2];
    let c = stGneiting[3];
    let psi = a * select(pow(timeLag, 2.0 * stGneiting[4]), 0.0, timeLag <= 0.0) + 1.0;
    let spatialPower = select(pow(spatialLag, 2.0 * stGneiting[5]), 0.0, spatialLag <= 0.0);
    return sill * pow(psi, -stGneiting[7]) * exp(-c * spatialPower * pow(psi, -stGneiting[6] * stGneiting[5])) + select(0.0, nugget, samePlace && sameTime);
  }
  let spatial = stStructureCovariance(0u, spatialLag, samePlace);
  let temporal = stStructureCovariance(1u, timeLag, sameTime);
  if (typeCode == 0u) { return stHeader.w * spatial * temporal; }
  return stHeader.w * spatial * temporal + spatial + temporal;
}`}export{b as a,m as c,D as i,d as l,g as n,O as o,_ as r,u as s,h as t};