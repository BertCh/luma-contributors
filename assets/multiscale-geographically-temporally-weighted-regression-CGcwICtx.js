import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as r,D as i,N as a,_ as o,j as s,v as c,w as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as u}from"./spatial-context-DmS4L1rK.js";import{d,f,h as p,i as m,m as h,n as g,o as _,p as v,r as y,u as b}from"./gpu-geographically-temporally-weighted-regression-Tk-naame.js";import{t as x}from"./regression-output-dispatches-BS2cuspK.js";import{a as S}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as C,u as w}from"./wgsl-common-BKrfDSni.js";import{t as T}from"./local-regression-pairs-wgsl-C5hbwSsM.js";import{C as E}from"./local-weighted-least-squares-wgsl-D6BGfOce.js";import{n as D}from"./temporal-context-xddVhAJD.js";import{n as O}from"./define-run-CmSjKmXo.js";import{a as k,c as A}from"./pointer-overlay-BrluZLp7.js";import{t as j}from"./kernel-Cm8qeQQI.js";import{a as M}from"./weights-D9RRnpbk.js";import{c as N,f as P}from"./charts-De9ppc3a.js";import{a as F,i as I,n as L,r as R,t as z}from"./gtwr-data-nCQff4S7.js";import{ni as B}from"./entry-preview-BpX85BBF.js";function V(e){let t=new Float32Array(2+2*e.components.length);return[e.initial,...e.components].forEach((e,n)=>{let r=Math.fround(e.bandwidth),i=Math.fround(e.timeScale);if(!(Number.isFinite(r)&&r>0))throw Error(`getGPUMGTWRParameterValues bandwidth must be a positive finite number`);if(!(Number.isFinite(i)&&i>=0))throw Error(`getGPUMGTWRParameterValues timeScale must be a non-negative finite number`);t[2*n]=r,t[2*n+1]=i}),t}var H=`GPUMultiscaleGeographicallyTemporallyWeightedRegression`,U=E,W=class{id;rows;estimatedCommandNodeCount;props;constructor(t){t=_(t),this.props=t,this.id=t.id??`multiscale-geographically-temporally-weighted-regression`;let{id:n}=this,r=t.predictorCount,i=t;e(n,i.gaussianCutoff===void 0,`gaussianCutoff is not supported by multiscale GTWR: initialization and component fits share the exact Gaussian/bisquare kernel; omit gaussianCutoff or use GPUGeographicallyTemporallyWeightedRegression for truncated fits`),e(n,i.searchStructure===void 0,`searchStructure is not supported by multiscale GTWR: component smoothing uses bounded exhaustive traversal; omit searchStructure or use GPUGeographicallyTemporallyWeightedRegression for indexed fits`);let d=p(n,t.bandwidthSearch,t.output.status);if(this.estimatedCommandNodeCount=12+Number(t.response.length>4096)+t.iterationCount*(r+2)+(d?v(d,8+Number(t.response.length>4096))+1+t.iterationCount*(r+1)*(1+v(d,3)):0)+Number(!!t.output.selectedParameters),c(n,this.estimatedCommandNodeCount),u(n,t.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`}),o(n,`predictorCount`,r,1,11),o(n,`iterationCount`,t.iterationCount,1,32),D(n,t.temporalContext,{encodings:[`float32-relative`]}),s(t.response,[`float32`],`${n} response`),this.rows=t.response.length,o(n,`rows`,this.rows,2,g),s(t.positions,[`float32x2`],`${n} positions`),a(n,`positions`,t.positions,this.rows),s(t.times,[`float32`],`${n} times`),a(n,`times`,t.times,this.rows),s(t.predictors,[`float32`],`${n} predictors`),a(n,`predictors`,t.predictors,this.rows*r),t.mask&&(s(t.mask,[`uint32`],`${n} mask`),a(n,`mask`,t.mask,this.rows)),s(t.parameters,[`float32`],`${n} parameters`),t.parameters.length<2+2*(r+1))throw Error(`${n} parameters must have ${2+2*(r+1)} values`);let{output:f}=t;for(let[e,i,o,c]of[[`coefficients`,f.coefficients,`float32`,this.rows*(r+1)],[`fitted`,f.fitted,`float32`,this.rows],[`residuals`,f.residuals,`float32`,this.rows],[`localStatus`,f.localStatus,`uint32`,this.rows],[`scores`,f.scores,`float32`,t.iterationCount]])s(i,[o],`${n} output.${e}`),a(n,`output.${e}`,i,c);f.selectedParameters&&(s(f.selectedParameters,[`float32`],`${n} output.selectedParameters`),a(n,`output.selectedParameters`,f.selectedParameters,2+2*(r+1))),l(n,this.getOutputViews(),this.getInputViews()),x(n,{...f,status:void 0,...Object.fromEntries(Object.entries(f.status??{}).map(([e,t])=>[`status.${e}`,t]))},[[`fitted`,`residuals`,`localStatus`],{read:[`coefficients`],write:[`fitted`,`residuals`,`localStatus`]},Object.keys(f.status??{}).map(e=>`status.${e}`)])}getInputViews(){let{props:e}=this;return[e.positions,e.times,e.predictors,e.response,e.mask,e.bandwidthSearch?void 0:e.parameters,e.bandwidthSearch?.parameters].filter(e=>e!==void 0)}getOutputViews(){let{status:e,...t}=this.props.output;return[...Object.values(t),...Object.values(e??{})].filter(e=>!!e)}getCommandNodes(e){let{id:a,props:o,rows:s}=this,{output:c}=o,l=o.predictorCount,u=l+1;i(a,e,[...this.getInputViews(),...this.getOutputViews()]),S(e,a,Object.fromEntries([...this.getInputViews(),...this.getOutputViews()].map((e,t)=>[`input/output[${t}]`,e]))),r(e.device,a,`initial summary scratch`,48,`use a device with a larger storage binding limit`),r(e.device,a,`component scratch`,s*Math.max(4,u*2)*4,`reduce rows or predictorCount`);let p=(n,r,i)=>t(e,`${a}-${n}`,r,i),g={coefficients:p(`initial-coefficients`,`float32`,s*u),localStatus:p(`initial-status`,`uint32`,s),fitted:p(`initial-fitted`,`float32`,s),hatDiagonal:p(`initial-hat`,`float32`,s),residuals:p(`initial-residuals`,`float32`,s),summary:p(`initial-summary`,`float32`,12)},_=o.bandwidthSearch?p(`internal-selected-parameters`,`float32`,2+2*u):o.parameters,v=m(e,a,o,s),x=[p(`components-a`,`float32`,s*u*2),p(`components-b`,`float32`,s*u*2)],E=[p(`errors-a`,`float32`,s*2),p(`errors-b`,`float32`,s*2)],D=p(`initial-residual-corrections`,`float32`,s),O=p(`iteration-state`,`uint32`,1),k=`fn getDesign(row: u32, column: u32) -> f32 {
  if (column == 0u) { return 1.0; }
  return predictors[predictorsOffset + row * ${l}u + column - 1u];
}`,A=h(),j=[...y(e,{id:`${a}-initial`,positions:o.positions,times:o.times,temporalContext:o.temporalContext,spatialContext:o.spatialContext,adaptive:o.adaptive,bandwidthSearch:o.bandwidthSearch,predictors:o.predictors,predictorCount:l,response:o.response,mask:o.mask,kernel:o.kernel,searchStructure:`brute-force`,parameters:o.parameters,output:{...g,selectedParameters:o.bandwidthSearch?_:void 0,status:c.status}},D),...v.nodes,n(e,{id:`${a}-start`,operation:H,variant:`initial-components`,invocationCount:s,bindings:[{name:`points`,view:v.points,type:`f32`,access:`read`},{name:`predictors`,view:o.predictors,type:`f32`,access:`read`},{name:`initialCoefficients`,view:g.coefficients,type:`f32`,access:`read`},{name:`components`,view:x[0],type:`f32`,access:`read_write`},{name:`iterationState`,view:O,type:`u32`,access:`read_write`}],declarations:`${w}
${T}
${k}`,body:`if (index == 0u) { iterationState[iterationStateOffset] = 0u; }
  let included = isFiniteBits(points[pointsOffset + 3u * index]);
  var finite = included;
  for (var column = 0u; column < ${u}u; column++) {
    let design = getDesign(index, column);
    let value = initialCoefficients[initialCoefficientsOffset + index * ${u}u + column] * design;
    finite = finite && isFiniteBits(value);
  }
  for (var column = 0u; column < ${u}u; column++) {
    let design = getDesign(index, column);
    let value = initialCoefficients[initialCoefficientsOffset + index * ${u}u + column] * design;
    let component = select(0.0, value, finite);
    components[componentsOffset + index * ${u}u + column] = component;
    components[componentsOffset + ${s*u}u + index * ${u}u + column] = select(0.0, getMultiplicationRoundingError(initialCoefficients[initialCoefficientsOffset + index * ${u}u + column], design, value), finite);
  }
`})];j.push(n(e,{id:`${a}-initial-errors`,operation:H,invocationCount:s,bindings:[{name:`points`,view:v.points,type:`f32`,access:`read`},{name:`response`,view:o.response,type:`f32`,access:`read`},{name:`initialResiduals`,view:g.residuals,type:`f32`,access:`read`},{name:`initialCorrections`,view:D,type:`f32`,access:`read`},{name:`initialCoefficients`,view:g.coefficients,type:`f32`,access:`read`},{name:`predictors`,view:o.predictors,type:`f32`,access:`read`},{name:`errors`,view:E[0],type:`f32`,access:`read_write`}],declarations:`${w}\n${T}\n${k}`,body:`let included = isFiniteBits(points[pointsOffset + 3u * index]);
  let residual = initialResiduals[initialResidualsOffset + index];
  let usable = isFiniteBits(residual);
  var error = vec2f(response[responseOffset + index], 0.0);
  if (usable) {
    let fitResidual = vec2f(residual, initialCorrections[initialCorrectionsOffset + index]);
    let centeredPrediction = addRegressionPairs(vec2f(response[responseOffset + index], 0.0), -fitResidual);
    var componentTotal = vec2f(0.0);
    for (var column = 0u; column < ${u}u; column++) {
      componentTotal = addRegressionPairs(componentTotal, multiplyRegressionPair(vec2f(initialCoefficients[initialCoefficientsOffset + index * ${u}u + column], 0.0), getDesign(index, column)));
    }
    // Retain the fit-time error, adjusting only for the separately rounded coefficient basis.
    let representationCorrection = addRegressionPairs(centeredPrediction, -componentTotal);
    error = addRegressionPairs(fitResidual, representationCorrection);
  }
  errors[errorsOffset + 2u * index] = select(0.0, error.x, included);
  errors[errorsOffset + 2u * index + 1u] = select(0.0, error.y, included);`}));for(let t=0;t<o.iterationCount;t++){let r=x[t%2],i=x[(t+1)%2];for(let m=0;m<u;m++){let h=t*u+m;if(o.bandwidthSearch){let i=p(`partial-${t}-${m}`,`float32`,s),f=p(`partial-low-${t}-${m}`,`float32`,s);j.push(n(e,{id:`${a}-partial-${t}-${m}`,operation:H,invocationCount:s,bindings:[{name:`previous`,view:r,type:`f32`,access:`read`},{name:`errors`,view:E[h%2],type:`f32`,access:`read`},{name:`partial`,view:i,type:`f32`,access:`read_write`},{name:`partialCorrections`,view:f,type:`f32`,access:`read_write`}],declarations:T,body:`let value = addRegressionPairs(vec2f(previous[previousOffset + index * ${u}u + ${m}u], previous[previousOffset + ${s*u}u + index * ${u}u + ${m}u]), vec2f(errors[errorsOffset + 2u * index], errors[errorsOffset + 2u * index + 1u]));
  partial[partialOffset + index] = value.x;
  partialCorrections[partialCorrectionsOffset + index] = value.y;`})),j.push(...b(e,{id:`${a}-search-${t}-${m}`,rows:s,adaptive:o.adaptive??!1,search:o.bandwidthSearch,parameters:_,parameterOffset:2+2*m,status:c.status,accumulateStatus:!0,evaluate:(t,n,r)=>d(e,{id:r,rows:s,predictorCount:l,component:m,points:v.points,predictors:o.predictors,partial:i,partialCorrections:f,parameters:t,gate:n,adaptive:o.adaptive??!1,bisquare:o.kernel===`bisquare`})}))}j.push(n(e,{id:`${a}-iteration-${t}-component-${m}`,operation:H,variant:`backfit-component`,invocationCount:s,bindings:[{name:`parameters`,view:_,type:`f32`,access:`read`},{name:`points`,view:v.points,type:`f32`,access:`read`},{name:`predictors`,view:o.predictors,type:`f32`,access:`read`},{name:`previous`,view:r,type:`f32`,access:`read`},{name:`next`,view:i,type:`f32`,access:`read_write`},{name:`errorsIn`,view:E[h%2],type:`f32`,access:`read`},{name:`errorsOut`,view:E[(h+1)%2],type:`f32`,access:`read_write`},{name:`coefficients`,view:c.coefficients,type:`f32`,access:`read_write`}],declarations:`${w}\n${C}\n${A}\n${T}\n${o.adaptive?f(s):``}
fn readPartial(row: u32) -> vec2f {
  return addRegressionPairs(vec2f(previous[previousOffset + row * ${u}u + ${m}u], previous[previousOffset + ${s*u}u + row * ${u}u + ${m}u]), vec2f(errorsIn[errorsInOffset + 2u * row], errorsIn[errorsInOffset + 2u * row + 1u]));
}`,body:`let timeScale = parameters[parametersOffset + ${3+2*m}u];
  let bandwidth = ${o.adaptive?`getAdaptiveBandwidth(index, parameters[parametersOffset + ${2+2*m}u], timeScale)`:`getGTWRFixedBandwidth(parameters[parametersOffset + ${2+2*m}u])`};
  let validParameters = isValidGTWRBandwidth(bandwidth) && timeScale >= 0.0 && isFiniteBits(timeScale);
  let originX = points[pointsOffset + 3u * index];
  if (!isFiniteBits(originX)) {
    next[nextOffset + index * ${u}u + ${m}u] = 0.0;
    next[nextOffset + ${s*u}u + index * ${u}u + ${m}u] = 0.0;
    errorsOut[errorsOutOffset + 2u * index] = 0.0;
    errorsOut[errorsOutOffset + 2u * index + 1u] = 0.0;
    coefficients[coefficientsOffset + index * ${u}u + ${m}u] = getNaN();
  } else {
    let originY = points[pointsOffset + 3u * index + 1u];
    let originTime = points[pointsOffset + 3u * index + 2u];
    var numeratorPair = vec2f(0.0);
    var denominatorPair = vec2f(0.0);
    ${m===0?`var partialMinimum = 3.402823466e+38;
    var partialMaximum = -3.402823466e+38;
    for (var row = 0u; row < ${s}u && validParameters; row++) {
      let rowX = points[pointsOffset + 3u * row];
      if (!isFiniteBits(rowX)) { continue; }
      let distance = getGTWRDistance(
        vec3f(rowX, points[pointsOffset + 3u * row + 1u], points[pointsOffset + 3u * row + 2u]),
        vec3f(originX, originY, originTime), timeScale);
      if (!(getGTWRKernelWeight(distance, bandwidth, ${o.kernel===`bisquare`?`true`:`false`}) > 0.0)) { continue; }
      let partialValue = readPartial(row);
      let value = partialValue.x;
      partialMinimum = min(partialMinimum, value);
      partialMaximum = max(partialMaximum, value);
    }
    let partialAnchor = getRegressionResponseOrigin(partialMinimum, partialMaximum);`:`let partialAnchor = 0.0;`}
    for (var row = 0u; row < ${s}u && validParameters; row++) {
      let rowX = points[pointsOffset + 3u * row];
      if (!isFiniteBits(rowX)) { continue; }
      let distance = getGTWRDistance(
        vec3f(rowX, points[pointsOffset + 3u * row + 1u], points[pointsOffset + 3u * row + 2u]),
        vec3f(originX, originY, originTime), timeScale);
      let weight = getGTWRKernelWeight(distance, bandwidth, ${o.kernel===`bisquare`?`true`:`false`});
      if (!(weight > 0.0)) { continue; }
      ${m===0?`let design = 1.0;`:`let design = predictors[predictorsOffset + row * ${l}u + ${m-1}u];`}
      let partial = addRegressionPairs(readPartial(row), vec2f(-partialAnchor, 0.0));
      numeratorPair = addRegressionPairs(numeratorPair, multiplyRegressionPair(multiplyRegressionPair(partial, design), weight));
      denominatorPair = addRegressionPairs(denominatorPair, multiplyRegressionPair(multiplyRegressionPair(vec2f(design, 0.0), design), weight));
    }
    ${m===0?`let ownDesign = 1.0;`:`let ownDesign = predictors[predictorsOffset + index * ${l}u + ${m-1}u];`}
    let ownPartial = readPartial(index);
    let numerator = numeratorPair.x + numeratorPair.y;
    let denominator = denominatorPair.x + denominatorPair.y;
    let ok = validParameters && denominator > 0.0 && isFiniteBits(numerator) && isFiniteBits(denominator);
    var beta = vec2f(getNaN());
    var smoothed = vec2f(0.0);
    if (ok) {
      beta = addRegressionPairs(vec2f(partialAnchor, 0.0), divideRegressionPair(numeratorPair, denominatorPair));
      smoothed = multiplyRegressionPair(beta, ownDesign);
    }
    let error = addRegressionPairs(ownPartial, -smoothed);
    next[nextOffset + index * ${u}u + ${m}u] = smoothed.x;
    next[nextOffset + ${s*u}u + index * ${u}u + ${m}u] = smoothed.y;
    errorsOut[errorsOutOffset + 2u * index] = error.x;
    errorsOut[errorsOutOffset + 2u * index + 1u] = error.y;
    coefficients[coefficientsOffset + index * ${u}u + ${m}u] = beta.x + beta.y;
  }`}))}j.push(n(e,{id:`${a}-iteration-${t}-score`,operation:H,variant:`convergence-score`,invocationCount:1,bindings:[{name:`points`,view:v.points,type:`f32`,access:`read`},{name:`previous`,view:r,type:`f32`,access:`read`},{name:`next`,view:i,type:`f32`,access:`read`},{name:`scores`,view:c.scores,type:`f32`,access:`read_write`},{name:`iterationState`,view:O,type:`u32`,access:`read_write`}],declarations:`${w}`,body:`var count = 0.0;
  var change = 0.0;
  var total = 0.0;
  for (var row = 0u; row < ${s}u; row++) {
    if (!isFiniteBits(points[pointsOffset + 3u * row])) { continue; }
    count += 1.0;
    var sum = 0.0;
    for (var column = 0u; column < ${u}u; column++) {
      let value = next[nextOffset + row * ${u}u + column];
      let difference = value - previous[previousOffset + row * ${u}u + column];
      change += difference * difference;
      sum += value;
    }
    total += sum * sum;
  }
  let scoreIndex = iterationState[iterationStateOffset];
  scores[scoresOffset + scoreIndex] = sqrt(change / count / total);
  iterationState[iterationStateOffset] = scoreIndex + 1u;`}))}let M=x[o.iterationCount%2],N=E[o.iterationCount*u%2];return j.push(n(e,{id:`${a}-results`,operation:H,variant:`results`,invocationCount:s,bindings:[{name:`points`,view:v.points,type:`f32`,access:`read`},{name:`finalComponents`,view:M,type:`f32`,access:`read`},{name:`finalErrors`,view:N,type:`f32`,access:`read`},{name:`coefficients`,view:c.coefficients,type:`f32`,access:`read`},{name:`fitted`,view:c.fitted,type:`f32`,access:`read_write`},{name:`residuals`,view:c.residuals,type:`f32`,access:`read_write`},{name:`localStatus`,view:c.localStatus,type:`u32`,access:`read_write`}],declarations:`${w}\n${C}\n${T}`,body:`let included = isFiniteBits(points[pointsOffset + 3u * index]);
  var total = vec2f(0.0);
  var finite = true;
  for (var column = 0u; column < ${u}u; column++) {
    total = addRegressionPairs(total, vec2f(finalComponents[finalComponentsOffset + index * ${u}u + column], finalComponents[finalComponentsOffset + ${s*u}u + index * ${u}u + column]));
    finite = finite && isFiniteBits(coefficients[coefficientsOffset + index * ${u}u + column]);
  }
  fitted[fittedOffset + index] = select(getNaN(), total.x + total.y, included);
  residuals[residualsOffset + index] = select(getNaN(), finalErrors[finalErrorsOffset + 2u * index] + finalErrors[finalErrorsOffset + 2u * index + 1u], included);
  localStatus[localStatusOffset + index] = select(${U.EXCLUDED}u, select(${U.SINGULAR}u, ${U.OK}u, finite), included);`})),c.selectedParameters&&j.push(n(e,{id:`${a}-publish-selected`,operation:H,invocationCount:2+2*u,bindings:[{name:`selected`,view:_,type:`f32`,access:`read`},{name:`output`,view:c.selectedParameters,type:`f32`,access:`read_write`}],body:`output[outputOffset + index] = selected[selectedOffset + index];`})),j}},G=5,K=.3,q=[.5,2.5],J=.24,Y=[.06,.04,.4,.2],X=[-7,0],Z=[0,3.4],Q=O({parameters:B,caption:`Intercept (top) and slope (bottom) in four periods, each with its own bandwidth and its own color scale; bottom left: log score of each backfitting iteration; the response is simulated on real tract poverty shares with a slowly varying intercept, a sweeping slope and noise.`,createInputs:({random:e,world:t})=>L(e,t,{tileColumns:4,tileRows:2,periodsFillGrid:!1,bottomMargin:J}),build(e,t){let n=F(e,t),r=e.allocate(`parameters`,`float32`,6),i=e.allocate(`coefficients`,`float32`,t.rowCount*2),a=e.allocate(`scores`,`float32`,G);e.graph.add(new W({positions:n.positions.view,times:n.times.view,temporalContext:z,predictors:n.predictors.view,predictorCount:1,response:n.response.view,kernel:`gaussian`,iterationCount:G,parameters:r.view,output:{coefficients:i.view,fitted:e.allocate(`fitted`,`float32`,t.rowCount).view,residuals:e.allocate(`residuals`,`float32`,t.rowCount).view,localStatus:e.allocate(`local-status`,`uint32`,t.rowCount).view,scores:a.view}}));let o=e.allocate(`log-scores`,`float32`,G);return j(e,{id:`log-scores`,invocationCount:G,bindings:[{name:`scores`,buffer:a,access:`read`},{name:`values`,buffer:o,access:`read_write`}],body:`values[valuesOffset + index] = log(max(scores[scoresOffset + index], 1e-9)) / 2.302585;`}),{outputs:{logScores:o,backing:e.upload(`backing`,`float32`,new Float32Array(G).fill(1)),meshes:[I(e,t,0),I(e,t,1)],intercept:M(e,`intercept`,i,2,0,t.rowCount),slope:M(e,`slope`,i,2,1,t.rowCount),scores:a},update:e=>r.write(V({initial:{bandwidth:K,timeScale:e.timeScale},components:[{bandwidth:e.interceptBandwidth,timeScale:e.timeScale},{bandwidth:e.slopeBandwidth,timeScale:e.timeScale}]}))}},interaction:k(B,{kind:`pad`,hint:`slope and intercept bandwidth`,x:{parameter:`slopeBandwidth`,scale:`logarithmic`},y:{parameter:`interceptBandwidth`,scale:`logarithmic`},decorate:(e,t,{outputs:n,peek:r})=>{let i=r(n.scores),a=i?` · score ${i[4].toExponential(0)} after ${G}`:``;return{glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`slope h ${A(e.slopeBandwidth)} · intercept h ${A(e.interceptBandwidth)}${a}`}}}),draw:({inputs:e,outputs:t,theme:n})=>[...R(e,0,t.meshes[0],t.intercept,q),...R(e,1,t.meshes[1],t.slope,Z),{layer:`chart`,kind:`bars`,values:t.backing,range:[0,1],color:P(n,.12),rectangle:Y},{layer:`chart`,kind:`line`,values:t.logScores,range:X,color:N(n,.95),radius:1.6,rectangle:Y}]});export{Q as default};