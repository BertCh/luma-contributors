import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t}from"./construction-snapshot-DoJVhTks.js";import{a as n}from"./graph-chunk-dispatch-DLy3DHz3.js";import{D as r,N as i,_ as a,j as o,v as s,w as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as l,s as u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as d,n as f,r as p}from"./splat-composite-nodes-fbUvS-qP.js";import{i as m}from"./splat-frame-port-TZgT9z1c.js";import{i as h}from"./splat-limits-CvlJG0xx.js";import{t as g}from"./splat-weighted-sum-wgsl-C3sv_Iuv.js";import{r as ee}from"./splat-scene-BBLMb_cA.js";import{n as _}from"./define-run-CmSjKmXo.js";import{r as v}from"./text-fVlFSh6m.js";import{i as y,l as b,n as x,r as S,s as C,t as w}from"./graph-k_NDdRny.js";import{i as T,n as E,r as D}from"./scene-B2czsKer.js";import{fr as O}from"./entry-preview-BpX85BBF.js";var k=`
${g}

fn addSplatAttributeValue(
  accumulator: ptr<function, SplatWeightedAccumulator>, value: f32, weight: f32, roundingMask: u32
) {
  if (!(*accumulator).extreme && abs(value) <= SPLAT_WEIGHTED_ORDINARY_MAXIMUM) {
    // Keep the legacy multiply-add expression for an ordinary component.
    addSplatCompensated(&(*accumulator).sum, value * weight);
    (*accumulator).minimum = min((*accumulator).minimum, value);
    (*accumulator).maximum = max((*accumulator).maximum, value);
  } else {
    *accumulator = addSplatExtremeWeightedValue(*accumulator, value, value * weight, roundingMask);
  }
}

fn getSplatAttributeResult(
  accumulator: SplatWeightedAccumulator, divisor: f32, normalize: bool, roundingMask: u32
) -> f32 {
  if (!accumulator.extreme) {
    let value = getSplatCompensated(accumulator.sum) / divisor;
    if (normalize) { return clamp(value, accumulator.minimum, accumulator.maximum); }
    return value;
  }
  let numerator = getSplatWeightedNumerator(accumulator, divisor, roundingMask);
  let result = numerator.x / divisor;
  if (normalize) {
    let mean = roundSplatWeightedQuotient(accumulator, numerator.x, divisor, result);
    if (numerator.y == 1.0) {
      return clamp(mean, accumulator.minimum, accumulator.maximum);
    }
    return restoreSplatWeightedMean(accumulator, mean, numerator.y);
  }
  // Mark an unrepresentable premultiplied sum so the raster can set its existing validity bit.
  if (numerator.y != 1.0 && abs(result) > 0x1.fffffep110f) {
    var nonfiniteWord = 0x7fc00000u;
    return bitcast<f32>(nonfiniteWord);
  }
  return result * numerator.y;
}
`,A=`gpu-splat-attribute-raster`,j=[`float32`,`float32x2`,`float32x3`,`float32x4`],M=[`candidateOverflow`],N=4;function P(e={}){let t=e.minimumAlpha??.00392156862745098,n=e.minimumOpacity??.00392156862745098;return d(A,`minimumAlpha`,t),d(A,`minimumOpacity`,n),new Float32Array([t,n])}var F=class{id;estimatedCommandNodeCount;primaryPlan;semanticPlan;semanticGather;valueValidityBindings;attributeInputs;constructor(n){let{id:r=A,frame:u,scene:f,attribute:g,components:_=1,normalization:v=`opacity`,minimumAlpha:y,minimumOpacity:b=h,maximumTileSplats:x,parameters:S,output:C}=t(n,[`id`,`frame`,`scene`,`attribute`,`components`,`normalization`,`minimumAlpha`,`minimumOpacity`,`maximumTileSplats`,`parameters`,`output`]);this.id=r,e(r,u!=null,`frame must be given`);let w=t(u,[`cameraKind`,`width`,`height`,`tileSize`,`rowCount`,`cameraParameters`,`records`,`tileOffsets`,`sceneRows`,`status`]),T={...w,status:m(r,w.status)};e(r,C!=null,`output must be given`);let{values:E,valueValidity:D,dominantRows:O,dominantSemanticIds:P,semanticWeight:F,validity:I,status:L}=t(C,[`values`,`valueValidity`,`dominantRows`,`dominantSemanticIds`,`semanticWeight`,`validity`,`status`]);ee(r,L,M);let{candidateOverflow:R}=t(L,M);a(r,`components`,_,1,N,`MAXIMUM_ATTRIBUTE_COMPONENTS`),e(r,v===`opacity`||v===`none`,`normalization must be 'opacity' or 'none'`),e(r,!!g==!!E,`attribute and output.values must be supplied together`),e(r,!D||!!E,`output.valueValidity requires output.values`),e(r,!!(E||O||P),`output must include values, dominantRows or dominantSemanticIds`),e(r,!F||!!P,`output.semanticWeight requires output.dominantSemanticIds`);let z=f?.semanticIds;this.attributeInputs=[g,z],e(r,!P||!!z,`scene.semanticIds must be given for output.dominantSemanticIds`);let B;if(S)o(S,[`float32`],`${r} parameters`),i(r,`parameters`,S,2);else{let e=y??.00392156862745098;d(r,`minimumAlpha`,e),d(r,`minimumOpacity`,b),B=new Float32Array([e,b])}let V=j[_-1];g&&o(g,[V],`${r} attribute`),z&&o(z,[`uint32`],`${r} scene.semanticIds`),E&&o(E,[V],`${r} output.values`),D&&o(D,[`uint32`],`${r} output.valueValidity`),o(I,[`uint32`],`${r} output.validity`),O&&o(O,[`uint32`],`${r} output.dominantRows`),P&&o(P,[`uint32`],`${r} output.dominantSemanticIds`),F&&o(F,[`float32`],`${r} output.semanticWeight`);let H={validity:I,...E?{values:E}:{},...O?{dominantRows:O}:P?{dominantSemanticIds:P}:{}},U={...D?{valueValidity:D}:{},...O&&P?{dominantSemanticIds:P}:{},...F?{semanticWeight:F}:{}};c(r,{"output.values":E,"output.valueValidity":D,"output.validity":I,"output.dominantRows":O,"output.dominantSemanticIds":P,"output.semanticWeight":F,"output.status.candidateOverflow":R},{attribute:g,"scene.semanticIds":z});let W=T.rowCount>0&&T.sceneRows?.length>0,G=g&&!!E,K=O?`DominantRows`:`DominantSemanticIds`,q=!!(O||P),te=T.cameraKind===`slice`?`abs(depth)`:`depth`,J=_===1?`f32`:`vec${_}f`,Y=Array.from({length:_},(e,t)=>t),X=v===`opacity`,ne=X?`attributeWeight`:`1.0`,Z=Y.map(e=>`getSplatAttributeResult(attributeSum${e}, ${ne}, ${X}, roundingMask)`),re=Y.map(e=>{let t=_===1?`value`:`value[${e}u]`;return`addSplatAttributeValue(&${`attributeSum${e}`}, ${t}, weight, roundingMask);`}),Q=e=>_===1?`isSplatFinite(${e})`:Array.from({length:_},(t,n)=>`isSplatFinite(${e}[${n}u])`).join(` && `),$={operation:`GPUSplatAttributeRaster`,frame:T,parameters:S,initialParameterValues:B,maximumTileSplats:x,includePreciseCompositing:!0,candidateOverflow:R};this.primaryPlan=p({...$,id:r,inputs:g&&W?{attributeValues:g}:void 0,outputs:H,additionalOutputs:U,declarations:G?k:void 0,initialize:[G?`${Y.map(e=>`var attributeSum${e} = createSplatWeightedAccumulator();`).join(`
`)}
var attributeWeights = vec2f(0.0);
var skippedAttribute = false;`:``,q?`var bestWeight = vec2f(0.0);
var bestDepth = 0.0;
var bestRow = 0xffffffffu;`:``].join(`
`),visit:[`let positiveWeight = isSplatWeightGreater(visitWeight, vec2f(0.0));`,G?`if (positiveWeight) {
  let value = readAttributeValues(row);
  if (${Q(`value`)}) {
    ${re.join(`
    `)}
    addSplatCompensated(&attributeWeights, weight);
  } else {
    skippedAttribute = true;
  }
}`:``,q?`let depthKey = ${te};
if (positiveWeight && (isSplatWeightGreater(visitWeight, bestWeight) ||
    (all(visitWeight == bestWeight) && (depthKey < bestDepth || (depthKey == bestDepth && row < bestRow))))) {
  bestWeight = visitWeight;
  bestDepth = depthKey;
  bestRow = row;
}`:``].join(`
`),finish:`
let minimumOpacity = readParameters(1u);
let valid = hasPositiveWeight &&
  splatReachesOpacity(remainingTransparency, minimumOpacity, roundingMask);
var validityWord = select(0u, 1u, valid);
${G?`
var result = ${J}(0.0);
if (valid) {
  validityWord |= select(0u, 2u, skippedAttribute);
  let attributeWeight = getSplatCompensated(attributeWeights);
  if (attributeWeight >= 0x1p-126f) {
    let value = ${_===1?Z[0]:`${J}(${Z.join(`, `)})`};
    if (${Q(`value`)}) {
      result = value;
    } else {
      validityWord |= 4u;
    }
  } else {
    validityWord |= 8u;
  }
}
writeValues(index, result);`:``}
${q?`write${K}(index, select(0xffffffffu, bestRow, valid));`:``}
writeValidity(index, validityWord);`});let ie=this.primaryPlan.invocationCount;g&&i(r,`attribute`,g,T.rowCount),z&&i(r,`scene.semanticIds`,z,T.rowCount);for(let[e,t]of Object.entries({...H,...U}))i(r,`output.${e}`,t,ie);if(D&&(this.valueValidityBindings=[l(`validity`,I),l(`valueValidity`,D,`read_write`)]),P&&z){if(F&&W)this.semanticPlan=p({...$,id:`${r}-semantic-weight`,inputs:{semanticIds:z,...O?{dominantRows:O}:{}},outputs:{dominantSemanticIds:P,semanticWeight:F},initialize:`
let winner = read${K}(index);
var semanticId = 0xffffffffu;
if (winner != 0xffffffffu) { semanticId = readSemanticIds(winner); }
var totalWeights = vec2f(0.0);
var classWeights = vec2f(0.0);`,visit:`
addSplatCompensated(&totalWeights, weight);
if (semanticId != 0xffffffffu && readSemanticIds(row) == semanticId) {
  addSplatCompensated(&classWeights, weight);
}`,finish:`
var confidence = 0.0;
let totalWeight = getSplatCompensated(totalWeights);
if (totalWeight >= 0x1p-126f) { confidence = getSplatCompensated(classWeights) / totalWeight; }
writeDominantSemanticIds(index, semanticId);
writeSemanticWeight(index, confidence);`});else{let e=[{name:`classRaster`,view:P,type:`u32`,access:`read_write`}];W&&(e.push({name:`classes`,view:z,type:`u32`,access:`read`}),O&&e.push({name:`rowRaster`,view:O,type:`u32`,access:`read`})),F&&e.push({name:`confidence`,view:F,type:`f32`,access:`read_write`}),this.semanticGather={bindings:e,body:`
var semanticId = 0xffffffffu;
${W?`
let winner = ${O?`rowRaster[rowRasterOffset + index]`:`classRaster[classRasterOffset + index]`};
if (winner != 0xffffffffu) { semanticId = classes[classesOffset + winner]; }`:``}
classRaster[classRasterOffset + index] = semanticId;
${F?`confidence[confidenceOffset + index] = 0.0;`:``}`}}}this.estimatedCommandNodeCount=this.primaryPlan.estimatedCommandNodeCount+(this.semanticPlan?.estimatedCommandNodeCount??Number(!!this.semanticGather))+Number(!!this.valueValidityBindings),s(r,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,primaryPlan:i,semanticPlan:a,semanticGather:o,valueValidityBindings:s}=this;r(t,e,this.attributeInputs),n(e,t,Object.fromEntries([...o?.bindings??[],...s??[]].map(({name:e,view:t})=>[e,t])));let c=f(e,i);return a&&c.push(...f(e,a)),o&&c.push(u(e,{id:`${t}-semantic-lookup`,operation:`GPUSplatAttributeRaster`,invocationCount:i.invocationCount,...o})),s&&c.push(u(e,{id:`${t}-value-validity`,operation:`GPUSplatAttributeRaster`,invocationCount:i.invocationCount,bindings:s,body:`
let validityWord = validity[validityOffset + index];
valueValidity[valueValidityOffset + index] = select(0u, 1u,
  (validityWord & 13u) == 1u);`})),c}},I=v({entries:D.map((e,t)=>({label:e,swatch:E[t]}))}),L=_({parameters:O,caption:`Synthetic mountain survey in color or by dominant class. Move the pointer to orbit.`,createInputs:({aspect:e})=>({data:T(e),size:y(e),orbit:{...w}}),build(e,t){let{data:n,size:r}=t,{scene:i}=b(e,n),a=x(e,{id:`frame`,scene:i,cameraKind:`perspective`,pairsPerRow:8,...r}),o=r.width*r.height,s=e.upload(`attribute-settings`,`float32`,P()),c=e.allocate(`blended-colors`,`float32x4`,o),l=e.allocate(`dominant-classes`,`uint32`,o),u=e.allocate(`attribute-validity`,`uint32`,o),d=S(e,`attribute`,[`candidateOverflow`]);return e.graph.add(new F({frame:a.port,scene:{semanticIds:i.semanticIds},attribute:i.colors,components:4,normalization:`none`,parameters:s.view,output:{values:c.view,dominantSemanticIds:l.view,validity:u.view,status:d.views}})),{outputs:{colors:c,semanticIds:l,...d.buffers},update(e){a.writeCamera(C(n,r,t.orbit)),s.write(P({minimumAlpha:e.minimumAlpha,minimumOpacity:e.minimumOpacity}))}}},interaction:{kind:`aim`,hint:`fly the camera`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,peek:r}){let i=w.bearing+(e.unitX-.5)*150,a=w.elevation+(.5-e.unitY)*36,o=i!==t.orbit.bearing||a!==t.orbit.elevation;t.orbit={bearing:i,elevation:a};let s=r(n.candidateOverflow)?.[0]?` (overflow)`:``;return{rerun:o,glyphs:[{shape:`crosshair`,at:[e.x,e.y],size:6}],readout:`bearing ${Math.round(i)}°${s} · elevation ${Math.round(a)}°`}}},draw:({inputs:e,outputs:t,values:n})=>{let r={columns:e.size.width,rows:e.size.height};return n.output===1?[{layer:`raster`,values:t.semanticIds,...r,ramp:`categorical`,range:[0,D.length-1],categories:E},{layer:`text`,...I}]:[{layer:`image`,colors:t.colors,...r}]}});export{L as default};