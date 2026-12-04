import{t as e}from"./classification-kernel-node-B6qbDy_U.js";import{_ as t,j as n,u as r,v as i,w as a}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as o}from"./construction-snapshot-DoJVhTks.js";import{r as s}from"./analysis-validation-error-CvcPbFHS.js";import{p as c}from"./wgsl-common-BKrfDSni.js";import{t as l}from"./float32-scale-down-wgsl-CdKr8KpA.js";import{i as u,n as d,r as f,t as p}from"./column-classification-rows-Bksf58W8.js";import{n as m}from"./define-run-CmSjKmXo.js";import{a as h}from"./pointer-overlay-BrluZLp7.js";import{t as g}from"./lightning-C0gvbE9a.js";import{Jm as _}from"./entry-preview-BpX85BBF.js";var v=`GPUScalarScale`,y={linear:0,sqrt:1,log:2,identity:3,point:4};function b(e,t=new Float32Array(4)){s(v,t.length>=4,`parameter target must hold at least 4 values`),s(v,Object.hasOwn(y,e.scale),`scale must be linear, sqrt, log, identity or point`);let n=e.domainCount;s(v,Number.isInteger(n)&&n>=0&&n<=256&&(e.scale===`point`||n===2),`domainCount must be an integer from 0 to 256, and exactly 2 unless scale is point`);let r=e.nullValue??0;return s(v,Number.isFinite(Math.fround(r)),`nullValue must be finite as float32`),s(v,!e.invert||e.scale===`identity`,`invert is accepted only for the identity scale`),t[0]=y[e.scale],t[1]=n,t[2]=r,t[3]=Number(e.invert??!1),t}var x=`
${c}
fn scalarTransform(value: f32, scale: u32) -> f32 {
  if (scale == 1u) {
    return select(sqrt(abs(value)), -sqrt(abs(value)), value < 0.0);
  }
  if (scale == 2u) {
    // For negative log domains d3 uses -log(-x); the sign cancels in normalization.
    return log(abs(value));
  }
  return value;
}
fn scalarInterpolate(first: f32, second: f32, position: f32) -> f32 {
  if (position == 0.0) { return first; }
  if (position == 1.0) { return second; }
  // Same convex interpolation convention as d3; unlike first+(second-first)*t this
  // remains finite for opposite large endpoints when the result is in range.
  return first * (1.0 - position) + second * position;
}
`,S=class{id;props;estimatedCommandNodeCount;mask;constructor(e){let c=o(e,[`id`,`values`,`mask`,`domain`,`range`,`parameters`,`maximumDomainCount`,`output`]),l=Object.freeze({...c,output:o(c.output,[`values`,`validity`])}),p=l.id??`scalar-scale`;s(p,!(`validity`in e),`input validity is unsupported (use mask)`),this.id=p,this.props=l,this.mask=l.mask,t(p,`maximumDomainCount`,l.maximumDomainCount,2,256),u(p,`values`,l.values,[`float32`,`uint32`]),n(l.domain,[`float32`],`${p} domain`),n(l.range,[`float32`],`${p} range`),n(l.parameters,[`float32`],`${p} parameters`),d(p,`output.values`,l.output.values,`float32`,l.values),s(p,l.domain.length>=l.maximumDomainCount,`domain must hold at least maximumDomainCount entries`),s(p,l.range.length>=2,`range must hold at least 2 entries`),s(p,l.parameters.length>=4,`parameters must hold at least 4 values`),s(p,l.output.values.length>=l.values.length,`output.values must hold at least one value per source row`),this.mask&&(u(p,`mask`,this.mask,[`uint32`],l.values),s(p,this.mask.length===l.values.length,`mask must hold exactly one entry per source row`)),l.output.validity&&(d(p,`output.validity`,l.output.validity,`uint32`,l.values),s(p,l.output.validity.length>=l.values.length,`output.validity must hold at least one value per source row`));let m=[l.output.values,l.output.validity];f(p,m),a(p,m,[l.values,this.mask,l.domain,l.range,l.parameters]),this.estimatedCommandNodeCount=r(l.values).filter(e=>e.length>0).length,i(p,this.estimatedCommandNodeCount)}getCommandNodes(t){let{props:n,id:i}=this;p(i,t,{values:n.values,mask:this.mask,domain:n.domain,range:n.range,parameters:n.parameters,"output.values":n.output.values,"output.validity":n.output.validity});let a=[],o=r(n.values);for(let n=0;n<o.length;n++){let s=o[n];if(s.length===0)continue;let c={...this.props,values:s,output:{values:r(this.props.output.values)[n],validity:this.props.output.validity?r(this.props.output.validity)[n]:void 0}},u=this.mask?r(this.mask)[n]:void 0,d=o.length===1?i:`${i}-chunk-${n}`,f=(e,t,n)=>({name:e,view:t,type:n,access:`read`});a.push(e(t,{id:`${d}-map`,operation:`GPUScalarScale`,variant:`finite-float32`,invocationCount:c.values.length,bindings:[f(`values`,c.values,c.values.format===`uint32`?`u32`:`f32`),...u?[f(`sourceMask`,u,`u32`)]:[],f(`domain`,c.domain,`f32`),f(`range`,c.range,`f32`),f(`parameters`,c.parameters,`f32`),{name:`outputValues`,view:c.output.values,type:`f32`,access:`read_write`},...c.output.validity?[{name:`outputValidity`,view:c.output.validity,type:`u32`,access:`read_write`}]:[]],declarations:`const MAXIMUM_DOMAIN_COUNT: u32 = ${c.maximumDomainCount}u;
${x}
${l}`,body:`let nullValue = parameters[parametersOffset + 2u];
  outputValues[outputValuesOffset + index] = select(0.0, nullValue, isFiniteValue(nullValue));
  ${c.output.validity?`outputValidity[outputValidityOffset + index] = 0u;`:``}
  ${u?`if (sourceMask[sourceMaskOffset + index] == 0u) { return; }`:``}
  let scaleParameter = parameters[parametersOffset];
  let domainCountParameter = parameters[parametersOffset + 1u];
  if (!isFiniteValue(scaleParameter) || !isFiniteValue(domainCountParameter) || !isFiniteValue(nullValue)) { return; }
  if (scaleParameter < 0.0 || scaleParameter > 4.0 || floor(scaleParameter) != scaleParameter || domainCountParameter < 0.0 || domainCountParameter > f32(MAXIMUM_DOMAIN_COUNT) || floor(domainCountParameter) != domainCountParameter) { return; }
  let invertParameter = parameters[parametersOffset + 3u];
  if (invertParameter != 0.0 && invertParameter != 1.0) { return; }
  if (invertParameter == 1.0 && scaleParameter != 3.0) { return; }
  let scale = u32(scaleParameter);
  let domainCount = u32(domainCountParameter);
  ${c.values.format===`uint32`?`if (scale != 4u || values[valuesOffset + index] > 16777216u) { return; }
  let value = f32(values[valuesOffset + index]);`:`let value = values[valuesOffset + index];`}
  if (!isFiniteValue(value)) { return; }
  var mapped: f32;
  if (scale == 4u) {
    if (domainCount == 0u) { return; }
    let firstRange = range[rangeOffset];
    let secondRange = range[rangeOffset + 1u];
    if (!isFiniteValue(firstRange) || !isFiniteValue(secondRange)) { return; }
    var categoryIndex = MAXIMUM_DOMAIN_COUNT;
    for (var candidate = 0u; candidate < domainCount; candidate++) {
      let category = domain[domainOffset + candidate];
      if (!isFiniteValue(category)) { return; }
      if (category == value && categoryIndex == MAXIMUM_DOMAIN_COUNT) { categoryIndex = candidate; }
    }
    if (categoryIndex == MAXIMUM_DOMAIN_COUNT) { return; }
    let position = select(0.5, f32(categoryIndex) / f32(max(domainCount - 1u, 1u)), domainCount > 1u);
    mapped = scalarInterpolate(firstRange, secondRange, position);
  } else {
    if (domainCount != 2u) { return; }
    let firstDomain = domain[domainOffset];
    let secondDomain = domain[domainOffset + 1u];
    if (!isFiniteValue(firstDomain) || !isFiniteValue(secondDomain)) { return; }
    if (scale == 2u && !((firstDomain > 0.0 && secondDomain > 0.0) || (firstDomain < 0.0 && secondDomain < 0.0))) { return; }
    if (scale == 3u && invertParameter == 0.0) {
      mapped = select(value, firstDomain, firstDomain == secondDomain);
    } else {
      let firstRange = select(range[rangeOffset], secondDomain, scale == 3u);
      let secondRange = select(range[rangeOffset + 1u], firstDomain, scale == 3u);
      if (!isFiniteValue(firstRange) || !isFiniteValue(secondRange)) { return; }
      if (firstDomain == secondDomain) {
        mapped = select(scalarInterpolate(firstRange, secondRange, 0.5), firstDomain, scale == 3u);
      } else {
        if (scale == 2u && ((value <= 0.0 && firstDomain > 0.0) || (value >= 0.0 && firstDomain < 0.0))) { return; }
        let first = scalarTransform(firstDomain, scale);
        let second = scalarTransform(secondDomain, scale);
        let transformed = scalarTransform(value, scale);
        if (!isFiniteValue(first) || !isFiniteValue(second) || !isFiniteValue(transformed) || first == second) { return; }
        // Normalize large magnitudes before dividing: hardware may flush the reciprocal of
        // a near-maximum f32 denominator to zero even when the quotient is ordinary finite.
        let magnitude = max(max(abs(first), abs(second)), abs(transformed));
        var shift = 0u;
        var scaledFirst = first;
        var scaledSecond = second;
        var scaledValue = transformed;
        if (bitcast<u32>(magnitude) > bitcast<u32>(1e19f)) {
          // Shift by 66 exactly so adjacent large endpoints stay distinct.
          shift = 66u;
          scaledFirst = scaleDownFloat32(first, shift);
          scaledSecond = scaleDownFloat32(second, shift);
          scaledValue = scaleDownFloat32(transformed, shift);
        }
        if (scaledFirst == scaledSecond) { return; }
        let position = (scaledValue - scaledFirst) / (scaledSecond - scaledFirst);
        if (!isFiniteValue(position)) { return; }
        if (scale == 3u) {
          // Keep both interpolation operands normalized too: GPU algebraic optimization may
          // form their difference, which overflows for opposite near-maximum f32 endpoints.
          mapped = scalarInterpolate(scaledSecond, scaledFirst, position);
          if (shift != 0u) {
            mapped = ldexp(mapped, i32(shift));
          }
        } else {
          mapped = scalarInterpolate(firstRange, secondRange, position);
        }
      }
    }
  }
  if (!isFiniteValue(mapped)) { return; }
  outputValues[outputValuesOffset + index] = mapped;
  ${c.output.validity?`outputValidity[outputValidityOffset + index] = 1u;`:``}`}))}return a}},C=1200,w=[`linear`,`sqrt`,`log`],T=[.08,.1,.94,.9],E=80,D=30,O=m({parameters:_,caption:`Measured flash energy in units of 10 fJ (x) and the scaled width (y).`,createInputs:({world:e})=>Float32Array.from(g(e,C).energy,e=>e/10),build(e,t){let n=e.upload(`values`,`float32`,t),r=e.allocate(`domain`,`float32`,2),i=e.allocate(`range`,`float32`,2),a=e.allocate(`parameters`,`float32`,4),o=e.allocate(`widths`,`float32`,C);return e.graph.add(new S({values:n.view,domain:r.view,range:i.view,parameters:a.view,maximumDomainCount:2,output:{values:o.view}})),{outputs:{input:n,widths:o},update:e=>{r.write(Float32Array.of(1,e.domainMaximum)),i.write(Float32Array.of(1,e.rangeMaximum)),a.write(b({scale:w[e.scale],domainCount:2}))}}},rebuildOn:[],interaction:h(_,{kind:`pad`,hint:`move the clamp knee`,x:`domainMaximum`,y:`rangeMaximum`,decorate:(e,t,{world:n})=>({glyphs:[{shape:`crosshair`,at:[(T[0]+e.domainMaximum/E*(T[2]-T[0]))*n.width,(T[1]+e.rangeMaximum/D*(T[3]-T[1]))*n.height],size:10}],readout:`${w[e.scale]} · domain 1-${e.domainMaximum} · range 1-${e.rangeMaximum}`})}),draw:({outputs:e})=>[{layer:`chart`,kind:`scatter`,context:!0,values:e.input,xValues:e.input,xRange:[0,E],radius:2,range:[0,D],rectangle:T},{layer:`chart`,kind:`scatter`,values:e.widths,xValues:e.input,xRange:[0,E],range:[0,D],rectangle:T,radius:7,color:[.2,.7,1,1]}]});export{O as default};