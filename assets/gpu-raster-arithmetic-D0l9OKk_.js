import{l as e}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as t}from"./raster-storage-preflight-7PdhsIKy.js";import{a as n,i as r,o as i,r as a,s as o,t as s}from"./raster-algebra-input-BHpCKD9G.js";import{s as c}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as l}from"./raster-band-utils-CSuUYOxG.js";import{a as u,c as d,i as f,o as p,r as m,s as h}from"./raster-algebra-utils-Dg4-pR1C.js";var g=`GPURasterArithmetic`,_=class{id;props;constructor(e){this.id=e.id??`raster-arithmetic`,this.props=e;let{id:t}=this,{cellCount:n,output:r}=e;if(u(t,`cellCount`,n,0,4294967295),h(t,e.noDataValue),!e.a)throw Error(`${t} needs a`);if(i(t,`a`,e.a,e.grid,n),e.b&&i(t,`b`,e.b,e.grid,n),d(t,`mask`,e.mask,`uint32`,n),d(t,`parameters`,e.parameters,`float32`,8),!r?.values)throw Error(`${t} needs output.values`);d(t,`output.values`,r.values,`float32`,n),f(t,{"output.values":r.values},{...s(e.a,`a`),...s(e.b,`b`),mask:e.mask,parameters:e.parameters})}getCommandNodes(i){let s=this.props;o(i,this.id,[s.a,s.b],s.grid),t(i,this.id,[s.mask,s.parameters,...e(s.output)]);let{id:u,props:d}=this;p(u,i,[...r(d.a),...r(d.b),d.mask,d.parameters,d.output.values]);for(let e of[d.a,d.b])e&&n(e)&&l(u,i,e,[]);let f=a(i,`${u}-a`,d.a,d.grid),h=d.b?a(i,`${u}-b`,d.b,d.grid):void 0,_=[{name:`aValues`,view:f.values,type:`f32`,access:`read`},...d.b?[{name:`bValues`,view:h.values,type:`f32`,access:`read`}]:[],...d.mask?[{name:`mask`,view:d.mask,type:`u32`,access:`read`}]:[],{name:`params`,view:d.parameters,type:`f32`,access:`read`},{name:`valuesOut`,view:d.output.values,type:`f32`,access:`read_write`}];return[...f.nodes,...h?.nodes??[],c(i,{id:`${u}-evaluate`,operation:g,variant:`evaluate`,bindings:_,invocationCount:d.cellCount,declarations:`${m(d.noDataValue)}
fn getPower(base: f32, exponent: f32) -> f32 {
  if (base > 0.0) {
    return pow(base, exponent);
  }
  if (base == 0.0 && exponent > 0.0) {
    return 0.0;
  }
  return getNaN();
}`,body:`let operation = u32(params[paramsOffset]);
  let aRaw = aValues[aValuesOffset + index];
  let bRaw = ${d.b?`bValues[bValuesOffset + index]`:`params[paramsOffset + 5u]`};
  let isUnary = operation >= 16u;
  // The sentinel marks raster cells only; a constant second operand that equals it is a value.
  let bMissing = ${d.b?`${n(d.b)?`isNaNValue`:`isNoDataValue`}(bRaw)`:`isNaNValue(bRaw)`};
  let isDefined = !${n(d.a)?`isNaNValue`:`isNoDataValue`}(aRaw) && (isUnary || !bMissing)${d.mask?` && mask[maskOffset + index] != 0u`:``};
  let a = aRaw * params[paramsOffset + 1u] + params[paramsOffset + 2u];
  let b = bRaw * params[paramsOffset + 3u] + params[paramsOffset + 4u];
  let nan = getNaN();
  var result = nan;
  switch operation {
    case 0u: { result = a + b; }
    case 1u: { result = a - b; }
    case 2u: { result = a * b; }
    case 3u: { result = select(a / b, nan, b == 0.0); }
    case 4u: { result = min(a, b); }
    case 5u: { result = max(a, b); }
    case 6u: { result = getPower(a, b); }
    case 7u: { result = abs(a - b); }
    case 8u: {
      let total = a + b;
      result = select((a - b) / total, nan, total == 0.0);
    }
    case 16u: { result = abs(a); }
    case 17u: { result = select(sqrt(a), nan, a < 0.0); }
    case 18u: { result = select(log(a), nan, a <= 0.0); }
    case 19u: { result = exp(a); }
    case 20u: { result = floor(a); }
    case 21u: { result = ceil(a); }
    case 22u: { result = round(a); }
    default: { result = nan; }
  }
  if (isDefined && !isNaNValue(result)) {
    result = min(max(result, params[paramsOffset + 6u]), params[paramsOffset + 7u]);
  } else {
    result = nan;
  }
  valuesOut[valuesOutOffset + index] = result;`})]}};export{_ as t};