import{d as e,s as t}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as n,t as r}from"./sorted-segment-sums-CXGMYNg_.js";function i(e){let t=[],n=e;do n=Math.ceil(n/256),t.push(n);while(n>1);return t}function a(e,t){return[e*t*256,256]}function o(o,s){let{id:c,operation:l,rowCount:u,fieldCount:d,partials:f,gate:p}=s,m=i(u);return m.map((i,h)=>{let g=h===0,_=g?u:m[h-1],v=g?s.leafBindings:[e(`previous`,f[h-1])],[y,b]=a(i,d);return t(o,{id:`${c}-${h}`,operation:l,bindings:[...v,e(`nextPartials`,f[h],`read_write`)],declarations:r+(g?s.leafDeclarations:``),body:`
  if (workgroupIndex >= INVOCATION_COUNT / 256u) { return; }
  let field = workgroupIndex % ${d}u;
  let tile = workgroupIndex / ${d}u;
  let row = tile * 256u + localInvocationIndex;
  var partialSum = ${s.neutralValue};
  if (row < ${_}u) {
    partialSum = ${g?s.leafExpression:`previous[previousOffset + row * ${d}u + field]`};
  }
  ${n(s.reduction)}
  if (localInvocationIndex == 0u) {
    nextPartials[nextPartialsOffset + workgroupIndex] = partialSums[0];
  }
`,invocationCount:y,workgroupSize:b,guardIndex:!1,...p?p.dispatch.getGate(p.firstSlot+h):{}})})}function s(e){return`
fn getDesignValue(row: u32, column: u32) -> f32 {
  ${e?`if (column == 0u) { return 1.0; }
  return ${e};`:`return 1.0;`}
}
`}function c(e){return`
fn getLogOffset(row: u32) -> f32 {
  return ${e};
}
`}function l(e){return`
fn getLinearCombination(row: u32, start: u32) -> f32 {
  var result = ${e}[${e}Offset + start];
  for (var column = 1u; column < COEFFICIENT_COUNT; column++) {
    result += getDesignValue(row, column) * ${e}[${e}Offset + start + column];
  }
  return result;
}
`}var u=`
fn getPoissonInitialTerm(field: u32, response: f32, logOffset: f32) -> f32 {
  switch field {
    case 0u: { return response; }
    case 1u: { return exp(logOffset); }
    case 2u: { return 1.0; }
    default: { return 0.0; }
  }
}
`;function d(e){return`
fn getPoissonInformationTerm(row: u32, field: u32, residual: f32, weight: f32) -> f32 {
  if (field < COEFFICIENT_COUNT) {
    return getDesignValue(row, field) * residual;
  }
  var entry = field - COEFFICIENT_COUNT;
  for (var lowerRow = 0u; lowerRow < COEFFICIENT_COUNT; lowerRow++) {
    if (entry <= lowerRow) {
      let rowValue = getDesignValue(row, lowerRow);
      let columnValue = getDesignValue(row, entry);
      ${e?`let scale = sqrt(weight);
      return (scale * rowValue) * (scale * columnValue);`:`return weight * rowValue * columnValue;`}
    }
    entry -= lowerRow + 1u;
  }
  return 0.0;
}
`}export{c as a,o as c,l as i,s as n,a as o,d as r,i as s,u as t};