import{d as e}from"./construction-snapshot-DoJVhTks.js";import{n as t}from"./gpu-raster-convolution-C0g3KI2C.js";import{i as n}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as r,s as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as a}from"./wgsl-common-BKrfDSni.js";var o=`
${a}
fn missingValue() -> f32 {
  var missingBits = 0x7fc00000u;
  return bitcast<f32>(missingBits);
}
`,s=`
fn interpolate(first: f32, second: f32, ratio: f32) -> f32 {
  if (ratio == 0.0) { return first; }
  if (!isFiniteValue(first) || !isFiniteValue(second)) { return missingValue(); }
  return mix(first, second, ratio);
}

fn sampleDenseImage(position: vec2<f32>, dimensions: vec2<u32>, movingBand: bool) -> f32 {
  let maximum = dimensions - vec2<u32>(1u);
  let bounded = clamp(position, vec2<f32>(0.0), vec2<f32>(maximum));
  let lower = vec2<u32>(floor(bounded));
  let upper = min(lower + vec2<u32>(1u), maximum);
  let ratio = fract(bounded);
  let upperRow = interpolate(
    denseImageValue(lower.y * dimensions.x + lower.x, movingBand),
    denseImageValue(lower.y * dimensions.x + upper.x, movingBand), ratio.x);
  if (ratio.y == 0.0) { return upperRow; }
  let lowerRow = interpolate(
    denseImageValue(upper.y * dimensions.x + lower.x, movingBand),
    denseImageValue(upper.y * dimensions.x + upper.x, movingBand), ratio.x);
  return interpolate(upperRow, lowerRow, ratio.y);
}
`,c=`
struct RegistrationGradientStencil {
  neighbors: vec4<f32>,
  span: vec2<f32>,
}

fn getRegistrationGradientStencil(position: vec2<i32>, dimensions: vec2<i32>)
    -> RegistrationGradientStencil {
  let before = max(position - vec2<i32>(1), vec2<i32>(0));
  let after = min(position + vec2<i32>(1), dimensions - vec2<i32>(1));
  let top = readGradientCell(vec2<i32>(position.x, before.y));
  let bottom = readGradientCell(vec2<i32>(position.x, after.y));
  let left = readGradientCell(vec2<i32>(before.x, position.y));
  let right = readGradientCell(vec2<i32>(after.x, position.y));
  return RegistrationGradientStencil(vec4<f32>(top, bottom, left, right), vec2<f32>(after - before));
}

fn isRegistrationGradientValid(stencil: RegistrationGradientStencil) -> bool {
  let values = stencil.neighbors;
  return isFiniteValue(values.x) && isFiniteValue(values.y) &&
    isFiniteValue(values.z) && isFiniteValue(values.w);
}

fn getRegistrationGradient(stencil: RegistrationGradientStencil, scale: f32) -> vec2<f32> {
  let values = stencil.neighbors;
  return vec2<f32>((values.w * scale - values.z * scale) / stencil.span.x,
    (values.y * scale - values.x * scale) / stencil.span.y);
}
`,l=2/3;function u(a,c,u,d,f){let p=[],m=g(`reference`),h=g(`moving`);return p.push(i(a,{id:`${c}-decimate`,operation:u,invocationCount:f.cellCount,bindings:[r(`reference`,m.blurred),r(`moving`,h.blurred),r(`coarseReference`,m.band.storage.values,`read_write`),r(`coarseMoving`,h.band.storage.values,`read_write`)],declarations:o+s+`
override WIDTH: u32;
override HEIGHT: u32;
override FINER_WIDTH: u32;
override FINER_HEIGHT: u32;

fn denseImageValue(index: u32, movingBand: bool) -> f32 {
  if (movingBand) { return moving[movingOffset + index]; }
  return reference[referenceOffset + index];
}
`,constants:{WIDTH:f.width,HEIGHT:f.height,FINER_WIDTH:d.width,FINER_HEIGHT:d.height},body:`let fineSize = vec2<u32>(FINER_WIDTH, FINER_HEIGHT);
      let coarsePosition = vec2<f32>(f32(index % WIDTH), f32(index / WIDTH));
      let ratio = vec2<f32>(fineSize) / vec2<f32>(f32(WIDTH), f32(HEIGHT));
      let finePosition = (coarsePosition + vec2<f32>(0.5)) * ratio - vec2<f32>(0.5);
      coarseReference[coarseReferenceOffset + index] = sampleDenseImage(finePosition, fineSize, false);
      coarseMoving[coarseMovingOffset + index] = sampleDenseImage(finePosition, fineSize, true);`})),{level:{...f,reference:m.band,moving:h.band},nodes:p};function g(r){let i=`${c}-${r}`,o=e(a,`${i}-blurred`,`float32`,d.cellCount),s=e(a,`${i}-blurred-validity`,`uint32`,d.cellCount),u=new t({id:`${i}-gaussian`,width:d.width,height:d.height,input:d[r],output:o,outputValidity:s,radius:3,sigma:l,borderMode:`reflect`,noDataPolicy:`ignore-renormalize`});return p.push(...n(a,()=>u.addToGraph(a))),{band:{id:i,format:`float32`,storage:{kind:`buffer`,values:e(a,`${i}-values`,`float32`,f.cellCount)}},blurred:o}}}export{s as i,o as n,c as r,u as t};