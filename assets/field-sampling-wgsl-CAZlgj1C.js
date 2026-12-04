import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{u as t}from"./wgsl-kernel-nodes-fscJqtt3.js";import{N as n,_ as r,j as i,x as a}from"./gpu-contributor-utils-OuVhDNj4.js";import{p as o,r as s}from"./wgsl-common-BKrfDSni.js";import{n as c,t as l}from"./flow-raster-placement--EOQUyg6.js";import{t as u}from"./vector-field-sampling-KzXxZj8z.js";var d=`differentiable-field-sampling`,f=`flow-parameter-inverse`,p=Math.fround(1e-12),m=2**126,h=1e6,g=0xe8d4a51000,_=2**-50,v=Math.fround(1e-24),y=Math.fround(2*g**2);function b(e,t){let[n,r,i,o]=c(e,t,`fieldPlacement`),[s,u]=l(e,t.localOrigin);return a(e,`fieldPlacement local origin x`,n-s),a(e,`fieldPlacement local origin y`,r-u),a(e,`fieldPlacement absolute cell width`,Math.abs(i),p),a(e,`fieldPlacement absolute cell height`,Math.abs(o),p),Float32Array.of(n-s,r-u,i,o)}function x(e){return b(d,e)}function S(t){let n=f,r=b(n,t),{initialParameter:i,minimumParameter:o,maximumParameter:s}=t,c=t.lossTolerance??1e-5,l=t.minimumSensitivity??1e-12;for(let[e,t]of Object.entries({initialParameter:i,minimumParameter:o,maximumParameter:s}))a(n,e,t,-1e6,h);return e(n,Math.fround(o)<Math.fround(s),`minimumParameter must be less than maximumParameter in float32`),e(n,Math.fround(i)>=Math.fround(o)&&Math.fround(i)<=Math.fround(s),`initialParameter must be in [minimumParameter, maximumParameter] in float32`),a(n,`lossTolerance`,c,0,g),a(n,`minimumSensitivity`,l,v,y),Float32Array.of(...r,i,o,s,c,l)}var C=65535,w=2**24;function T(e,t,a,o){let s={id:e,contributor:`FlowSamplingInput`};r(e,`fieldWidth`,t.fieldWidth,1,C),r(e,`fieldHeight`,t.fieldHeight,1,C);let c=t.fieldWidth*t.fieldHeight;r(e,`fieldWidth * fieldHeight`,c,1,w),i(t.velocities,[`float32x2`],s,`velocities`),n(e,`velocities`,t.velocities,c),t.fieldValidity!==void 0&&(i(t.fieldValidity,[`uint32`],s,`fieldValidity`),n(e,`fieldValidity`,t.fieldValidity,c)),i(t.positions,[`float32x2`],s,`positions`),r(e,`positions.length`,t.positions.length,1,a),i(t.parameters,[`float32`],s,`parameters`),n(e,`parameters`,t.parameters,o)}function E(e){let{velocities:t,fieldValidity:n,positions:r,parameters:i}=e;return{velocities:t,fieldValidity:n,positions:r,parameters:i}}var D=`
${o}
fn isFinitePair(value: vec2f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y);
}
`,O=`
${D}
fn getFieldExtent() -> vec4f {
  return vec4f(parameters[parametersOffset], parameters[parametersOffset + 1u],
    parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
}

fn isValidFieldExtent(extent: vec4f) -> bool {
  return isFinitePair(extent.xy) && isFinitePair(extent.zw) &&
    all(abs(extent.zw) >= vec2f(${t(p)}));
}
`;function k(e,n,r){return`
${s}
${O}
${u(`velocities`,e,n)}

struct FieldFootprint {
  lowerFirst: vec2f,
  lowerSecond: vec2f,
  upperFirst: vec2f,
  upperSecond: vec2f,
  fraction: vec2f,
  interpolates: vec2<bool>,
  validity: bool,
}

fn isUsableFieldCorner(velocity: vec2f) -> bool {
  return isFinitePair(velocity) &&
    all(abs(velocity) <= vec2f(${t(m)}));
}

fn getFieldFootprint(centre: vec2f, indexDirection: vec2f) -> FieldFootprint {
  let lastCentre = vec2u(FIELD_WIDTH - 1u, FIELD_HEIGHT - 1u);
  let cell = clamp(centre, vec2f(0.0), vec2f(lastCentre));
  let ordinaryFirst = vec2u(cell);
  // On an exact knot, a negative index move enters the preceding patch. Subtract
  // only where a preceding patch exists; the first centre leads into the clamped strip.
  let preceding = vec2<bool>(
    indexDirection.x < 0.0 && ordinaryFirst.x > 0u && centre.x == f32(ordinaryFirst.x),
    indexDirection.y < 0.0 && ordinaryFirst.y > 0u && centre.y == f32(ordinaryFirst.y)
  );
  let first = ordinaryFirst - select(vec2u(0u), vec2u(1u), preceding);
  let second = min(first + vec2u(1u), lastCentre);
  let fraction = cell - vec2f(first);
  let interpolates = vec2<bool>(
    first.x < second.x && (centre.x > 0.0 || (centre.x == 0.0 && indexDirection.x >= 0.0)),
    first.y < second.y && (centre.y > 0.0 || (centre.y == 0.0 && indexDirection.y >= 0.0))
  );
  let lowerFirst = readFieldVelocity(first.x, first.y);
  let lowerSecond = readFieldVelocity(second.x, first.y);
  let upperFirst = readFieldVelocity(first.x, second.y);
  let upperSecond = readFieldVelocity(second.x, second.y);
  var valid = isUsableFieldCorner(lowerFirst) && isUsableFieldCorner(lowerSecond) &&
    isUsableFieldCorner(upperFirst) && isUsableFieldCorner(upperSecond);
  ${r?`
  let firstRow = fieldValidityOffset + first.y * FIELD_WIDTH;
  let secondRow = fieldValidityOffset + second.y * FIELD_WIDTH;
  valid = valid && fieldValidity[firstRow + first.x] != 0u &&
    fieldValidity[firstRow + second.x] != 0u && fieldValidity[secondRow + first.x] != 0u &&
    fieldValidity[secondRow + second.x] != 0u;`:``}
  return FieldFootprint(lowerFirst, lowerSecond, upperFirst, upperSecond, fraction, interpolates, valid);
}

fn getPositionDerivativeX(footprint: FieldFootprint, cellWidth: f32) -> vec2f {
  return ((footprint.lowerSecond - footprint.lowerFirst) * (1.0 - footprint.fraction.y) +
    (footprint.upperSecond - footprint.upperFirst) * footprint.fraction.y) / cellWidth;
}

fn getPositionDerivativeY(footprint: FieldFootprint, cellHeight: f32) -> vec2f {
  return ((footprint.upperFirst - footprint.lowerFirst) * (1.0 - footprint.fraction.x) +
    (footprint.upperSecond - footprint.lowerSecond) * footprint.fraction.x) / cellHeight;
}
`}var A=`
struct FieldSampleJacobian {
  velocity: vec2f,
  derivativeX: vec2f,
  derivativeY: vec2f,
  validity: u32,
}

fn invalidFieldSample() -> FieldSampleJacobian {
  let missing = vec2f(getNaN());
  return FieldSampleJacobian(missing, missing, missing, 0u);
}

fn sampleFieldWithJacobian(position: vec2f, extent: vec4f) -> FieldSampleJacobian {
  // Keep the value and interpolation order of the ordinary flow sampler.
  let forward = sampleField(position, extent);
  if (forward.z == 0.0 || !isFinitePair(forward.xy)) {
    return invalidFieldSample();
  }

  let centre = (position - extent.xy) / extent.zw - vec2f(0.5);
  // Zero selects the increasing-index patch at a knot, including the first centre.
  let footprint = getFieldFootprint(centre, vec2f(0.0));
  if (!footprint.validity) {
    return invalidFieldSample();
  }
  var derivativeX = vec2f(0.0);
  var derivativeY = vec2f(0.0);
  if (footprint.interpolates.x) {
    derivativeX = getPositionDerivativeX(footprint, extent.z);
  }
  if (footprint.interpolates.y) {
    derivativeY = getPositionDerivativeY(footprint, extent.w);
  }
  if (!isFinitePair(derivativeX) || !isFinitePair(derivativeY)) {
    return invalidFieldSample();
  }
  return FieldSampleJacobian(forward.xy, derivativeX, derivativeY, 1u);
}
`;export{E as a,f as c,y as d,v as f,S as h,k as i,g as l,x as m,A as n,T as o,_ as p,D as r,d as s,O as t,h as u};