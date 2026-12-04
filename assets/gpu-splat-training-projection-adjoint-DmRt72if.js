import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{v as r}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as i,s as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as o}from"./wgsl-common-BKrfDSni.js";import{a as s,addTrainingProjection as c,allocateTrainingProjectionStatus as l,c as u,createTrainingProjectionInputs as d,i as f,n as p,o as m,r as h,s as g,t as _}from"./gpu-splat-training-projection-DQ-5ds28.js";import{n as v}from"./define-run-CmSjKmXo.js";import{a as y}from"./pointer-overlay-BrluZLp7.js";import{n as b,o as x}from"./text-fVlFSh6m.js";import{_r as S}from"./entry-preview-BpX85BBF.js";var C=`
${o}
override SPLAT_COUNT: u32;
const MAXIMUM_SPLATS: u32 = ${u}u;
const CAMERA_GRADIENT_WORDS: u32 = 10u;
const CAMERA_ROW_WORDS: u32 = 11u;
// Nine little-endian limbs in units of 2^-149. The magnitude of 256 terms bounded by
// 2^118 fits in bits 0–275, leaving room for the sign in a 288-bit sum.
const CAMERA_SUM_LIMBS: u32 = 9u;

fn addTrainingCameraTerm(sum: ptr<function, array<u32, CAMERA_SUM_LIMBS>>, term: f32) {
  let bits = bitcast<u32>(term);
  let biasedExponent = (bits >> 23u) & 255u;
  let mantissa = (bits & 0x7fffffu) | select(0u, 0x800000u, biasedExponent != 0u);
  if (mantissa == 0u) { return; }
  let shift = max(1u, biasedExponent) - 1u;
  let firstLimb = shift / 32u;
  let bit = shift % 32u;
  let low = mantissa << bit;
  let high = (mantissa >> 1u) >> (31u - bit);
  let negative = (bits >> 31u) != 0u;
  var carry = select(0u, 1u, negative);
  for (var limb = firstLimb; limb < CAMERA_SUM_LIMBS; limb++) {
    let magnitude = select(0u, low, limb == firstLimb) | select(0u, high, limb == firstLimb + 1u);
    let addend = select(magnitude, ~magnitude, negative);
    let previous = (*sum)[limb];
    let partial = previous + addend;
    let total = partial + carry;
    carry = select(0u, 1u, partial < previous || total < partial);
    (*sum)[limb] = total;
  }
}

fn decodeTrainingCameraSum(sum: ptr<function, array<u32, CAMERA_SUM_LIMBS>>) -> f32 {
  let sign = (*sum)[CAMERA_SUM_LIMBS - 1u] & 0x80000000u;
  if (sign != 0u) {
    var carry = 1u;
    for (var limb = 0u; limb < CAMERA_SUM_LIMBS; limb++) {
      let inverted = ~(*sum)[limb];
      let magnitude = inverted + carry;
      carry = select(0u, 1u, magnitude < inverted);
      (*sum)[limb] = magnitude;
    }
  }
  var leading = 0u;
  for (var limb = 0u; limb < CAMERA_SUM_LIMBS; limb++) {
    let word = (*sum)[limb];
    if (word != 0u) { leading = limb * 32u + firstLeadingBit(word); }
  }
  if (leading <= 23u) { return bitcast<f32>(sign | (*sum)[0]); }
  let discarded = leading - 23u;
  let firstLimb = discarded / 32u;
  let bit = discarded % 32u;
  // leading <= 275, so firstLimb <= 7 and the next limb always exists.
  let significand = ((*sum)[firstLimb] >> bit) | (((*sum)[firstLimb + 1u] << 1u) << (31u - bit));
  let guardPosition = discarded - 1u;
  let guardLimb = guardPosition / 32u;
  let guardMask = 1u << (guardPosition % 32u);
  let hasGuard = ((*sum)[guardLimb] & guardMask) != 0u;
  var sticky = ((*sum)[guardLimb] & (guardMask - 1u)) != 0u;
  for (var limb = 0u; limb < CAMERA_SUM_LIMBS; limb++) {
    sticky = sticky || (limb < guardLimb && (*sum)[limb] != 0u);
  }
  let increment = select(0u, 1u, hasGuard && (sticky || (significand & 1u) != 0u));
  let rounded = ((leading - 22u) << 23u) + (significand - 0x800000u) + increment;
  return bitcast<f32>(sign | rounded);
}`,w=`
  var sum: array<u32, CAMERA_SUM_LIMBS>;
  var rejected = 0u;
  for (var row = 0u; row < MAXIMUM_SPLATS; row++) {
    if (row >= SPLAT_COUNT) { break; }
    let rowWord = cameraPartialsOffset + row * CAMERA_ROW_WORDS;
    rejected += u32(cameraPartials[rowWord + CAMERA_GRADIENT_WORDS]);
    addTrainingCameraTerm(&sum, cameraPartials[rowWord + index]);
  }
  let completeResult = rejected == 0u;
  if (index == 0u) {
    complete[completeOffset] = select(0u, 1u, completeResult);
    publishedInvalidCount[publishedInvalidCountOffset] = rejected;
    approximation[approximationOffset] = 1u;
  }
  cameraGradients[cameraGradientsOffset + index] = select(getNaN(), decodeTrainingCameraSum(&sum), completeResult);
`,T=`GPUSplatTrainingProjectionAdjoint`,E=10,D=class{id;output;spatialContext;estimatedCommandNodeCount=2;props;bindings;splatCount;constructor(t){let i=n(t,[`id`,`positions`,`covariances`,`camera`,`spatialContext`,`projectionValidity`,`projectedGradients`,`depthAdjoints`,`output`]),a=i.id??`gpu-splat-training-projection-adjoint`;this.id=a;let{splatCount:o,spatialContext:c}=s(a,i),{positions:l,covariances:u,camera:d,projectionValidity:p,projectedGradients:m,depthAdjoints:g}=i;f(a,`projectionValidity`,p,`uint32`,o),f(a,`projectedGradients`,m,`float32`,o*9),g!==void 0&&f(a,`depthAdjoints`,g,`float32`,o),e(a,i.output!=null,`output must be given`);let v=n(i.output,[`gradients`,`cameraGradients`,`status`]),{gradients:y,cameraGradients:b}=v,x=_(a,v.status);f(a,`output.gradients`,y,`float32`,o*9),f(a,`output.cameraGradients`,b,`float32`,E),this.bindings=h(a,{positions:l,covariances:u,camera:d,projectionValidity:p,projectedGradients:m,depthAdjoints:g},{"output.gradients":y},x,{"output.cameraGradients":b}),r(a,this.estimatedCommandNodeCount),this.props=i,this.output=Object.freeze({...v,status:x}),this.splatCount=o,this.spatialContext=c}getCommandNodes(e){let{id:n,props:r,output:o,splatCount:s}=this;p(e,n,this.bindings,r.depthAdjoints?8:7,s,!0);let c=t(e,`${n}-camera-rows`,`float32`,s*(E+1)),l=i;return[a(e,{id:`${n}-differentiate`,operation:T,variant:`perspective-adjoint`,invocationCount:s,bindings:[l(`positions`,r.positions),l(`covariances`,r.covariances),l(`camera`,r.camera),l(`projectionValidity`,r.projectionValidity),l(`projectedGradients`,r.projectedGradients),...r.depthAdjoints?[l(`depthAdjoints`,r.depthAdjoints)]:[],l(`gradients`,o.gradients,`read_write`),l(`cameraPartials`,c,`read_write`)],declarations:m,body:g(!!r.depthAdjoints)}),a(e,{id:`${n}-publish`,operation:T,variant:`camera-sum`,invocationCount:E,constants:{SPLAT_COUNT:s},bindings:[l(`cameraPartials`,c),l(`cameraGradients`,o.cameraGradients,`read_write`),l(`complete`,o.status.complete,`read_write`),l(`publishedInvalidCount`,o.status.invalidCount,`read_write`),l(`approximation`,o.status.approximation,`read_write`)],declarations:C,body:w})]}},O=[.13,.25,.95,.91],k=[-24,24],A=[`Rx`,`Ry`,`Rz`,`Tx`,`Ty`,`Tz`,`fx`,`fy`,`cx`,`cy`],j=v({parameters:S,caption:`Camera derivatives of a fixed illustrative screen-space and depth loss. R is rotation and T is translation.`,createInputs:d,build(e,t,n){let{scene:r,splatCount:i,validity:a,update:o}=c(e,t,n),s=e.upload(`screen-adjoints`,`float32`,Float32Array.of(0,0,0,0,-.34,.12,-.019,.031,.028,0,0,0,0,.21,-.31,.045,-.022,.011)),u=e.upload(`depth-adjoints`,`float32`,Float32Array.of(-.47,.73)),d=e.allocate(`scene-gradients`,`float32`,i*9),f=e.allocate(`camera-gradients`,`float32`,10),p=e.upload(`camera-term-positions`,`float32`,Float32Array.from(A,(e,t)=>(t+.5)/A.length));return e.graph.add(new D({...r,projectionValidity:a.view,projectedGradients:s.view,depthAdjoints:u.view,output:{gradients:d.view,cameraGradients:f.view,status:l(e,`adjoint`)}})),{outputs:{cameraGradients:f,cameraTermPositions:p},update:o}},interaction:y(S,{kind:`pad`,hint:`adjust focal lengths`,x:`focalLengthX`,y:`focalLengthY`,decorate({focalLengthX:e,focalLengthY:t},n,{outputs:r,peek:i}){let a=i(r.cameraGradients),o=`fx ${e} · fy ${t} px`;return{glyphs:[{shape:`crosshair`,at:[n.x,n.y]}],readout:a?`${o} · Tx ${a[3].toFixed(2)}`:o}}}),draw:({outputs:e,world:t})=>{let n=b({rectangle:x(t,O),x:{categories:A},y:{range:k},references:[{value:0}]});return[{layer:`text`,...n.grid,context:!0},{layer:`chart`,kind:`scatter`,values:e.cameraGradients,xValues:e.cameraTermPositions,radius:4.5,rectangle:O,range:k,ramp:`diverging`},{layer:`text`,labels:n.labels,rules:n.rules}]}});export{j as default};