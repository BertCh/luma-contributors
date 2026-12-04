import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t}from"./construction-snapshot-DoJVhTks.js";import{D as n,N as r,j as i,v as a,w as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as s,n as c,r as l}from"./splat-composite-nodes-fbUvS-qP.js";import"./splat-limits-CvlJG0xx.js";import{r as u}from"./splat-scene-BBLMb_cA.js";var d=`gpu-splat-orthomosaic`,f=[`candidateOverflow`];function p(e={}){return m(d,e)}function m(e,t){let n=t.minimumAlpha??.00392156862745098,r=t.minimumOpacity??.00392156862745098;return s(e,`minimumAlpha`,n),s(e,`minimumOpacity`,r),Float32Array.of(n,r)}var h=`
fn encodeOrthomosaicSrgb(linear: vec3f) -> vec3f {
  return select(
    12.92 * linear,
    1.055 * pow(linear, vec3f(1.0 / 2.4)) - vec3f(0.055),
    linear > vec3f(0.0031308));
}`,g=class{id;estimatedCommandNodeCount;plan;unboundBaseColors;constructor(n){let s=t(n,[`id`,`frame`,`scene`,`parameters`,`minimumAlpha`,`minimumOpacity`,`premultiplied`,`packedColorTransfer`,`maximumTileSplats`,`output`]),c=s.id??d;this.id=c;let p=s.frame;e(c,p?.cameraKind===`orthographic`,`frame.cameraKind must be 'orthographic'; build the frame using getSplatNadirCamera`);let g=s.scene?.colors;e(c,g!=null,`scene.colors must be given`),i(g,[`float32x4`,`unorm8x4`],`${c} scene.colors`),r(c,`scene.colors`,g,p.rowCount),e(c,s.output!=null,`output must be given`);let{colors:_,packedColors:v,validity:y,status:b}=t(s.output,[`colors`,`packedColors`,`validity`,`status`]);u(c,b,f);let{candidateOverflow:x}=t(b,f);i(_,[`float32x4`],`${c} output.colors`),i(y,[`uint32`],`${c} output.validity`),v!==void 0&&i(v,[`uint32`],`${c} output.packedColors`),i(x,[`uint32`],`${c} output.status.candidateOverflow`);let S=s.premultiplied??!1;e(c,typeof S==`boolean`,`premultiplied must be boolean`);let C=s.packedColorTransfer??`linear`;e(c,C===`linear`||C===`srgb`,`packedColorTransfer must be 'linear' or 'srgb'`);let w=s.parameters,T;w===void 0?T=m(c,s):(i(w,[`float32`],`${c} parameters`),r(c,`parameters`,w,2));let E={colors:_,validity:y,...v?{packedColors:v}:{}};o(c,{"output.colors":_,"output.validity":y,"output.packedColors":v,"output.status.candidateOverflow":x},{"scene.colors":g});let D=p.rowCount>0&&p.sceneRows?.length>0;D||(this.unboundBaseColors=g);let O=!!v&&C===`srgb`;this.plan=l({id:c,operation:`GPUSplatOrthomosaic`,frame:p,parameters:w,initialParameterValues:T,includePreciseCompositing:!0,maximumTileSplats:s.maximumTileSplats,inputs:D?{baseColors:g}:void 0,outputs:E,candidateOverflow:x,declarations:O?h:void 0,initialize:`
var redSum = vec2f(0.0);
var greenSum = vec2f(0.0);
var blueSum = vec2f(0.0);`,visit:`
let rgb = readBaseColors(row).rgb;
let finite = vec3<bool>(isSplatFinite(rgb.r), isSplatFinite(rgb.g), isSplatFinite(rgb.b));
let weighted = weight * select(vec3f(0.0), rgb, finite);
addSplatCompensated(&redSum, getSplatRounded(weighted.r, roundingMask));
addSplatCompensated(&greenSum, getSplatRounded(weighted.g, roundingMask));
addSplatCompensated(&blueSum, getSplatRounded(weighted.b, roundingMask));`,finish:`
let minimumOpacity = readParameters(1u);
let valid = hasPositiveWeight && splatReachesOpacity(remainingTransparency, minimumOpacity, roundingMask);
var rgba = vec4f(0.0);
if (valid) {
  let rgbSum = vec3f(
    getSplatCompensated(redSum), getSplatCompensated(greenSum), getSplatCompensated(blueSum));
  ${S?`rgba = vec4f(rgbSum, opacity);`:`if (opacity > 0.0) { rgba = vec4f(rgbSum / opacity, opacity); }`}
}
writeColors(index, rgba);
writeValidity(index, select(0u, 1u, valid));
${v?`let linear = clamp(rgba.rgb, vec3f(0.0), vec3f(1.0));
writePackedColors(index, pack4x8unorm(vec4f(${O?`encodeOrthomosaicSrgb(linear)`:`linear`}, rgba.a)));`:``}`});for(let[e,t]of Object.entries(E))r(c,`output.${e}`,t,this.plan.invocationCount);this.estimatedCommandNodeCount=this.plan.estimatedCommandNodeCount,a(c,this.estimatedCommandNodeCount)}getCommandNodes(e){return this.unboundBaseColors&&n(this.id,e,[this.unboundBaseColors]),c(e,this.plan)}};export{p as n,g as t};