import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{c as t,d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{n as i,t as a}from"./flow-raster-placement--EOQUyg6.js";import{C as o,D as s,N as c,O as l,_ as u,j as d,k as f,x as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{C as m,s as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as g}from"./wgsl-common-BKrfDSni.js";import{t as _}from"./vector-field-sampling-KzXxZj8z.js";import{s as v,t as y,u as b}from"./geospatial-utils-BHOd-mMG.js";import{a as ee,t as x}from"./projection-shader-DJElmfLv.js";import{t as te}from"./web-mercator-B0kaE2A1.js";import{b as ne}from"./spatial-context-DmS4L1rK.js";import{f as S}from"./raster-band-utils-CSuUYOxG.js";var C=new Float32Array(1),w=new Uint32Array(C.buffer);function T(e,t){return e===0?t?2**-149:-(2**-149):(C[0]=e,w[0]+=e>0===t?1:-1,C[0])}function E(e){let t=e.inverse?e.radius*Math.PI:Math.PI,n=e.inverse?t:Math.atan(Math.sinh(Math.PI));return[-t,-n,t,n]}function re(e,t){if(e.arithmetic!==`float32`||!(e.radius>0)||!Number.isFinite(Math.fround(e.radius*Math.PI))||Math.fround(e.radius)===0)throw Error(`Web Mercator requires explicit float32 arithmetic and a finite positive radius`);return`{
    if (compare_fp64(value.xy, PROGRAM_scalar(${t+2}u)) < 0 ||
        compare_fp64(value.zw, PROGRAM_scalar(${t+4}u)) < 0 ||
        compare_fp64(value.xy, PROGRAM_scalar(${t+6}u)) > 0 ||
        compare_fp64(value.zw, PROGRAM_scalar(${t+8}u)) > 0) { return invalid; }
    let radius = PROGRAM_scalar(${t}u).x;
    let coordinates = vec2f(value.x + value.y, value.z + value.w);
    let ordinate = ${e.inverse?`coordinates.y / radius`:`coordinates.y`};
    var transformed: f32;
    if (abs(ordinate) < 0.01) {
      // Odd fifth-order expansion avoids cancellation in implementations of asinh/sinh near zero.
      // The first omitted term is below Float32 rounding throughout this interval.
      let squared = ordinate * ordinate;
      transformed = ordinate * (1.0 + squared * (${e.inverse?`-`:``}1.0 / 6.0 + squared / 24.0));
    } else {
      transformed = ${e.inverse?`atan(sinh(ordinate))`:`sign(ordinate) * asinh(tan(abs(ordinate)))`};
    }
    let projected = ${e.inverse?`vec2f(coordinates.x / radius, transformed)`:`vec2f(coordinates.x * radius, transformed * radius)`};
    value = vec4f(projected.x, 0.0, projected.y, 0.0);
  }`}var ie=[[-2,2/3,4/3,-82/45,32/45,4642/4725],[5/3,-16/15,-13/9,904/315,-1522/945],[-26/15,34/21,8/5,-12686/2835],[1237/630,-12/5,-24832/14175],[-734/315,109598/31185],[444337/155925]],D=[[2,-2/3,-2,116/45,26/45,-2854/675],[7/3,-8/5,-227/45,2704/315,2323/945],[56/15,-136/35,-1262/105,73814/2835],[4279/630,-332/35,-399572/14175],[4174/315,-144838/6237],[601676/22275]],O=[[1/2,-2/3,5/16,41/180,-127/288,7891/37800],[13/48,-3/5,557/1440,281/630,-1983433/1935360],[61/240,-103/140,15061/26880,167603/181440],[49561/161280,-179/168,6601661/7257600],[34729/80640,-3418889/1995840],[212378941/319334400]],ae=[[-1/2,2/3,-37/96,1/360,81/512,-96199/604800],[-1/48,-1/15,437/1440,-46/105,1118711/3870720],[-17/480,37/840,209/4480,-5569/90720],[-4397/161280,11/504,830251/7257600],[-4583/161280,108847/3991680],[-20648693/638668800]],k=[-Math.PI/15,-85*Math.PI/180,Math.PI/15,85*Math.PI/180];function A(e){let{semiMajorAxis:t,semiMinorAxis:n,scaleFactor:r,latitudeOrigin:i}=e;if(e.arithmetic!==`float32`||![t,n,r,i].every(Number.isFinite)||!(t>0&&n>=.99*t&&n<=t&&r>0)||Math.abs(i)>k[3])throw Error(`unsupported Transverse Mercator parameters`);let a=(1-n/t)/(1+n/t),o=a*a,s=t/(1+a)*(1+o/4+o**2/64+o**3/256)*r;if(!Number.isFinite(Math.fround(s*Math.PI))||Math.fround(s)<2**-126)throw Error(`Transverse Mercator scale must fit the normal Float32 range`);let c=M(ie,a),l=M(O,a);return[s,s*N(N(i,c),l),...e.inverse?M(D,a):c,...e.inverse?M(ae,a):l]}function j(e){if(!e.inverse)return[...k];let[t,n]=A(e);return[-.3*t,-Math.PI/2*t-n,.3*t,Math.PI/2*t-n]}function M(e,t){return e.map((e,n)=>e.reduceRight((e,n)=>e*t+n,0)*t**(n+1))}function N(e,t){return e+t.reduce((t,n,r)=>t+n*Math.sin(2*(r+1)*e),0)}var oe=`
fn PROGRAM_transverseSin(value: f32) -> f32 {
  if (abs(value) < 0.01) {
    let squared = value * value;
    return value * (1.0 + squared * (-1.0 / 6.0 + squared / 120.0));
  }
  return sin(value);
}
fn PROGRAM_transverseTan(value: f32) -> f32 {
  if (abs(value) < 0.01) {
    let squared = value * value;
    return value * (1.0 + squared * (1.0 / 3.0 + 2.0 * squared / 15.0));
  }
  return tan(value);
}
fn PROGRAM_transverseAtan2(numerator: f32, denominator: f32) -> f32 {
  if (denominator > 0.0 && abs(numerator) < 0.01 * denominator) {
    let ratio = numerator / denominator;
    let squared = ratio * ratio;
    return ratio * (1.0 + squared * (-1.0 / 3.0 + squared / 5.0));
  }
  return atan2(numerator, denominator);
}
fn PROGRAM_transverseSinh(value: f32) -> f32 {
  if (abs(value) < 0.01) {
    let squared = value * value;
    return value * (1.0 + squared * (1.0 / 6.0 + squared / 120.0));
  }
  return sinh(value);
}
fn PROGRAM_transverseAsinh(value: f32) -> f32 {
  if (abs(value) < 0.01) {
    let squared = value * value;
    return value * (1.0 + squared * (-1.0 / 6.0 + 3.0 * squared / 40.0));
  }
  return sign(value) * asinh(abs(value));
}`;function se(e,t){return`{
    if (compare_fp64(value.xy, PROGRAM_scalar(${t+28}u)) < 0 ||
        compare_fp64(value.zw, PROGRAM_scalar(${t+30}u)) < 0 ||
        compare_fp64(value.xy, PROGRAM_scalar(${t+32}u)) > 0 ||
        compare_fp64(value.zw, PROGRAM_scalar(${t+34}u)) > 0) { return invalid; }
    let scale = PROGRAM_scalar(${t}u).x;
    let origin = PROGRAM_scalar(${t+2}u).x;
    let coordinates = vec2f(value.x + value.y, value.z + value.w);
    ${e.inverse?`let sphericalNorthing = (coordinates.y + origin) / scale;
    let sphericalEasting = coordinates.x / scale;`:`var conformalLatitude = coordinates.y;
    for (var index = 0u; index < 6u; index++) {
      conformalLatitude += PROGRAM_scalar(${t+4}u + 2u * index).x * PROGRAM_transverseSin(2.0 * f32(index + 1u) * coordinates.y);
    }
    let tangent = PROGRAM_transverseTan(conformalLatitude);
    let cosine = cos(coordinates.x);
    let sphericalNorthing = PROGRAM_transverseAtan2(tangent, cosine);
    let sphericalEasting = PROGRAM_transverseAsinh(PROGRAM_transverseSin(coordinates.x) / sqrt(tangent * tangent + cosine * cosine));`}
    var northing = sphericalNorthing;
    var easting = sphericalEasting;
    for (var index = 0u; index < 6u; index++) {
      let harmonic = 2.0 * f32(index + 1u);
      let coefficient = PROGRAM_scalar(${t+16}u + 2u * index).x;
      northing += coefficient * PROGRAM_transverseSin(harmonic * sphericalNorthing) * cosh(harmonic * sphericalEasting);
      easting += coefficient * cos(harmonic * sphericalNorthing) * PROGRAM_transverseSinh(harmonic * sphericalEasting);
    }
    ${e.inverse?`let hyperbolic = PROGRAM_transverseSinh(easting);
    let cosine = cos(northing);
    let longitude = PROGRAM_transverseAtan2(hyperbolic, cosine);
    let conformalLatitude = PROGRAM_transverseAtan2(PROGRAM_transverseSin(northing), sqrt(hyperbolic * hyperbolic + cosine * cosine));
    var latitude = conformalLatitude;
    for (var index = 0u; index < 6u; index++) {
      latitude += PROGRAM_scalar(${t+4}u + 2u * index).x * PROGRAM_transverseSin(2.0 * f32(index + 1u) * conformalLatitude);
    }
    value = vec4f(longitude, 0.0, latitude, 0.0);
    if (compare_fp64(value.xy, PROGRAM_scalar(${t+36}u)) < 0 ||
        compare_fp64(value.zw, PROGRAM_scalar(${t+38}u)) < 0 ||
        compare_fp64(value.xy, PROGRAM_scalar(${t+40}u)) > 0 ||
        compare_fp64(value.zw, PROGRAM_scalar(${t+42}u)) > 0) { return invalid; }`:`value = vec4f(scale * easting, 0.0, scale * northing - origin, 0.0);`}
  }`}var P=[-Math.PI/2,-80*Math.PI/180,Math.PI/2,80*Math.PI/180],F=2**-20;function I(e){let{semiMajorAxis:t,semiMinorAxis:n,latitudeOrigin:r,firstStandardParallel:i,secondStandardParallel:a}=e,o=e.type===`lambert-conformal-conic`?e.scaleFactor:1;if(e.arithmetic!==`float32`||![t,n,r,i,a,o].every(Number.isFinite)||!(t>0&&n>=.99*t&&n<=t&&o>0)||[r,i,a].some(e=>Math.abs(e)>P[3])||i!==a&&Math.abs(i-a)<1e-7)throw Error(`unsupported conic parameters`);let s=1-(n/t)**2,c=Math.cos(i)/Math.sqrt(1-s*Math.sin(i)**2),l=Math.cos(a)/Math.sqrt(1-s*Math.sin(a)**2),u=i===a?Math.sin(i):e.type===`lambert-conformal-conic`?Math.log(c/l)/(R(i,s)-R(a,s)):(c**2-l**2)/(z(a,s)-z(i,s));if(!Number.isFinite(u)||Math.abs(u)<.05||Math.abs(u)>=1)throw Error(`conic exponent is outside the bounded native branch`);let d=e.type===`lambert-conformal-conic`?c/(u*Math.exp(u*R(i,s))):c**2+u*z(i,s),f=t=>e.type===`lambert-conformal-conic`?d*Math.exp(u*R(t,s)):Math.sqrt(d-u*z(t,s))/u,p=t*o,m=p*f(r),h=[f(P[1])**2,f(P[3])**2],g=Math.max(...h),_=[p,s,u,d,m,Math.min(...h)*(1+F),g*(1-F),Math.tan(Math.abs(u)*P[2])*(1-F)];if(Math.fround(p)<2**-126||![..._,Math.abs(m)+p*Math.sqrt(g)].every(e=>Number.isFinite(Math.fround(e))))throw Error(`conic parameters must fit the normal Float32 range`);return _}function L(e){if(!e.inverse)return[...P];let[t,,,,n,,r]=I(e),i=t*Math.sqrt(r);return[-i,n-i,i,n+i]}function R(e,t){let n=Math.sqrt(t);return-Math.asinh(Math.tan(e))+n*Math.atanh(n*Math.sin(e))}function z(e,t){let n=Math.sin(e),r=Math.sqrt(t);return r?(1-t)*(n/(1-t*n*n)+Math.atanh(r*n)/r):2*n}var B=`
fn PROGRAM_conicSin(value: f32) -> f32 {
  if (abs(value) < 0.01) {
    let squared = value * value;
    return value * (1.0 + squared * (-1.0 / 6.0 + squared / 120.0));
  }
  return sin(value);
}
fn PROGRAM_conicAtan2(numerator: f32, denominator: f32) -> f32 {
  if (denominator > 0.0 && abs(numerator) < 0.01 * denominator) {
    let ratio = numerator / denominator;
    let squared = ratio * ratio;
    return ratio * (1.0 + squared * (-1.0 / 3.0 + squared / 5.0));
  }
  return atan2(numerator, denominator);
}
fn PROGRAM_conicAtanhRatio(squared: f32) -> f32 {
  return 1.0 + squared * (1.0 / 3.0 + squared * (1.0 / 5.0 + squared * (1.0 / 7.0 + squared / 9.0)));
}
fn PROGRAM_conicLogT(latitude: f32, eccentricitySquared: f32) -> f32 {
  var spherical: f32;
  if (abs(latitude) < 0.01) {
    let squared = latitude * latitude;
    spherical = latitude * (1.0 + squared * (1.0 / 6.0 + squared / 24.0));
  } else {
    spherical = sign(latitude) * asinh(tan(abs(latitude)));
  }
  let sine = PROGRAM_conicSin(latitude);
  return -spherical + eccentricitySquared * sine * PROGRAM_conicAtanhRatio(eccentricitySquared * sine * sine);
}
fn PROGRAM_conicQ(latitude: f32, eccentricitySquared: f32) -> f32 {
  let sine = PROGRAM_conicSin(latitude);
  let squared = eccentricitySquared * sine * sine;
  return (1.0 - eccentricitySquared) * sine * (1.0 / (1.0 - squared) + PROGRAM_conicAtanhRatio(squared));
}`;function V(e,t){let n=e.type===`lambert-conformal-conic`;return`{
    if (compare_fp64(value.xy, PROGRAM_scalar(${t+16}u)) < 0 ||
        compare_fp64(value.zw, PROGRAM_scalar(${t+18}u)) < 0 ||
        compare_fp64(value.xy, PROGRAM_scalar(${t+20}u)) > 0 ||
        compare_fp64(value.zw, PROGRAM_scalar(${t+22}u)) > 0) { return invalid; }
    let scale = PROGRAM_scalar(${t}u).x;
    let eccentricitySquared = PROGRAM_scalar(${t+2}u).x;
    let exponent = PROGRAM_scalar(${t+4}u).x;
    let constant = PROGRAM_scalar(${t+6}u).x;
    ${e.inverse?`
    let direction = sign(exponent);
    let eastingPair = mul_fp64(div_fp64(value.xy, PROGRAM_scalar(${t}u)), vec2f(direction, 0.0));
    let northingPair = mul_fp64(div_fp64(sub_fp64(PROGRAM_scalar(${t+8}u), value.zw), PROGRAM_scalar(${t}u)), vec2f(direction, 0.0));
    let squaredPair = sum_fp64(mul_fp64(eastingPair, eastingPair), mul_fp64(northingPair, northingPair));
    let absoluteEasting = select(eastingPair, -eastingPair, compare_fp64(eastingPair, vec2f(0.0)) < 0);
    if (compare_fp64(squaredPair, PROGRAM_scalar(${t+10}u)) < 0 ||
        compare_fp64(squaredPair, PROGRAM_scalar(${t+12}u)) > 0 ||
        compare_fp64(northingPair, vec2f(0.0)) <= 0 ||
        compare_fp64(absoluteEasting, mul_fp64(northingPair, PROGRAM_scalar(${t+14}u))) > 0) { return invalid; }
    let easting = eastingPair.x + eastingPair.y;
    let northing = northingPair.x + northingPair.y;
    let radius = direction * sqrt(easting * easting + northing * northing);
    let longitude = PROGRAM_conicAtan2(easting, northing) / exponent;
    let inverseValue = ${n?`log(radius / constant) / exponent`:`(constant - exponent * exponent * radius * radius) / exponent`};
    var latitude = ${n?`1.5707963267948966 - 2.0 * atan(exp(inverseValue))`:`asin(clamp(inverseValue * 0.5, -1.0, 1.0))`};
    for (var iteration = 0u; iteration < 8u; iteration++) {
      let sine = PROGRAM_conicSin(latitude);
      let denominator = 1.0 - eccentricitySquared * sine * sine;
      latitude += ${n?`(PROGRAM_conicLogT(latitude, eccentricitySquared) - inverseValue) * cos(latitude) * denominator / (1.0 - eccentricitySquared)`:`(inverseValue - PROGRAM_conicQ(latitude, eccentricitySquared)) * denominator * denominator / (2.0 * (1.0 - eccentricitySquared) * cos(latitude))`};
    }
    value = vec4f(longitude, 0.0, latitude, 0.0);
    if (compare_fp64(value.xy, PROGRAM_scalar(${t+24}u)) < 0 ||
        compare_fp64(value.zw, PROGRAM_scalar(${t+26}u)) < 0 ||
        compare_fp64(value.xy, PROGRAM_scalar(${t+28}u)) > 0 ||
        compare_fp64(value.zw, PROGRAM_scalar(${t+30}u)) > 0) { return invalid; }
    `:`
    let coordinates = vec2f(value.x + value.y, value.z + value.w);
    let radius = ${n?`scale * constant * exp(exponent * PROGRAM_conicLogT(coordinates.y, eccentricitySquared))`:`scale * sqrt(constant - exponent * PROGRAM_conicQ(coordinates.y, eccentricitySquared)) / exponent`};
    let angle = exponent * coordinates.x;
    let northing = sub_fp64(PROGRAM_scalar(${t+8}u), vec2f(radius * cos(angle), 0.0));
    value = vec4f(radius * PROGRAM_conicSin(angle), 0.0, northing);
    `}
  }`}var H=1024;function U(e){let[t,n]=e.interval,r=n-t,i=e.seamTolerance===void 0?r*2**-32:e.seamTolerance;if(![t,n,r,i].every(Number.isFinite)||r<2**-80||r>2**100||Math.max(Math.abs(t),Math.abs(n))>H*r||i<r*2**-32||i>=r/2)throw Error(`unsupported longitude interval or seam tolerance`);return{minimum:t,maximum:n,period:r,seamTolerance:i,inputBounds:[t-H*r,-Number.MAX_VALUE,n+H*r,Number.MAX_VALUE]}}function W(e){return`{
    let minimum = PROGRAM_scalar(${e}u);
    let period = PROGRAM_scalar(${e+2}u);
    let seamTolerance = PROGRAM_scalar(${e+4}u);
    if (compare_fp64(value.xy, PROGRAM_scalar(${e+6}u)) < 0 ||
        compare_fp64(value.xy, PROGRAM_scalar(${e+10}u)) > 0) { return invalid; }
    let relative = sub_fp64(value.xy, minimum);
    let quotient = div_fp64(relative, period);
    // The Float32 integer estimate may be one turn off near a boundary; correct in double-single.
    let turns = floor(quotient.x);
    var reduced = sub_fp64(relative, mul_fp64(vec2f(turns, 0.0), period));
    if (compare_fp64(reduced, vec2f(0.0)) < 0) { reduced = sum_fp64(reduced, period); }
    if (compare_fp64(reduced, period) >= 0) { reduced = sub_fp64(reduced, period); }
    if (compare_fp64(reduced, seamTolerance) <= 0 ||
        compare_fp64(sub_fp64(period, reduced), seamTolerance) <= 0) { return invalid; }
    value = vec4f(sum_fp64(minimum, reduced), value.zw);
  }`}function G(e,t=`float32x2`){let n=0,r=!1,i=e.operations.map((e,t)=>{let i=1,a=null,o=!0;switch(e.type){case`longitude-wrap`:a=Object.freeze(U(e).inputBounds),i=null,o=!1,n!==0&&(n=null);break;case`axis`:break;case`unit`:i=Math.abs(e.inverse?1/e.factor:e.factor);break;case`affine`:i=Math.max(...e.scale.map(t=>Math.abs(e.inverse?1/t:t)));break;case`web-mercator`:case`transverse-mercator`:case`lambert-conformal-conic`:case`albers-equal-area`:i=null,a=Object.freeze(e.type===`web-mercator`?E(e):e.type===`transverse-mercator`?j(e):L(e)),n!==0&&(n=null);break;case`adaptive`:i=null,a=Object.freeze([...e.plan.bounds]),o=!!e.inversePlan,n=r?null:e.plan.doubleSingleMaxError,r=!0}return i!==null&&n!==null&&(n*=i),n!==null&&!Number.isFinite(n)&&(n=null),Object.freeze({index:t,operation:e.type,arithmetic:e.type===`web-mercator`||e.type===`transverse-mercator`||e.type===`lambert-conformal-conic`||e.type===`albers-equal-area`?`float32`:`double-single`,inputDimensions:2,outputDimensions:2,inputBounds:a,invertible:o,...e.type===`adaptive`?{patchDomain:Object.freeze({kind:e.plan.strictDomains?`patch-union`:`rectangle`,patchCount:e.plan.patches.length,routing:e.plan.routingIndex?`indexed`:`scan`})}:{},...e.type===`longitude-wrap`?{longitudeWrap:Object.freeze({interval:Object.freeze([e.interval[0],e.interval[1]]),seamTolerance:U(e).seamTolerance,seamValidity:`invalid`})}:{},errorAmplification:i,approximationError:K(n,r)})});return Object.freeze({inputDimensions:2,outputDimensions:2,inputFormat:t,inputEncoding:t===`uint32x4`?`binary64`:t===`float32x4`?`double-single`:`float32`,arithmetic:i.some(e=>e.arithmetic===`float32`)?`mixed`:`double-single`,outputPrecision:e.precision,outputFrame:e.precision===`local-f32`?`origin-relative`:`absolute`,validity:`upstream-and-finite-and-stage-domain`,invertible:i.every(e=>e.invertible),approximationError:K(n,r),stages:Object.freeze(i)})}function K(e,t){return Object.freeze({kind:e===null?`unknown`:t?`sampled-estimate`:`none`,maximum:e,guaranteed:!1})}var ce=class{precision;inputFormat;destinationOrigin;metadata;parameterWords;shaderSource;constructor(e,t=`float32x2`){this.precision=e.precision,this.inputFormat=t,this.destinationOrigin=[...e.destinationOrigin??[0,0]];let n=ue(e,t);this.parameterWords=n.parameters,this.shaderSource=n.source,this.metadata=G(e,t)}packParameters(){return this.parameterWords.slice()}getShader(e={}){let t=e.namespace??`projection`,n=e.parameterOffset??0;if(!/^[A-Za-z][A-Za-z0-9_]*$/.test(t)||t.includes(`__`))throw Error(`projection namespace must be a simple identifier`);if(!Number.isSafeInteger(n)||n<0||n+this.parameterWords.length>4294967296)throw Error(`projection parameter offset must be a uint32 word offset`);let{device:r}=e,i=e.fp64Arithmetic??(r?b(r):`integer`),a=`projection_${t}`;return{source:this.shaderSource.replace(/PROGRAM|PARAMETER_OFFSET/g,e=>e===`PROGRAM`?a:`${n}u`),modules:[r||i===`classic`?m:y],defines:i===`classic`?v(r?.info.gpu??`unknown`):{LUMA_FP64_INTEGER_ARITHMETIC:!0},entryPoint:`${a}_project`,bindingName:`${a}_parameters`,inputType:this.inputFormat===`uint32x4`?`vec4u`:this.inputFormat===`float32x4`?`vec4f`:`vec2f`,outputType:this.precision===`double-single`?`vec4f`:`vec2f`}}isCompatible(e){return this.shaderSource===e.shaderSource&&this.parameterWords.length===e.parameterWords.length}};function q(e,t={}){return new ce(e,t.inputFormat)}function le(e,t={}){return{precision:e.precision,destinationOrigin:t.destinationOrigin??[0,0],operations:[...e.operations].reverse().map(e=>{switch(e.type){case`longitude-wrap`:throw Error(`longitude normalization discards turns and has no automatic inverse`);case`axis`:return{...e,order:[...e.order]};case`unit`:return{...e,inverse:!e.inverse};case`affine`:case`web-mercator`:case`transverse-mercator`:case`lambert-conformal-conic`:case`albers-equal-area`:return{...e,inverse:!e.inverse};case`adaptive`:if(!e.inversePlan)throw Error(`adaptive inversion requires an inverse projection plan`);return{type:`adaptive`,plan:e.inversePlan,inversePlan:e.plan}}})}}function ue(e,t){if(![`local-f32`,`double-single`].includes(e.precision)||![`float32x2`,`float32x4`,`uint32x4`].includes(t))throw Error(`unsupported projection precision or input format`);let n=[],r=e=>{let t=Math.fround(e),r=Math.fround(e-t);if(!Number.isFinite(e)||!Number.isFinite(t)||e!==0&&t===0)throw Error(`projection parameters must fit the double-single exponent range`);n.push(...new Uint32Array(Float32Array.of(t,r).buffer))},i=e=>{for(let[t,r]of e.entries()){let e=Math.fround(r),i=Math.fround(r-e),a=e+i;(t<2&&a<r||t>=2&&a>r)&&(i=T(i,t<2)),n.push(...new Uint32Array(Float32Array.of(e,i).buffer))}};for(let t of e.destinationOrigin??[0,0])r(t);let a=[],o=[];for(let[s,c]of e.operations.entries()){let e=n.length,l=e=>`PROGRAM_scalar(${e}u)`;switch(c.type){case`longitude-wrap`:{let{minimum:t,period:n,seamTolerance:a,inputBounds:s}=U(c);for(let e of[t,n,a])r(e);i([s[0],0,s[2],0]),o.push(W(e));break}case`axis`:if(!(c.order[0]===0&&c.order[1]===1||c.order[0]===1&&c.order[1]===0))throw Error(`projection axes must be a permutation`);o.push(`value = ${c.order[0]===0?`value`:`value.zwxy`};`);break;case`unit`:case`affine`:{let t=c.type===`unit`?[c.factor,c.factor]:c.scale,n=c.type===`unit`?[0,0]:c.offset;if(t.some(e=>e===0))throw Error(`projection scale must be invertible`);for(let e of[...t,...n])r(e);let i=(t,n)=>c.inverse?`div_fp64(sub_fp64(${t}, ${l(e+4+n*2)}), ${l(e+n*2)})`:`sum_fp64(mul_fp64(${t}, ${l(e+n*2)}), ${l(e+4+n*2)})`;o.push(`value = vec4f(${i(`value.xy`,0)}, ${i(`value.zw`,1)});`);break}case`web-mercator`:o.push(re(c,e)),r(c.radius),i(E(c));break;case`transverse-mercator`:for(let e of A(c))r(e);i(j(c)),i(k),a.includes(`
fn PROGRAM_transverseSin(value: f32) -> f32 {
  if (abs(value) < 0.01) {
    let squared = value * value;
    return value * (1.0 + squared * (-1.0 / 6.0 + squared / 120.0));
  }
  return sin(value);
}
fn PROGRAM_transverseTan(value: f32) -> f32 {
  if (abs(value) < 0.01) {
    let squared = value * value;
    return value * (1.0 + squared * (1.0 / 3.0 + 2.0 * squared / 15.0));
  }
  return tan(value);
}
fn PROGRAM_transverseAtan2(numerator: f32, denominator: f32) -> f32 {
  if (denominator > 0.0 && abs(numerator) < 0.01 * denominator) {
    let ratio = numerator / denominator;
    let squared = ratio * ratio;
    return ratio * (1.0 + squared * (-1.0 / 3.0 + squared / 5.0));
  }
  return atan2(numerator, denominator);
}
fn PROGRAM_transverseSinh(value: f32) -> f32 {
  if (abs(value) < 0.01) {
    let squared = value * value;
    return value * (1.0 + squared * (1.0 / 6.0 + squared / 120.0));
  }
  return sinh(value);
}
fn PROGRAM_transverseAsinh(value: f32) -> f32 {
  if (abs(value) < 0.01) {
    let squared = value * value;
    return value * (1.0 + squared * (-1.0 / 6.0 + 3.0 * squared / 40.0));
  }
  return sign(value) * asinh(abs(value));
}`)||a.push(oe),o.push(se(c,e));break;case`lambert-conformal-conic`:case`albers-equal-area`:for(let e of I(c))r(e);i(L(c)),i(P),a.includes(`
fn PROGRAM_conicSin(value: f32) -> f32 {
  if (abs(value) < 0.01) {
    let squared = value * value;
    return value * (1.0 + squared * (-1.0 / 6.0 + squared / 120.0));
  }
  return sin(value);
}
fn PROGRAM_conicAtan2(numerator: f32, denominator: f32) -> f32 {
  if (denominator > 0.0 && abs(numerator) < 0.01 * denominator) {
    let ratio = numerator / denominator;
    let squared = ratio * ratio;
    return ratio * (1.0 + squared * (-1.0 / 3.0 + squared / 5.0));
  }
  return atan2(numerator, denominator);
}
fn PROGRAM_conicAtanhRatio(squared: f32) -> f32 {
  return 1.0 + squared * (1.0 / 3.0 + squared * (1.0 / 5.0 + squared * (1.0 / 7.0 + squared / 9.0)));
}
fn PROGRAM_conicLogT(latitude: f32, eccentricitySquared: f32) -> f32 {
  var spherical: f32;
  if (abs(latitude) < 0.01) {
    let squared = latitude * latitude;
    spherical = latitude * (1.0 + squared * (1.0 / 6.0 + squared / 24.0));
  } else {
    spherical = sign(latitude) * asinh(tan(abs(latitude)));
  }
  let sine = PROGRAM_conicSin(latitude);
  return -spherical + eccentricitySquared * sine * PROGRAM_conicAtanhRatio(eccentricitySquared * sine * sine);
}
fn PROGRAM_conicQ(latitude: f32, eccentricitySquared: f32) -> f32 {
  let sine = PROGRAM_conicSin(latitude);
  let squared = eccentricitySquared * sine * sine;
  return (1.0 - eccentricitySquared) * sine * (1.0 / (1.0 - squared) + PROGRAM_conicAtanhRatio(squared));
}`)||a.push(B),o.push(V(c,e));break;case`adaptive`:{if(c.plan.precision!==`double-single`||c.plan.patches.length===0)throw Error(`program adaptive stages require double-single projection plans`);for(let e of ee(c.plan))n.push(e);let r=n.length;i(c.plan.bounds);let l=s===0&&t===`uint32x4`,u=x({precise:l,doubleSingle:!0,doubleSingleInput:!l,patchCount:c.plan.patches.length,routingNodeCount:c.plan.routingIndex?.length,strictDomains:c.plan.strictDomains,planOffset:e,inputBoundsOffset:r}),d=[...u.matchAll(/\b(?:fn|struct|const)\s+([A-Za-z_][A-Za-z0-9_]*)/g)].map(e=>e[1]),f=new Set(d);u=u.replace(/\b[A-Za-z_][A-Za-z0-9_]*\b/g,e=>f.has(e)?`PROGRAM_stage${s}_${e}`:e),u=u.replace(`@group(0) @binding(auto) var<storage, read> projectionPlans: array<u32>;`,``),u=u.replace(/projectionPlans\[([^\]]+)\]/g,`PROGRAM_parameters[PARAMETER_OFFSET + $1]`),a.push(u);let p=l?`PROGRAM_stage${s}_makeRawPoint(position.x, position.y, position.z, position.w)`:`value`;o.push(`let stage${s} = PROGRAM_stage${s}_project(${p}, 0xffffffffu);
  if (stage${s}.valid == 0u) { return invalid; }
  value = stage${s}.position;`);break}default:throw Error(`unsupported projection operation`)}o.push(`if (!PROGRAM_finite(value)) { return invalid; }`)}let s=t===`uint32x4`?`vec4u`:t===`float32x4`?`vec4f`:`vec2f`,c=e.precision===`double-single`?`vec4f`:`vec2f`,l=t===`uint32x4`?`vec4f(sub_fp64u32_to_fp64(position.yx, vec2u(0u)), sub_fp64u32_to_fp64(position.wz, vec2u(0u)))`:t===`float32x4`?`vec4f(normalize_fp64(position.xy), normalize_fp64(position.zw))`:`vec4f(position.x, 0.0, position.y, 0.0)`,u=t===`uint32x4`&&e.operations[0]?.type===`adaptive`,d=n.length===4&&e.precision===`double-single`?`if (arrayLength(&PROGRAM_parameters) <= PARAMETER_OFFSET + 3u) { return invalid; }`:``;return{source:`
@group(0) @binding(auto) var<storage, read> PROGRAM_parameters: array<u32>;
struct PROGRAM_Result { position: ${c}, valid: u32 }
fn PROGRAM_scalar(offset: u32) -> vec2f {
  return vec2f(bitcast<f32>(PROGRAM_parameters[PARAMETER_OFFSET + offset]), bitcast<f32>(PROGRAM_parameters[PARAMETER_OFFSET + offset + 1u]));
}
fn PROGRAM_finite(value: vec4f) -> bool { return is_finite_fp64(value.xy) && is_finite_fp64(value.zw); }
${a.join(`
`)}
fn PROGRAM_project(position: ${s}, inputValidity: u32) -> PROGRAM_Result {
  let invalid = PROGRAM_Result(${c}(0.0), 0u);
  if (inputValidity == 0u) { return invalid; }
  ${d}
  var value = ${u?`vec4f(0.0)`:l};
  if (!PROGRAM_finite(value)) { return invalid; }
  ${o.join(`
  `)}
  ${e.precision===`double-single`?`return PROGRAM_Result(value, 1u);`:`let localX = sub_fp64(value.xy, PROGRAM_scalar(0u));
  let localY = sub_fp64(value.zw, PROGRAM_scalar(2u));
  let local = vec2f(localX.x + localX.y, localY.x + localY.y);
  if (!PROGRAM_finite(vec4f(local.x, 0.0, local.y, 0.0))) { return invalid; }
  return PROGRAM_Result(local, 1u);`}
}`,parameters:Uint32Array.from(n)}}var J={precision:`local-f32`,operations:[{type:`unit`,factor:Math.PI/180},{type:`web-mercator`,arithmetic:`float32`,radius:te}]};function Y(e,t){return ne(e,t,{coordinateSpaces:[`planar`,`longitude-latitude`],metricsByCoordinateSpace:{planar:[`none`,`native`],"longitude-latitude":[`none`]}})}function X(e,t){let r=q(J),i=q(le(J)),a=r.packParameters(),o=i.packParameters(),s=new Uint32Array(a.length+o.length);s.set(a),s.set(o,a.length);let c=r.getShader({namespace:`flowForward`}),l=i.getShader({namespace:`flowInverse`,parameterOffset:a.length}),u=e=>e.source.replace(`@group(0) @binding(auto) var<storage, read> ${e.bindingName}: array<u32>;`,``).replaceAll(e.bindingName,`projectionParameters`).replaceAll(`projectionParameters[`,`projectionParameters[projectionParametersOffset + `),d=n(e,`${t}-projection-parameters`,`uint32`,s.length);return{binding:{name:`projectionParameters`,view:d,type:`u32`,access:`read`},modules:[m],defines:c.defines,declarations:`${u(c)}\n${u(l)}`,forward:c.entryPoint,inverse:l.entryPoint,nodes:[h(e,{id:`${t}-projection-parameters-initialize`,operation:`LagrangianGeographicProjection`,invocationCount:s.length,bindings:[{name:`projectionParameters`,view:d,type:`u32`,access:`read_write`}],declarations:`const WORDS = array<u32, ${s.length}>(${Array.from(s,e=>`${e}u`).join(`, `)});`,body:`projectionParameters[projectionParametersOffset + index] = WORDS[index];`})]}}var Z=`GPULagrangianFlowMap`,Q=65535,$=8192;function de(t,n=new Float32Array(8)){if(n.length<8)throw Error(`${Z} parameter target must hold 8 elements`);let[r,o,s,c]=i(Z,t,`fieldPlacement`);f(Z,`fieldPlacement cellWidth`,s),f(Z,`fieldPlacement cellHeight`,c);for(let[n,i]of[[`originX`,r],[`originY`,o],[`startTime`,t.startTime],[`timeStep`,t.timeStep],[`sliceStartTime`,t.sliceStartTime],[`sliceEndTime`,t.sliceEndTime]])e(Z,Number.isFinite(i),`${n} must be finite; received ${i}`);let[l,u]=a(Z,t.localOrigin);p(Z,`timeStep`,t.timeStep),p(Z,`fieldPlacement originX - localOrigin`,r-l),p(Z,`fieldPlacement originY - localOrigin`,o-u);let d=t.timeOrigin??0;e(Z,Number.isFinite(d),`timeOrigin must be finite; received ${d}`);let m=t.startTime-d,h=t.sliceStartTime-d,g=t.sliceEndTime-d;for(let[e,t]of[[`startTime`,m],[`sliceStartTime`,h],[`sliceEndTime`,g]])p(Z,`${e} - timeOrigin (received ${t})`,t);return e(Z,t.sliceStartTime===t.sliceEndTime||Math.fround(h)!==Math.fround(g),`sliceStartTime (${t.sliceStartTime}) and sliceEndTime (${t.sliceEndTime}) must remain distinct in float32; supply timeOrigin near the slice times (received ${d})`),n.set([r-l,o-u,s,c,m,t.timeStep,h,g]),n}function fe(e,t,n){return _(e,t,n).replace(/\b(FIELD_WIDTH|FIELD_HEIGHT|isNanFloat|readFieldVelocity|isNanVelocity|sampleField)\b/g,`$1End`)}var pe=class{id;seedCount;props;constructor(n){let i=r(n,[`id`,`spatialContext`,`seeds`,`velocitiesStart`,`velocitiesEnd`,`fieldWidth`,`fieldHeight`,`stepCount`,`parameters`,`regions`,`output`]),a=Object.freeze({...i,spatialContext:i.spatialContext&&t(i.spatialContext),output:r(i.output,[`positions`,`validity`,`regionClasses`,`residenceTimes`])}),o=a.id??`lagrangian-flow-map`;Y(o,a.spatialContext);let{fieldWidth:s,fieldHeight:f,stepCount:p,output:m}=a;u(o,`fieldWidth`,s,1,Q),u(o,`fieldHeight`,f,1,Q),u(o,`stepCount`,p),l(o,`stepCount`,p,$),d(a.seeds,[`float32x2`],`${o} seeds`),d(a.velocitiesStart,[`float32x2`],`${o} velocitiesStart`),d(a.velocitiesEnd,[`float32x2`],`${o} velocitiesEnd`),c(o,`velocitiesStart`,a.velocitiesStart,s*f),c(o,`velocitiesEnd`,a.velocitiesEnd,s*f),d(a.parameters,[`float32`],`${o} parameters`),e(o,a.parameters.length>=8,`parameters must contain 8 float32 rows`),this.seedCount=a.seeds.length,u(o,`seeds`,this.seedCount),d(m.positions,[`float32x2`],`${o} output.positions`),c(o,`output.positions`,m.positions,this.seedCount),m.validity&&(d(m.validity,[`uint32`],`${o} output.validity`),c(o,`output.validity`,m.validity,this.seedCount)),a.regions&&(d(a.regions,[`uint32`],`${o} regions`),c(o,`regions`,a.regions,s*f)),e(o,!(m.regionClasses||m.residenceTimes)||a.regions!==void 0,`output.regionClasses and output.residenceTimes require regions`),m.regionClasses&&(d(m.regionClasses,[`uint32`],`${o} output.regionClasses`),c(o,`output.regionClasses`,m.regionClasses,2*this.seedCount)),m.residenceTimes&&(d(m.residenceTimes,[`float32`],`${o} output.residenceTimes`),c(o,`output.residenceTimes`,m.residenceTimes,this.seedCount)),S(o,[m.positions,m.regionClasses,m.residenceTimes,m.validity],[a.seeds,a.velocitiesStart,a.velocitiesEnd,a.parameters,a.regions]),this.id=o,this.props=a}getCommandNodes(e){let{id:t,props:r,seedCount:i}=this,{output:a,regions:c,fieldWidth:l,fieldHeight:u,stepCount:d}=r;s(t,e,[r.seeds,r.velocitiesStart,r.velocitiesEnd,r.parameters,c,a.positions,a.validity,a.regionClasses,a.residenceTimes]);let f=c!==void 0;o(e.device,t,`seeds`,i*8,`release fewer particles per graph`),o(e.device,t,`velocitiesStart/velocitiesEnd`,l*u*8,`use a smaller field`);let p=r.spatialContext?.coordinateSpace===`longitude-latitude`,m=!!(a.regionClasses||a.residenceTimes||a.validity);m&&o(e.device,t,`diagnostics`,i*16,`release fewer particles per graph`);let v=p?X(e,t):void 0,y=m?n(e,`${t}-diagnostics`,`uint32x4`,i):void 0;return[...v?.nodes??[],h(e,{id:`${t}-integrate`,operation:Z,variant:f?`regions`:`positions`,invocationCount:i,bindings:[{name:`seeds`,view:r.seeds,type:`f32`,access:`read`},{name:`velocitiesStart`,view:r.velocitiesStart,type:`f32`,access:`read`},{name:`velocitiesEnd`,view:r.velocitiesEnd,type:`f32`,access:`read`},{name:`parameters`,view:r.parameters,type:`f32`,access:`read`},{name:`positions`,view:a.positions,type:`f32`,access:`read_write`},...f?[{name:`regions`,view:c,type:`u32`,access:`read`}]:[],...y?[{name:`diagnostics`,view:y,type:`u32`,access:`read_write`}]:[],...v?[v.binding]:[]],modules:v?.modules,defines:v?.defines,declarations:`
${v?.declarations??``}
${_(`velocitiesStart`,l,u)}
${fe(`velocitiesEnd`,l,u)}
${g}
const STEP_COUNT: u32 = ${d}u;
const NO_REGION: u32 = 0xffffffffu;

fn readParameter(slot: u32) -> f32 { return parameters[parametersOffset + slot]; }

// Time-interpolated velocity: (u, v, valid).
fn sampleVelocity(position: vec2<f32>, extent: vec4<f32>, weight: f32) -> vec3<f32> {
  ${v?`let geographicPosition = ${v.inverse}(position, 1u);
  if (geographicPosition.valid == 0u) { return vec3<f32>(0.0); }
  let samplePosition = geographicPosition.position;`:`let samplePosition = position;`}
  let first = sampleField(samplePosition, extent);
  let second = sampleFieldEnd(samplePosition, extent);
  if (first.z == 0.0 || second.z == 0.0) {
    return vec3<f32>(0.0);
  }
  return vec3<f32>(mix(first.xy, second.xy, weight), 1.0);
}

fn isInsideField(position: vec2<f32>, extent: vec4<f32>) -> bool {
  ${v?`let geographicPosition = ${v.inverse}(position, 1u);
  if (geographicPosition.valid == 0u) { return false; }
  let samplePosition = geographicPosition.position;`:`let samplePosition = position;`}
  let local = (samplePosition - extent.xy) / extent.zw;
  return !isNanVelocity(local) && local.x >= 0.0 && local.y >= 0.0 &&
    local.x < f32(FIELD_WIDTH) && local.y < f32(FIELD_HEIGHT);
}

${f?`fn getRegion(position: vec2<f32>, extent: vec4<f32>) -> u32 {
  if (!isInsideField(position, extent)) {
    return NO_REGION;
  }
  ${v?`let samplePosition = ${v.inverse}(position, 1u).position;`:`let samplePosition = position;`}
  let local = (samplePosition - extent.xy) / extent.zw;
  let column = min(u32(local.x), FIELD_WIDTH - 1u);
  let row = min(u32(local.y), FIELD_HEIGHT - 1u);
  return regions[regionsOffset + row * FIELD_WIDTH + column];
}`:``}`,body:`
  let extent = vec4<f32>(readParameter(0u), readParameter(1u), readParameter(2u), readParameter(3u));
  let startTime = readParameter(4u);
  let timeStep = readParameter(5u);
  let sliceStart = readParameter(6u);
  let sliceEnd = readParameter(7u);
  let inverseSpan = select(0.0, 1.0 / (sliceEnd - sliceStart), sliceEnd != sliceStart);
  var position = vec2<f32>(seeds[seedsOffset + 2u * index], seeds[seedsOffset + 2u * index + 1u]);
  ${v?`let projectedSeed = ${v.forward}(position, 1u);
  position = projectedSeed.position;
  var lost = projectedSeed.valid == 0u || !isInsideField(position, extent);`:`var lost = !isInsideField(position, extent);`}
${f?`  let startRegion = select(getRegion(position, extent), NO_REGION, lost);
  var exited = startRegion == NO_REGION;
  var insideSteps = 0u;`:``}
  for (var step = 0u; step < STEP_COUNT; step = step + 1u) {
    if (lost) {
      break;
    }
${f?`    if (!exited) {
      if (getRegion(position, extent) == startRegion) {
        insideSteps = insideSteps + 1u;
      } else {
        exited = true;
      }
    }`:``}
    let time = startTime + f32(step) * timeStep;
    let weightStart = clamp((time - sliceStart) * inverseSpan, 0.0, 1.0);
    let weightMiddle = clamp((time + 0.5 * timeStep - sliceStart) * inverseSpan, 0.0, 1.0);
    let first = sampleVelocity(position, extent, weightStart);
    if (first.z == 0.0) {
      lost = true;
      break;
    }
    let second = sampleVelocity(position + 0.5 * timeStep * first.xy, extent, weightMiddle);
    if (second.z == 0.0) {
      lost = true;
      break;
    }
    position = position + timeStep * second.xy;
    let weightEnd = clamp((time + timeStep - sliceStart) * inverseSpan, 0.0, 1.0);
    if (sampleVelocity(position, extent, weightEnd).z == 0.0) {
      lost = true;
    }
  }
  ${v?`let finalPosition = ${v.inverse}(position, select(1u, 0u, lost));
  lost = lost || finalPosition.valid == 0u;
  let endPosition = position;
  position = finalPosition.position;`:`let endPosition = position;`}
  if (lost) {
    position = vec2<f32>(getNaN());
  }
  positions[positionsOffset + 2u * index] = position.x;
  positions[positionsOffset + 2u * index + 1u] = position.y;
${y?`
  diagnostics[diagnosticsOffset + 4u * index] = ${f?`startRegion`:`NO_REGION`};
  diagnostics[diagnosticsOffset + 4u * index + 1u] = ${f?`select(getRegion(endPosition, extent), NO_REGION, lost)`:`NO_REGION`};
  diagnostics[diagnosticsOffset + 4u * index + 2u] = bitcast<u32>(${f?`f32(insideSteps) * abs(timeStep)`:`0.0`});
  diagnostics[diagnosticsOffset + 4u * index + 3u] = select(1u, 0u, lost);`:``}`}),...y?[h(e,{id:`${t}-publish-diagnostics`,operation:Z,invocationCount:i,bindings:[{name:`diagnostics`,view:y,type:`u32`,access:`read`},...a.regionClasses?[{name:`regionClasses`,view:a.regionClasses,type:`u32`,access:`read_write`}]:[],...a.residenceTimes?[{name:`residenceTimes`,view:a.residenceTimes,type:`f32`,access:`read_write`}]:[],...a.validity?[{name:`validity`,view:a.validity,type:`u32`,access:`read_write`}]:[]],body:`
${a.regionClasses?`regionClasses[regionClassesOffset + index] = diagnostics[diagnosticsOffset + 4u * index];
regionClasses[regionClassesOffset + ${i}u + index] = diagnostics[diagnosticsOffset + 4u * index + 1u];`:``}
${a.residenceTimes?`residenceTimes[residenceTimesOffset + index] = bitcast<f32>(diagnostics[diagnosticsOffset + 4u * index + 2u]);`:``}
${a.validity?`validity[validityOffset + index] = diagnostics[diagnosticsOffset + 4u * index + 3u];`:``}`})]:[]]}};export{X as a,de as i,Q as n,Y as o,$ as r,pe as t};