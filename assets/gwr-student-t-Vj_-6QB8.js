import{n as e}from"./wgsl-common-BKrfDSni.js";function t(e,t,n,r=400,i=1e-15){let a=1e-300,o=e+t,s=e+1,c=e-1,l=1,u=1-o*n/s;Math.abs(u)<a&&(u=a),u=1/u;let d=u;for(let f=1;f<=r;f++){let r=2*f,p=f*(t-f)*n/((c+r)*(e+r));u=1+p*u,Math.abs(u)<a&&(u=a),l=1+p/l,Math.abs(l)<a&&(l=a),u=1/u,d*=u*l,p=-(e+f)*(o+f)*n/((e+r)*(s+r)),u=1+p*u,Math.abs(u)<a&&(u=a),l=1+p/l,Math.abs(l)<a&&(l=a),u=1/u;let m=u*l;if(d*=m,Math.abs(m-1)<i)break}return d}function n(e){let t=e,n=0;for(let e=0;e<32&&t<32;e++)n+=Math.log(t/(t+.5)),t+=1;let r=1/t;return n+.5*Math.log(t)-r/8+r**3/192-r**5/640}function r(e,r,i=400){let a=r/2,o=.5,s=e/Math.sqrt(r),c,l,u,d;if(s<=1){let e=s*s;l=e/(1+e),c=1/(1+e),u=-Math.log1p(e),d=2*Math.log(s)-Math.log1p(e)}else{let t=Math.sqrt(r)/e,n=t*t;c=n/(1+n),l=1/(1+n),u=2*Math.log(t)-Math.log1p(n),d=-Math.log1p(n)}let f=1/a,p=(a>=32?.5*Math.log(a)-f/8+f**3/192-f**5/640:n(a))-.5*Math.log(Math.PI)+a*u+o*d,m=Math.exp(p);return c<(a+1)/(a+o+2)?Math.min(1,m*t(a,o,c,i)/a):Math.max(0,1-m*t(o,a,l,i)/o)}var i=2e5,a=3e3,o=40;function s(){return`
${e.replaceAll(`erfcValue`,`gwrStudentErfcValue`)}
const GWR_T_EPSILON: f32 = 3.0e-7;
const GWR_T_MINIMUM: f32 = 1.0e-30;
const GWR_T_SQRT_PI: f32 = 1.7724538509055159;
const GWR_T_MAXIMUM_DF: f32 = ${i}.0;

// log(1 + z) without the rounding of 1 + z (z small and positive).
fn gwrLog1p(z: f32) -> f32 {
  // The relative 1/z correction is negligible here; log(u) * z would overflow first.
  if (z > 1.0e30) {
    return log(z);
  }
  let u = 1.0 + z;
  if (u == 1.0) {
    return z;
  }
  return log(u) * z / (u - 1.0);
}

// Gamma(a + 1/2) / Gamma(a) for a > 0: recurrence up to a >= 10, then the asymptotic series.
fn gwrGammaHalfRatio(a: f32) -> f32 {
  var s = a;
  var factor = 1.0;
  for (var step = 0u; step < 12u; step++) {
    if (s >= 10.0) {
      break;
    }
    factor = factor * s / (s + 0.5);
    s = s + 1.0;
  }
  let inverse = 1.0 / s;
  let series = 1.0 - 0.125 * inverse +
    inverse * inverse * (1.0 / 128.0 + inverse * (5.0 / 1024.0 -
      inverse * (21.0 / 32768.0 + inverse * (399.0 / 262144.0 - inverse * (869.0 / 4194304.0)))));
  return factor * sqrt(s) * series;
}

// Lentz continued fraction of the incomplete beta function (Numerical Recipes betacf).
fn gwrBetaContinuedFraction(a: f32, b: f32, x: f32) -> f32 {
  let qab = a + b;
  let qap = a + 1.0;
  let qam = a - 1.0;
  var c = 1.0;
  var d = 1.0 - qab * x / qap;
  if (abs(d) < GWR_T_MINIMUM) {
    d = GWR_T_MINIMUM;
  }
  d = 1.0 / d;
  var h = d;
  for (var m = 1u; m <= ${a}u; m++) {
    let fm = f32(m);
    let m2 = 2.0 * fm;
    var aa = fm * (b - fm) * x / ((qam + m2) * (a + m2));
    d = 1.0 + aa * d;
    if (abs(d) < GWR_T_MINIMUM) {
      d = GWR_T_MINIMUM;
    }
    c = 1.0 + aa / c;
    if (abs(c) < GWR_T_MINIMUM) {
      c = GWR_T_MINIMUM;
    }
    d = 1.0 / d;
    h = h * d * c;
    aa = -(a + fm) * (qab + fm) * x / ((a + m2) * (qap + m2));
    d = 1.0 + aa * d;
    if (abs(d) < GWR_T_MINIMUM) {
      d = GWR_T_MINIMUM;
    }
    c = 1.0 + aa / c;
    if (abs(c) < GWR_T_MINIMUM) {
      c = GWR_T_MINIMUM;
    }
    d = 1.0 / d;
    let delta = d * c;
    h = h * delta;
    if (abs(delta - 1.0) < GWR_T_EPSILON) {
      break;
    }
  }
  return h;
}

// P(|T| >= t) for a Student t variate with df degrees of freedom.
fn gwrStudentTwoSidedTail(t: f32, degreesOfFreedom: f32) -> f32 {
  if ((bitcast<u32>(t) & 0x7fffffffu) > 0x7f800000u) { return getNaN(); }
  if (!(t > 0.0)) {
    return 1.0;
  }
  let df = min(degreesOfFreedom, GWR_T_MAXIMUM_DF);
  // Invert the large-df Cornish-Fisher t quantile. This avoids forming a beta argument
  // indistinguishable from one in f32, while erfc retains small tails without subtraction.
  if (df >= 4096.0 && t <= 16.0) {
    var normal = t;
    let inverse = 1.0 / df;
    for (var step = 0u; step < 4u; step++) {
      let squared = normal * normal;
      let first = normal * (squared + 1.0) / 4.0;
      let second = normal * (5.0 * squared * squared + 16.0 * squared + 3.0) / 96.0;
      let third = normal * (3.0 * squared * squared * squared + 19.0 * squared * squared + 17.0 * squared - 15.0) / 384.0;
      let value = normal + inverse * (first + inverse * (second + inverse * third));
      let derivative = 1.0 + inverse * ((3.0 * squared + 1.0) / 4.0 + inverse * ((25.0 * squared * squared + 48.0 * squared + 3.0) / 96.0 + inverse * (21.0 * squared * squared * squared + 95.0 * squared * squared + 51.0 * squared - 15.0) / 384.0));
      normal -= (value - t) / derivative;
    }
    return clamp(gwrStudentErfcValue(normal * 0.7071067811865476), 0.0, 1.0);
  }
  let a = 0.5 * df;
  let ratio = t * t / df;
  // Once t^2 overflows, x is tiny enough that betacf(a, 1/2, x) is 1 to f32 precision.
  // Evaluate x^a in log space instead of creating inf/inf in y = ratio / (1 + ratio).
  if (ratio > 3.0e38) {
    let logRatio = 2.0 * log(t) - log(df);
    return exp(-a * logRatio) * gwrGammaHalfRatio(a) / (GWR_T_SQRT_PI * a);
  }
  let x = 1.0 / (1.0 + ratio);
  let y = ratio / (1.0 + ratio);
  let front = exp(-a * gwrLog1p(ratio)) * sqrt(y) * gwrGammaHalfRatio(a) / GWR_T_SQRT_PI;
  if (x < (a + 1.0) / (a + 2.5)) {
    return front * gwrBetaContinuedFraction(a, 0.5, x) / a;
  }
  return 1.0 - 2.0 * front * gwrBetaContinuedFraction(0.5, a, y);
}

// The t >= 0 with P(|T| >= t) = tail.
fn gwrStudentCriticalValue(tail: f32, degreesOfFreedom: f32) -> f32 {
  if (!(tail > 0.0) || !(degreesOfFreedom >= 1.0) || tail > 3.0e38) {
    return getNaN();
  }
  if (tail >= 1.0) {
    return 0.0;
  }
  var low = 0.0;
  var high = 1.0;
  // A Cauchy quantile for an f32 tail can require more than 60 doublings.
  for (var step = 0u; step < 128u; step++) {
    if (gwrStudentTwoSidedTail(high, degreesOfFreedom) < tail) {
      break;
    }
    low = high;
    high = min(high * 2.0, 3.4028234663852886e38);
  }
  if (high == 3.4028234663852886e38 && gwrStudentTwoSidedTail(high, degreesOfFreedom) > tail) {
    return bitcast<f32>(0x7f800000u | (bitcast<u32>(tail) & 0u));
  }
  for (var step = 0u; step < ${o}u; step++) {
    let middle = select(0.5 * (low + high), low + 0.5 * (high - low), high > 1.0e38);
    if (gwrStudentTwoSidedTail(middle, degreesOfFreedom) < tail) {
      high = middle;
    } else {
      low = middle;
    }
  }
  return select(0.5 * (low + high), low + 0.5 * (high - low), high > 1.0e38);
}
`}function c(e,t){if(Number.isNaN(e))return NaN;if(!(e>0))return 1;let n=Math.min(t,i);return e===1/0&&Number.isFinite(n)&&n>0?0:r(e,n,a)}function l(e,t){if(!(e>0)||!(t>=1)||!Number.isFinite(e))return NaN;if(e>=1)return 0;let n=0,r=1;for(let i=0;i<1024&&!(c(r,t)<e);i++)n=r,r=Math.min(r*2,Number.MAX_VALUE);if(r===Number.MAX_VALUE&&c(r,t)>e)return 1/0;for(let i=0;i<100;i++){let i=r>1e308?n+.5*(r-n):.5*(n+r);c(i,t)<e?r=i:n=i}return r>1e308?n+.5*(r-n):.5*(n+r)}export{s as n,l as t};