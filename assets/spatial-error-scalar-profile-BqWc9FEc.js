import{O as e}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as t}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{i as n,t as r}from"./chunked-weights-kernels-ClytEkIa.js";import{n as i,r as a}from"./regression-row-tiles-DVPh92kO.js";var o=4096;function s(e,t){if(e<3)throw Error(`tail extrapolation needs maximumPower >= 3`);let n=e=>`${t}[${t}Offset + ${e-1}u]`;return`
fn getSeriesTailPower(t: f32, exponent: u32) -> f32 {
  if (t == 0.0) {
    return 0.0;
  }
  let magnitude = pow(abs(t), f32(exponent));
  return select(magnitude, -magnitude, t < 0.0 && (exponent & 1u) == 1u);
}

// (level, ratio, alternatingLevel, alternatingRatio) of the tail c_(Q+k) = level * ratio^k + alternatingLevel * alternatingRatio^k.
fn getSeriesTailModel() -> vec4f {
  let last = ${n(e)};
  let before = ${n(e-1)};
  let first = ${n(e-2)};
  let pairNow = last + before;
  let pairBefore = before + first;
  var ratio = 0.0;
  if (pairBefore > 1.0e-30 && pairNow > 0.0) {
    ratio = min(pairNow / pairBefore, 1.0);
  }
  let differenceNow = last - before;
  let differenceBefore = before - first;
  var alternatingRatio = 0.0;
  if (abs(differenceBefore) > 1.0e-30 && differenceNow * differenceBefore < 0.0) {
    alternatingRatio = max(differenceNow / differenceBefore, -1.0);
  }
  return vec4f(0.5 * pairNow, ratio, select(0.5 * differenceNow, 0.0, alternatingRatio == 0.0), alternatingRatio);
}

fn getSeriesTailRatio(t: f32, ratio: f32) -> f32 {
  return clamp(t * ratio, -0.9999, 0.9999);
}

fn getSeriesTailDerivativeComponent(scale: f32, t: f32, level: f32, ratio: f32) -> f32 {
  let u = getSeriesTailRatio(t, ratio);
  return level * scale * u / (1.0 - u);
}

fn getSeriesTailDerivative(t: f32) -> f32 {
  let model = getSeriesTailModel();
  let scale = getSeriesTailPower(t, ${e-1}u);
  return getSeriesTailDerivativeComponent(scale, t, model.x, model.y)
    + getSeriesTailDerivativeComponent(scale, t, model.z, model.w);
}

fn getSeriesTailSecondComponent(scale: f32, t: f32, level: f32, ratio: f32) -> f32 {
  let u = getSeriesTailRatio(t, ratio);
  let geometric = u / (1.0 - u);
  return level * scale * (${e-1}.0 * geometric + geometric / (1.0 - u));
}

fn getSeriesTailSecond(t: f32) -> f32 {
  let model = getSeriesTailModel();
  let scale = getSeriesTailPower(t, ${e-2}u);
  return getSeriesTailSecondComponent(scale, t, model.x, model.y)
    + getSeriesTailSecondComponent(scale, t, model.z, model.w);
}

fn getSeriesTailLogDeterminantComponent(scale: f32, t: f32, level: f32, ratio: f32) -> f32 {
  let u = getSeriesTailRatio(t, ratio);
  var power = u;
  var sum = 0.0;
  var step = 1u;
  for (; step <= ${o}u; step++) {
    sum += power / f32(${e}u + step);
    power *= u;
    if (abs(power) < 1.0e-9) {
      step++;
      break;
    }
  }
  sum += power / ((1.0 - u) * f32(${e}u + step));
  return level * scale * sum;
}

fn getSeriesTailLogDeterminant(t: f32) -> f32 {
  let model = getSeriesTailModel();
  let scale = getSeriesTailPower(t, ${e}u);
  return -(getSeriesTailLogDeterminantComponent(scale, t, model.x, model.y)
    + getSeriesTailLogDeterminantComponent(scale, t, model.z, model.w));
}
`}function c(n,o,s){let c=Math.max(32,Math.ceil(s/1024)),l=r(o,c).tileCount,u=t(o).filter(e=>e.rowCount>0).length<=a;for(;u&&l>4096&&c<s;)c=Math.min(s,c*2),l=r(o,c).tileCount;return e(n,`trace tileCount`,l,i),{tileRowCount:c,tileCount:l}}function l(e=n(),t=`index`){return`let scalarWeight = eigenvalues[eigenvaluesOffset];
  var scalarRow = isFiniteValue(scalarWeight) && eigenvalues[eigenvaluesOffset + ${t}] == scalarWeight;
  var diagonalWeight = 0.0;
  for (var slot = ${e(`index`)}; slot < ${e(`index`,1)}; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor >= ROWS) { continue; }
    let weight = weights[weightsOffset + slot];
    if (neighbor == index) {
      diagonalWeight = weight;
    } else if ((bitcast<u32>(weight) & 0x7fffffffu) != 0u) {
      // Inspect stored bits so a subnormal link cannot be certified as zero by float flushing.
      scalarRow = false;
    }
  }
  scalarDifferences[scalarDifferencesOffset + index] = select(1.0, 0.0, scalarRow && diagonalWeight == scalarWeight);`}export{c as n,s as r,l as t};