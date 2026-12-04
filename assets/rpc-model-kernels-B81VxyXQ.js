import{a as e,i as t,n,o as r}from"./rpc-model-parameters-BtQ0DuJR.js";var i=2**-24,a=[[`1.0`,`longitude`,`longitudeSquared`,`(longitudeSquared * longitude)`],[`1.0`,`latitude`,`latitudeSquared`,`(latitudeSquared * latitude)`],[`1.0`,`height`,`heightSquared`,`(heightSquared * height)`]],o=e.map(e=>e.flatMap((e,t)=>e>0?[a[t][e]]:[]).join(` * `)||`1.0`).join(`,
    `),s=`
struct RPC00BLocalResult {
  lineSample: vec2f,
  validity: u32,
}

fn evaluateRPC00BLocal(normalizedGround: vec3f) -> RPC00BLocalResult {
  let longitude = normalizedGround.x;
  let latitude = normalizedGround.y;
  let height = normalizedGround.z;
  let invalid = RPC00BLocalResult(vec2f(getNaN()), 0u);
  let tolerance = readRPC00BParameter(${r}u);
  if (!isFiniteValue(longitude) || !isFiniteValue(latitude) || !isFiniteValue(height) ||
      !isFiniteValue(tolerance) || tolerance < 0.0 || tolerance >= 1.0) {
    return invalid;
  }
  let longitudeSquared = longitude * longitude;
  let latitudeSquared = latitude * latitude;
  let heightSquared = height * height;
  let terms = array<f32, ${n}>(
    ${o}
  );
  var roundedNumerator = vec2f(0.0);
  var numeratorResidual = vec2f(0.0);
  var denominator = vec2f(0.0);
  var denominatorMagnitude = vec2f(0.0);
  var denominatorTermCount = vec2f(0.0);
  for (var termIndex = 0u; termIndex < ${n}u; termIndex++) {
    let term = terms[termIndex];
    let numeratorCoefficients = vec2f(
      readRPC00BParameter(termIndex),
      readRPC00BParameter(${2*n}u + termIndex)
    );
    let numeratorResidualCoefficients = vec2f(
      readRPC00BParameter(${t}u + termIndex),
      readRPC00BParameter(${t+n}u + termIndex)
    );
    let denominatorCoefficients = vec2f(
      readRPC00BParameter(${n}u + termIndex),
      readRPC00BParameter(${3*n}u + termIndex)
    );
    let denominatorTerms = term * denominatorCoefficients;
    roundedNumerator += term * numeratorCoefficients;
    numeratorResidual += term * numeratorResidualCoefficients;
    denominator += denominatorTerms;
    denominatorMagnitude += abs(denominatorTerms);
    denominatorTermCount += select(vec2f(0.0), vec2f(1.0), denominatorTerms != vec2f(0.0));
  }
  // A finite tolerance in [0, 1) never has this exponent bit set, even for negative zero.
  // Use the runtime word to prevent fast math from regrouping the packed residuals with
  // the larger terms before the rounded polynomial has cancelled.
  let roundingMask = bitcast<u32>(tolerance) & 0x40000000u;
  let evaluatedNumerator = bitcast<vec2f>(bitcast<vec2u>(roundedNumerator) ^ vec2u(roundingMask));
  let numerator = evaluatedNumerator + numeratorResidual;
  // Allow one rounding per coefficient, up to two per cubic monomial, one per product
  // and n - 1 per nonzero-term sum. One extra unit covers the magnitude estimate.
  let roundoffTolerance = (denominatorTermCount + vec2f(4.0)) * ${i};
  let minimumDenominator = max(vec2f(tolerance), roundoffTolerance) * denominatorMagnitude;
  if (!isFiniteValue(numerator.x) || !isFiniteValue(numerator.y) ||
      !isFiniteValue(denominatorMagnitude.x) || !isFiniteValue(denominatorMagnitude.y) ||
      any(abs(denominator) <= minimumDenominator)) {
    return invalid;
  }
  let lineSample = numerator / denominator;
  if (!isFiniteValue(lineSample.x) || !isFiniteValue(lineSample.y)) {
    return invalid;
  }
  return RPC00BLocalResult(lineSample, 1u);
}
`;export{s as t};