import{n as e}from"./uint64-wgsl-j3I60ZlC.js";var t=`
fn getWordExponent(bits: u32) -> u32 {
  return max(1u, (bits >> 23u) & 255u) - 1u;
}

fn getWordSignificand(bits: u32) -> u32 {
  return (bits & 0x7fffffu) | select(0u, 0x800000u, (bits & 0x7f800000u) != 0u);
}

`,n=`
fn getPointWords(point: u32) -> vec2<u32> {
  let word = positionsOffset + 2u * point;
  return vec2<u32>(positions[word], positions[word + 1u]);
}
`,r=`
${e}
${t}
${n}
alias ForestSquaredDistance = array<u32, 14>;

fn accumulateForestProduct(
  words: ptr<function, ForestSquaredDistance>, product: vec2<u32>, shift: u32, subtract: bool
) {
  if (all(product == vec2<u32>(0u))) { return; }
  let firstWord = shift / 32u;
  let bit = shift % 32u;
  var low = product.y << bit;
  var high = product.x << bit;
  var spill = 0u;
  if (bit != 0u) {
    high |= product.y >> (32u - bit);
    spill = product.x >> (32u - bit);
  }
  var carry = 0u;
  for (var word = firstWord; word < 14u; word++) {
    let previous = (*words)[word];
    let partial = select(previous + low, previous - low, subtract);
    let result = select(partial + carry, partial - carry, subtract);
    carry = u32(select(partial < previous || result < partial,
      previous < low || partial < carry, subtract));
    (*words)[word] = result;
    low = high;
    high = spill;
    spill = 0u;
    if ((low | high | carry) == 0u) { break; }
  }
}

fn addForestSquaredAxis(words: ptr<function, ForestSquaredDistance>, first: u32, second: u32) {
  if (first == second) { return; }
  let firstSignificand = getWordSignificand(first);
  let secondSignificand = getWordSignificand(second);
  let firstExponent = getWordExponent(first);
  let secondExponent = getWordExponent(second);
  // (first - second)^2 = first^2 + second^2 - 2 * first * second.
  accumulateForestProduct(words, multiplyUint32Wide(firstSignificand, firstSignificand),
    2u * firstExponent + 2u, false);
  accumulateForestProduct(words, multiplyUint32Wide(secondSignificand, secondSignificand),
    2u * secondExponent + 2u, false);
  accumulateForestProduct(words, multiplyUint32Wide(firstSignificand, secondSignificand),
    firstExponent + secondExponent + 3u, ((first ^ second) & 0x80000000u) == 0u);
}

fn getForestSquaredDistance(first: vec2<u32>, second: vec2<u32>) -> ForestSquaredDistance {
  var squared: ForestSquaredDistance;
  addForestSquaredAxis(&squared, first.x, second.x);
  addForestSquaredAxis(&squared, first.y, second.y);
  return squared;
}

fn compareForestSquaredDistances(
  first: ptr<function, ForestSquaredDistance>, second: ptr<function, ForestSquaredDistance>
) -> i32 {
  for (var remaining = 14u; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    if ((*first)[word] != (*second)[word]) {
      return select(-1i, 1i, (*first)[word] > (*second)[word]);
    }
  }
  return 0i;
}
`;export{r as n,n as r,t};