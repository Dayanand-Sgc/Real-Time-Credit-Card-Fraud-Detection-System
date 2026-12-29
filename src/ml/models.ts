import {
  applySmote,
  computeLegitStats,
  createRng,
  extractFeatureVector,
  fitStandardScaler,
  stratifiedSplit,
  transformWithScaler,
} from './dataset';
import {
  ConfusionMatrix,
  CurvePoint,
  FEATURE_NAMES,
  FeatureImportanceItem,
  ModelEvaluation,
  ModelKey,
  TrainedModelSuite,
  TrainingConfig,
  TransactionRecord,
} from './types';

function sigmoid(z: number): number {
  if (z >= 35) return 1;
  if (z <= -35) return 0;
  return 1 / (1 + Math.exp(-z));
}

function normalizeImportance(raw: number[]): FeatureImportanceItem[] {
  const sum = raw.reduce((a, b) => a + Math.abs(b), 0) || 1;
  return FEATURE_NAMES.map((feature, i) => ({
    feature,
    importance: Math.abs(raw[i]) / sum,
  })).sort((a, b) => b.importance - a.importance);
}

/** Harmonic number approximation H(i) for Isolation Forest path normalization. */
function averagePathLength(n: number): number {
  if (n <= 1) return 0;
  if (n === 2) return 1;
  const eulerGamma = 0.5772156649;
  return 2 * (Math.log(n - 1) + eulerGamma) - (2 * (n - 1)) / n;
}

// ============================================================
// 1. Logistic Regression (L2-regularized Batch Gradient Descent)
// ============================================================
interface LogisticModel {
  weights: number[];
  bias: number;
}

function trainLogisticRegression(
  X: number[][],
  y: Array<0 | 1>,
  sampleWeights: number[]
): LogisticModel {
  const n = X.length;
  const d = FEATURE_NAMES.length;
  const weights = new Array<number>(d).fill(0);
  let bias = 0;

  const lr = 0.25;
  const lambda = 0.04;
  const epochs = 180;
  const totalWeight = sampleWeights.reduce((a, b) => a + b, 0) || 1;

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradW = new Array<number>(d).fill(0);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      let z = bias;
      const row = X[i];
      for (let j = 0; j < d; j++) {
        z += weights[j] * row[j];
      }
      const err = (sigmoid(z) - y[i]) * sampleWeights[i];
      gradB += err;
      for (let j = 0; j < d; j++) {
        gradW[j] += err * row[j];
      }
    }

    bias -= (lr * gradB) / totalWeight;
    for (let j = 0; j < d; j++) {
      weights[j] -= lr * (gradW[j] / totalWeight + lambda * weights[j]);
    }
  }

  return { weights, bias };
}

function predictLogistic(model: LogisticModel, x: number[]): number {
  let z = model.bias;
  for (let j = 0; j < model.weights.length; j++) {
    z += model.weights[j] * x[j];
  }
  return sigmoid(z);
}

// ============================================================
// 2. CART Decision Tree (Weighted Gini Impurity)
// ============================================================
interface TreeNode {
  leaf: boolean;
  value: number; // probability for classification or residual for boosting
  featureIdx?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

function fitClassificationTree(
  X: number[][],
  y: Array<0 | 1>,
  sampleWeights: number[],
  indices: number[],
  depth: number,
  maxDepth: number,
  minSamplesSplit: number,
  featureSubsetSize: number,
  rng: () => number,
  importanceAccum: number[]
): TreeNode {
  let wSum = 0;
  let wPos = 0;
  for (const idx of indices) {
    wSum += sampleWeights[idx];
    if (y[idx] === 1) wPos += sampleWeights[idx];
  }

  const prob = wSum > 0 ? wPos / wSum : 0;
  if (depth >= maxDepth || indices.length < minSamplesSplit || wPos === 0 || wPos === wSum) {
    return { leaf: true, value: prob };
  }

  const d = FEATURE_NAMES.length;
  const featIndices = Array.from({ length: d }, (_, i) => i);
  if (featureSubsetSize < d) {
    for (let i = d - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [featIndices[i], featIndices[j]] = [featIndices[j], featIndices[i]];
    }
  }
  const chosenFeatures = featIndices.slice(0, featureSubsetSize);
  const parentGini = 2 * prob * (1 - prob);

  let bestGain = 1e-6;
  let bestFeature = -1;
  let bestThreshold = 0;
  let bestLeft: number[] = [];
  let bestRight: number[] = [];

  for (const f of chosenFeatures) {
    // Candidate quantile thresholds for speed and split stability
    const vals = indices.map((idx) => X[idx][f]).sort((a, b) => a - b);
    const minVal = vals[0];
    const maxVal = vals[vals.length - 1];
    if (maxVal - minVal < 1e-9) continue;

    const numBins = 9;
    for (let b = 1; b <= numBins; b++) {
      const qIdx = Math.floor((b / (numBins + 1)) * vals.length);
      const thr = vals[qIdx];

      let lw = 0;
      let lp = 0;
      let rw = 0;
      let rp = 0;
      for (const idx of indices) {
        const w = sampleWeights[idx];
        if (X[idx][f] <= thr) {
          lw += w;
          if (y[idx] === 1) lp += w;
        } else {
          rw += w;
          if (y[idx] === 1) rp += w;
        }
      }
      if (lw === 0 || rw === 0) continue;

      const pL = lp / lw;
      const pR = rp / rw;
      const giniL = 2 * pL * (1 - pL);
      const giniR = 2 * pR * (1 - pR);
      const weightedGini = (lw / wSum) * giniL + (rw / wSum) * giniR;
      const gain = parentGini - weightedGini;

      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = f;
        bestThreshold = thr;
      }
    }
  }

  if (bestFeature === -1) {
    return { leaf: true, value: prob };
  }

  for (const idx of indices) {
    if (X[idx][bestFeature] <= bestThreshold) bestLeft.push(idx);
    else bestRight.push(idx);
  }

  if (bestLeft.length === 0 || bestRight.length === 0) {
    return { leaf: true, value: prob };
  }

  importanceAccum[bestFeature] += bestGain * wSum;

  return {
    leaf: false,
    value: prob,
    featureIdx: bestFeature,
    threshold: bestThreshold,
    left: fitClassificationTree(
      X,
      y,
      sampleWeights,
      bestLeft,
      depth + 1,
      maxDepth,
      minSamplesSplit,
      featureSubsetSize,
      rng,
      importanceAccum
    ),
    right: fitClassificationTree(
      X,
      y,
      sampleWeights,
      bestRight,
      depth + 1,
      maxDepth,
      minSamplesSplit,
      featureSubsetSize,
      rng,
      importanceAccum
    ),
  };
}

function predictTree(node: TreeNode, x: number[]): number {
  let curr = node;
  while (!curr.leaf) {
    if (x[curr.featureIdx!] <= curr.threshold!) {
      curr = curr.left!;
    } else {
      curr = curr.right!;
    }
  }
  return curr.value;
}

// ============================================================
// 3. Random Forest (Bagged CART Trees + Feature Subsampling)
// ============================================================
function trainRandomForest(
  X: number[][],
  y: Array<0 | 1>,
  sampleWeights: number[],
  maxDepth: number,
  seed: number
): { trees: TreeNode[]; importance: number[] } {
  const rng = createRng(seed + 313);
  const nTrees = 24;
  const n = X.length;
  const featSub = Math.max(3, Math.round(Math.sqrt(FEATURE_NAMES.length)));
  const importance = new Array<number>(FEATURE_NAMES.length).fill(0);
  const trees: TreeNode[] = [];

  for (let t = 0; t < nTrees; t++) {
    const bootIndices: number[] = new Array(n);
    for (let i = 0; i < n; i++) {
      bootIndices[i] = Math.floor(rng() * n);
    }
    trees.push(
      fitClassificationTree(
        X,
        y,
        sampleWeights,
        bootIndices,
        0,
        maxDepth,
        6,
        featSub,
        rng,
        importance
      )
    );
  }

  return { trees, importance };
}

function predictRandomForest(trees: TreeNode[], x: number[]): number {
  let sum = 0;
  for (let i = 0; i < trees.length; i++) {
    sum += predictTree(trees[i], x);
  }
  return sum / trees.length;
}

// ============================================================
// 4. Gradient Boosted Trees (XGBoost-style Log-Loss Boosting)
// ============================================================
interface BoostedModel {
  baseLogit: number;
  learningRate: number;
  trees: TreeNode[];
  importance: number[];
}

function fitRegressionStumpTree(
  X: number[][],
  gradients: number[],
  hessians: number[],
  indices: number[],
  depth: number,
  maxDepth: number,
  regLambda: number,
  importanceAccum: number[]
): TreeNode {
  let G = 0;
  let H = 0;
  for (const idx of indices) {
    G += gradients[idx];
    H += hessians[idx];
  }
  const leafWeight = -G / (H + regLambda);

  if (depth >= maxDepth || indices.length < 10) {
    return { leaf: true, value: Math.max(-4, Math.min(4, leafWeight)) };
  }

  const baseScore = (G * G) / (H + regLambda);
  let bestGain = 1e-4;
  let bestFeature = -1;
  let bestThreshold = 0;

  for (let f = 0; f < FEATURE_NAMES.length; f++) {
    const vals = indices.map((idx) => X[idx][f]).sort((a, b) => a - b);
    if (vals[vals.length - 1] - vals[0] < 1e-9) continue;

    for (let b = 1; b <= 7; b++) {
      const thr = vals[Math.floor((b / 8) * vals.length)];
      let gL = 0;
      let hL = 0;
      for (const idx of indices) {
        if (X[idx][f] <= thr) {
          gL += gradients[idx];
          hL += hessians[idx];
        }
      }
      const gR = G - gL;
      const hR = H - hL;
      if (hL < 1e-5 || hR < 1e-5) continue;

      const gain =
        0.5 * ((gL * gL) / (hL + regLambda) + (gR * gR) / (hR + regLambda) - baseScore);
      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = f;
        bestThreshold = thr;
      }
    }
  }

  if (bestFeature === -1) {
    return { leaf: true, value: Math.max(-4, Math.min(4, leafWeight)) };
  }

  const left: number[] = [];
  const right: number[] = [];
  for (const idx of indices) {
    if (X[idx][bestFeature] <= bestThreshold) left.push(idx);
    else right.push(idx);
  }
  if (left.length === 0 || right.length === 0) {
    return { leaf: true, value: Math.max(-4, Math.min(4, leafWeight)) };
  }

  importanceAccum[bestFeature] += bestGain;

  return {
    leaf: false,
    value: leafWeight,
    featureIdx: bestFeature,
    threshold: bestThreshold,
    left: fitRegressionStumpTree(
      X,
      gradients,
      hessians,
      left,
      depth + 1,
      maxDepth,
      regLambda,
      importanceAccum
    ),
    right: fitRegressionStumpTree(
      X,
      gradients,
      hessians,
      right,
      depth + 1,
      maxDepth,
      regLambda,
      importanceAccum
    ),
  };
}

function trainBoostedTrees(
  X: number[][],
  y: Array<0 | 1>,
  sampleWeights: number[],
  maxDepth: number
): BoostedModel {
  const n = X.length;
  let wPos = 0;
  let wNeg = 0;
  for (let i = 0; i < n; i++) {
    if (y[i] === 1) wPos += sampleWeights[i];
    else wNeg += sampleWeights[i];
  }
  const baseProb = Math.min(0.99, Math.max(0.01, wPos / Math.max(wPos + wNeg, 1e-6)));
  const baseLogit = Math.log(baseProb / (1 - baseProb));
  const rawPreds = new Array<number>(n).fill(baseLogit);
  const allIndices = Array.from({ length: n }, (_, i) => i);

  const nRounds = 26;
  const learningRate = 0.24;
  const regLambda = 1.8;
  const treeDepth = Math.min(3, Math.max(2, maxDepth - 1));
  const importance = new Array<number>(FEATURE_NAMES.length).fill(0);
  const trees: TreeNode[] = [];

  for (let r = 0; r < nRounds; r++) {
    const gradients = new Array<number>(n);
    const hessians = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      const p = sigmoid(rawPreds[i]);
      const w = sampleWeights[i];
      gradients[i] = w * (p - y[i]);
      hessians[i] = w * Math.max(p * (1 - p), 1e-4);
    }
    const tree = fitRegressionStumpTree(
      X,
      gradients,
      hessians,
      allIndices,
      0,
      treeDepth,
      regLambda,
      importance
    );
    trees.push(tree);
    for (let i = 0; i < n; i++) {
      rawPreds[i] += learningRate * predictTree(tree, X[i]);
    }
  }

  return { baseLogit, learningRate, trees, importance };
}

function predictBoosted(model: BoostedModel, x: number[]): number {
  let logit = model.baseLogit;
  for (let i = 0; i < model.trees.length; i++) {
    logit += model.learningRate * predictTree(model.trees[i], x);
  }
  return sigmoid(logit);
}

// ============================================================
// 5. Isolation Forest (Unsupervised Anomaly Detection)
// ============================================================
interface IsoNode {
  leaf: boolean;
  size: number;
  featureIdx?: number;
  splitVal?: number;
  left?: IsoNode;
  right?: IsoNode;
}

interface IsolationForestModel {
  trees: IsoNode[];
  subsampleSize: number;
  cn: number;
  importance: number[];
}

function buildIsoTree(
  X: number[][],
  indices: number[],
  depth: number,
  maxDepth: number,
  rng: () => number,
  featureSplits: number[]
): IsoNode {
  if (depth >= maxDepth || indices.length <= 1) {
    return { leaf: true, size: indices.length };
  }

  const d = FEATURE_NAMES.length;
  // Pick a random feature with non-zero variance
  let feat = Math.floor(rng() * d);
  let minVal = Infinity;
  let maxVal = -Infinity;
  for (let attempt = 0; attempt < 5; attempt++) {
    minVal = Infinity;
    maxVal = -Infinity;
    for (const idx of indices) {
      const v = X[idx][feat];
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    }
    if (maxVal - minVal > 1e-9) break;
    feat = (feat + 1) % d;
  }

  if (maxVal - minVal <= 1e-9) {
    return { leaf: true, size: indices.length };
  }

  const splitVal = minVal + rng() * (maxVal - minVal);
  const left: number[] = [];
  const right: number[] = [];
  for (const idx of indices) {
    if (X[idx][feat] < splitVal) left.push(idx);
    else right.push(idx);
  }
  if (left.length === 0 || right.length === 0) {
    return { leaf: true, size: indices.length };
  }

  featureSplits[feat] += 1 / (depth + 1);

  return {
    leaf: false,
    size: indices.length,
    featureIdx: feat,
    splitVal,
    left: buildIsoTree(X, left, depth + 1, maxDepth, rng, featureSplits),
    right: buildIsoTree(X, right, depth + 1, maxDepth, rng, featureSplits),
  };
}

function isoPathLength(node: IsoNode, x: number[], depth: number): number {
  if (node.leaf) {
    return depth + averagePathLength(node.size);
  }
  if (x[node.featureIdx!] < node.splitVal!) {
    return isoPathLength(node.left!, x, depth + 1);
  }
  return isoPathLength(node.right!, x, depth + 1);
}

function trainIsolationForest(X: number[][], seed: number): IsolationForestModel {
  const rng = createRng(seed + 907);
  const nTrees = 60;
  const subsampleSize = Math.min(256, X.length);
  const maxDepth = Math.ceil(Math.log2(subsampleSize));
  const importance = new Array<number>(FEATURE_NAMES.length).fill(0);
  const trees: IsoNode[] = [];

  for (let t = 0; t < nTrees; t++) {
    const sampleIndices: number[] = [];
    const used = new Set<number>();
    while (sampleIndices.length < subsampleSize) {
      const idx = Math.floor(rng() * X.length);
      if (!used.has(idx)) {
        used.add(idx);
        sampleIndices.push(idx);
      }
    }
    trees.push(buildIsoTree(X, sampleIndices, 0, maxDepth, rng, importance));
  }

  return {
    trees,
    subsampleSize,
    cn: averagePathLength(subsampleSize),
    importance,
  };
}

function predictIsoRawScore(model: IsolationForestModel, x: number[]): number {
  let avgLen = 0;
  for (let i = 0; i < model.trees.length; i++) {
    avgLen += isoPathLength(model.trees[i], x, 0);
  }
  avgLen /= model.trees.length;
  // Standard Liu et al. (2008) anomaly score s(x, n) = 2^(-E(h(x))/c(n))
  return Math.pow(2, -avgLen / Math.max(model.cn, 1e-6));
}

// ============================================================
// Evaluation Metrics (Fraud-Specific, Imbalance-Aware)
// ============================================================
function computeConfusion(
  labels: Array<0 | 1>,
  probs: number[],
  threshold: number
): ConfusionMatrix {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  for (let i = 0; i < labels.length; i++) {
    const pred = probs[i] >= threshold ? 1 : 0;
    const actual = labels[i];
    if (pred === 1 && actual === 1) tp++;
    else if (pred === 1 && actual === 0) fp++;
    else if (pred === 0 && actual === 0) tn++;
    else fn++;
  }
  return { tp, fp, tn, fn };
}

function trapezoidAuc(points: CurvePoint[]): number {
  let area = 0;
  for (let i = 1; i < points.length; i++) {
    area += (points[i].x - points[i - 1].x) * ((points[i].y + points[i - 1].y) / 2);
  }
  return Math.max(0, Math.min(1, area));
}

function buildEvaluation(
  key: ModelKey,
  name: string,
  shortName: string,
  family: 'Supervised' | 'Unsupervised',
  labels: Array<0 | 1>,
  probs: number[],
  decisionThreshold: number,
  importance: FeatureImportanceItem[],
  trainTimeMs: number
): ModelEvaluation {
  const cm = computeConfusion(labels, probs, decisionThreshold);
  const total = Math.max(labels.length, 1);
  const accuracy = (cm.tp + cm.tn) / total;
  const precision = cm.tp + cm.fp > 0 ? cm.tp / (cm.tp + cm.fp) : 0;
  const recall = cm.tp + cm.fn > 0 ? cm.tp / (cm.tp + cm.fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const fpr = cm.fp + cm.tn > 0 ? cm.fp / (cm.fp + cm.tn) : 0;

  // Sweep 40 evenly spaced thresholds + boundaries for smooth ROC and PR curves
  const steps = 40;
  const rocRaw: CurvePoint[] = [];
  const prRaw: CurvePoint[] = [];

  for (let s = steps; s >= 0; s--) {
    const thr = s / steps;
    const m = computeConfusion(labels, probs, thr);
    const tRec = m.tp + m.fn > 0 ? m.tp / (m.tp + m.fn) : 0;
    const tFpr = m.fp + m.tn > 0 ? m.fp / (m.fp + m.tn) : 0;
    const tPrec = m.tp + m.fp > 0 ? m.tp / (m.tp + m.fp) : 1;
    rocRaw.push({ x: tFpr, y: tRec, threshold: Number(thr.toFixed(2)) });
    prRaw.push({ x: tRec, y: tPrec, threshold: Number(thr.toFixed(2)) });
  }

  rocRaw.sort((a, b) => a.x - b.x || a.y - b.y);
  prRaw.sort((a, b) => a.x - b.x || b.y - a.y);

  // Anchor curves cleanly
  if (rocRaw[0].x > 0 || rocRaw[0].y > 0) {
    rocRaw.unshift({ x: 0, y: 0, threshold: 1 });
  }
  if (rocRaw[rocRaw.length - 1].x < 1 || rocRaw[rocRaw.length - 1].y < 1) {
    rocRaw.push({ x: 1, y: 1, threshold: 0 });
  }
  if (prRaw[0].x > 0) {
    prRaw.unshift({ x: 0, y: 1, threshold: 1 });
  }

  return {
    key,
    name,
    shortName,
    family,
    accuracy,
    precision,
    recall,
    f1,
    fpr,
    rocAuc: trapezoidAuc(rocRaw),
    prAuc: trapezoidAuc(prRaw),
    confusionMatrix: cm,
    rocCurve: rocRaw,
    prCurve: prRaw,
    featureImportance: importance,
    trainTimeMs: Math.round(trainTimeMs),
    testProbabilities: probs,
  };
}

/**
 * Full leak-free ML training & evaluation pipeline.
 * 1. Stratified split into train / test
 * 2. Fit StandardScaler strictly on X_train
 * 3. Apply SMOTE or class weighting strictly on X_train
 * 4. Train all 5 algorithms
 * 5. Evaluate all 5 on untouched scaled X_test
 */
export function trainFullModelSuite(
  records: TransactionRecord[],
  config: TrainingConfig,
  datasetSource: 'synthetic' | 'csv',
  datasetName: string
): TrainedModelSuite {
  const { train, test } = stratifiedSplit(records, config.testSplitRatio, config.randomSeed);

  const rawTrainX = train.map((r) => extractFeatureVector(r.features));
  const rawTrainY = train.map((r) => r.label);
  const rawTestX = test.map((r) => extractFeatureVector(r.features));
  const testLabels = test.map((r) => r.label);

  // Leak-free scaling: fit ONLY on rawTrainX
  const scaler = fitStandardScaler(rawTrainX);
  const scaledTrainXBase = rawTrainX.map((row) => transformWithScaler(row, scaler));
  const scaledTestX = rawTestX.map((row) => transformWithScaler(row, scaler));

  // Imbalance handling strictly on training set
  let trainX = scaledTrainXBase;
  let trainY = rawTrainY;
  if (config.imbalanceStrategy === 'smote') {
    const resampled = applySmote(scaledTrainXBase, rawTrainY, config.randomSeed, 0.45);
    trainX = resampled.X;
    trainY = resampled.y;
  }

  const posCount = trainY.filter((l) => l === 1).length || 1;
  const negCount = trainY.length - posCount || 1;
  const fraudClassWeight =
    config.imbalanceStrategy === 'class_weight' ? Math.min(18, negCount / posCount) : 1;
  const sampleWeights = trainY.map((label) => (label === 1 ? fraudClassWeight : 1));

  // 1. Logistic Regression
  const t0 = performance.now();
  const logModel = trainLogisticRegression(trainX, trainY, sampleWeights);
  const logTime = performance.now() - t0;
  const logProbs = scaledTestX.map((x) => predictLogistic(logModel, x));
  const logEval = buildEvaluation(
    'logistic_regression',
    'Logistic Regression',
    'LogReg',
    'Supervised',
    testLabels,
    logProbs,
    config.decisionThreshold,
    normalizeImportance(logModel.weights),
    logTime
  );

  // 2. Decision Tree
  const t1 = performance.now();
  const dtImp = new Array<number>(FEATURE_NAMES.length).fill(0);
  const dtTree = fitClassificationTree(
    trainX,
    trainY,
    sampleWeights,
    Array.from({ length: trainX.length }, (_, i) => i),
    0,
    config.maxTreeDepth,
    6,
    FEATURE_NAMES.length,
    createRng(config.randomSeed + 211),
    dtImp
  );
  const dtTime = performance.now() - t1;
  const dtProbs = scaledTestX.map((x) => predictTree(dtTree, x));
  const dtEval = buildEvaluation(
    'decision_tree',
    'Decision Tree',
    'Tree',
    'Supervised',
    testLabels,
    dtProbs,
    config.decisionThreshold,
    normalizeImportance(dtImp),
    dtTime
  );

  // 3. Random Forest
  const t2 = performance.now();
  const rfModel = trainRandomForest(trainX, trainY, sampleWeights, config.maxTreeDepth, config.randomSeed);
  const rfTime = performance.now() - t2;
  const rfProbs = scaledTestX.map((x) => predictRandomForest(rfModel.trees, x));
  const rfEval = buildEvaluation(
    'random_forest',
    'Random Forest',
    'RF',
    'Supervised',
    testLabels,
    rfProbs,
    config.decisionThreshold,
    normalizeImportance(rfModel.importance),
    rfTime
  );

  // 4. Gradient Boosted Trees (XGBoost-style)
  const t3 = performance.now();
  const xgbModel = trainBoostedTrees(trainX, trainY, sampleWeights, config.maxTreeDepth);
  const xgbTime = performance.now() - t3;
  const xgbProbs = scaledTestX.map((x) => predictBoosted(xgbModel, x));
  const xgbEval = buildEvaluation(
    'xgboost',
    'Gradient Boosting (XGBoost-style)',
    'XGB',
    'Supervised',
    testLabels,
    xgbProbs,
    config.decisionThreshold,
    normalizeImportance(xgbModel.importance),
    xgbTime
  );

  // 5. Isolation Forest (fitted ONLY on unresampled scaledTrainXBase — unsupervised!)
  const t4 = performance.now();
  const isoModel = trainIsolationForest(scaledTrainXBase, config.randomSeed);
  const isoTime = performance.now() - t4;

  // Calibrate raw Isolation Forest score range using training set quantiles
  const trainRawIso = scaledTrainXBase.map((x) => predictIsoRawScore(isoModel, x)).sort((a, b) => a - b);
  const isoLo = trainRawIso[Math.floor(trainRawIso.length * 0.1)] ?? 0.35;
  const isoHi = trainRawIso[Math.floor(trainRawIso.length * 0.995)] ?? 0.72;
  const normalizeIso = (raw: number) =>
    Math.max(0, Math.min(1, (raw - isoLo) / Math.max(isoHi - isoLo, 0.08)));

  const isoProbs = scaledTestX.map((x) => normalizeIso(predictIsoRawScore(isoModel, x)));
  // Evaluate anomaly detector at typical top-anomaly threshold (~0.55)
  const isoEval = buildEvaluation(
    'isolation_forest',
    'Isolation Forest',
    'IsoForest',
    'Unsupervised',
    testLabels,
    isoProbs,
    Math.max(0.45, Math.min(0.8, config.decisionThreshold + 0.08)),
    normalizeImportance(isoModel.importance),
    isoTime
  );

  const evaluations: Record<ModelKey, ModelEvaluation> = {
    logistic_regression: logEval,
    decision_tree: dtEval,
    random_forest: rfEval,
    xgboost: xgbEval,
    isolation_forest: isoEval,
  };

  // Best supervised model selected by Precision-Recall AUC (gold standard for imbalanced fraud)
  const supervisedKeys: Array<Exclude<ModelKey, 'isolation_forest'>> = [
    'logistic_regression',
    'decision_tree',
    'random_forest',
    'xgboost',
  ];
  const bestModelKey = supervisedKeys.reduce((best, k) =>
    evaluations[k].prAuc > evaluations[best].prAuc ? k : best
  );

  const legitStats = computeLegitStats(train);

  return {
    config,
    datasetSource,
    datasetName,
    totalRows: records.length,
    fraudCount: records.filter((r) => r.label === 1).length,
    legitimateCount: records.filter((r) => r.label === 0).length,
    trainCount: train.length,
    trainFraudCount: rawTrainY.filter((l) => l === 1).length,
    trainAfterResampleCount: trainX.length,
    trainAfterResampleFraudCount: trainY.filter((l) => l === 1).length,
    testCount: test.length,
    testFraudCount: testLabels.filter((l) => l === 1).length,
    scaler,
    legitMeans: legitStats.means,
    legitStds: legitStats.stds,
    evaluations,
    bestModelKey,
    testLabels,
    testAmounts: test.map((r) => r.features.Amount),
    testRecords: test,
    predictSupervised: (key, scaled) => {
      if (key === 'logistic_regression') return predictLogistic(logModel, scaled);
      if (key === 'decision_tree') return predictTree(dtTree, scaled);
      if (key === 'random_forest') return predictRandomForest(rfModel.trees, scaled);
      return predictBoosted(xgbModel, scaled);
    },
    predictAnomalyScore: (scaled) => normalizeIso(predictIsoRawScore(isoModel, scaled)),
    trainedAt: new Date().toISOString(),
  };
}
