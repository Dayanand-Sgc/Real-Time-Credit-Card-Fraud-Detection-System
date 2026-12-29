import { FEATURE_NAMES, FeatureName, ScalerParams, TransactionRecord } from './types';

/** Deterministic PRNG (Mulberry32) so experiments are reproducible like random_state=42. */
export function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Box-Muller normal sampler. */
export function sampleNormal(rng: () => number, mean = 0, std = 1): number {
  const u1 = Math.max(rng(), 1e-12);
  const u2 = rng();
  const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  return mean + z * std;
}

const LEGIT_MERCHANTS = [
  'Metro Supermarket',
  'Greenleaf Pharmacy',
  'City Transit Pass',
  'Harbor Coffee Co.',
  'Cornerstone Books',
  'Northside Electric',
  'FreshMart Grocery',
  'Midtown Bakery',
  'Pacific Fuel Station',
  'Central Telecom Bill',
];

const FRAUD_SCENARIOS = [
  'Cross-Border Electronics',
  'Unusual Gift Card Batch',
  'Late-Night Luxury Retail',
  'Digital Wallet Top-Up',
  'Rapid Online Jewelry',
  'Remote Wire Gateway',
];

/**
 * Generates a realistic imbalanced credit card dataset modeled on the structure
 * and predictive PCA directions of the Kaggle European Credit Card Fraud dataset
 * (Time, Amount, and top discriminative components V1, V2, V3, V4, V7, V10, V11, V12, V14, V17).
 * Includes intentional overlap between legitimate outliers and subtle frauds so
 * evaluation metrics (precision, recall, FPR, AUC) behave realistically rather than 100%.
 */
export function generateSyntheticDataset(
  count: number,
  fraudRate: number,
  seed: number
): TransactionRecord[] {
  const rng = createRng(seed);
  const records: TransactionRecord[] = [];
  const fraudTarget = Math.max(8, Math.round(count * fraudRate));
  const labels: Array<0 | 1> = Array.from({ length: count }, (_, i) => (i < fraudTarget ? 1 : 0));

  // Fisher-Yates shuffle labels
  for (let i = labels.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [labels[i], labels[j]] = [labels[j], labels[i]];
  }

  for (let i = 0; i < count; i++) {
    const label = labels[i];
    const isFraud = label === 1;
    // Some frauds are subtle ("borderline") and some legitimate txns are outliers
    const isHardCase = rng() < 0.24;
    const isLegitOutlier = !isFraud && rng() < 0.04;

    const timeBase = rng() * 172800; // 48 hours in seconds
    const time = isFraud && !isHardCase ? (rng() < 0.55 ? rng() * 21600 : timeBase) : timeBase;

    let amount: number;
    if (isFraud) {
      amount =
        rng() < 0.3
          ? Math.max(1.2, Number((rng() * 18).toFixed(2))) // card testing small charge
          : Math.max(25, Number((Math.exp(sampleNormal(rng, 5.4, 0.9))).toFixed(2)));
    } else if (isLegitOutlier) {
      amount = Math.max(120, Number((Math.exp(sampleNormal(rng, 6.0, 0.7))).toFixed(2)));
    } else {
      amount = Math.max(1, Number((Math.exp(sampleNormal(rng, 3.6, 1.05))).toFixed(2)));
    }
    amount = Math.min(amount, 4950);

    const strength = isFraud ? (isHardCase ? 0.5 : 1.0) : isLegitOutlier ? 0.42 : 0;

    const features: Record<FeatureName, number> = {
      Time: Number(time.toFixed(0)),
      Amount: Number(amount.toFixed(2)),
      V1: Number((sampleNormal(rng, -2.1 * strength, 1.45)).toFixed(3)),
      V2: Number((sampleNormal(rng, 1.75 * strength, 1.35)).toFixed(3)),
      V3: Number((sampleNormal(rng, -2.5 * strength, 1.5)).toFixed(3)),
      V4: Number((sampleNormal(rng, 2.2 * strength, 1.25)).toFixed(3)),
      V7: Number((sampleNormal(rng, -2.0 * strength, 1.4)).toFixed(3)),
      V10: Number((sampleNormal(rng, -2.75 * strength, 1.45)).toFixed(3)),
      V11: Number((sampleNormal(rng, 2.05 * strength, 1.15)).toFixed(3)),
      V12: Number((sampleNormal(rng, -2.95 * strength, 1.4)).toFixed(3)),
      V14: Number((sampleNormal(rng, -3.4 * strength, 1.55)).toFixed(3)),
      V17: Number((sampleNormal(rng, -2.65 * strength, 1.55)).toFixed(3)),
    };

    const merchantPool = isFraud ? FRAUD_SCENARIOS : LEGIT_MERCHANTS;
    const merchantLabel = merchantPool[Math.floor(rng() * merchantPool.length)];

    records.push({
      id: `TX-${String(100001 + i)}`,
      merchantLabel,
      features,
      label,
    });
  }

  return records;
}

/**
 * Parses an uploaded CSV containing Kaggle-style columns (Time, Amount, Class, V1..V28).
 * Safely trims whitespace, skips duplicates, handles missing numeric entries with column medians.
 */
export function parseUploadedCsv(csvText: string, maxRows = 4000): {
  records: TransactionRecord[];
  error?: string;
} {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  if (lines.length < 30) {
    return { records: [], error: 'CSV must contain at least 30 transaction rows (plus header).' };
  }

  const headers = lines[0].split(',').map((h) => h.replace(/^"|"$/g, '').trim());
  const headerIndex = new Map<string, number>();
  headers.forEach((h, i) => headerIndex.set(h.toLowerCase(), i));

  const classIdx = headerIndex.get('class');
  if (classIdx === undefined) {
    return { records: [], error: 'Missing required target column "Class" (0 = legitimate, 1 = fraud).' };
  }

  const missingFeatures = FEATURE_NAMES.filter((f) => !headerIndex.has(f.toLowerCase()));
  if (missingFeatures.length > 0) {
    return {
      records: [],
      error: `Missing required feature columns: ${missingFeatures.join(', ')}. Expected Kaggle creditcard.csv format.`,
    };
  }

  const seen = new Set<string>();
  const rawRows: Array<{ features: Array<number | null>; label: 0 | 1; id: string }> = [];

  for (let i = 1; i < lines.length && rawRows.length < maxRows; i++) {
    const line = lines[i];
    if (seen.has(line)) continue;
    seen.add(line);

    const cols = line.split(',').map((c) => c.replace(/^"|"$/g, '').trim());
    const rawClass = Number(cols[classIdx]);
    if (rawClass !== 0 && rawClass !== 1) continue;

    const features = FEATURE_NAMES.map((f) => {
      const idx = headerIndex.get(f.toLowerCase())!;
      const val = Number(cols[idx]);
      return Number.isFinite(val) ? val : null;
    });

    rawRows.push({
      id: `CSV-${String(100001 + i)}`,
      features,
      label: rawClass as 0 | 1,
    });
  }

  if (rawRows.length < 25) {
    return { records: [], error: 'Could not parse at least 25 valid rows from the CSV.' };
  }

  // Median imputation for any missing numeric cells
  const medians = FEATURE_NAMES.map((_, fIdx) => {
    const vals = rawRows
      .map((r) => r.features[fIdx])
      .filter((v): v is number => v !== null)
      .sort((a, b) => a - b);
    if (vals.length === 0) return 0;
    const mid = Math.floor(vals.length / 2);
    return vals.length % 2 === 0 ? (vals[mid - 1] + vals[mid]) / 2 : vals[mid];
  });

  const records: TransactionRecord[] = rawRows.map((r) => {
    const featObj = {} as Record<FeatureName, number>;
    FEATURE_NAMES.forEach((f, idx) => {
      featObj[f] = r.features[idx] ?? medians[idx];
    });
    return {
      id: r.id,
      merchantLabel: r.label === 1 ? 'Uploaded CSV (Fraud)' : 'Uploaded CSV (Legit)',
      features: featObj,
      label: r.label,
    };
  });

  const fraudCount = records.filter((r) => r.label === 1).length;
  if (fraudCount < 4) {
    return {
      records: [],
      error: `Only ${fraudCount} fraud rows found in the first ${maxRows} rows. Please upload a CSV containing at least 4 fraud examples.`,
    };
  }

  return { records };
}

export function extractFeatureVector(features: Record<FeatureName, number>): number[] {
  return FEATURE_NAMES.map((name) => features[name]);
}

/**
 * Stratified train/test split to preserve exact class imbalance ratio in both splits.
 */
export function stratifiedSplit(
  records: TransactionRecord[],
  testRatio: number,
  seed: number
): { train: TransactionRecord[]; test: TransactionRecord[] } {
  const rng = createRng(seed + 101);
  const legit = records.filter((r) => r.label === 0);
  const fraud = records.filter((r) => r.label === 1);

  const shuffle = <T,>(arr: T[]) => {
    const copy = [...arr];
    for (let i = copy.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    return copy;
  };

  const sLegit = shuffle(legit);
  const sFraud = shuffle(fraud);

  const legitTestCount = Math.max(1, Math.round(sLegit.length * testRatio));
  const fraudTestCount = Math.max(2, Math.round(sFraud.length * testRatio));

  const test = shuffle([
    ...sLegit.slice(0, legitTestCount),
    ...sFraud.slice(0, fraudTestCount),
  ]);
  const train = shuffle([
    ...sLegit.slice(legitTestCount),
    ...sFraud.slice(fraudTestCount),
  ]);

  return { train, test };
}

/**
 * Fits StandardScaler STRICTLY on training feature matrix X_train (zero data leakage).
 */
export function fitStandardScaler(matrix: number[][]): ScalerParams {
  const n = matrix.length;
  const d = FEATURE_NAMES.length;
  const means = new Array<number>(d).fill(0);
  const stds = new Array<number>(d).fill(1);

  if (n === 0) return { means, stds };

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) {
      means[j] += matrix[i][j];
    }
  }
  for (let j = 0; j < d; j++) {
    means[j] /= n;
  }

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) {
      const diff = matrix[i][j] - means[j];
      stds[j] += diff * diff;
    }
  }
  for (let j = 0; j < d; j++) {
    const variance = stds[j] / n;
    stds[j] = variance > 1e-12 ? Math.sqrt(variance) : 1;
  }

  return { means, stds };
}

export function transformWithScaler(vector: number[], scaler: ScalerParams): number[] {
  return vector.map((val, j) => (val - scaler.means[j]) / scaler.stds[j]);
}

/**
 * Applies SMOTE (Synthetic Minority Over-sampling Technique) ONLY to training data.
 * Interpolates between minority examples and their k=5 nearest minority neighbors.
 */
export function applySmote(
  X: number[][],
  y: Array<0 | 1>,
  seed: number,
  targetRatio = 0.5
): { X: number[][]; y: Array<0 | 1> } {
  const rng = createRng(seed + 777);
  const minority: number[][] = [];
  let majorityCount = 0;

  for (let i = 0; i < X.length; i++) {
    if (y[i] === 1) minority.push(X[i]);
    else majorityCount++;
  }

  const desiredMinority = Math.round(majorityCount * targetRatio);
  const toGenerate = desiredMinority - minority.length;
  if (minority.length < 2 || toGenerate <= 0) {
    return { X, y };
  }

  const k = Math.min(5, minority.length - 1);
  // Precompute k-nearest neighbors within minority set
  const neighbors: number[][][] = minority.map((point, idx) => {
    const dists = minority
      .map((other, j) => {
        if (idx === j) return { j, d: Infinity };
        let sum = 0;
        for (let f = 0; f < point.length; f++) {
          const diff = point[f] - other[f];
          sum += diff * diff;
        }
        return { j, d: sum };
      })
      .sort((a, b) => a.d - b.d)
      .slice(0, k);
    return dists.map((item) => minority[item.j]);
  });

  const outX = [...X];
  const outY = [...y];

  for (let s = 0; s < toGenerate; s++) {
    const idx = Math.floor(rng() * minority.length);
    const base = minority[idx];
    const nbrList = neighbors[idx];
    const nbr = nbrList[Math.floor(rng() * nbrList.length)];
    const alpha = rng();
    const synthetic = base.map((val, f) => val + alpha * (nbr[f] - val));
    outX.push(synthetic);
    outY.push(1);
  }

  return { X: outX, y: outY };
}

export function computeLegitStats(records: TransactionRecord[]): {
  means: Record<FeatureName, number>;
  stds: Record<FeatureName, number>;
} {
  const legit = records.filter((r) => r.label === 0);
  const means = {} as Record<FeatureName, number>;
  const stds = {} as Record<FeatureName, number>;

  FEATURE_NAMES.forEach((f) => {
    const vals = legit.map((r) => r.features[f]);
    const mean = vals.reduce((a, b) => a + b, 0) / Math.max(vals.length, 1);
    const variance =
      vals.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) / Math.max(vals.length, 1);
    means[f] = mean;
    stds[f] = variance > 1e-12 ? Math.sqrt(variance) : 1;
  });

  return { means, stds };
}
