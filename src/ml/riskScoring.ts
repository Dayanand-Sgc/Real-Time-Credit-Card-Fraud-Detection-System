import { extractFeatureVector, transformWithScaler } from './dataset';
import {
  FEATURE_NAMES,
  FeatureName,
  PipelineStepTrace,
  RiskPolicy,
  RiskTier,
  ScoredTransaction,
  TrainedModelSuite,
  ValidationIssue,
} from './types';

export const DEFAULT_RISK_POLICY: RiskPolicy = {
  supervisedModelKey: 'xgboost',
  supervisedWeight: 0.7,
  anomalyWeight: 0.3,
  lowMaxScore: 34,
  mediumMaxScore: 69,
  falsePositiveCost: 18,
  falseNegativeCost: 240,
};

export interface TransactionInputPayload {
  merchantLabel: string;
  features: Partial<Record<FeatureName, string | number>>;
}

export function validateTransactionInput(payload: TransactionInputPayload): {
  valid: boolean;
  issues: ValidationIssue[];
  parsedFeatures?: Record<FeatureName, number>;
} {
  const issues: ValidationIssue[] = [];
  const parsed = {} as Record<FeatureName, number>;

  for (const name of FEATURE_NAMES) {
    const raw = payload.features[name];
    if (raw === undefined || raw === null || String(raw).trim() === '') {
      issues.push({ field: name, message: `${name} is required and cannot be blank.` });
      continue;
    }
    const num = Number(raw);
    if (!Number.isFinite(num)) {
      issues.push({ field: name, message: `${name} must be a valid finite number.` });
      continue;
    }
    if (name === 'Amount' && num < 0) {
      issues.push({ field: 'Amount', message: 'Transaction amount cannot be negative.' });
    }
    if (name === 'Amount' && num > 100000) {
      issues.push({ field: 'Amount', message: 'Amount exceeds academic prototype cap ($100,000).' });
    }
    if (name === 'Time' && (num < 0 || num > 172800 * 7)) {
      issues.push({ field: 'Time', message: 'Time must be between 0 and 1,209,600 seconds.' });
    }
    if (name.startsWith('V') && Math.abs(num) > 40) {
      issues.push({ field: name, message: `${name} looks out of range (expected -40 to +40 for PCA component).` });
    }
    parsed[name] = num;
  }

  return {
    valid: issues.length === 0,
    issues,
    parsedFeatures: issues.length === 0 ? parsed : undefined,
  };
}

export function classifyRiskTier(score: number, policy: RiskPolicy): {
  tier: RiskTier;
  label: 'Legitimate' | 'Suspicious' | 'Fraudulent';
} {
  if (score <= policy.lowMaxScore) {
    return { tier: 'Low', label: 'Legitimate' };
  }
  if (score <= policy.mediumMaxScore) {
    return { tier: 'Medium', label: 'Suspicious' };
  }
  return { tier: 'High', label: 'Fraudulent' };
}

export function scoreTransaction(
  suite: TrainedModelSuite,
  policy: RiskPolicy,
  merchantLabel: string,
  features: Record<FeatureName, number>,
  options?: { id?: string; actualLabel?: 0 | 1; timestamp?: string }
): ScoredTransaction {
  const rawVector = extractFeatureVector(features);
  const scaledVector = transformWithScaler(rawVector, suite.scaler);

  const supervisedProbability = suite.predictSupervised(policy.supervisedModelKey, scaledVector);
  const anomalyScore = suite.predictAnomalyScore(scaledVector);

  const rawCombined =
    policy.supervisedWeight * supervisedProbability + policy.anomalyWeight * anomalyScore;
  const riskScore = Math.max(0, Math.min(100, Math.round(rawCombined * 100)));

  const { tier, label } = classifyRiskTier(riskScore, policy);
  const modelName = suite.evaluations[policy.supervisedModelKey].name;

  // Compute feature deviation vs legitimate training baseline (z-score explanation)
  const topDrivers = FEATURE_NAMES.map((feature) => {
    const zScore = (features[feature] - suite.legitMeans[feature]) / suite.legitStds[feature];
    return { feature, value: features[feature], zScore };
  })
    .sort((a, b) => Math.abs(b.zScore) - Math.abs(a.zScore))
    .slice(0, 6);

  const id = options?.id ?? `TX-${Math.floor(200000 + Math.random() * 799999)}`;
  const timestamp = options?.timestamp ?? new Date().toISOString();

  const pipelineTrace: PipelineStepTrace[] = [
    {
      step: 1,
      title: 'Accept transaction details',
      detail: `${merchantLabel} · Amount $${features.Amount.toFixed(2)} · Time ${features.Time}s`,
      status: 'passed',
    },
    {
      step: 2,
      title: 'Validate input schema',
      detail: `All ${FEATURE_NAMES.length} numeric features verified finite and within bounds.`,
      status: 'passed',
    },
    {
      step: 3,
      title: 'Preprocess & scale features',
      detail: `Applied training-fitted StandardScaler (Amount z=${scaledVector[1].toFixed(2)}, V14 z=${scaledVector[10].toFixed(2)}).`,
      status: 'passed',
    },
    {
      step: 4,
      title: 'Load active trained models',
      detail: `${modelName} + Isolation Forest (${suite.config.imbalanceStrategy.replace('_', ' ')}).`,
      status: 'passed',
    },
    {
      step: 5,
      title: 'Predict fraud probability',
      detail: `Supervised classifier estimated ${(supervisedProbability * 100).toFixed(1)}% fraud probability.`,
      status: supervisedProbability >= 0.7 ? 'flagged' : supervisedProbability >= 0.35 ? 'warning' : 'passed',
    },
    {
      step: 6,
      title: 'Run anomaly detection',
      detail: `Isolation Forest normalized anomaly signal: ${(anomalyScore * 100).toFixed(1)}/100.`,
      status: anomalyScore >= 0.7 ? 'flagged' : anomalyScore >= 0.45 ? 'warning' : 'passed',
    },
    {
      step: 7,
      title: 'Compute combined risk score',
      detail: `round(100 × (${policy.supervisedWeight.toFixed(2)} × ${supervisedProbability.toFixed(2)} + ${policy.anomalyWeight.toFixed(2)} × ${anomalyScore.toFixed(2)})) = ${riskScore}/100.`,
      status: tier === 'High' ? 'flagged' : tier === 'Medium' ? 'warning' : 'passed',
    },
    {
      step: 8,
      title: 'Assign risk category',
      detail: `${tier} Risk → Classified as ${label} (thresholds: Low ≤ ${policy.lowMaxScore}, Med ≤ ${policy.mediumMaxScore}).`,
      status: tier === 'High' ? 'flagged' : tier === 'Medium' ? 'warning' : 'passed',
    },
    {
      step: 9,
      title: 'Log to prediction history',
      detail: `Saved locally under transaction ID ${id}.`,
      status: 'passed',
    },
  ];

  return {
    id,
    timestamp,
    merchantLabel,
    amount: features.Amount,
    timeSeconds: features.Time,
    features,
    supervisedModelName: modelName,
    supervisedProbability,
    anomalyScore,
    riskScore,
    riskTier: tier,
    predictionLabel: label,
    actualLabel: options?.actualLabel,
    topDrivers,
    pipelineTrace,
  };
}

export interface ThresholdCostPoint {
  threshold: number;
  falsePositives: number;
  falseNegatives: number;
  truePositives: number;
  totalCost: number;
  precision: number;
  recall: number;
}

/**
 * Evaluates total business cost across risk score thresholds (10..95) on the held-out test set.
 */
export function simulateThresholdCosts(
  suite: TrainedModelSuite,
  policy: RiskPolicy
): ThresholdCostPoint[] {
  const supProbs = suite.evaluations[policy.supervisedModelKey].testProbabilities;
  const isoProbs = suite.evaluations.isolation_forest.testProbabilities;
  const combinedScores = supProbs.map((sp, i) =>
    Math.round(100 * (policy.supervisedWeight * sp + policy.anomalyWeight * isoProbs[i]))
  );

  const points: ThresholdCostPoint[] = [];
  for (let thr = 10; thr <= 95; thr += 5) {
    let tp = 0;
    let fp = 0;
    let fn = 0;
    for (let i = 0; i < suite.testLabels.length; i++) {
      const predFlag = combinedScores[i] >= thr ? 1 : 0;
      const actual = suite.testLabels[i];
      if (predFlag === 1 && actual === 1) tp++;
      else if (predFlag === 1 && actual === 0) fp++;
      else if (predFlag === 0 && actual === 1) fn++;
    }
    const precision = tp + fp > 0 ? tp / (tp + fp) : 1;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const totalCost = fp * policy.falsePositiveCost + fn * policy.falseNegativeCost;
    points.push({
      threshold: thr,
      falsePositives: fp,
      falseNegatives: fn,
      truePositives: tp,
      totalCost,
      precision,
      recall,
    });
  }

  return points;
}

export const TRANSACTION_PRESETS: Array<{
  id: string;
  name: string;
  description: string;
  merchantLabel: string;
  features: Record<FeatureName, string>;
}> = [
  {
    id: 'legit_grocery',
    name: 'Normal Grocery',
    description: 'Typical daytime retail purchase near baseline PCA values.',
    merchantLabel: 'FreshMart Grocery',
    features: {
      Time: '48200',
      Amount: '54.20',
      V1: '0.18',
      V2: '-0.12',
      V3: '0.35',
      V4: '-0.21',
      V7: '0.09',
      V10: '0.24',
      V11: '-0.14',
      V12: '0.31',
      V14: '0.22',
      V17: '0.15',
    },
  },
  {
    id: 'borderline_travel',
    name: 'Borderline Travel',
    description: 'Higher amount purchase with moderate deviation for review.',
    merchantLabel: 'AeroLine Bookings',
    features: {
      Time: '94500',
      Amount: '890.00',
      V1: '-1.35',
      V2: '1.05',
      V3: '-1.42',
      V4: '1.18',
      V7: '-0.95',
      V10: '-1.38',
      V11: '1.12',
      V12: '-1.45',
      V14: '-1.65',
      V17: '-1.20',
    },
  },
  {
    id: 'high_risk_fraud',
    name: 'Suspected Card Fraud',
    description: 'Late-night high-value purchase with extreme V14/V12/V10 anomaly.',
    merchantLabel: 'Cross-Border Electronics',
    features: {
      Time: '11240',
      Amount: '1485.90',
      V1: '-3.10',
      V2: '2.75',
      V3: '-3.65',
      V4: '3.22',
      V7: '-2.85',
      V10: '-4.12',
      V11: '3.05',
      V12: '-4.28',
      V14: '-4.95',
      V17: '-3.90',
    },
  },
  {
    id: 'invalid_input',
    name: 'Invalid Input Test',
    description: 'Triggers input validation guardrails (negative amount & NaN).',
    merchantLabel: 'Malformed Payload',
    features: {
      Time: '4500',
      Amount: '-42.00',
      V1: '0.10',
      V2: 'abc',
      V3: '0.00',
      V4: '0.00',
      V7: '0.00',
      V10: '0.00',
      V11: '0.00',
      V12: '0.00',
      V14: '0.00',
      V17: '0.00',
    },
  },
];
