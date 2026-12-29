export const FEATURE_NAMES = [
  'Time',
  'Amount',
  'V1',
  'V2',
  'V3',
  'V4',
  'V7',
  'V10',
  'V11',
  'V12',
  'V14',
  'V17',
] as const;

export type FeatureName = (typeof FEATURE_NAMES)[number];

export interface TransactionRecord {
  id: string;
  merchantLabel?: string;
  features: Record<FeatureName, number>;
  label: 0 | 1; // 0 = Legitimate, 1 = Fraudulent
}

export type ImbalanceStrategy = 'none' | 'class_weight' | 'smote';

export type ModelKey =
  | 'logistic_regression'
  | 'decision_tree'
  | 'random_forest'
  | 'xgboost'
  | 'isolation_forest';

export interface TrainingConfig {
  datasetSize: number;
  fraudRate: number; // e.g. 0.025 (2.5%)
  testSplitRatio: number; // e.g. 0.25
  imbalanceStrategy: ImbalanceStrategy;
  maxTreeDepth: number;
  randomSeed: number;
  decisionThreshold: number; // e.g. 0.5
}

export interface ScalerParams {
  means: number[];
  stds: number[];
}

export interface ConfusionMatrix {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface CurvePoint {
  x: number;
  y: number;
  threshold: number;
}

export interface FeatureImportanceItem {
  feature: FeatureName;
  importance: number; // normalized 0..1
}

export interface ModelEvaluation {
  key: ModelKey;
  name: string;
  shortName: string;
  family: 'Supervised' | 'Unsupervised';
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  fpr: number;
  rocAuc: number;
  prAuc: number;
  confusionMatrix: ConfusionMatrix;
  rocCurve: CurvePoint[];
  prCurve: CurvePoint[];
  featureImportance: FeatureImportanceItem[];
  trainTimeMs: number;
  testProbabilities: number[]; // probabilities or normalized anomaly scores on test set
}

export interface TrainedModelSuite {
  config: TrainingConfig;
  datasetSource: 'synthetic' | 'csv';
  datasetName: string;
  totalRows: number;
  fraudCount: number;
  legitimateCount: number;
  trainCount: number;
  trainFraudCount: number;
  trainAfterResampleCount: number;
  trainAfterResampleFraudCount: number;
  testCount: number;
  testFraudCount: number;
  scaler: ScalerParams;
  legitMeans: Record<FeatureName, number>;
  legitStds: Record<FeatureName, number>;
  evaluations: Record<ModelKey, ModelEvaluation>;
  bestModelKey: ModelKey;
  testLabels: Array<0 | 1>;
  testAmounts: number[];
  testRecords: TransactionRecord[];
  predictSupervised: (key: Exclude<ModelKey, 'isolation_forest'>, scaled: number[]) => number;
  predictAnomalyScore: (scaled: number[]) => number; // 0..1 normalized anomaly score
  trainedAt: string;
}

export interface RiskPolicy {
  supervisedModelKey: Exclude<ModelKey, 'isolation_forest'>;
  supervisedWeight: number; // 0..1
  anomalyWeight: number; // 1 - supervisedWeight
  lowMaxScore: number; // e.g. 34
  mediumMaxScore: number; // e.g. 69
  falsePositiveCost: number; // USD friction/manual review cost
  falseNegativeCost: number; // USD average fraud loss multiplier or fixed cost
}

export type RiskTier = 'Low' | 'Medium' | 'High';

export interface PipelineStepTrace {
  step: number;
  title: string;
  detail: string;
  status: 'passed' | 'warning' | 'flagged';
}

export interface ScoredTransaction {
  id: string;
  timestamp: string;
  merchantLabel: string;
  amount: number;
  timeSeconds: number;
  features: Record<FeatureName, number>;
  supervisedModelName: string;
  supervisedProbability: number; // 0..1
  anomalyScore: number; // 0..1
  riskScore: number; // 0..100
  riskTier: RiskTier;
  predictionLabel: 'Legitimate' | 'Suspicious' | 'Fraudulent';
  actualLabel?: 0 | 1;
  topDrivers: Array<{ feature: FeatureName; value: number; zScore: number }>;
  pipelineTrace: PipelineStepTrace[];
}

export interface ValidationIssue {
  field: string;
  message: string;
}
