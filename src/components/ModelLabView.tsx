import React, { useRef, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Upload, RefreshCw } from 'lucide-react';
import {
  ImbalanceStrategy,
  ModelKey,
  TrainedModelSuite,
  TrainingConfig,
} from '../ml/types';

interface ModelLabViewProps {
  suite: TrainedModelSuite;
  config: TrainingConfig;
  isTraining: boolean;
  csvError: string | null;
  onUpdateAndTrain: (nextConfig: TrainingConfig) => void;
  onUploadCsv: (csvText: string, fileName: string) => void;
  onResetToSynthetic: () => void;
}

const ALGORITHM_EXPLANATIONS: Record<ModelKey, string> = {
  logistic_regression:
    'Linear baseline that computes a weighted sum of standardized features and passes it through a sigmoid function to estimate fraud probability. Fast and highly interpretable.',
  decision_tree:
    'Splits transactions into a hierarchy of yes/no threshold rules (e.g., V14 ≤ -2.4) to isolate fraud using Gini impurity. Easy to visualize, though prone to overfitting if too deep.',
  random_forest:
    'Bagged ensemble of multiple decision trees trained on bootstrapped subsets with random feature selection. Averaging tree votes sharply reduces variance and stabilizes recall.',
  xgboost:
    'Gradient-boosted sequence of regularized shallow trees where each new tree corrects residual log-loss errors made by prior trees. Strong tabular benchmark for fraud detection.',
  isolation_forest:
    'Unsupervised anomaly detector that isolates points via random splits. Unusual transactions require fewer splits to isolate, yielding higher anomaly scores even without fraud labels.',
};

const MODEL_ORDER: ModelKey[] = [
  'logistic_regression',
  'decision_tree',
  'random_forest',
  'xgboost',
  'isolation_forest',
];

export const ModelLabView: React.FC<ModelLabViewProps> = ({
  suite,
  config,
  isTraining,
  csvError,
  onUpdateAndTrain,
  onUploadCsv,
  onResetToSynthetic,
}) => {
  const [draftConfig, setDraftConfig] = useState<TrainingConfig>(config);
  const [selectedModel, setSelectedModel] = useState<ModelKey>(suite.bestModelKey);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const selectedEval = suite.evaluations[selectedModel];
  const cm = selectedEval.confusionMatrix;

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        onUploadCsv(reader.result, file.name);
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 border-b border-slate-200 pb-5">
        <div className="max-w-3xl">
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Model Training &amp; Evaluation Lab
          </h1>
          <p className="mt-1.5 text-sm text-slate-600">
            Experiment with class imbalance strategies (SMOTE vs. Class Weighting vs. None), tree
            depth, and decision thresholds. Every metric below is freshly computed from the held-out
            test split after leak-free scaling.
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv"
            onChange={handleFileChange}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
          >
            <Upload className="w-3.5 h-3.5" />
            Upload Kaggle CSV
          </button>
          {suite.datasetSource === 'csv' && (
            <button
              type="button"
              onClick={onResetToSynthetic}
              className="px-3 py-2 text-xs font-medium text-slate-600 border border-slate-200 rounded-lg hover:bg-slate-50 whitespace-nowrap shrink-0"
            >
              Use Demo Data
            </button>
          )}
        </div>
      </div>

      {csvError && (
        <div className="bg-red-50 border border-red-200 rounded-lg p-3.5 text-xs text-red-700">
          {csvError}
        </div>
      )}

      {/* Training Controls */}
      <div className="bg-white border border-slate-200 rounded-xl p-5">
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4 items-end">
          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1">
              Imbalance Strategy (train-only)
            </label>
            <select
              value={draftConfig.imbalanceStrategy}
              onChange={(e) =>
                setDraftConfig((c) => ({
                  ...c,
                  imbalanceStrategy: e.target.value as ImbalanceStrategy,
                }))
              }
              className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg bg-white text-slate-900"
            >
              <option value="smote">SMOTE Oversampling</option>
              <option value="class_weight">Balanced Class Weight</option>
              <option value="none">None (Raw Imbalanced)</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1">
              Synthetic Fraud Rate ({(draftConfig.fraudRate * 100).toFixed(1)}%)
            </label>
            <input
              type="range"
              min="0.01"
              max="0.08"
              step="0.005"
              disabled={suite.datasetSource === 'csv'}
              value={draftConfig.fraudRate}
              onChange={(e) =>
                setDraftConfig((c) => ({ ...c, fraudRate: Number(e.target.value) }))
              }
              className="w-full accent-blue-700"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1">
              Max Tree Depth ({draftConfig.maxTreeDepth})
            </label>
            <input
              type="range"
              min="2"
              max="7"
              step="1"
              value={draftConfig.maxTreeDepth}
              onChange={(e) =>
                setDraftConfig((c) => ({ ...c, maxTreeDepth: Number(e.target.value) }))
              }
              className="w-full accent-blue-700"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1">
              Decision Threshold ({draftConfig.decisionThreshold.toFixed(2)})
            </label>
            <input
              type="range"
              min="0.15"
              max="0.85"
              step="0.05"
              value={draftConfig.decisionThreshold}
              onChange={(e) =>
                setDraftConfig((c) => ({ ...c, decisionThreshold: Number(e.target.value) }))
              }
              className="w-full accent-blue-700"
            />
          </div>

          <div>
            <button
              type="button"
              disabled={isTraining}
              onClick={() => onUpdateAndTrain(draftConfig)}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2 text-sm font-medium text-white bg-blue-700 rounded-lg hover:bg-blue-800 disabled:opacity-60 transition-colors whitespace-nowrap"
            >
              <RefreshCw className={`w-4 h-4 ${isTraining ? 'animate-spin' : ''}`} />
              {isTraining ? 'Training…' : 'Train All 5 Models'}
            </button>
          </div>
        </div>

        <div className="mt-4 pt-3.5 border-t border-slate-100 flex flex-wrap items-center gap-x-6 gap-y-1 text-xs text-slate-600 tabular-nums">
          <span>
            Dataset: <strong className="text-slate-900">{suite.totalRows.toLocaleString()}</strong> rows (
            {suite.fraudCount} fraud, {((suite.fraudCount / suite.totalRows) * 100).toFixed(2)}%)
          </span>
          <span>
            Train split: <strong className="text-slate-900">{suite.trainCount.toLocaleString()}</strong> →{' '}
            <strong className="text-slate-900">{suite.trainAfterResampleCount.toLocaleString()}</strong> rows (
            {suite.trainAfterResampleFraudCount} fraud after resampling)
          </span>
          <span>
            Held-out test split:{' '}
            <strong className="text-slate-900">{suite.testCount.toLocaleString()}</strong> untouched rows (
            {suite.testFraudCount} fraud)
          </span>
        </div>
      </div>

      {/* Model Comparison Table */}
      <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200">
          <h2 className="text-base font-semibold text-slate-900">Algorithm Comparison Matrix</h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Why Accuracy alone misleads: with only{' '}
            {((suite.fraudCount / suite.totalRows) * 100).toFixed(1)}% fraud, predicting
            &ldquo;Legitimate&rdquo; for every row achieves{' '}
            {(100 - (suite.fraudCount / suite.totalRows) * 100).toFixed(1)}% accuracy while catching
            0% of frauds. Best supervised model selected by <strong>PR-AUC</strong>.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-left text-xs font-medium text-slate-500">
                <th className="py-2.5 px-5">Algorithm</th>
                <th className="py-2.5 px-3">Type</th>
                <th className="py-2.5 px-3 text-right">Accuracy</th>
                <th className="py-2.5 px-3 text-right">Precision</th>
                <th className="py-2.5 px-3 text-right">Recall</th>
                <th className="py-2.5 px-3 text-right">F1</th>
                <th className="py-2.5 px-3 text-right">PR-AUC</th>
                <th className="py-2.5 px-3 text-right">ROC-AUC</th>
                <th className="py-2.5 px-3 text-right">FPR</th>
                <th className="py-2.5 px-5 text-right">Train ms</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {MODEL_ORDER.map((key) => {
                const ev = suite.evaluations[key];
                const isBest = key === suite.bestModelKey;
                const isSelected = key === selectedModel;
                return (
                  <tr
                    key={key}
                    onClick={() => setSelectedModel(key)}
                    className={`cursor-pointer transition-colors ${
                      isSelected ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                    }`}
                  >
                    <td className="py-2.5 px-5 font-medium text-slate-900">
                      {ev.name}
                      {isBest && (
                        <span className="ml-2 text-xs font-semibold text-blue-700">
                          · Best PR-AUC
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 px-3 text-xs text-slate-600">{ev.family}</td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                      {(ev.accuracy * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900">
                      {(ev.precision * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900">
                      {(ev.recall * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900">
                      {(ev.f1 * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums font-semibold text-blue-800">
                      {ev.prAuc.toFixed(3)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900">
                      {ev.rocAuc.toFixed(3)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                      {(ev.fpr * 100).toFixed(2)}%
                    </td>
                    <td className="py-2.5 px-5 text-right font-mono tabular-nums text-slate-500">
                      {ev.trainTimeMs}ms
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Selected Algorithm Inspector */}
      <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 pb-4 border-b border-slate-100">
          <div>
            <h2 className="text-base font-semibold text-slate-900">{selectedEval.name}</h2>
            <p className="text-xs text-slate-600 mt-1 max-w-3xl leading-relaxed">
              {ALGORITHM_EXPLANATIONS[selectedModel]}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-lg shrink-0">
            {MODEL_ORDER.map((k) => (
              <button
                key={k}
                type="button"
                onClick={() => setSelectedModel(k)}
                className={`px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  selectedModel === k
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {suite.evaluations[k].shortName}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Confusion Matrix */}
          <div>
            <h3 className="text-sm font-semibold text-slate-900 mb-3">Confusion Matrix</h3>
            <div className="grid grid-cols-2 gap-2 text-center">
              <div className="bg-emerald-50 border border-emerald-200 rounded-lg p-4">
                <p className="text-xs font-medium text-emerald-800">True Negative (TN)</p>
                <p className="mt-1 text-2xl font-bold font-mono tabular-nums text-emerald-900">
                  {cm.tn}
                </p>
                <p className="text-[11px] text-emerald-700 mt-0.5">Legit approved</p>
              </div>
              <div className="bg-amber-50 border border-amber-200 rounded-lg p-4">
                <p className="text-xs font-medium text-amber-800">False Positive (FP)</p>
                <p className="mt-1 text-2xl font-bold font-mono tabular-nums text-amber-900">
                  {cm.fp}
                </p>
                <p className="text-[11px] text-amber-700 mt-0.5">False alarm</p>
              </div>
              <div className="bg-red-50 border border-red-200 rounded-lg p-4">
                <p className="text-xs font-medium text-red-800">False Negative (FN)</p>
                <p className="mt-1 text-2xl font-bold font-mono tabular-nums text-red-900">
                  {cm.fn}
                </p>
                <p className="text-[11px] text-red-700 mt-0.5">Missed fraud</p>
              </div>
              <div className="bg-blue-50 border border-blue-200 rounded-lg p-4">
                <p className="text-xs font-medium text-blue-800">True Positive (TP)</p>
                <p className="mt-1 text-2xl font-bold font-mono tabular-nums text-blue-900">
                  {cm.tp}
                </p>
                <p className="text-[11px] text-blue-700 mt-0.5">Fraud caught</p>
              </div>
            </div>
          </div>

          {/* Precision-Recall Curve */}
          <div>
            <h3 className="text-sm font-semibold text-slate-900 mb-3">
              Precision-Recall Curve (AUC: {selectedEval.prAuc.toFixed(3)})
            </h3>
            <div className="h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={selectedEval.prCurve} margin={{ top: 5, right: 10, left: -18, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis
                    type="number"
                    dataKey="x"
                    domain={[0, 1]}
                    tick={{ fontSize: 10, fill: '#475569' }}
                    label={{ value: 'Recall', position: 'insideBottomRight', offset: -2, fontSize: 10 }}
                  />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: '#475569' }} />
                  <Tooltip
                    formatter={(v: unknown) => [Number(v).toFixed(3), 'Precision']}
                    labelFormatter={(l) => `Recall: ${Number(l).toFixed(2)}`}
                    contentStyle={{ fontSize: '11px', borderRadius: '8px' }}
                  />
                  <Line type="monotone" dataKey="y" stroke="#1d4ed8" strokeWidth={2.5} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* ROC Curve */}
          <div>
            <h3 className="text-sm font-semibold text-slate-900 mb-3">
              ROC Curve (AUC: {selectedEval.rocAuc.toFixed(3)})
            </h3>
            <div className="h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={selectedEval.rocCurve} margin={{ top: 5, right: 10, left: -18, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis
                    type="number"
                    dataKey="x"
                    domain={[0, 1]}
                    tick={{ fontSize: 10, fill: '#475569' }}
                    label={{ value: 'FPR', position: 'insideBottomRight', offset: -2, fontSize: 10 }}
                  />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: '#475569' }} />
                  <Tooltip
                    formatter={(v: unknown) => [Number(v).toFixed(3), 'TPR (Recall)']}
                    labelFormatter={(l) => `FPR: ${Number(l).toFixed(2)}`}
                    contentStyle={{ fontSize: '11px', borderRadius: '8px' }}
                  />
                  <Line type="monotone" dataKey="y" stroke="#0f766e" strokeWidth={2.5} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>

        {/* Feature Importance */}
        <div className="pt-4 border-t border-slate-100">
          <h3 className="text-sm font-semibold text-slate-900 mb-3">
            Feature Importance ({selectedEval.shortName})
          </h3>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={selectedEval.featureImportance.slice(0, 10)}
                margin={{ top: 4, right: 16, left: -12, bottom: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="feature" tick={{ fontSize: 11, fill: '#334155' }} />
                <YAxis tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} tick={{ fontSize: 11, fill: '#475569' }} />
                <Tooltip
                  formatter={(v: unknown) => [`${(Number(v) * 100).toFixed(1)}%`, 'Relative Importance']}
                  contentStyle={{ fontSize: '12px', borderRadius: '8px' }}
                />
                <Bar dataKey="importance" fill="#1e40af" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
};
