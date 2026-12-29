import React, { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AlertCircle, CheckCircle2, AlertTriangle, RotateCcw } from 'lucide-react';
import {
  TRANSACTION_PRESETS,
  scoreTransaction,
  validateTransactionInput,
} from '../ml/riskScoring';
import {
  FEATURE_NAMES,
  FeatureName,
  RiskPolicy,
  ScoredTransaction,
  TrainedModelSuite,
  ValidationIssue,
} from '../ml/types';

interface PredictorViewProps {
  suite: TrainedModelSuite;
  policy: RiskPolicy;
  onRecordScored: (tx: ScoredTransaction) => void;
  latestScored: ScoredTransaction | null;
}

const DEFAULT_PRESET = TRANSACTION_PRESETS[0];

export const PredictorView: React.FC<PredictorViewProps> = ({
  suite,
  policy,
  onRecordScored,
  latestScored,
}) => {
  const [merchantLabel, setMerchantLabel] = useState(DEFAULT_PRESET.merchantLabel);
  const [inputs, setInputs] = useState<Record<FeatureName, string>>({ ...DEFAULT_PRESET.features });
  const [issues, setIssues] = useState<ValidationIssue[]>([]);
  const [result, setResult] = useState<ScoredTransaction | null>(latestScored);

  const applyPreset = (presetId: string) => {
    const preset = TRANSACTION_PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    setMerchantLabel(preset.merchantLabel);
    setInputs({ ...preset.features });
    setIssues([]);
  };

  const handleFieldChange = (name: FeatureName, value: string) => {
    setInputs((prev) => ({ ...prev, [name]: value }));
    if (issues.length > 0) {
      setIssues((prev) => prev.filter((item) => item.field !== name));
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const validation = validateTransactionInput({
      merchantLabel,
      features: inputs,
    });
    if (!validation.valid || !validation.parsedFeatures) {
      setIssues(validation.issues);
      return;
    }
    setIssues([]);
    const scored = scoreTransaction(
      suite,
      policy,
      merchantLabel.trim() || 'Manual Input',
      validation.parsedFeatures
    );
    setResult(scored);
    onRecordScored(scored);
  };

  const scoreColor = (tier: ScoredTransaction['riskTier']) => {
    if (tier === 'High') return '#dc2626';
    if (tier === 'Medium') return '#d97706';
    return '#15803d';
  };

  // Semicircle SVG gauge arc geometry
  const gaugeAngle = result ? (result.riskScore / 100) * Math.PI : 0;
  const radius = 84;
  const cx = 110;
  const cy = 104;
  const endX = cx - radius * Math.cos(gaugeAngle);
  const endY = cy - radius * Math.sin(gaugeAngle);
  const largeArc = 0;

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-200 pb-5">
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">
          Real-Time Transaction Predictor
        </h1>
        <p className="mt-1.5 text-sm text-slate-600 max-w-3xl">
          Enter transaction features below to execute the full 9-step inference pipeline: input
          validation, training-fitted scaling, supervised probability, Isolation Forest anomaly
          signal, and configurable 0–100 risk categorization.
        </p>
      </div>

      {/* Preset Selector Strip */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-medium text-slate-500 mr-1">Load sample scenario:</span>
        {TRANSACTION_PRESETS.map((preset) => (
          <button
            key={preset.id}
            type="button"
            onClick={() => applyPreset(preset.id)}
            className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 hover:border-slate-300 transition-colors whitespace-nowrap shrink-0"
          >
            {preset.name}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left: Input Form */}
        <form
          onSubmit={handleSubmit}
          className="xl:col-span-5 bg-white border border-slate-200 rounded-xl p-5 space-y-5"
        >
          <div>
            <h2 className="text-base font-semibold text-slate-900">Transaction Details</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Time, Amount, and key PCA components matching the European Credit Card dataset.
            </p>
          </div>

          <div className="space-y-3">
            <div>
              <label htmlFor="merchantLabel" className="block text-xs font-medium text-slate-700 mb-1">
                Merchant / Context Label
              </label>
              <input
                id="merchantLabel"
                type="text"
                value={merchantLabel}
                onChange={(e) => setMerchantLabel(e.target.value)}
                className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg bg-white text-slate-900 focus:border-blue-700 focus:outline-none"
                placeholder="e.g. FreshMart Grocery"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              {(['Time', 'Amount'] as FeatureName[]).map((field) => {
                const hasError = issues.some((i) => i.field === field);
                return (
                  <div key={field}>
                    <label
                      htmlFor={`field-${field}`}
                      className="block text-xs font-medium text-slate-700 mb-1"
                    >
                      {field === 'Amount' ? 'Amount (USD)' : 'Time (seconds)'}
                    </label>
                    <input
                      id={`field-${field}`}
                      type="text"
                      value={inputs[field]}
                      onChange={(e) => handleFieldChange(field, e.target.value)}
                      className={`w-full px-3 py-2 text-sm font-mono tabular-nums border rounded-lg bg-white text-slate-900 focus:outline-none ${
                        hasError ? 'border-red-500 bg-red-50/40' : 'border-slate-300 focus:border-blue-700'
                      }`}
                    />
                  </div>
                );
              })}
            </div>
          </div>

          <div className="pt-4 border-t border-slate-100">
            <p className="text-xs font-medium text-slate-700 mb-2.5">
              Top Predictive PCA Components (V-features)
            </p>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
              {FEATURE_NAMES.filter((f) => f.startsWith('V')).map((field) => {
                const hasError = issues.some((i) => i.field === field);
                return (
                  <div key={field}>
                    <label
                      htmlFor={`field-${field}`}
                      className="block text-xs font-mono text-slate-500 mb-1"
                    >
                      {field}
                    </label>
                    <input
                      id={`field-${field}`}
                      type="text"
                      value={inputs[field]}
                      onChange={(e) => handleFieldChange(field, e.target.value)}
                      className={`w-full px-2.5 py-1.5 text-sm font-mono tabular-nums border rounded-lg bg-white text-slate-900 focus:outline-none ${
                        hasError ? 'border-red-500 bg-red-50/40' : 'border-slate-300 focus:border-blue-700'
                      }`}
                    />
                  </div>
                );
              })}
            </div>
          </div>

          {issues.length > 0 && (
            <div className="bg-red-50 border border-red-200 rounded-lg p-3.5 space-y-1">
              <div className="flex items-center gap-2 text-xs font-semibold text-red-800">
                <AlertCircle className="w-4 h-4 shrink-0" />
                Input Validation Failed ({issues.length} issue{issues.length > 1 ? 's' : ''})
              </div>
              <ul className="pl-6 list-disc text-xs text-red-700 space-y-0.5">
                {issues.map((issue, idx) => (
                  <li key={`${issue.field}-${idx}`}>{issue.message}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="flex items-center gap-3 pt-2">
            <button
              type="submit"
              className="flex-1 px-4 py-2.5 text-sm font-medium text-white bg-blue-700 rounded-lg hover:bg-blue-800 transition-colors whitespace-nowrap"
            >
              Analyze Transaction
            </button>
            <button
              type="button"
              onClick={() => applyPreset('legit_grocery')}
              className="inline-flex items-center gap-1.5 px-3 py-2.5 text-sm font-medium text-slate-700 border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset
            </button>
          </div>
        </form>

        {/* Right: Result Gauge, Signals & Deviation Chart */}
        <div className="xl:col-span-7 space-y-6">
          {result ? (
            <>
              <div className="bg-white border border-slate-200 rounded-xl p-5">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6 items-center">
                  {/* Gauge SVG */}
                  <div className="flex flex-col items-center">
                    <svg
                      viewBox="0 0 220 120"
                      className="w-full max-w-[260px]"
                      aria-label={`Risk score ${result.riskScore} out of 100`}
                    >
                      {/* Track arc */}
                      <path
                        d={`M ${cx - radius} ${cy} A ${radius} ${radius} 0 0 1 ${cx + radius} ${cy}`}
                        fill="none"
                        stroke="#e2e8f0"
                        strokeWidth="16"
                        strokeLinecap="round"
                      />
                      {/* Active value arc */}
                      {result.riskScore > 0 && (
                        <path
                          d={`M ${cx - radius} ${cy} A ${radius} ${radius} 0 ${largeArc} 1 ${endX.toFixed(2)} ${endY.toFixed(2)}`}
                          fill="none"
                          stroke={scoreColor(result.riskTier)}
                          strokeWidth="16"
                          strokeLinecap="round"
                        />
                      )}
                      <text
                        x={cx}
                        y={cy - 18}
                        textAnchor="middle"
                        className="font-mono font-bold fill-slate-900"
                        style={{ fontSize: '34px' }}
                      >
                        {result.riskScore}
                      </text>
                      <text
                        x={cx}
                        y={cy + 2}
                        textAnchor="middle"
                        className="fill-slate-500"
                        style={{ fontSize: '12px' }}
                      >
                        Risk Score (0–100)
                      </text>
                    </svg>
                    <p
                      className="mt-1 text-sm font-semibold"
                      style={{ color: scoreColor(result.riskTier) }}
                    >
                      {result.riskTier} Risk · {result.predictionLabel}
                    </p>
                  </div>

                  {/* Breakdown Math */}
                  <div className="space-y-3 text-sm">
                    <div className="pb-3 border-b border-slate-100">
                      <p className="text-xs text-slate-500">Transaction</p>
                      <p className="font-semibold text-slate-900 mt-0.5">
                        {result.merchantLabel}{' '}
                        <span className="font-mono font-normal text-slate-600">
                          (${result.amount.toFixed(2)})
                        </span>
                      </p>
                      <p className="text-xs font-mono text-slate-400 mt-0.5">{result.id}</p>
                    </div>

                    <div className="flex items-center justify-between">
                      <span className="text-slate-600">
                        Supervised ({result.supervisedModelName.split(' ')[0]})
                      </span>
                      <span className="font-mono tabular-nums font-semibold text-slate-900">
                        {(result.supervisedProbability * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-slate-600">Isolation Forest Anomaly</span>
                      <span className="font-mono tabular-nums font-semibold text-slate-900">
                        {(result.anomalyScore * 100).toFixed(1)} / 100
                      </span>
                    </div>
                    <div className="pt-2 border-t border-slate-100 text-xs font-mono text-slate-600 leading-relaxed">
                      Formula: {policy.supervisedWeight.toFixed(2)}×
                      {(result.supervisedProbability * 100).toFixed(1)} +{' '}
                      {policy.anomalyWeight.toFixed(2)}×{(result.anomalyScore * 100).toFixed(1)} ≈{' '}
                      <strong className="text-slate-900">{result.riskScore}</strong>
                    </div>
                  </div>
                </div>
              </div>

              {/* Per-Feature Deviation vs Legitimate Mean */}
              <div className="bg-white border border-slate-200 rounded-xl p-5">
                <h3 className="text-base font-semibold text-slate-900">
                  Top Feature Deviations (z-score vs. Legitimate Baseline)
                </h3>
                <p className="text-xs text-slate-500 mt-0.5 mb-4">
                  Shows which standardized features shifted farthest from normal cardholder transactions.
                </p>
                <div className="h-52 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={result.topDrivers}
                      layout="vertical"
                      margin={{ top: 0, right: 20, left: 10, bottom: 0 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                      <XAxis type="number" tick={{ fontSize: 11, fill: '#475569' }} />
                      <YAxis
                        type="category"
                        dataKey="feature"
                        tick={{ fontSize: 11, fill: '#334155' }}
                        width={54}
                      />
                      <ReferenceLine x={0} stroke="#64748b" />
                      <Tooltip
                        formatter={(val: unknown) => [`${Number(val).toFixed(2)} σ`, 'Deviation']}
                        contentStyle={{
                          backgroundColor: '#fff',
                          border: '1px solid #cbd5e1',
                          borderRadius: '8px',
                          fontSize: '12px',
                        }}
                      />
                      <Bar dataKey="zScore" radius={[0, 4, 4, 0]}>
                        {result.topDrivers.map((d, i) => (
                          <Cell
                            key={`drv-${i}`}
                            fill={Math.abs(d.zScore) >= 2.2 ? '#dc2626' : '#1d4ed8'}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* 9-Step Pipeline Trace */}
              <div className="bg-white border border-slate-200 rounded-xl p-5">
                <h3 className="text-base font-semibold text-slate-900 mb-3">
                  Real-Time Prediction Pipeline Trace
                </h3>
                <ol className="divide-y divide-slate-100">
                  {result.pipelineTrace.map((step) => (
                    <li key={step.step} className="py-2.5 flex items-start gap-3 text-sm">
                      <span className="mt-0.5 shrink-0">
                        {step.status === 'flagged' ? (
                          <AlertCircle className="w-4 h-4 text-red-600" />
                        ) : step.status === 'warning' ? (
                          <AlertTriangle className="w-4 h-4 text-amber-600" />
                        ) : (
                          <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                        )}
                      </span>
                      <div className="min-w-0">
                        <p className="font-medium text-slate-900">
                          {step.step}. {step.title}
                        </p>
                        <p className="text-xs text-slate-600 mt-0.5 font-mono leading-relaxed break-words">
                          {step.detail}
                        </p>
                      </div>
                    </li>
                  ))}
                </ol>
              </div>
            </>
          ) : (
            <div className="bg-white border border-slate-200 rounded-xl p-10 text-center text-sm text-slate-500">
              Submit a transaction on the left to inspect its risk score and pipeline trace.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
