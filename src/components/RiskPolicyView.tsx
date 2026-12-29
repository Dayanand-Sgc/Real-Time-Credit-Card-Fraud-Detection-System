import React, { useMemo } from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { simulateThresholdCosts } from '../ml/riskScoring';
import { ModelKey, RiskPolicy, TrainedModelSuite } from '../ml/types';

interface RiskPolicyViewProps {
  suite: TrainedModelSuite;
  policy: RiskPolicy;
  onUpdatePolicy: (next: RiskPolicy) => void;
}

const SUPERVISED_OPTIONS: Array<{ key: Exclude<ModelKey, 'isolation_forest'>; label: string }> = [
  { key: 'xgboost', label: 'Gradient Boosting (XGBoost-style)' },
  { key: 'random_forest', label: 'Random Forest' },
  { key: 'decision_tree', label: 'Decision Tree' },
  { key: 'logistic_regression', label: 'Logistic Regression' },
];

export const RiskPolicyView: React.FC<RiskPolicyViewProps> = ({
  suite,
  policy,
  onUpdatePolicy,
}) => {
  const costCurve = useMemo(() => simulateThresholdCosts(suite, policy), [suite, policy]);

  const optimalPoint = useMemo(
    () =>
      costCurve.reduce((best, p) => (p.totalCost < best.totalCost ? p : best), costCurve[0]),
    [costCurve]
  );

  const handleSupWeightChange = (val: number) => {
    const clamped = Math.round(val * 100) / 100;
    onUpdatePolicy({
      ...policy,
      supervisedWeight: clamped,
      anomalyWeight: Number((1 - clamped).toFixed(2)),
    });
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-200 pb-5">
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">
          Risk Scoring Policy &amp; Business-Cost Calibration
        </h1>
        <p className="mt-1.5 text-sm text-slate-600 max-w-3xl">
          Risk score combines supervised fraud probability and unsupervised Isolation Forest
          anomaly signal into a 0–100 score. Thresholds are <strong>never one-size-fits-all</strong>
          — calibrate them directly against false-positive friction and false-negative chargeback
          costs.
        </p>
      </div>

      {/* Formula Highlight */}
      <div className="bg-white border border-slate-200 rounded-xl p-5">
        <p className="text-xs font-medium text-slate-500">Active Hybrid Risk Scoring Formula</p>
        <p className="mt-2 font-mono text-sm sm:text-base text-slate-900">
          RiskScore = round(100 × ({policy.supervisedWeight.toFixed(2)} × P_fraud +{' '}
          {policy.anomalyWeight.toFixed(2)} × S_anomaly))
        </p>
        <div className="mt-3 pt-3 border-t border-slate-100 grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
          <p className="text-emerald-800">
            <strong>Low Risk (0 – {policy.lowMaxScore}):</strong> Approve automatically
          </p>
          <p className="text-amber-800">
            <strong>Medium Risk ({policy.lowMaxScore + 1} – {policy.mediumMaxScore}):</strong> Step-up OTP / manual review
          </p>
          <p className="text-red-800">
            <strong>High Risk ({policy.mediumMaxScore + 1} – 100):</strong> Flag / block transaction
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Sliders */}
        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-5 space-y-5">
          <h2 className="text-base font-semibold text-slate-900">Policy Controls</h2>

          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1">
              Active Supervised Classifier
            </label>
            <select
              value={policy.supervisedModelKey}
              onChange={(e) =>
                onUpdatePolicy({
                  ...policy,
                  supervisedModelKey: e.target.value as Exclude<ModelKey, 'isolation_forest'>,
                })
              }
              className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg bg-white text-slate-900"
            >
              {SUPERVISED_OPTIONS.map((opt) => (
                <option key={opt.key} value={opt.key}>
                  {opt.label} (PR-AUC {suite.evaluations[opt.key].prAuc.toFixed(3)})
                </option>
              ))}
            </select>
          </div>

          <div>
            <div className="flex justify-between text-xs font-medium text-slate-700 mb-1">
              <span>Supervised Weight</span>
              <span className="font-mono tabular-nums">
                {Math.round(policy.supervisedWeight * 100)}% / Anomaly{' '}
                {Math.round(policy.anomalyWeight * 100)}%
              </span>
            </div>
            <input
              type="range"
              min="0"
              max="1"
              step="0.05"
              value={policy.supervisedWeight}
              onChange={(e) => handleSupWeightChange(Number(e.target.value))}
              className="w-full accent-blue-700"
            />
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Low Max ({policy.lowMaxScore})
              </label>
              <input
                type="range"
                min="10"
                max="55"
                value={policy.lowMaxScore}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  onUpdatePolicy({
                    ...policy,
                    lowMaxScore: val,
                    mediumMaxScore: Math.max(policy.mediumMaxScore, val + 10),
                  });
                }}
                className="w-full accent-emerald-700"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Medium Max ({policy.mediumMaxScore})
              </label>
              <input
                type="range"
                min={policy.lowMaxScore + 10}
                max="95"
                value={policy.mediumMaxScore}
                onChange={(e) =>
                  onUpdatePolicy({ ...policy, mediumMaxScore: Number(e.target.value) })
                }
                className="w-full accent-amber-600"
              />
            </div>
          </div>

          <div className="pt-4 border-t border-slate-100 space-y-3">
            <p className="text-xs font-semibold text-slate-800">
              Assumed Business Error Costs (USD per transaction)
            </p>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-slate-600 mb-1">
                  False Positive Cost ($)
                </label>
                <input
                  type="number"
                  min={1}
                  max={500}
                  value={policy.falsePositiveCost}
                  onChange={(e) =>
                    onUpdatePolicy({
                      ...policy,
                      falsePositiveCost: Math.max(1, Number(e.target.value) || 1),
                    })
                  }
                  className="w-full px-3 py-2 text-sm font-mono tabular-nums border border-slate-300 rounded-lg"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-600 mb-1">
                  False Negative Cost ($)
                </label>
                <input
                  type="number"
                  min={10}
                  max={5000}
                  value={policy.falseNegativeCost}
                  onChange={(e) =>
                    onUpdatePolicy({
                      ...policy,
                      falseNegativeCost: Math.max(10, Number(e.target.value) || 10),
                    })
                  }
                  className="w-full px-3 py-2 text-sm font-mono tabular-nums border border-slate-300 rounded-lg"
                />
              </div>
            </div>
            <p className="text-xs text-slate-500 leading-relaxed">
              Changes immediately re-score transactions in your active session and update the
              cost-optimization curve on the right.
            </p>
          </div>
        </div>

        {/* Business Cost Simulation Chart */}
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-5 space-y-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Estimated Total Error Cost vs. Alert Threshold
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Computed on {suite.testCount} held-out test transactions (Total Cost = FP×$
                {policy.falsePositiveCost} + FN×${policy.falseNegativeCost}).
              </p>
            </div>
            <div className="text-xs text-slate-700 font-mono tabular-nums">
              Lowest cost at score ≥{' '}
              <strong className="text-blue-700">{optimalPoint.threshold}</strong> ($
              {optimalPoint.totalCost.toLocaleString()})
            </div>
          </div>

          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={costCurve} margin={{ top: 10, right: 16, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="threshold"
                  tick={{ fontSize: 11, fill: '#475569' }}
                  label={{ value: 'Risk Score Threshold', position: 'insideBottomRight', offset: -2, fontSize: 11 }}
                />
                <YAxis
                  tick={{ fontSize: 11, fill: '#475569' }}
                  tickFormatter={(v) => `$${v}`}
                />
                <Tooltip
                  formatter={(v: unknown, name: unknown) => [
                    name === 'totalCost' ? `$${Number(v).toLocaleString()}` : Number(v),
                    name === 'totalCost' ? 'Total Cost' : String(name),
                  ]}
                  labelFormatter={(l) => `Threshold ≥ ${l}`}
                  contentStyle={{ fontSize: '12px', borderRadius: '8px' }}
                />
                <ReferenceLine
                  x={optimalPoint.threshold}
                  stroke="#1d4ed8"
                  strokeDasharray="4 4"
                />
                <Line
                  type="monotone"
                  dataKey="totalCost"
                  stroke="#dc2626"
                  strokeWidth={2.5}
                  dot={{ r: 3 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="pt-3 border-t border-slate-100 grid grid-cols-3 gap-4 text-xs">
            <div>
              <p className="text-slate-500">At Optimal Threshold ({optimalPoint.threshold})</p>
              <p className="font-mono tabular-nums text-sm font-semibold text-slate-900 mt-0.5">
                {optimalPoint.falsePositives} FP · {optimalPoint.falseNegatives} FN
              </p>
            </div>
            <div>
              <p className="text-slate-500">Recall at Optimal</p>
              <p className="font-mono tabular-nums text-sm font-semibold text-slate-900 mt-0.5">
                {(optimalPoint.recall * 100).toFixed(1)}%
              </p>
            </div>
            <div>
              <p className="text-slate-500">Precision at Optimal</p>
              <p className="font-mono tabular-nums text-sm font-semibold text-slate-900 mt-0.5">
                {(optimalPoint.precision * 100).toFixed(1)}%
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
