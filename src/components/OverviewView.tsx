import React, { useMemo } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ArrowRight } from 'lucide-react';
import { RiskPolicy, ScoredTransaction, TrainedModelSuite } from '../ml/types';

interface OverviewViewProps {
  suite: TrainedModelSuite;
  policy: RiskPolicy;
  history: ScoredTransaction[];
  onNavigate: (tab: string) => void;
  onSelectHistoryItem: (item: ScoredTransaction) => void;
}

export const OverviewView: React.FC<OverviewViewProps> = ({
  suite,
  policy,
  history,
  onNavigate,
  onSelectHistoryItem,
}) => {
  const stats = useMemo(() => {
    const total = history.length;
    const highCount = history.filter((h) => h.riskTier === 'High').length;
    const mediumCount = history.filter((h) => h.riskTier === 'Medium').length;
    const lowCount = history.filter((h) => h.riskTier === 'Low').length;
    const fraudPct = total > 0 ? (highCount / total) * 100 : 0;
    const avgScore =
      total > 0 ? history.reduce((acc, h) => acc + h.riskScore, 0) / total : 0;

    return { total, highCount, mediumCount, lowCount, fraudPct, avgScore };
  }, [history]);

  const distributionData = useMemo(() => {
    const bins = Array.from({ length: 10 }, (_, i) => ({
      range: `${i * 10}–${i * 10 + (i === 9 ? 10 : 9)}`,
      midpoint: i * 10 + 5,
      count: 0,
    }));

    history.forEach((h) => {
      const idx = Math.min(9, Math.floor(h.riskScore / 10));
      bins[idx].count += 1;
    });
    return bins;
  }, [history]);

  const activeEval = suite.evaluations[policy.supervisedModelKey];
  const bestEval = suite.evaluations[suite.bestModelKey];

  const tierTextClass = (tier: ScoredTransaction['riskTier']) => {
    if (tier === 'High') return 'text-red-700 font-semibold';
    if (tier === 'Medium') return 'text-amber-700 font-semibold';
    return 'text-emerald-700 font-semibold';
  };

  const barColor = (midpoint: number) => {
    if (midpoint > policy.mediumMaxScore) return '#dc2626';
    if (midpoint > policy.lowMaxScore) return '#d97706';
    return '#15803d';
  };

  return (
    <div className="space-y-6">
      {/* Intro Context */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 border-b border-slate-200 pb-5">
        <div className="max-w-3xl">
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Credit Card Fraud Detection Overview
          </h1>
          <p className="mt-1.5 text-sm leading-relaxed text-slate-600">
            Hybrid academic workbench combining supervised classification, Isolation Forest anomaly
            detection, and configurable 0–100 risk scoring. All models below are trained live in
            your browser on{' '}
            <span className="font-medium text-slate-900">
              {suite.datasetSource === 'csv' ? suite.datasetName : 'synthetic European-style PCA data'}
            </span>{' '}
            with zero test-set data leakage.
          </p>
        </div>
        <div className="flex items-center gap-3 shrink-0">
          <button
            onClick={() => onNavigate('predictor')}
            className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-blue-700 rounded-lg hover:bg-blue-800 transition-colors whitespace-nowrap shrink-0"
          >
            Score New Transaction
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Total Transactions Analyzed</p>
          <p className="mt-2 text-3xl font-bold font-mono tabular-nums text-slate-900">
            {stats.total.toLocaleString()}
          </p>
          <p className="mt-1.5 text-xs text-slate-500 tabular-nums">
            Mean risk score: {stats.avgScore.toFixed(1)} / 100
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">High Risk (Fraudulent)</p>
          <p className="mt-2 text-3xl font-bold font-mono tabular-nums text-red-700">
            {stats.highCount.toLocaleString()}
          </p>
          <p className="mt-1.5 text-xs text-slate-500 tabular-nums">
            Score &gt; {policy.mediumMaxScore} · Blocked for review
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Low Risk (Legitimate)</p>
          <p className="mt-2 text-3xl font-bold font-mono tabular-nums text-emerald-700">
            {stats.lowCount.toLocaleString()}
          </p>
          <p className="mt-1.5 text-xs text-slate-500 tabular-nums">
            {stats.mediumCount} flagged Medium (Suspicious)
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <p className="text-xs font-medium text-slate-500">Flagged Fraud Percentage</p>
          <p className="mt-2 text-3xl font-bold font-mono tabular-nums text-slate-900">
            {stats.fraudPct.toFixed(1)}%
          </p>
          <p className="mt-1.5 text-xs text-slate-500 tabular-nums">
            Dataset base rate: {((suite.fraudCount / suite.totalRows) * 100).toFixed(2)}%
          </p>
        </div>
      </div>

      {/* Main Analytics Split */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 items-stretch">
        <div className="lg:col-span-2 bg-white border border-slate-200 rounded-xl p-5 flex flex-col">
          <div className="flex flex-wrap items-baseline justify-between gap-2 mb-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Fraud Risk Score Distribution
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Histogram across scored transactions · Low ≤ {policy.lowMaxScore} · Medium{' '}
                {policy.lowMaxScore + 1}–{policy.mediumMaxScore} · High &gt; {policy.mediumMaxScore}
              </p>
            </div>
            <button
              onClick={() => onNavigate('policy')}
              className="text-xs font-medium text-blue-700 hover:underline whitespace-nowrap shrink-0"
            >
              Adjust thresholds
            </button>
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={distributionData} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis
                  dataKey="range"
                  tick={{ fontSize: 11, fill: '#475569' }}
                  axisLine={{ stroke: '#cbd5e1' }}
                  tickLine={false}
                />
                <YAxis
                  allowDecimals={false}
                  tick={{ fontSize: 11, fill: '#475569' }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  cursor={{ fill: '#f1f5f9' }}
                  contentStyle={{
                    backgroundColor: '#ffffff',
                    border: '1px solid #cbd5e1',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="count" name="Transactions" radius={[4, 4, 0, 0]}>
                  {distributionData.map((entry, idx) => (
                    <Cell key={`cell-${idx}`} fill={barColor(entry.midpoint)} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Active Model Snapshot */}
        <div className="bg-white border border-slate-200 rounded-xl p-5 flex flex-col justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Active Scoring Models</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Held-out test metrics ({suite.testCount} untouched rows)
            </p>

            <div className="mt-4 pt-4 border-t border-slate-100 space-y-2.5 text-sm">
              <div className="flex items-center justify-between">
                <span className="text-slate-600">Supervised ({Math.round(policy.supervisedWeight * 100)}%)</span>
                <span className="font-medium text-slate-900">{activeEval.shortName}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-slate-600">Anomaly ({Math.round(policy.anomalyWeight * 100)}%)</span>
                <span className="font-medium text-slate-900">Isolation Forest</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-slate-600">Imbalance Strategy</span>
                <span className="font-medium text-slate-900 capitalize">
                  {suite.config.imbalanceStrategy.replace('_', ' ')}
                </span>
              </div>
            </div>

            <div className="mt-4 pt-4 border-t border-slate-100 grid grid-cols-2 gap-y-3 gap-x-4">
              <div>
                <p className="text-xs text-slate-500">PR-AUC</p>
                <p className="font-mono tabular-nums text-lg font-semibold text-slate-900">
                  {activeEval.prAuc.toFixed(3)}
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-500">ROC-AUC</p>
                <p className="font-mono tabular-nums text-lg font-semibold text-slate-900">
                  {activeEval.rocAuc.toFixed(3)}
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-500">Recall</p>
                <p className="font-mono tabular-nums text-lg font-semibold text-slate-900">
                  {(activeEval.recall * 100).toFixed(1)}%
                </p>
              </div>
              <div>
                <p className="text-xs text-slate-500">Precision</p>
                <p className="font-mono tabular-nums text-lg font-semibold text-slate-900">
                  {(activeEval.precision * 100).toFixed(1)}%
                </p>
              </div>
            </div>
          </div>

          <div className="mt-5 pt-4 border-t border-slate-100 flex items-center justify-between text-xs">
            <span className="text-slate-500">
              Top PR-AUC: <strong className="text-slate-800">{bestEval.shortName}</strong>
            </span>
            <button
              onClick={() => onNavigate('models')}
              className="font-medium text-blue-700 hover:underline whitespace-nowrap shrink-0"
            >
              Open Model Lab
            </button>
          </div>
        </div>
      </div>

      {/* Recent Transactions Table */}
      <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Recent Scored Transactions</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Click any row to inspect the risk score formula and top feature deviations.
            </p>
          </div>
          <button
            onClick={() => onNavigate('history')}
            className="text-xs font-medium text-blue-700 hover:underline whitespace-nowrap shrink-0"
          >
            View full history
          </button>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-left text-xs font-medium text-slate-500">
                <th className="py-2.5 px-5">Transaction ID</th>
                <th className="py-2.5 px-4">Merchant / Context</th>
                <th className="py-2.5 px-4 text-right">Amount</th>
                <th className="py-2.5 px-4 text-right">Fraud Prob.</th>
                <th className="py-2.5 px-4 text-right">Anomaly</th>
                <th className="py-2.5 px-4 text-right">Risk Score</th>
                <th className="py-2.5 px-5">Assessment</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {history.slice(0, 8).map((row) => (
                <tr
                  key={row.id}
                  onClick={() => onSelectHistoryItem(row)}
                  className="hover:bg-slate-50 cursor-pointer transition-colors"
                >
                  <td className="py-2.5 px-5 font-mono text-xs text-slate-600">{row.id}</td>
                  <td className="py-2.5 px-4 text-slate-900 font-medium">{row.merchantLabel}</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-900">
                    ${row.amount.toFixed(2)}
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                    {(row.supervisedProbability * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                    {(row.anomalyScore * 100).toFixed(1)}
                  </td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums font-semibold text-slate-900">
                    {row.riskScore} / 100
                  </td>
                  <td className={`py-2.5 px-5 text-xs ${tierTextClass(row.riskTier)}`}>
                    {row.riskTier} Risk · {row.predictionLabel}
                  </td>
                </tr>
              ))}
              {history.length === 0 && (
                <tr>
                  <td colSpan={7} className="py-10 text-center text-sm text-slate-500">
                    No transactions scored yet. Use the Live Predictor to score your first transaction.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Academic Scope Note */}
      <div className="pt-2 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
        <span>
          Academic prototype — not production banking software. Always validate thresholds against real business costs.
        </span>
        <button
          onClick={() => onNavigate('blueprint')}
          className="font-medium text-blue-700 hover:underline whitespace-nowrap shrink-0"
        >
          Explore downloadable Python &amp; Streamlit project
        </button>
      </div>
    </div>
  );
};
