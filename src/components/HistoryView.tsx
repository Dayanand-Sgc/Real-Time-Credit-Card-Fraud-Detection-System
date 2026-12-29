import React, { useMemo, useState } from 'react';
import { Download, Search, Trash2, X } from 'lucide-react';
import { RiskTier, ScoredTransaction } from '../ml/types';

interface HistoryViewProps {
  history: ScoredTransaction[];
  selectedItem: ScoredTransaction | null;
  onSelectItem: (item: ScoredTransaction | null) => void;
  onClearHistory: () => void;
}

export const HistoryView: React.FC<HistoryViewProps> = ({
  history,
  selectedItem,
  onSelectItem,
  onClearHistory,
}) => {
  const [tierFilter, setTierFilter] = useState<'All' | RiskTier>('All');
  const [query, setQuery] = useState('');

  const filtered = useMemo(() => {
    return history.filter((item) => {
      if (tierFilter !== 'All' && item.riskTier !== tierFilter) return false;
      if (query.trim()) {
        const q = query.trim().toLowerCase();
        return (
          item.id.toLowerCase().includes(q) ||
          item.merchantLabel.toLowerCase().includes(q) ||
          item.predictionLabel.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [history, tierFilter, query]);

  const exportCsv = () => {
    if (filtered.length === 0) return;
    const headers = [
      'id',
      'timestamp',
      'merchantLabel',
      'amount',
      'timeSeconds',
      'supervisedProbability',
      'anomalyScore',
      'riskScore',
      'riskTier',
      'predictionLabel',
    ];
    const rows = filtered.map((r) =>
      [
        r.id,
        r.timestamp,
        `"${r.merchantLabel.replace(/"/g, '""')}"`,
        r.amount.toFixed(2),
        r.timeSeconds,
        r.supervisedProbability.toFixed(4),
        r.anomalyScore.toFixed(4),
        r.riskScore,
        r.riskTier,
        r.predictionLabel,
      ].join(',')
    );
    const blob = new Blob([[headers.join(','), ...rows].join('\n')], {
      type: 'text/csv;charset=utf-8;',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'fraud_prediction_history.csv';
    a.click();
    URL.revokeObjectURL(url);
  };

  const tierTextClass = (tier: RiskTier) => {
    if (tier === 'High') return 'text-red-700 font-semibold';
    if (tier === 'Medium') return 'text-amber-700 font-semibold';
    return 'text-emerald-700 font-semibold';
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-slate-200 pb-5">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Transaction History Ledger
          </h1>
          <p className="mt-1.5 text-sm text-slate-600">
            Stored locally in your browser via <span className="font-mono text-xs">localStorage</span>.
            Filter by risk tier, search merchants, or export CSV records for documentation.
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={exportCsv}
            disabled={filtered.length === 0}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 disabled:opacity-50 whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" />
            Export CSV
          </button>
          <button
            type="button"
            onClick={onClearHistory}
            disabled={history.length === 0}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-red-700 bg-white border border-slate-200 rounded-lg hover:bg-red-50 disabled:opacity-50 whitespace-nowrap shrink-0"
          >
            <Trash2 className="w-3.5 h-3.5" />
            Clear
          </button>
        </div>
      </div>

      {/* Filter Toolbar */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
        <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg w-fit">
          {(['All', 'Low', 'Medium', 'High'] as const).map((tier) => (
            <button
              key={tier}
              type="button"
              onClick={() => setTierFilter(tier)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                tierFilter === tier
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {tier} {tier !== 'All' ? 'Risk' : `(${history.length})`}
            </button>
          ))}
        </div>

        <div className="relative w-full md:w-72">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search ID or merchant..."
            className="w-full pl-9 pr-3 py-2 text-sm border border-slate-200 rounded-lg bg-white text-slate-900 focus:border-blue-700 focus:outline-none"
          />
        </div>
      </div>

      {/* Table + Optional Inspector */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        <div
          className={`${
            selectedItem ? 'xl:col-span-8' : 'xl:col-span-12'
          } bg-white border border-slate-200 rounded-xl overflow-hidden`}
        >
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-left text-xs font-medium text-slate-500">
                  <th className="py-2.5 px-4">ID</th>
                  <th className="py-2.5 px-4">Merchant</th>
                  <th className="py-2.5 px-4 text-right">Amount</th>
                  <th className="py-2.5 px-4 text-right">Prob.</th>
                  <th className="py-2.5 px-4 text-right">Anomaly</th>
                  <th className="py-2.5 px-4 text-right">Score</th>
                  <th className="py-2.5 px-4">Tier</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filtered.map((item) => {
                  const isSel = selectedItem?.id === item.id;
                  return (
                    <tr
                      key={item.id}
                      onClick={() => onSelectItem(item)}
                      className={`cursor-pointer transition-colors ${
                        isSel ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                      }`}
                    >
                      <td className="py-2.5 px-4 font-mono text-xs text-slate-600">{item.id}</td>
                      <td className="py-2.5 px-4 font-medium text-slate-900">{item.merchantLabel}</td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-900">
                        ${item.amount.toFixed(2)}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                        {(item.supervisedProbability * 100).toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                        {(item.anomalyScore * 100).toFixed(1)}
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono tabular-nums font-semibold text-slate-900">
                        {item.riskScore}
                      </td>
                      <td className={`py-2.5 px-4 text-xs ${tierTextClass(item.riskTier)}`}>
                        {item.riskTier}
                      </td>
                    </tr>
                  );
                })}
                {filtered.length === 0 && (
                  <tr>
                    <td colSpan={7} className="py-10 text-center text-sm text-slate-500">
                      No matching transactions found. Adjust your filters or score a new transaction.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>

        {selectedItem && (
          <div className="xl:col-span-4 bg-white border border-slate-200 rounded-xl p-5 space-y-4">
            <div className="flex items-start justify-between gap-2 pb-3 border-b border-slate-100">
              <div>
                <p className="text-xs font-mono text-slate-500">{selectedItem.id}</p>
                <h2 className="text-base font-semibold text-slate-900 mt-0.5">
                  {selectedItem.merchantLabel}
                </h2>
                <p className={`text-xs mt-1 ${tierTextClass(selectedItem.riskTier)}`}>
                  {selectedItem.riskTier} Risk · {selectedItem.predictionLabel} ({selectedItem.riskScore}/100)
                </p>
              </div>
              <button
                type="button"
                onClick={() => onSelectItem(null)}
                className="p-1 text-slate-400 hover:text-slate-700 rounded"
                aria-label="Close transaction inspector"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="space-y-2 text-xs">
              <div className="flex justify-between">
                <span className="text-slate-500">Amount</span>
                <span className="font-mono tabular-nums font-medium text-slate-900">
                  ${selectedItem.amount.toFixed(2)}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-500">Model</span>
                <span className="text-slate-900 font-medium">{selectedItem.supervisedModelName}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-500">Supervised Probability</span>
                <span className="font-mono tabular-nums text-slate-900">
                  {(selectedItem.supervisedProbability * 100).toFixed(2)}%
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-500">Anomaly Score</span>
                <span className="font-mono tabular-nums text-slate-900">
                  {(selectedItem.anomalyScore * 100).toFixed(1)} / 100
                </span>
              </div>
              {selectedItem.actualLabel !== undefined && (
                <div className="flex justify-between">
                  <span className="text-slate-500">Ground Truth (Test Sample)</span>
                  <span className="font-medium text-slate-900">
                    {selectedItem.actualLabel === 1 ? 'Actual Fraud (1)' : 'Actual Legitimate (0)'}
                  </span>
                </div>
              )}
            </div>

            <div className="pt-3 border-t border-slate-100">
              <p className="text-xs font-semibold text-slate-800 mb-2">
                Top Feature Deviations
              </p>
              <div className="space-y-1.5 text-xs">
                {selectedItem.topDrivers.map((d) => (
                  <div key={d.feature} className="flex items-center justify-between font-mono">
                    <span className="text-slate-600">{d.feature} = {d.value.toFixed(2)}</span>
                    <span className={Math.abs(d.zScore) >= 2.2 ? 'text-red-700 font-semibold' : 'text-slate-700'}>
                      {d.zScore >= 0 ? '+' : ''}{d.zScore.toFixed(2)}σ
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
