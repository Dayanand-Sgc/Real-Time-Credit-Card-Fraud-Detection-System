import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  BookOpen,
  History,
  LayoutDashboard,
  Menu,
  SlidersHorizontal,
  ShieldCheck,
  X,
} from 'lucide-react';
import { BlueprintView } from './components/BlueprintView';
import { HistoryView } from './components/HistoryView';
import { ModelLabView } from './components/ModelLabView';
import { OverviewView } from './components/OverviewView';
import { PredictorView } from './components/PredictorView';
import { RiskPolicyView } from './components/RiskPolicyView';
import { generateSyntheticDataset, parseUploadedCsv } from './ml/dataset';
import { trainFullModelSuite } from './ml/models';
import {
  DEFAULT_RISK_POLICY,
  classifyRiskTier,
  scoreTransaction,
} from './ml/riskScoring';
import {
  RiskPolicy,
  ScoredTransaction,
  TrainedModelSuite,
  TrainingConfig,
  TransactionRecord,
} from './ml/types';

type NavKey = 'overview' | 'predictor' | 'models' | 'history' | 'policy' | 'blueprint';

const NAV_ITEMS: Array<{ key: NavKey; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { key: 'overview', label: 'Overview', icon: LayoutDashboard },
  { key: 'predictor', label: 'Live Predictor', icon: ShieldCheck },
  { key: 'models', label: 'Model Lab', icon: Activity },
  { key: 'history', label: 'History', icon: History },
  { key: 'policy', label: 'Risk Policy', icon: SlidersHorizontal },
  { key: 'blueprint', label: 'Project Blueprint', icon: BookOpen },
];

const INITIAL_CONFIG: TrainingConfig = {
  datasetSize: 1600,
  fraudRate: 0.035,
  testSplitRatio: 0.25,
  imbalanceStrategy: 'smote',
  maxTreeDepth: 4,
  randomSeed: 42,
  decisionThreshold: 0.5,
};

const STORAGE_HISTORY_KEY = 'fraudguard_history_v1';
const STORAGE_POLICY_KEY = 'fraudguard_policy_v1';

function seedHistoryFromSuite(
  suite: TrainedModelSuite,
  policy: RiskPolicy
): ScoredTransaction[] {
  // Select a real representative sample from held-out test set (all fraud test samples + sample legit)
  const frauds = suite.testRecords.filter((r) => r.label === 1).slice(0, 8);
  const legits = suite.testRecords.filter((r) => r.label === 0).slice(0, 22);
  const combined = [...frauds, ...legits];

  return combined
    .map((rec, i) =>
      scoreTransaction(suite, policy, rec.merchantLabel || 'Card Transaction', rec.features, {
        id: rec.id,
        actualLabel: rec.label,
        timestamp: new Date(Date.now() - i * 1000 * 60 * 14).toISOString(),
      })
    )
    .sort((a, b) => b.timestamp.localeCompare(a.timestamp));
}

export default function App() {
  const [activeNav, setActiveNav] = useState<NavKey>('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [config, setConfig] = useState<TrainingConfig>(INITIAL_CONFIG);
  const [customRecords, setCustomRecords] = useState<TransactionRecord[] | null>(null);
  const [customFileName, setCustomFileName] = useState<string | null>(null);
  const [csvError, setCsvError] = useState<string | null>(null);
  const [isTraining, setIsTraining] = useState(false);

  const [policy, setPolicy] = useState<RiskPolicy>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_POLICY_KEY);
      if (saved) return { ...DEFAULT_RISK_POLICY, ...JSON.parse(saved) };
    } catch {
      // Fallback to default policy
    }
    return DEFAULT_RISK_POLICY;
  });

  // Initial synchronous real ML training run so dashboard opens with authentic computed metrics
  const [suite, setSuite] = useState<TrainedModelSuite>(() => {
    const data = generateSyntheticDataset(
      INITIAL_CONFIG.datasetSize,
      INITIAL_CONFIG.fraudRate,
      INITIAL_CONFIG.randomSeed
    );
    return trainFullModelSuite(data, INITIAL_CONFIG, 'synthetic', 'Synthetic European PCA Dataset');
  });

  const [history, setHistory] = useState<ScoredTransaction[]>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_HISTORY_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (Array.isArray(parsed) && parsed.length > 0) return parsed;
      }
    } catch {
      // Seed freshly from real held-out test set below
    }
    return seedHistoryFromSuite(suite, policy);
  });

  const [selectedHistoryItem, setSelectedHistoryItem] = useState<ScoredTransaction | null>(null);
  const [latestScored, setLatestScored] = useState<ScoredTransaction | null>(
    () => history[0] ?? null
  );

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_POLICY_KEY, JSON.stringify(policy));
    } catch {
      // Ignore storage quota errors
    }
  }, [policy]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_HISTORY_KEY, JSON.stringify(history.slice(0, 150)));
    } catch {
      // Ignore storage quota errors
    }
  }, [history]);

  const handleUpdateAndTrain = useCallback(
    (nextConfig: TrainingConfig) => {
      setIsTraining(true);
      setCsvError(null);
      window.setTimeout(() => {
        const records =
          customRecords ??
          generateSyntheticDataset(
            nextConfig.datasetSize,
            nextConfig.fraudRate,
            nextConfig.randomSeed
          );
        const nextSuite = trainFullModelSuite(
          records,
          nextConfig,
          customRecords ? 'csv' : 'synthetic',
          customFileName || 'Synthetic European PCA Dataset'
        );
        setConfig(nextConfig);
        setSuite(nextSuite);
        // Ensure active policy supervised key matches trained suite
        setIsTraining(false);
      }, 24);
    },
    [customRecords, customFileName]
  );

  const handleUploadCsv = useCallback(
    (csvText: string, fileName: string) => {
      const parsed = parseUploadedCsv(csvText);
      if (parsed.error) {
        setCsvError(parsed.error);
        return;
      }
      setCsvError(null);
      setCustomRecords(parsed.records);
      setCustomFileName(fileName);
      setIsTraining(true);
      window.setTimeout(() => {
        const nextSuite = trainFullModelSuite(parsed.records, config, 'csv', fileName);
        setSuite(nextSuite);
        setHistory(seedHistoryFromSuite(nextSuite, policy));
        setIsTraining(false);
      }, 24);
    },
    [config, policy]
  );

  const handleResetToSynthetic = useCallback(() => {
    setCustomRecords(null);
    setCustomFileName(null);
    setCsvError(null);
    setIsTraining(true);
    window.setTimeout(() => {
      const data = generateSyntheticDataset(
        config.datasetSize,
        config.fraudRate,
        config.randomSeed
      );
      const nextSuite = trainFullModelSuite(
        data,
        config,
        'synthetic',
        'Synthetic European PCA Dataset'
      );
      setSuite(nextSuite);
      setHistory(seedHistoryFromSuite(nextSuite, policy));
      setIsTraining(false);
    }, 24);
  }, [config, policy]);

  const handleUpdatePolicy = useCallback(
    (nextPolicy: RiskPolicy) => {
      setPolicy(nextPolicy);
      // Dynamically re-score existing history rows with new policy weights & thresholds
      setHistory((prev) =>
        prev.map((item) => {
          const newCombined = Math.round(
            100 *
              (nextPolicy.supervisedWeight * item.supervisedProbability +
                nextPolicy.anomalyWeight * item.anomalyScore)
          );
          const clamped = Math.max(0, Math.min(100, newCombined));
          const { tier, label } = classifyRiskTier(clamped, nextPolicy);
          return {
            ...item,
            riskScore: clamped,
            riskTier: tier,
            predictionLabel: label,
          };
        })
      );
    },
    []
  );

  const handleRecordScored = useCallback((tx: ScoredTransaction) => {
    setLatestScored(tx);
    setHistory((prev) => [tx, ...prev]);
  }, []);

  const handleClearHistory = useCallback(() => {
    setHistory([]);
    setSelectedHistoryItem(null);
  }, []);

  const handleSelectHistoryFromOverview = useCallback((item: ScoredTransaction) => {
    setSelectedHistoryItem(item);
    setActiveNav('history');
  }, []);

  const activeLabel = useMemo(
    () => NAV_ITEMS.find((i) => i.key === activeNav)?.label ?? 'Overview',
    [activeNav]
  );

  const navigate = (key: string) => {
    setActiveNav(key as NavKey);
    setMobileMenuOpen(false);
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-60 lg:fixed lg:inset-y-0 bg-white border-r border-slate-200 z-20">
        <div className="h-16 px-5 flex items-center border-b border-slate-200">
          <button
            type="button"
            onClick={() => navigate('overview')}
            className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            FraudGuard ML
          </button>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeNav === item.key;
            return (
              <button
                key={item.key}
                type="button"
                onClick={() => navigate(item.key)}
                className={`w-full flex items-center gap-3 px-3 py-2.5 text-sm font-medium rounded-lg transition-colors whitespace-nowrap shrink-0 ${
                  active
                    ? 'bg-blue-50 text-blue-800'
                    : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-200 text-xs text-slate-500 space-y-1">
          <p className="font-medium text-slate-700">Academic ML Prototype</p>
          <p>
            Active model:{' '}
            <span className="font-mono text-slate-800">
              {suite.evaluations[policy.supervisedModelKey].shortName}
            </span>
          </p>
          <p className="tabular-nums">
            PR-AUC:{' '}
            <span className="font-mono text-slate-800">
              {suite.evaluations[policy.supervisedModelKey].prAuc.toFixed(3)}
            </span>
          </p>
        </div>
      </aside>

      {/* Mobile Drawer Overlay */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/40"
            onClick={() => setMobileMenuOpen(false)}
          />
          <aside className="relative w-64 max-w-[82vw] bg-white border-r border-slate-200 flex flex-col z-50">
            <div className="h-16 px-5 flex items-center justify-between border-b border-slate-200">
              <span className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap">
                FraudGuard ML
              </span>
              <button
                type="button"
                onClick={() => setMobileMenuOpen(false)}
                className="p-1.5 text-slate-500 hover:text-slate-900 rounded"
                aria-label="Close navigation menu"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav className="flex-1 px-3 py-4 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = activeNav === item.key;
                return (
                  <button
                    key={item.key}
                    type="button"
                    onClick={() => navigate(item.key)}
                    className={`w-full flex items-center gap-3 px-3 py-2.5 text-sm font-medium rounded-lg transition-colors whitespace-nowrap ${
                      active
                        ? 'bg-blue-50 text-blue-800'
                        : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    {item.label}
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content Shell */}
      <div className="flex-1 lg:pl-60 flex flex-col min-w-0">
        <header className="sticky top-0 z-10 h-16 bg-white/95 backdrop-blur border-b border-slate-200 px-4 sm:px-6 lg:px-8 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-2 -ml-2 text-slate-600 hover:text-slate-900 rounded-lg"
              aria-label="Open navigation menu"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0">
              <span className="text-slate-500 hidden sm:inline whitespace-nowrap">
                FraudGuard ML
              </span>
              <span className="text-slate-300 hidden sm:inline">/</span>
              <span className="font-semibold text-slate-900 truncate">{activeLabel}</span>
            </div>
          </div>

          <button
            type="button"
            onClick={() => navigate('predictor')}
            className="px-4 py-2 text-xs font-medium text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
          >
            Analyze Transaction
          </button>
        </header>

        <main className="flex-1 px-4 sm:px-6 lg:px-8 py-6 max-w-[1360px] w-full mx-auto">
          {activeNav === 'overview' && (
            <OverviewView
              suite={suite}
              policy={policy}
              history={history}
              onNavigate={navigate}
              onSelectHistoryItem={handleSelectHistoryFromOverview}
            />
          )}
          {activeNav === 'predictor' && (
            <PredictorView
              suite={suite}
              policy={policy}
              onRecordScored={handleRecordScored}
              latestScored={latestScored}
            />
          )}
          {activeNav === 'models' && (
            <ModelLabView
              suite={suite}
              config={config}
              isTraining={isTraining}
              csvError={csvError}
              onUpdateAndTrain={handleUpdateAndTrain}
              onUploadCsv={handleUploadCsv}
              onResetToSynthetic={handleResetToSynthetic}
            />
          )}
          {activeNav === 'history' && (
            <HistoryView
              history={history}
              selectedItem={selectedHistoryItem}
              onSelectItem={setSelectedHistoryItem}
              onClearHistory={handleClearHistory}
            />
          )}
          {activeNav === 'policy' && (
            <RiskPolicyView
              suite={suite}
              policy={policy}
              onUpdatePolicy={handleUpdatePolicy}
            />
          )}
          {activeNav === 'blueprint' && <BlueprintView />}
        </main>
      </div>
    </div>
  );
}
