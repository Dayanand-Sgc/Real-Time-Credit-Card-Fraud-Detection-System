import React, { useState } from 'react';
import JSZip from 'jszip';
import { Check, Copy, Download, FileCode, FolderTree } from 'lucide-react';
import {
  ADVANCED_EXTENSIONS,
  ETHICS_AND_LIMITATIONS,
  FOLDER_STRUCTURE_TREE,
  INTERVIEW_POINTS,
  PYTHON_PROJECT_FILES,
  SCREENSHOT_CHECKLIST,
  WINDOWS_SETUP_STEPS,
} from '../data/pythonProject';

type BlueprintTab = 'architecture' | 'code' | 'setup' | 'portfolio';

export const BlueprintView: React.FC = () => {
  const [subTab, setSubTab] = useState<BlueprintTab>('architecture');
  const [selectedFilePath, setSelectedFilePath] = useState(PYTHON_PROJECT_FILES[0].path);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [zipping, setZipping] = useState(false);

  const activeFile =
    PYTHON_PROJECT_FILES.find((f) => f.path === selectedFilePath) ?? PYTHON_PROJECT_FILES[0];

  const copyText = async (text: string, id: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1800);
    } catch {
      // Ignore clipboard failure in restricted iframes
    }
  };

  const downloadSingleFile = (path: string, content: string) => {
    const fileName = path.split('/').pop() || 'file.py';
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = fileName;
    a.click();
    URL.revokeObjectURL(url);
  };

  const downloadProjectZip = async () => {
    setZipping(true);
    try {
      const zip = new JSZip();
      const root = zip.folder('credit_card_fraud_detection');
      if (root) {
        PYTHON_PROJECT_FILES.forEach((file) => {
          root.file(file.path, file.code);
        });
        root.file('data/raw/.gitkeep', '# Place creditcard.csv downloaded from Kaggle here.\n');
        root.file('models/.gitkeep', '# Saved joblib model artifacts appear here after training.\n');
        root.file('notebooks/.gitkeep', '# Add Jupyter EDA notebooks here.\n');
        root.file('docs/.gitkeep', '# Add presentation notes and report PDFs here.\n');
      }
      const blob = await zip.generateAsync({ type: 'blob' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'credit_card_fraud_detection_python.zip';
      a.click();
      URL.revokeObjectURL(url);
    } finally {
      setZipping(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 border-b border-slate-200 pb-5">
        <div className="max-w-3xl">
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Academic Project Blueprint (Python &amp; Streamlit)
          </h1>
          <p className="mt-1.5 text-sm text-slate-600">
            Complete step-by-step reference to run this exact project locally on Windows using VS
            Code, Scikit-learn, XGBoost, Imbalanced-learn, Joblib, pytest, and Streamlit.
          </p>
        </div>
        <button
          type="button"
          disabled={zipping}
          onClick={downloadProjectZip}
          className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-blue-700 rounded-lg hover:bg-blue-800 disabled:opacity-60 transition-colors whitespace-nowrap shrink-0"
        >
          <Download className="w-4 h-4" />
          {zipping ? 'Packaging ZIP…' : 'Download Python Project (.zip)'}
        </button>
      </div>

      {/* Sub-navigation Tabs */}
      <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-lg w-fit">
        {[
          { id: 'architecture', label: 'Architecture & Dataset' },
          { id: 'code', label: 'Folder & Python Code' },
          { id: 'setup', label: 'Windows Setup' },
          { id: 'portfolio', label: 'Ethics & Portfolio' },
        ].map((tab) => (
          <button
            key={tab.id}
            type="button"
            onClick={() => setSubTab(tab.id as BlueprintTab)}
            className={`px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              subTab === tab.id
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {/* TAB 1: Architecture & Dataset */}
      {subTab === 'architecture' && (
        <div className="space-y-6">
          <div className="bg-white border border-slate-200 rounded-xl p-5">
            <h2 className="text-base font-semibold text-slate-900 mb-4">
              End-to-End System Architecture (Leak-Free Pipeline)
            </h2>
            <div className="overflow-x-auto">
              <svg viewBox="0 0 920 170" className="w-full min-w-[680px]" role="img" aria-label="Fraud Detection Architecture Diagram">
                {[
                  { x: 10, w: 145, title: '1. Kaggle CSV', sub: '284,807 txns · 0.172% fraud' },
                  { x: 185, w: 155, title: '2. Clean & Split', sub: 'Dedup · Stratified 75/25' },
                  { x: 370, w: 160, title: '3. Train-Only Fit', sub: 'StandardScaler + SMOTE' },
                  { x: 560, w: 160, title: '4. Train 5 Models', sub: '4 Classifiers + IsoForest' },
                  { x: 750, w: 160, title: '5. Live Risk Score', sub: '0–100 + Streamlit UI' },
                ].map((box, idx) => (
                  <g key={box.title}>
                    <rect
                      x={box.x}
                      y={28}
                      width={box.w}
                      height={78}
                      rx={10}
                      fill="#f8fafc"
                      stroke="#cbd5e1"
                      strokeWidth={1.5}
                    />
                    <text x={box.x + 14} y={58} fontSize={13} fontWeight={600} fill="#0f172a">
                      {box.title}
                    </text>
                    <text x={box.x + 14} y={80} fontSize={11} fill="#475569">
                      {box.sub}
                    </text>
                    {idx < 4 && (
                      <line
                        x1={box.x + box.w + 4}
                        y1={67}
                        x2={box.x + box.w + 26}
                        y2={67}
                        stroke="#1d4ed8"
                        strokeWidth={2}
                      />
                    )}
                    {idx < 4 && (
                      <polygon
                        points={`${box.x + box.w + 26},67 ${box.x + box.w + 20},63 ${box.x + box.w + 20},71`}
                        fill="#1d4ed8"
                      />
                    )}
                  </g>
                ))}
                <text x={370} y={138} fontSize={11.5} fill="#1d4ed8" fontWeight={600}>
                  Saved joblib scaler + models guarantee identical training and inference preprocessing
                </text>
                <line x1={450} y1={106} x2={450} y2={122} stroke="#94a3b8" strokeDasharray="3 3" />
                <line x1={830} y1={106} x2={830} y2={122} stroke="#94a3b8" strokeDasharray="3 3" />
              </svg>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
              <h2 className="text-base font-semibold text-slate-900">
                Recommended Dataset: Kaggle Credit Card Fraud Detection
              </h2>
              <p className="text-sm text-slate-600 leading-relaxed">
                Collected by Worldline and the Machine Learning Group of ULB (European cardholders,
                September 2013). It is the standard academic benchmark for imbalanced classification.
              </p>
              <dl className="divide-y divide-slate-100 text-sm">
                <div className="py-2 flex justify-between">
                  <dt className="text-slate-500">Total Transactions</dt>
                  <dd className="font-mono tabular-nums font-medium text-slate-900">284,807</dd>
                </div>
                <div className="py-2 flex justify-between">
                  <dt className="text-slate-500">Legitimate (Class = 0)</dt>
                  <dd className="font-mono tabular-nums font-medium text-slate-900">284,315 (99.828%)</dd>
                </div>
                <div className="py-2 flex justify-between">
                  <dt className="text-slate-500">Fraudulent (Class = 1)</dt>
                  <dd className="font-mono tabular-nums font-medium text-red-700">492 (0.172%)</dd>
                </div>
                <div className="py-2 flex justify-between">
                  <dt className="text-slate-500">Input Features</dt>
                  <dd className="font-mono text-xs text-slate-900">Time, Amount, V1–V28 (PCA)</dd>
                </div>
                <div className="py-2 flex justify-between">
                  <dt className="text-slate-500">Local File Path</dt>
                  <dd className="font-mono text-xs text-slate-900">data/raw/creditcard.csv</dd>
                </div>
              </dl>
            </div>

            <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
              <h2 className="text-base font-semibold text-slate-900">
                Preprocessing &amp; Zero-Leakage Checklist
              </h2>
              <ol className="space-y-2.5 text-sm text-slate-600 list-decimal pl-5 leading-relaxed">
                <li>
                  <strong className="text-slate-900">Check nulls &amp; duplicates:</strong> Remove
                  exact duplicate rows and median-impute any missing numeric values before modeling.
                </li>
                <li>
                  <strong className="text-slate-900">Stratified Split First:</strong> Split into
                  train (75%) and test (25%) while preserving the exact 0.172% fraud ratio in both.
                </li>
                <li>
                  <strong className="text-slate-900">Fit Scaler on Train Only:</strong> Call{' '}
                  <code className="font-mono text-xs">scaler.fit_transform(X_train)</code>, then{' '}
                  <code className="font-mono text-xs">scaler.transform(X_test)</code>. Never fit on
                  combined data.
                </li>
                <li>
                  <strong className="text-slate-900">Apply SMOTE on Train Only:</strong> Synthesize
                  minority fraud points only inside <code className="font-mono text-xs">X_train</code>.
                  Keep <code className="font-mono text-xs">X_test</code> untouched to mirror real life.
                </li>
                <li>
                  <strong className="text-slate-900">Persist artifacts:</strong> Save scaler, best
                  model, and Isolation Forest together with <code className="font-mono text-xs">joblib</code>.
                </li>
              </ol>
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: Folder Structure & Complete Executable Source Code */}
      {subTab === 'code' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <div className="lg:col-span-4 space-y-4">
            <div className="bg-white border border-slate-200 rounded-xl p-4">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 mb-2">
                <FolderTree className="w-4 h-4 text-blue-700" />
                Project Folder Structure
              </div>
              <pre className="text-[11px] font-mono text-slate-700 leading-relaxed overflow-x-auto bg-slate-50 rounded-lg p-3 border border-slate-100">
                {FOLDER_STRUCTURE_TREE}
              </pre>
            </div>

            <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-100 text-xs font-semibold text-slate-700">
                Executable Project Files ({PYTHON_PROJECT_FILES.length})
              </div>
              <div className="divide-y divide-slate-100">
                {PYTHON_PROJECT_FILES.map((file) => {
                  const active = file.path === activeFile.path;
                  return (
                    <button
                      key={file.path}
                      type="button"
                      onClick={() => setSelectedFilePath(file.path)}
                      className={`w-full text-left px-4 py-2.5 flex items-center gap-2.5 transition-colors ${
                        active ? 'bg-blue-50 text-blue-900' : 'hover:bg-slate-50 text-slate-700'
                      }`}
                    >
                      <FileCode className="w-4 h-4 shrink-0 opacity-75" />
                      <div className="min-w-0">
                        <p className="text-xs font-mono font-medium truncate">{file.path}</p>
                        <p className="text-[11px] text-slate-500 truncate">{file.title}</p>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          <div className="lg:col-span-8 bg-white border border-slate-200 rounded-xl overflow-hidden">
            <div className="px-5 py-4 border-b border-slate-200 flex flex-wrap items-start justify-between gap-3">
              <div>
                <p className="font-mono text-sm font-semibold text-slate-900">{activeFile.path}</p>
                <p className="text-xs text-slate-600 mt-0.5 max-w-xl">{activeFile.purpose}</p>
              </div>
              <div className="flex items-center gap-2 shrink-0">
                <button
                  type="button"
                  onClick={() => copyText(activeFile.code, activeFile.path)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 whitespace-nowrap"
                >
                  {copiedId === activeFile.path ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-600" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" />
                      Copy
                    </>
                  )}
                </button>
                <button
                  type="button"
                  onClick={() => downloadSingleFile(activeFile.path, activeFile.code)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50 whitespace-nowrap"
                >
                  <Download className="w-3.5 h-3.5" />
                  Save File
                </button>
              </div>
            </div>
            <pre className="p-5 text-xs font-mono leading-relaxed text-slate-800 bg-slate-50 overflow-x-auto max-h-[620px] overflow-y-auto">
              <code>{activeFile.code}</code>
            </pre>
          </div>
        </div>
      )}

      {/* TAB 3: Windows Setup */}
      {subTab === 'setup' && (
        <div className="bg-white border border-slate-200 rounded-xl divide-y divide-slate-100">
          {WINDOWS_SETUP_STEPS.map((item) => (
            <div key={item.step} className="p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
              <div className="max-w-2xl">
                <h3 className="text-sm font-semibold text-slate-900">
                  {item.step}. {item.title}
                </h3>
                <p className="text-xs text-slate-600 mt-1">{item.detail}</p>
                <pre className="mt-2 px-3 py-2 text-xs font-mono bg-slate-900 text-slate-100 rounded-lg overflow-x-auto">
                  {item.command}
                </pre>
              </div>
              <button
                type="button"
                onClick={() => copyText(item.command, `cmd-${item.step}`)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 border border-slate-200 rounded-lg hover:bg-slate-50 whitespace-nowrap shrink-0 self-start md:self-center"
              >
                {copiedId === `cmd-${item.step}` ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-emerald-600" />
                    Copied
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" />
                    Copy Command
                  </>
                )}
              </button>
            </div>
          ))}
        </div>
      )}

      {/* TAB 4: Ethics, Advanced Extensions & Portfolio */}
      {subTab === 'portfolio' && (
        <div className="space-y-6">
          <div className="bg-white border border-slate-200 rounded-xl p-5">
            <h2 className="text-base font-semibold text-slate-900 mb-3">
              Ethical Considerations &amp; Academic Limitations
            </h2>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
              {ETHICS_AND_LIMITATIONS.map((item) => (
                <div key={item.title} className="space-y-1">
                  <h3 className="text-sm font-semibold text-slate-900">{item.title}</h3>
                  <p className="text-xs text-slate-600 leading-relaxed">{item.body}</p>
                </div>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
              <h2 className="text-base font-semibold text-slate-900">
                5 Strong Technical Interview Talking Points
              </h2>
              <ol className="list-decimal pl-5 space-y-2 text-sm text-slate-700 leading-relaxed">
                {INTERVIEW_POINTS.map((pt, i) => (
                  <li key={i}>{pt}</li>
                ))}
              </ol>
            </div>

            <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
              <h2 className="text-base font-semibold text-slate-900">
                GitHub Screenshots Checklist
              </h2>
              <ul className="list-disc pl-5 space-y-2 text-sm text-slate-700 leading-relaxed">
                {SCREENSHOT_CHECKLIST.map((pt, i) => (
                  <li key={i}>{pt}</li>
                ))}
              </ul>
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-xl p-5">
            <h2 className="text-base font-semibold text-slate-900 mb-3">
              Optional Advanced Extensions (After MVP Works)
            </h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
              {ADVANCED_EXTENSIONS.map((ext) => (
                <div key={ext.title} className="border-t border-slate-100 pt-3">
                  <h3 className="text-sm font-semibold text-slate-900">{ext.title}</h3>
                  <p className="text-xs text-slate-600 mt-1 leading-relaxed">{ext.detail}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
