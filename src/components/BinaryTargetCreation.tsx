import React, { useMemo } from "react";
import { WineRecord } from "../data/wineDataset";
import { FEATURE_NAMES } from "../utils/mlEngine";
import { HelpCircle, Check, Eye, Columns, FileText } from "lucide-react";

interface BinaryTargetCreationProps {
  dataset: WineRecord[];
}

export default function BinaryTargetCreation({ dataset }: BinaryTargetCreationProps) {
  // Compute Good (>= 7) vs Bad (< 7) counts dynamically
  const balance = useMemo(() => {
    let good = 0;
    let bad = 0;
    
    dataset.forEach(row => {
      if (row.quality >= 7) good++;
      else bad++;
    });

    const total = dataset.length || 1;
    return {
      goodCount: good,
      goodPct: (good / total) * 100,
      badCount: bad,
      badPct: (bad / total) * 100,
      total
    };
  }, [dataset]);

  return (
    <div className="bg-white border border-slate-100 rounded-2xl p-6 md:p-8 shadow-sm">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-6 border-b border-slate-100">
        <div className="space-y-1">
          <span className="inline-block text-[10px] font-bold text-red-600 bg-red-50 px-2 py-0.5 rounded uppercase tracking-wider">
            STEPS 5 & 6 • DATA WRANGLING
          </span>
          <h2 id="target-title" className="text-xl md:text-2xl font-bold text-slate-800 tracking-tight">
            Target Binarization & Matrix Splitting
          </h2>
          <p className="text-sm text-slate-500">
            Convert the multi-level quality rating into an explicit binary label and isolate input features.
          </p>
        </div>
      </div>

      <div className="mt-8 grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Left Column: Target Conversion (Good/Bad Mapping) */}
        <div className="lg:col-span-6 space-y-6">
          <div className="space-y-2">
            <h3 className="text-sm font-bold text-slate-700 uppercase tracking-wider flex items-center gap-1.5">
              <span>Step 5: Define Binary Class Boundary</span>
            </h3>
            <p className="text-xs text-slate-600">
              The neural or statistical models require distinct labels. Convert the continuous rating scale:
            </p>
          </div>

          <div className="bg-slate-50 border border-slate-100 rounded-xl p-4 flex items-center justify-around gap-4 text-center">
            <div className="p-3 bg-white border border-slate-150 rounded-lg text-slate-700">
              <span className="text-[10px] font-bold bg-amber-100 text-amber-800 px-1.5 py-0.5 rounded uppercase block mb-1">
                BAD label (0)
              </span>
              <span className="text-lg font-bold font-mono">Quality &lt; 7</span>
            </div>
            <div className="text-slate-350 font-bold text-lg select-none">→</div>
            <div className="p-3 bg-white border border-slate-150 rounded-lg text-slate-700">
              <span className="text-[10px] font-bold bg-emerald-100 text-emerald-800 px-1.5 py-0.5 rounded uppercase block mb-1">
                GOOD label (1)
              </span>
              <span className="text-lg font-bold font-mono">Quality ≥ 7</span>
            </div>
          </div>

          {/* Real-time Dynamic Class Balance Progress Bar  */}
          <div className="space-y-3 bg-slate-50 border border-slate-100 rounded-xl p-5">
            <div className="flex justify-between items-center text-xs">
              <span className="font-semibold text-slate-700">Target Distribution Balance Ratio</span>
              <span className="text-[11px] text-slate-400 font-medium">Imbalance Analysis</span>
            </div>

            <div className="h-4 bg-amber-500 rounded-full overflow-hidden flex shadow-2xs">
              <div
                style={{ width: `${balance.goodPct}%` }}
                className="bg-emerald-500 h-full transition-all duration-500"
                title={`Good: ${balance.goodPct.toFixed(1)}%`}
              />
            </div>

            <div className="grid grid-cols-2 gap-4 text-xs pt-1">
              <div className="flex items-center gap-2">
                <span className="w-3 h-3 rounded bg-emerald-500 inline-block shrink-0" />
                <div>
                  <span className="font-semibold text-slate-700 block">GOOD (Class 1)</span>
                  <span className="text-[11px] text-slate-500">{balance.goodCount} rows • {balance.goodPct.toFixed(1)}%</span>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <span className="w-3 h-3 rounded bg-amber-500 inline-block shrink-0" />
                <div>
                  <span className="font-semibold text-slate-700 block">BAD (Class 0)</span>
                  <span className="text-[11px] text-slate-500">{balance.badCount} rows • {balance.badPct.toFixed(1)}%</span>
                </div>
              </div>
            </div>

            <div className="text-[10.5px] p-2.5 bg-white border border-slate-100 rounded-lg text-slate-500 leading-normal">
              <span className="font-bold text-slate-700">Educational Tip:</span> Notice the Class Imbalance! There are far fewer high-quality wines (approx. 15-20%) than basic ones. Models must learn to distinguish positive markers heavily, otherwise they risk over-rewarding simple bulk bad-quality flags.
            </div>
          </div>
        </div>

        {/* Right Column: Step 6 Feature and Label Separation shapes */}
        <div className="lg:col-span-6 space-y-6">
          <div className="space-y-2">
            <h3 className="text-sm font-bold text-slate-700 uppercase tracking-wider flex items-center gap-1.5">
              <span>Step 6: Split Predictors & Targets</span>
            </h3>
            <p className="text-xs text-slate-600">
              Separate features ($X$) from target labels ($y$) to isolate the input space from predicted outputs:
            </p>
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div className="bg-slate-900 rounded-xl p-4 text-white font-mono space-y-2 relative overflow-hidden">
              <div className="opacity-10 absolute right-1 bottom-1">
                <Columns className="w-16 h-16 text-white stroke-[1]" />
              </div>
              <span className="text-[10px] text-slate-400 font-bold uppercase tracking-wider block">Features Matrix (X)</span>
              <span className="text-2xl font-bold block text-teal-400">
                [{balance.total} × 11]
              </span>
              <span className="text-[10px] text-slate-400 block pb-1 border-b border-slate-800">11 physical features</span>
              <p className="text-[10px] text-slate-350 leading-snug pt-1">
                Extract inputs omitting "quality" or "quality_label".
              </p>
            </div>

            <div className="bg-slate-900 rounded-xl p-4 text-white font-mono space-y-2 relative overflow-hidden">
              <div className="opacity-10 absolute right-1 bottom-1">
                <FileText className="w-16 h-16 text-white stroke-[1]" />
              </div>
              <span className="text-[10px] text-slate-400 font-bold uppercase tracking-wider block">Target Vector (y)</span>
              <span className="text-2xl font-bold block text-pink-400">
                [{balance.total}]
              </span>
              <span className="text-[10px] text-slate-400 block pb-1 border-b border-slate-800">1 binary label</span>
              <p className="text-[10px] text-slate-355 leading-snug pt-1">
                Output dimension containing binary classified scores.
              </p>
            </div>
          </div>

          <div className="space-y-2">
            <span className="text-xs text-slate-400 font-semibold flex items-center gap-1">
              Notebook Equivalent Py-Script:
            </span>
            <pre className="bg-slate-900 text-slate-300 p-3 rounded-lg overflow-x-auto font-mono text-[10px] leading-relaxed select-all">
{`# Create target column and separate matrices
df['quality_label'] = df['quality'].apply(lambda x: 1 if x>=7 else 0)

X = df.drop(['quality', 'quality_label'], axis=1)
y = df['quality_label']`}
            </pre>
          </div>
        </div>
      </div>
    </div>
  );
}
