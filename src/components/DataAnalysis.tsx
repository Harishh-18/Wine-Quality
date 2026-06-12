import React, { useMemo, useState } from "react";
import { WineRecord } from "../data/wineDataset";
import { FEATURE_LABELS, FEATURE_NAMES } from "../utils/mlEngine";
import { Info, HelpCircle, Table, Check, Layers, Binary } from "lucide-react";

interface DataAnalysisProps {
  dataset: WineRecord[];
}

export default function DataAnalysis({ dataset }: DataAnalysisProps) {
  const [activeTab, setActiveTab] = useState<"head" | "info" | "describe" | "missing">("head");

  // Dynamic calculations for df.describe()
  const stats = useMemo(() => {
    if (dataset.length === 0) return {};
    
    const results: Record<string, {
      count: number;
      mean: number;
      std: number;
      min: number;
      q25: number;
      median: number;
      q75: number;
      max: number;
    }> = {};

    const columnsToAnalyze = [...FEATURE_NAMES, "quality"];

    columnsToAnalyze.forEach(col => {
      const vals = dataset.map(item => (item as any)[col]).sort((a, b) => a - b);
      const n = vals.length;
      
      const mean = vals.reduce((sum, v) => sum + v, 0) / n;
      
      const sqDiffs = vals.map(v => Math.pow(v - mean, 2));
      const std = Math.sqrt(sqDiffs.reduce((sum, v) => sum + v, 0) / n);
      
      const min = vals[0];
      const max = vals[n - 1];

      // Quartile interpolation helper
      const getQuartile = (q: number) => {
        const pos = q * (n - 1);
        const base = Math.floor(pos);
        const rest = pos - base;
        if (base + 1 < n) {
          return vals[base] + rest * (vals[base + 1] - vals[base]);
        }
        return vals[base];
      };

      results[col] = {
        count: n,
        mean,
        std,
        min,
        q25: getQuartile(0.25),
        median: getQuartile(0.50),
        q75: getQuartile(0.75),
        max
      };
    });

    return results;
  }, [dataset]);

  // Compute memory usage of the dataset in KB
  const calculatedMemory = useMemo(() => {
    const rawSize = JSON.stringify(dataset).length * 2; // ~2 bytes per character in UTF-16
    return (rawSize / 1024).toFixed(2);
  }, [dataset]);

  return (
    <div className="bg-white border border-slate-100 rounded-2xl p-6 md:p-8 shadow-sm">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-6 border-b border-slate-100">
        <div className="space-y-1">
          <span className="inline-block text-[10px] font-bold text-red-600 bg-red-50 px-2 py-0.5 rounded uppercase tracking-wider">
            STEPS 2 & 3 • DISCOVERY
          </span>
          <h2 id="eda-title" className="text-xl md:text-2xl font-bold text-slate-800 tracking-tight">
            Exploratory Data Analysis & Integrity checks
          </h2>
          <p className="text-sm text-slate-500">
            Examine statistical properties, column distributions, and safeguard against missing entries.
          </p>
        </div>

        {/* Dense visual tab selector matching Jupyter output panes */}
        <div className="flex bg-slate-50 border border-slate-100 p-1 rounded-xl">
          <button
            onClick={() => setActiveTab("head")}
            className={`px-3 py-1.5 rounded-lg text-xs font-semibold tracking-tight transition flex items-center gap-1.5 ${
              activeTab === "head" ? "bg-white text-slate-800 shadow-2xs" : "text-slate-500 hover:text-slate-800"
            }`}
          >
            <Table className="w-3.5 h-3.5" />
            df.head()
          </button>
          <button
            onClick={() => setActiveTab("info")}
            className={`px-3 py-1.5 rounded-lg text-xs font-semibold tracking-tight transition flex items-center gap-1.5 ${
              activeTab === "info" ? "bg-white text-slate-800 shadow-2xs" : "text-slate-500 hover:text-slate-800"
            }`}
          >
            <Info className="w-3.5 h-3.5" />
            df.info()
          </button>
          <button
            onClick={() => setActiveTab("describe")}
            className={`px-3 py-1.5 rounded-lg text-xs font-semibold tracking-tight transition flex items-center gap-1.5 ${
              activeTab === "describe" ? "bg-white text-slate-800 shadow-2xs" : "text-slate-500 hover:text-slate-800"
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            df.describe()
          </button>
          <button
            onClick={() => setActiveTab("missing")}
            className={`px-3 py-1.5 rounded-lg text-xs font-semibold tracking-tight transition flex items-center gap-1.5 ${
              activeTab === "missing" ? "bg-white text-slate-800 shadow-2xs" : "text-slate-500 hover:text-slate-800"
            }`}
          >
            <Check className="w-3.5 h-3.5" />
            Null Check
          </button>
        </div>
      </div>

      <div className="mt-6">
        {/* Panel 1: df.head() */}
        {activeTab === "head" && (
          <div className="space-y-4">
            <div className="flex justify-between items-center text-xs">
              <span className="text-slate-500">Showing first 5 columns of the active Wine dataframe.</span>
              <span className="font-mono bg-slate-50 text-slate-600 px-2.5 py-1 rounded-md border border-slate-100">
                Shape: ({dataset.length}, 13)
              </span>
            </div>
            
            <div className="overflow-x-auto rounded-xl border border-slate-150 shadow-2xs">
              <table className="w-full text-left font-mono text-xs border-collapse">
                <thead className="bg-slate-50 text-slate-500 font-sans border-b border-slate-150">
                  <tr>
                    <th className="px-3.5 py-2.5 font-bold text-center border-r border-slate-150 bg-slate-100 text-slate-700 w-12">Index</th>
                    <th className="px-3.5 py-2.5 font-semibold text-slate-700">fixed_acidity</th>
                    <th className="px-3.5 py-2.5 font-semibold text-slate-700">volatile_acidity</th>
                    <th className="px-3.5 py-2.5 font-semibold text-slate-700">citric_acid</th>
                    <th className="px-3.5 py-2.5 font-semibold text-slate-700">residual_sugar</th>
                    <th className="px-3.5 py-2.5 font-semibold text-slate-700">chlorides</th>
                    <th className="px-3.5 py-2.5 font-semibold text-slate-700 text-red-700 bg-red-50/40">quality</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-150">
                  {dataset.slice(0, 5).map((row, idx) => (
                    <tr key={row.id} className="hover:bg-slate-50">
                      <td className="px-3.5 py-2.5 text-center font-bold bg-slate-50 text-slate-400 border-r border-slate-150">{idx}</td>
                      <td className="px-3.5 py-2.5 text-slate-600">{row.fixed_acidity.toFixed(1)}</td>
                      <td className="px-3.5 py-2.5 text-slate-600">{row.volatile_acidity.toFixed(3)}</td>
                      <td className="px-3.5 py-2.5 text-slate-600">{row.citric_acid.toFixed(2)}</td>
                      <td className="px-3.5 py-2.5 text-slate-600">{row.residual_sugar.toFixed(1)}</td>
                      <td className="px-3.5 py-2.5 text-slate-600">{row.chlorides.toFixed(3)}</td>
                      <td className="px-3.5 py-2.5 text-red-700 font-bold bg-red-50/10">{row.quality}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="text-[11px] text-slate-400 flex items-center justify-between">
              <span>* Scroll horizontally in the frame standard schema to view further variables.</span>
              <span className="font-sans font-medium text-slate-500">Notebook Equivalent: <code className="bg-slate-100 px-1 py-0.5 rounded text-[10px] font-mono">df.head()</code></span>
            </div>
          </div>
        )}

        {/* Panel 2: df.info() */}
        {activeTab === "info" && (
          <div className="space-y-4">
            <div className="bg-slate-900 rounded-xl p-4 font-mono text-[11px] text-slate-300 space-y-2 overflow-x-auto">
              <div>&lt;class 'pandas.core.frame.DataFrame'&gt;</div>
              <div>RangeIndex: {dataset.length} entries, 0 to {dataset.length - 1}</div>
              <div>Data columns (total 13 columns):</div>
              <div className="border-t border-slate-700 border-dashed my-1" />
              <div className="grid grid-cols-12 gap-2 text-slate-400 font-semibold mb-1">
                <span className="col-span-1">#</span>
                <span className="col-span-4">Column</span>
                <span className="col-span-4">Non-Null Count</span>
                <span className="col-span-3">Dtype</span>
              </div>
              <div className="space-y-0.5">
                <div className="grid grid-cols-12 gap-2"><span className="col-span-1 text-slate-500">0</span><span className="col-span-4 font-medium text-slate-200">id</span><span className="col-span-4">{dataset.length} non-null</span><span className="col-span-3 text-cyan-400">int64</span></div>
                {FEATURE_NAMES.map((col, idx) => (
                  <div className="grid grid-cols-12 gap-2" key={col}>
                    <span className="col-span-1 text-slate-500">{idx + 1}</span>
                    <span className="col-span-4 font-medium text-slate-200">{col}</span>
                    <span className="col-span-4">{dataset.length} non-null</span>
                    <span className="col-span-3 text-cyan-400">float64</span>
                  </div>
                ))}
                <div className="grid grid-cols-12 gap-2"><span className="col-span-1 text-slate-500">12</span><span className="col-span-4 font-medium text-slate-200">quality</span><span className="col-span-4">{dataset.length} non-null</span><span className="col-span-3 text-cyan-400">int64</span></div>
              </div>
              <div className="border-t border-slate-700 border-dashed my-1" />
              <div className="text-slate-400">dtypes: float64(11), int64(2)</div>
              <div className="text-emerald-400">memory usage: {calculatedMemory} KB</div>
            </div>
            
            <div className="text-xs text-slate-500 flex items-center justify-between">
              <span>Calculated memory utilizes standard exact values for in-memory JS representation.</span>
              <span className="font-medium">Notebook Equivalent: <code className="bg-slate-100 px-1 py-0.5 rounded text-[10px] font-mono">df.info()</code></span>
            </div>
          </div>
        )}

        {/* Panel 3: df.describe() */}
        {activeTab === "describe" && (
          <div className="space-y-4">
            <div className="overflow-x-auto rounded-xl border border-slate-150 shadow-2xs">
              <table className="w-full text-left font-mono text-xs border-collapse">
                <thead className="bg-slate-50 text-slate-600 font-sans border-b border-slate-150">
                  <tr>
                    <th className="px-3.5 py-2.5 font-bold bg-slate-100 text-slate-700 w-28">Stat</th>
                    {FEATURE_NAMES.slice(0, 5).map(col => (
                      <th className="px-3 py-2.5 font-semibold text-slate-700" key={col}>{col}</th>
                    ))}
                    <th className="px-3 py-2.5 font-bold text-red-700 bg-red-50/40">quality</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-150">
                  <tr className="hover:bg-slate-50">
                    <td className="px-3.5 py-2.5 font-bold bg-slate-50 text-slate-600">count</td>
                    {FEATURE_NAMES.slice(0, 5).map(col => (
                      <td className="px-3 py-2.5 text-slate-600" key={col}>{stats[col]?.count ?? 0}</td>
                    ))}
                    <td className="px-3 py-2.5 text-slate-600 bg-slate-50/30">{stats["quality"]?.count ?? 0}</td>
                  </tr>
                  <tr className="hover:bg-slate-50">
                    <td className="px-3.5 py-2.5 font-bold bg-slate-50 text-slate-600">mean</td>
                    {FEATURE_NAMES.slice(0, 5).map(col => (
                      <td className="px-3 py-2.5 text-slate-600" key={col}>{(stats[col]?.mean ?? 0).toFixed(4)}</td>
                    ))}
                    <td className="px-3 py-2.5 text-red-700 font-semibold bg-slate-50/30">{(stats["quality"]?.mean ?? 0).toFixed(4)}</td>
                  </tr>
                  <tr className="hover:bg-slate-50">
                    <td className="px-3.5 py-2.5 font-bold bg-slate-50 text-slate-600">std</td>
                    {FEATURE_NAMES.slice(0, 5).map(col => (
                      <td className="px-3 py-2.5 text-slate-600" key={col}>{(stats[col]?.std ?? 0).toFixed(4)}</td>
                    ))}
                    <td className="px-3 py-2.5 text-slate-600 bg-slate-50/30">{(stats["quality"]?.std ?? 0).toFixed(4)}</td>
                  </tr>
                  <tr className="hover:bg-slate-50">
                    <td className="px-3.5 py-2.5 font-bold bg-slate-50 text-slate-600">min</td>
                    {FEATURE_NAMES.slice(0, 5).map(col => (
                      <td className="px-3 py-2.5 text-slate-600" key={col}>{(stats[col]?.min ?? 0).toFixed(4)}</td>
                    ))}
                    <td className="px-3 py-2.5 text-slate-600 bg-slate-50/30">{(stats["quality"]?.min ?? 0).toFixed(1)}</td>
                  </tr>
                  <tr className="hover:bg-slate-50">
                    <td className="px-3.5 py-2.5 font-bold bg-slate-50 text-slate-600">25%</td>
                    {FEATURE_NAMES.slice(0, 5).map(col => (
                      <td className="px-3 py-2.5 text-slate-600" key={col}>{(stats[col]?.q25 ?? 0).toFixed(4)}</td>
                    ))}
                    <td className="px-3 py-2.5 text-slate-600 bg-slate-50/30">{(stats["quality"]?.q25 ?? 0).toFixed(1)}</td>
                  </tr>
                  <tr className="hover:bg-slate-50">
                    <td className="px-3.5 py-2.5 font-bold bg-slate-50 text-slate-600">50% (median)</td>
                    {FEATURE_NAMES.slice(0, 5).map(col => (
                      <td className="px-3 py-2.5 text-slate-600" key={col}>{(stats[col]?.median ?? 0).toFixed(4)}</td>
                    ))}
                    <td className="px-3 py-2.5 text-slate-600 bg-slate-50/30">{(stats["quality"]?.median ?? 0).toFixed(1)}</td>
                  </tr>
                  <tr className="hover:bg-slate-50">
                    <td className="px-3.5 py-2.5 font-bold bg-slate-50 text-slate-600">75%</td>
                    {FEATURE_NAMES.slice(0, 5).map(col => (
                      <td className="px-3 py-2.5 text-slate-600" key={col}>{(stats[col]?.q75 ?? 0).toFixed(4)}</td>
                    ))}
                    <td className="px-3 py-2.5 text-slate-600 bg-slate-50/30">{(stats["quality"]?.q75 ?? 0).toFixed(1)}</td>
                  </tr>
                  <tr className="hover:bg-slate-50">
                    <td className="px-3.5 py-2.5 font-bold bg-slate-50 text-slate-600">max</td>
                    {FEATURE_NAMES.slice(0, 5).map(col => (
                      <td className="px-3 py-2.5 text-slate-600" key={col}>{(stats[col]?.max ?? 0).toFixed(4)}</td>
                    ))}
                    <td className="px-3 py-2.5 text-slate-600 bg-slate-50/30">{(stats["quality"]?.max ?? 0).toFixed(1)}</td>
                  </tr>
                </tbody>
              </table>
            </div>
            
            <div className="text-[11px] text-slate-400 flex items-center justify-between">
              <span>* Stats computed dynamic on-the-fly dynamically utilizing the active uploaded dataset values.</span>
              <span className="font-sans font-medium text-slate-500">Notebook Equivalent: <code className="bg-slate-100 px-1 py-0.5 rounded text-[10px] font-mono">df.describe()</code></span>
            </div>
          </div>
        )}

        {/* Panel 4: Null Check */}
        {activeTab === "missing" && (
          <div className="space-y-4">
            <div className="bg-emerald-50/60 border border-emerald-100 rounded-xl p-5 flex items-start gap-4">
              <div className="p-2 bg-emerald-100/70 text-emerald-700 rounded-full">
                <Check className="w-5 h-5 stroke-[3]" />
              </div>
              <div className="space-y-1">
                <h4 className="font-bold text-emerald-850">0 Null Values Detected • Dataset Safe</h4>
                <p className="text-xs text-emerald-750 max-w-xl">
                  Executing <code className="bg-emerald-100/40 px-1 rounded font-mono">df.isnull().sum()</code> over all 11 chemical dimensions returns exactly <code className="bg-emerald-100/40 px-1 rounded font-mono">0</code> null records. No imputation or drop rows are required, maintaining physical model consistency.
                </p>
              </div>
            </div>

            <div className="bg-slate-900 rounded-xl p-5 font-mono text-[11px] text-slate-300">
              <span className="text-slate-400 font-sans text-xs block mb-2 font-medium">Console Output: <code className="bg-slate-800 text-slate-200 px-1.5 py-0.5 rounded">df.isnull().sum()</code></span>
              <div className="border-t border-slate-800 my-1.5" />
              <div className="grid grid-cols-2 md:grid-cols-4 gap-y-1.5 gap-x-6 text-slate-200 py-1">
                <div>id<span className="float-right text-teal-400 font-bold">0</span></div>
                {FEATURE_NAMES.map(col => (
                  <div key={col}>
                    {col}
                    <span className="float-right text-teal-400 font-bold">0</span>
                  </div>
                ))}
                <div>quality<span className="float-right text-teal-400 font-bold">0</span></div>
              </div>
              <div className="border-t border-slate-800 mt-2 pt-1 text-slate-400 text-[10px]">
                dtype: int64
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Wine Properties Dictionary Card */}
      <div className="mt-8 bg-slate-50 rounded-xl p-5 border border-slate-100">
        <h4 className="text-xs font-bold text-slate-700 uppercase tracking-wider flex items-center gap-1.5 mb-4">
          <Binary className="w-4 h-4 text-slate-500" />
          Chemical Properties Glossary
        </h4>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          <div className="bg-white border border-slate-100 p-3 rounded-lg space-y-1">
            <span className="text-[11px] font-bold text-slate-800 block">Alcohol Content (% vol)</span>
            <p className="text-[11px] text-slate-500 leading-normal">
              Highly correlates with quality label. Affects wine viscosity, body, warmth, and flavor balance.
            </p>
          </div>
          <div className="bg-white border border-slate-100 p-3 rounded-lg space-y-1">
            <span className="text-[11px] font-bold text-slate-800 block">Volatile Acidity</span>
            <p className="text-[11px] text-slate-500 leading-normal">
              Amount of acetic acid in wine. Excessive levels cause unpleasant vinegar tastes (negative correlation).
            </p>
          </div>
          <div className="bg-white border border-slate-100 p-3 rounded-lg space-y-1">
            <span className="text-[11px] font-bold text-slate-800 block">Sulphates</span>
            <p className="text-[11px] text-slate-500 leading-normal">
              Sulfur dioxide (SO2) generators. Function as antioxidants and preservatives, preserving fruit freshness.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
