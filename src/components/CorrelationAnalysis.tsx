import React, { useMemo, useState } from "react";
import { WineRecord } from "../data/wineDataset";
import { calculateCorrelationMatrix, FEATURE_LABELS, FEATURE_NAMES } from "../utils/mlEngine";
import { HelpCircle, TrendingUp, TrendingDown, ArrowRight } from "lucide-react";

interface CorrelationAnalysisProps {
  dataset: WineRecord[];
}

export default function CorrelationAnalysis({ dataset }: CorrelationAnalysisProps) {
  const [hoveredCell, setHoveredCell] = useState<{ rowIdx: number; colIdx: number; r: number } | null>(null);

  // We want to calculate the correlation of the 11 features PLUS the 'quality' Target
  const columnsForCorrelation = useMemo(() => {
    return [...FEATURE_NAMES, "quality"];
  }, []);

  const correlationMatrix = useMemo(() => {
    if (dataset.length === 0) return [];

    // Convert WineRecord[] into Matrix format
    const matrix: number[][] = dataset.map(record => {
      const row: number[] = [];
      columnsForCorrelation.forEach(col => {
        row.push((record as any)[col]);
      });
      return row;
    });

    return calculateCorrelationMatrix(matrix);
  }, [dataset, columnsForCorrelation]);

  // Extract variables with highest positive and negative correlation with 'quality'
  const qualityCorrelations = useMemo(() => {
    if (correlationMatrix.length === 0) return [];
    
    const targetIdx = columnsForCorrelation.indexOf("quality");
    const list: { name: string; r: number }[] = [];

    columnsForCorrelation.forEach((name, colIdx) => {
      if (name !== "quality") {
        list.push({
          name,
          r: correlationMatrix[targetIdx][colIdx] || 0
        });
      }
    });

    // Sort by r descending
    return list.sort((a, b) => b.r - a.r);
  }, [correlationMatrix, columnsForCorrelation]);

  const strongestPositive = useMemo(() => {
    return qualityCorrelations.slice(0, 2);
  }, [qualityCorrelations]);

  const strongestNegative = useMemo(() => {
    return [...qualityCorrelations].reverse().slice(0, 2);
  }, [qualityCorrelations]);

  const getCoolWarmColor = (r: number) => {
    // Maps r in [-1, 1] to coolwarm scale
    // -1 -> Pure Blue (rgba(59, 130, 246, 0.9)) -> Tailwind blue-500
    // 0  -> Pure White (rgba(255, 255, 255, 1))
    // +1 -> Pure Red (rgba(239, 68, 68, 0.9)) -> Tailwind red-500

    if (r < 0) {
      const alpha = Math.abs(r);
      return `rgba(59, 130, 246, ${alpha.toFixed(2)})`; // Blue
    } else {
      const alpha = r;
      return `rgba(239, 68, 68, ${alpha.toFixed(2)})`; // Red
    }
  };

  const getTextColor = (r: number) => {
    return Math.abs(r) > 0.45 ? "text-white" : "text-slate-700";
  };

  return (
    <div className="bg-white border border-slate-100 rounded-2xl p-6 md:p-8 shadow-sm">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-6 border-b border-slate-100">
        <div className="space-y-1">
          <span className="inline-block text-[10px] font-bold text-red-600 bg-red-50 px-2 py-0.5 rounded uppercase tracking-wider">
            STEP 4 • STATISTICAL HEATMAP
          </span>
          <h2 id="correlation-title" className="text-xl md:text-2xl font-bold text-slate-800 tracking-tight">
            Feature Correlation Matrix
          </h2>
          <p className="text-sm text-slate-500">
            Identify associations between physical chemistry variables and the final wine quality score.
          </p>
        </div>
      </div>

      <div className="mt-8 grid grid-cols-1 xl:grid-cols-12 gap-8">
        {/* Left Column: Interactive Heatmap Grid */}
        <div className="xl:col-span-8 overflow-x-auto pb-4">
          <div className="min-w-[620px]">
            {/* Headers Row */}
            <div className="grid grid-cols-13 gap-1 border-b border-slate-100 pb-2 mb-1">
              <div className="col-span-2 text-[10px] font-bold text-slate-400 uppercase tracking-wider select-none">
                Parameter
              </div>
              {columnsForCorrelation.map(col => (
                <div
                  key={col}
                  className="text-[9px] font-bold text-slate-500 text-center uppercase tracking-tighter truncate"
                  title={FEATURE_LABELS[col] || "Quality"}
                >
                  {col === "quality" ? "Target" : col.slice(0, 4)}
                </div>
              ))}
            </div>

            {/* Matrix Rows */}
            <div className="space-y-1">
              {columnsForCorrelation.map((rowName, rIdx) => (
                <div className="grid grid-cols-13 gap-1 items-center" key={rowName}>
                  {/* Left Label */}
                  <div className="col-span-2 text-[11px] font-semibold text-slate-600 truncate pr-1" title={FEATURE_LABELS[rowName] || "Quality"}>
                    {rowName === "quality" ? "🍷 Quality" : rowName}
                  </div>

                  {/* Grid Cells */}
                  {columnsForCorrelation.map((colName, cIdx) => {
                    const r = correlationMatrix[rIdx]?.[cIdx] ?? 0;
                    const isDiagonal = rIdx === cIdx;
                    return (
                      <div
                        key={colName}
                        onMouseEnter={() => setHoveredCell({ rowIdx: rIdx, colIdx: cIdx, r })}
                        onMouseLeave={() => setHoveredCell(null)}
                        style={{ backgroundColor: isDiagonal ? "rgba(100, 116, 139, 0.1)" : getCoolWarmColor(r) }}
                        className={`aspect-square rounded flex items-center justify-center font-mono text-[10px] font-medium transition-all duration-150 cursor-crosshair border border-slate-50 relative group ${getTextColor(r)} hover:scale-110 hover:shadow-md hover:z-10`}
                      >
                        {isDiagonal ? (
                          <span className="text-slate-400 font-bold">1</span>
                        ) : (
                          r.toFixed(2)
                        )}
                      </div>
                    );
                  })}
                </div>
              ))}
            </div>
          </div>

          <div className="mt-4 flex items-center justify-between text-[11px] text-slate-400">
            <span className="flex items-center gap-1">
              <span className="inline-block w-3 h-3 bg-red-400 rounded-xs" />
              Positive Correlation (value &gt; 0)
              <span className="inline-block w-3 h-3 bg-blue-400 rounded-xs ml-3" />
              Negative Correlation (value &lt; 0)
            </span>
            <span className="font-sans font-medium text-slate-500">Notebook Equivalent: <code className="bg-slate-100 px-1 py-0.5 rounded text-[10px] font-mono">sns.heatmap(df.corr())</code></span>
          </div>
        </div>

        {/* Right Column: Analysis Output Card */}
        <div className="xl:col-span-4 space-y-6">
          {/* Tooltip Hover Overlay */}
          <div className="bg-slate-50 rounded-xl p-4 border border-slate-100 min-h-[100px] flex flex-col justify-center">
            {hoveredCell ? (
              <div className="space-y-1.5">
                <span className="text-[10px] font-bold text-red-600 uppercase tracking-wider block">Interactive Probe</span>
                <span className="text-xs text-slate-500 font-mono block">
                  {columnsForCorrelation[hoveredCell.rowIdx]} ↔ {columnsForCorrelation[hoveredCell.colIdx]}
                </span>
                <div className="flex items-baseline gap-2">
                  <span className="text-xl font-bold text-slate-800 font-mono">
                    r = {hoveredCell.r.toFixed(4)}
                  </span>
                  <span className={`text-[10px] font-semibold px-2 py-0.5 rounded ${
                    hoveredCell.r > 0.4 ? "bg-red-100 text-red-800" :
                    hoveredCell.r < -0.4 ? "bg-blue-100 text-blue-800" : "bg-slate-150 text-slate-600"
                  }`}>
                    {hoveredCell.r > 0.4 ? "Strong Positive" :
                     hoveredCell.r < -0.4 ? "Strong Negative" : "Moderate/Weak Association"}
                  </span>
                </div>
              </div>
            ) : (
              <div className="text-center p-3 text-slate-400 text-xs">
                Hover over heatmap grid cells to inspect precise correlation coefficients.
              </div>
            )}
          </div>

          {/* Correlations with Quality label lists */}
          <div className="space-y-4">
            <h4 className="text-xs font-bold text-slate-700 uppercase tracking-wider flex items-center gap-1">
              Associations with Quality Target
            </h4>

            {/* Positive correlate list */}
            <div className="space-y-3.5">
              <span className="text-[11px] font-bold text-emerald-700 flex items-center gap-1 bg-emerald-50 px-2 py-1 rounded w-fit">
                <TrendingUp className="w-3.5 h-3.5" /> Strong Positive Drivers (r &gt; 0)
              </span>
              <div className="space-y-2">
                {strongestPositive.map(item => (
                  <div className="flex items-center justify-between p-2 bg-white border border-slate-100 rounded-lg text-xs" key={item.name}>
                    <span className="font-semibold text-slate-700">{FEATURE_LABELS[item.name] || item.name}</span>
                    <span className="font-mono font-bold text-red-650 flex items-center gap-1.5">
                      r = +{item.r.toFixed(3)}
                      <ArrowRight className="w-3.5 h-3.5 text-slate-300" />
                    </span>
                  </div>
                ))}
              </div>
            </div>

            {/* Negative correlate list */}
            <div className="space-y-3.5 pt-2">
              <span className="text-[11px] font-bold text-blue-700 flex items-center gap-1 bg-blue-50 px-2 py-1 rounded w-fit">
                <TrendingDown className="w-3.5 h-3.5" /> Strong Negative Inhibitors (r &lt; 0)
              </span>
              <div className="space-y-2">
                {strongestNegative.map(item => (
                  <div className="flex items-center justify-between p-2 bg-white border border-slate-100 rounded-lg text-xs" key={item.name}>
                    <span className="font-semibold text-slate-700">{FEATURE_LABELS[item.name] || item.name}</span>
                    <span className="font-mono font-bold text-blue-655 flex items-center gap-1.5">
                      r = {item.r.toFixed(3)}
                      <ArrowRight className="w-3.5 h-3.5 text-slate-300" />
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
