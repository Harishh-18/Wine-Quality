import React, { useMemo } from "react";
import { DecisionTreeClassifier, FEATURE_LABELS, FEATURE_NAMES } from "../utils/mlEngine";
import { WineRecord } from "../data/wineDataset";
import { HelpCircle, TrendingUp, TrendingDown, AlignLeft, BarChart } from "lucide-react";

interface FeatureImportanceSectionProps {
  dataset: WineRecord[];
  X_train_scaled: number[][];
  y_train: number[];
}

export default function FeatureImportanceSection({
  dataset,
  X_train_scaled,
  y_train
}: FeatureImportanceSectionProps) {
  const importances = useMemo(() => {
    if (X_train_scaled.length === 0 || y_train.length === 0) return [];

    // Fit a robust decision tree of depth 5 to compute actual Gini-Impurity-based feature importances
    const dt = new DecisionTreeClassifier(5, 2);
    dt.fit(X_train_scaled, y_train);

    // Map feature names to importances
    const mapped = FEATURE_NAMES.map((name, colIdx) => ({
      name,
      importance: dt.featureImportances[colIdx] ?? 0.05
    }));

    // Sort descending by importance
    return mapped.sort((a, b) => b.importance - a.importance);
  }, [X_train_scaled, y_train]);

  return (
    <div className="bg-white border border-slate-100 rounded-2xl p-6 md:p-8 shadow-sm space-y-8">
      {/* Step Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-6 border-b border-slate-100">
        <div className="space-y-1">
          <span className="inline-block text-[10px] font-bold text-red-600 bg-red-50 px-2 py-0.5 rounded uppercase tracking-wider">
            STEP 10 • DECISION BOUNDARIES
          </span>
          <h2 id="importance-title" className="text-xl md:text-2xl font-bold text-slate-800 tracking-tight">
            Feature Importance Analysis
          </h2>
          <p className="text-sm text-slate-500">
            Plot the mathematical relative importance of each chemical parameter computed directly via Gini Impurity reduction splits.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Left Column: Horizontal Bar Chart of Importances */}
        <div className="lg:col-span-7 space-y-6">
          <h3 className="text-xs font-bold text-slate-700 uppercase tracking-wider flex items-center gap-1.5 animate-pulse">
            <BarChart className="w-4 h-4 text-slate-500" />
            Decision Tree Feature Importances (Gini-Gain Series)
          </h3>

          {importances.length > 0 ? (
            <div className="space-y-4">
              {importances.map((item, idx) => {
                const label = FEATURE_LABELS[item.name] || item.name;
                const percentage = item.importance * 100;
                return (
                  <div className="grid grid-cols-12 gap-4 items-center" key={item.name}>
                    {/* Sorter and Label */}
                    <div className="col-span-4 text-xs font-semibold text-slate-700 truncate flex items-center gap-2">
                      <span className="text-[10px] font-bold text-slate-400 font-mono w-4">#{idx + 1}</span>
                      <span title={label} className="truncate">{label}</span>
                    </div>

                    {/* Progress Bar Container */}
                    <div className="col-span-6">
                      <div className="h-4 bg-slate-50 border border-slate-100 rounded-full overflow-hidden flex items-center">
                        <div
                          style={{ width: `${percentage}%` }}
                          className="h-full bg-red-600 opacity-90 transition-all duration-700"
                        />
                      </div>
                    </div>

                    {/* Percentage Value */}
                    <div className="col-span-2 text-right">
                      <span className="font-mono text-xs font-bold text-slate-655" title={`Score: ${item.importance.toFixed(5)}`}>
                        {percentage.toFixed(1)}%
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <span className="text-xs text-slate-400 block p-4 text-center border rounded-xl">Missing active values</span>
          )}

          <div className="pt-2">
            <pre className="bg-slate-900 text-slate-300 p-3 rounded-lg overflow-x-auto font-mono text-[10px] leading-relaxed select-all">
{`# Colab code equivalent for Feature Importance plotting
importance = pd.Series(best_model.feature_importances_, index=X.columns)
importance.sort_values().plot(kind='barh', figsize=(8,6))
plt.title('Feature Importances mapped by Decision Tree')
plt.show()`}
            </pre>
          </div>
        </div>

        {/* Right Column: Physical Insights cards */}
        <div className="lg:col-span-5 space-y-6">
          <div className="space-y-4">
            <h3 className="text-xs font-bold text-slate-700 uppercase tracking-wider">Report Findings & Chemical Drivers</h3>
            
            <div className="space-y-3">
              {/* Insight 1: Alcohol */}
              <div className="p-4 bg-emerald-50/20 border border-emerald-100/50 rounded-xl space-y-1.5">
                <span className="text-[10px] font-bold text-emerald-800 uppercase tracking-wider flex items-center gap-1 leading-none">
                  <TrendingUp className="w-3.5 h-3.5" /> High Quality Booster
                </span>
                <h4 className="font-bold text-slate-800 text-xs">Alcohol Content</h4>
                <p className="text-[11px] text-slate-500 leading-normal">
                  Alcohol consistently acts as the strongest split point. Higher levels indicate well-fermented sugars, enhancing body, texture, shelf life, and expert quality evaluations.
                </p>
              </div>

              {/* Insight 2: Volatile Acidity */}
              <div className="p-4 bg-blue-50/20 border border-blue-100/50 rounded-xl space-y-1.5">
                <span className="text-[10px] font-bold text-blue-800 uppercase tracking-wider flex items-center gap-1 leading-none">
                  <TrendingDown className="w-3.5 h-3.5" /> Quality Inhibitor
                </span>
                <h4 className="font-bold text-slate-800 text-xs">Volatile Acidity (Acetic Acid)</h4>
                <p className="text-[11px] text-slate-500 leading-normal">
                  Strong negative split driver. Volatile acidity dictates acetic acid density. High concentrations lead to vinegar-like flavors, destroying sensory balance.
                </p>
              </div>

              {/* Insight 3: Sulphates */}
              <div className="p-4 bg-slate-50 border border-slate-100 rounded-xl space-y-1.5">
                <span className="text-[10px] font-bold text-slate-500 uppercase tracking-wider flex items-center gap-1 leading-none">
                  <AlignLeft className="w-3.5 h-3.5 text-slate-400" /> Preservative Balance
                </span>
                <h4 className="font-bold text-slate-800 text-xs">Sulphates & Sulfur Dioxide</h4>
                <p className="text-[11px] text-slate-500 leading-normal">
                  Sulphates positively regulate secondary bacterial growths, acting as vital antimicrobials that preserve fresh fruit aromas in physical wine profiles.
                </p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
