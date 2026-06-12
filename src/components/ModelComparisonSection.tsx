import React, { useState, useEffect, useMemo } from "react";
import {
  LogisticRegression,
  KNeighborsClassifier,
  DecisionTreeClassifier,
  evaluateModel,
  Metrics
} from "../utils/mlEngine";
import { Trophy, HelpCircle, RefreshCw, BarChart2, Star, Cpu } from "lucide-react";

interface ModelComparisonSectionProps {
  X_train_scaled: number[][];
  X_test_scaled: number[][];
  y_train: number[];
  y_test: number[];
  // Callback to share the best model type and comparison details with parent workspace
  onComparisonCompleted: (bestModel: string, comparison: {
    "Logistic Regression": Metrics;
    "KNN": Metrics;
    "Decision Tree": Metrics;
  }) => void;
}

export default function ModelComparisonSection({
  X_train_scaled,
  X_test_scaled,
  y_train,
  y_test,
  onComparisonCompleted
}: ModelComparisonSectionProps) {
  // Local hyperparameters configurations
  const [knnK, setKnnK] = useState<number>(5);
  const [dtDepth, setDtDepth] = useState<number>(5);
  const [lrIter, setLrIter] = useState<number>(1000);

  // States
  const [lrMetrics, setLrMetrics] = useState<Metrics | null>(null);
  const [knnMetrics, setKnnMetrics] = useState<Metrics | null>(null);
  const [dtMetrics, setDtMetrics] = useState<Metrics | null>(null);
  const [bestModel, setBestModel] = useState<string>("");

  const runComparison = () => {
    if (X_train_scaled.length === 0 || X_test_scaled.length === 0) return;

    // 1. Logistic Regression
    const lr = new LogisticRegression(lrIter, 0.05, 0.1);
    lr.fit(X_train_scaled, y_train);
    const lrPred = lr.predict(X_test_scaled);
    const mRegression = evaluateModel(y_test, lrPred);
    setLrMetrics(mRegression);

    // 2. K-Nearest Neighbors
    const knn = new KNeighborsClassifier(knnK);
    knn.fit(X_train_scaled, y_train);
    const knnPred = knn.predict(X_test_scaled);
    const mKnn = evaluateModel(y_test, knnPred);
    setKnnMetrics(mKnn);

    // 3. Decision Tree
    const dt = new DecisionTreeClassifier(dtDepth, 2);
    dt.fit(X_train_scaled, y_train);
    const dtPred = dt.predict(X_test_scaled);
    const mDt = evaluateModel(y_test, dtPred);
    setDtMetrics(mDt);

    // Find Best Model
    const candidates = [
      { name: "Logistic Regression", accuracy: mRegression.accuracy, metrics: mRegression },
      { name: "KNN", accuracy: mKnn.accuracy, metrics: mKnn },
      { name: "Decision Tree", accuracy: mDt.accuracy, metrics: mDt }
    ];

    candidates.sort((a, b) => b.accuracy - a.accuracy);
    const winner = candidates[0].name;
    setBestModel(winner);

    onComparisonCompleted(winner, {
      "Logistic Regression": mRegression,
      "KNN": mKnn,
      "Decision Tree": mDt
    });
  };

  useEffect(() => {
    runComparison();
  }, [X_train_scaled, X_test_scaled, y_train, y_test, knnK, dtDepth, lrIter]);

  // Model Metadata
  const modelSummaries = {
    "Logistic Regression": "Calculates decision boundary lines based on log-odds ratios. Good baseline for linear features.",
    "KNN": "Classifies records by voting based on Euclidean distances in 11D space. Flexible non-linear memory boundaries.",
    "Decision Tree": "Recurse-splits chemical predictors reducing impurity Gini. Creates highly transparent rule logic."
  };

  const accuracies = useMemo(() => {
    return [
      { name: "Logistic Regression", val: lrMetrics?.accuracy ?? 0, color: "bg-amber-500" },
      { name: "KNN", val: knnMetrics?.accuracy ?? 0, color: "bg-emerald-500" },
      { name: "Decision Tree", val: dtMetrics?.accuracy ?? 0, color: "bg-teal-500" }
    ];
  }, [lrMetrics, knnMetrics, dtMetrics]);

  return (
    <div className="bg-white border border-slate-100 rounded-2xl p-6 md:p-8 shadow-sm space-y-8">
      {/* Step Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-6 pb-6 border-b border-slate-100">
        <div className="space-y-1">
          <span className="inline-block text-[10px] font-bold text-red-600 bg-red-50 px-2 py-0.5 rounded uppercase tracking-wider">
            STEP 8 • MODEL TOURNAMENT
          </span>
          <h2 id="comparison-title" className="text-xl md:text-2xl font-bold text-slate-800 tracking-tight">
            Multi-Model Comparison & Benchmarking
          </h2>
          <p className="text-sm text-slate-500">
            Train three distinct classification architectures simultaneously and analyze validation metrics side-by-side.
          </p>
        </div>

        {/* Configurations list */}
        <div className="flex flex-wrap gap-4 items-center bg-slate-50 border border-slate-100 p-3 rounded-xl">
          <div className="space-y-1">
            <span className="text-[9px] font-bold text-slate-500 uppercase block select-none">KNN neighbors (K)</span>
            <input
              type="number"
              min="1"
              max="15"
              value={knnK}
              onChange={(e) => setKnnK(Math.max(1, parseInt(e.target.value) || 5))}
              className="bg-white border border-slate-200 px-2 py-1 rounded text-xs font-mono font-semibold w-12 text-center"
            />
          </div>
          <div className="space-y-1">
            <span className="text-[9px] font-bold text-slate-500 uppercase block select-none">DT Depth</span>
            <input
              type="number"
              min="1"
              max="10"
              value={dtDepth}
              onChange={(e) => setDtDepth(Math.max(1, parseInt(e.target.value) || 5))}
              className="bg-white border border-slate-200 px-2 py-1 rounded text-xs font-mono font-semibold w-12 text-center"
            />
          </div>
          <button
            onClick={runComparison}
            className="p-2 bg-white border border-slate-150 hover:bg-slate-50 rounded-lg text-slate-600 self-end transition shadow-2xs"
          >
            <RefreshCw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Accuracy Bar Charts Graphics */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
        {/* Progress chart representation */}
        <div className="lg:col-span-7 space-y-6">
          <h3 className="text-xs font-bold text-slate-700 uppercase tracking-wider">Test Accuracy Performance Benchmarks</h3>
          
          <div className="space-y-5">
            {accuracies.map(item => {
              const isWinner = item.name === bestModel;
              return (
                <div className="space-y-2" key={item.name}>
                  <div className="flex justify-between items-baseline text-xs">
                    <span className="font-semibold text-slate-800 flex items-center gap-1.5">
                      {item.name}
                      {isWinner && (
                        <Star className="w-3.5 h-3.5 text-amber-500 fill-amber-400" />
                      )}
                    </span>
                    <span className="font-mono font-bold text-slate-700">{(item.val * 100).toFixed(1)}% Accuracy</span>
                  </div>

                  <div className="h-6 bg-slate-50 border border-slate-100 rounded-lg overflow-hidden flex items-center relative shadow-3xs hover:border-slate-200 transition">
                    <div
                      style={{ width: `${item.val * 100}%` }}
                      className={`h-full ${item.color} opacity-90 transition-all duration-500`}
                    />
                    {isWinner && (
                      <span className="absolute right-3 text-[10px] font-semibold text-emerald-800 uppercase tracking-wide bg-emerald-100 px-1.5 py-0.5 rounded flex items-center gap-1">
                        <Trophy className="w-3 h-3 text-emerald-700" /> Best Model
                      </span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>

          <div className="pt-2">
            <pre className="bg-slate-900 text-slate-300 p-3 rounded-lg overflow-x-auto font-mono text-[10px] leading-relaxed select-all">
{`# Colab comparative evaluation loop
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=${knnK}),
    "Decision Tree": DecisionTreeClassifier(max_depth=${dtDepth})
}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    pred = model.predict(X_test_scaled)
    print(f"{name} Train-Test Accuracy: {accuracy_score(y_test, pred):.4f}")`}
            </pre>
          </div>
        </div>

        {/* Right Dashboard: Winner / Trophy Spotlight */}
        <div className="lg:col-span-5 space-y-6">
          {bestModel && (
            <div className="bg-emerald-50/50 border border-emerald-100/60 rounded-2xl p-6 flex flex-col items-center text-center space-y-4">
              <div className="w-16 h-16 bg-emerald-100/80 rounded-full flex items-center justify-center text-emerald-700 shadow-sm border border-emerald-200">
                <Trophy className="w-8 h-8 stroke-[2.5]" />
              </div>
              <div className="space-y-1">
                <span className="text-[10px] font-bold text-emerald-700 bg-emerald-100 px-2.5 py-1 rounded-full uppercase tracking-wider">
                  TOURNAMENT LEADER
                </span>
                <h4 className="text-lg font-extrabold text-slate-800 pt-1">
                  {bestModel}
                </h4>
                <p className="text-xs text-slate-500 max-w-sm px-2">
                  {modelSummaries[bestModel as keyof typeof modelSummaries] || ""}
                </p>
              </div>

              {/* Dynamic model metrics overview */}
              <div className="w-full bg-white border border-slate-100 rounded-xl p-3 grid grid-cols-2 gap-4 divide-x divide-slate-100">
                <div className="text-center">
                  <span className="text-[9px] text-slate-400 uppercase tracking-wider block">Precision</span>
                  <span className="text-sm font-bold text-slate-800 font-mono mt-0.5 block">
                    {bestModel === "Logistic Regression" ? lrMetrics?.precision.toFixed(3) :
                     bestModel === "KNN" ? knnMetrics?.precision.toFixed(3) : dtMetrics?.precision.toFixed(3)}
                  </span>
                </div>
                <div className="text-center">
                  <span className="text-[9px] text-slate-400 uppercase tracking-wider block">F1 Score</span>
                  <span className="text-sm font-bold text-slate-800 font-mono mt-0.5 block">
                    {bestModel === "Logistic Regression" ? lrMetrics?.f1.toFixed(3) :
                     bestModel === "KNN" ? knnMetrics?.f1.toFixed(3) : dtMetrics?.f1.toFixed(3)}
                  </span>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Model Descriptions Card Stack */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-4">
        {Object.entries(modelSummaries).map(([name, desc]) => (
          <div className="p-4 rounded-xl border border-slate-100 bg-slate-50/50 space-y-2 text-xs" key={name}>
            <span className="font-semibold text-slate-800 flex items-center gap-1.5 leading-none mb-1">
              <Cpu className="w-3.5 h-3.5 text-slate-500" />
              {name}
            </span>
            <p className="text-slate-500 leading-relaxed">
              {desc}
            </p>
          </div>
        ))}
      </div>
    </div>
  );
}
