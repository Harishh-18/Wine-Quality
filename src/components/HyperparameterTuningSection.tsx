import React, { useState, useMemo } from "react";
import { kFoldCrossValidation, KNeighborsClassifier, DecisionTreeClassifier, LogisticRegression, evaluateModel } from "../utils/mlEngine";
import { HelpCircle, Play, PlayCircle, Loader2, Sparkles, Sliders } from "lucide-react";

interface HyperparameterTuningSectionProps {
  bestModelName: string;
  X_train_scaled: number[][];
  X_test_scaled: number[][];
  y_train: number[];
  y_test: number[];
}

export default function HyperparameterTuningSection({
  bestModelName,
  X_train_scaled,
  X_test_scaled,
  y_train,
  y_test
}: HyperparameterTuningSectionProps) {
  const [isTuning, setIsTuning] = useState<boolean>(false);
  const [logs, setLogs] = useState<{ param: number; score: number }[]>([]);
  const [bestParam, setBestParam] = useState<number | null>(null);
  const [finalAccuracy, setFinalAccuracy] = useState<number | null>(null);

  // Parameter grid configs based on model
  const config = useMemo(() => {
    const isKNN = bestModelName === "KNN";
    const isDT = bestModelName === "Decision Tree";

    return {
      paramName: isKNN ? "n_neighbors" : isDT ? "max_depth" : "max_iter",
      paramLabel: isKNN ? "Number of Neighbors (K)" : isDT ? "Maximum Tree Depth" : "Max Iterations",
      options: isKNN ? [3, 5, 7, 9, 11] : isDT ? [2, 3, 4, 5, 6, 7] : [200, 500, 1000, 1500, 2000]
    };
  }, [bestModelName]);

  const executeGridSearch = async () => {
    setIsTuning(true);
    setLogs([]);
    setBestParam(null);
    setFinalAccuracy(null);

    const tempLogs: { param: number; score: number }[] = [];

    // Trigger visual simulation cycles per param option
    for (const option of config.options) {
      // Small pause to allow React render frames to animate the tuning progress beautifully
      await new Promise(resolve => setTimeout(resolve, 350));

      let score = 0;

      if (bestModelName === "KNN") {
        const creator = (params: { k: number }) => new KNeighborsClassifier(params.k);
        score = kFoldCrossValidation(creator, X_train_scaled, y_train, { k: option }, 5);
      } else if (bestModelName === "Decision Tree") {
        const creator = (params: { depth: number }) => new DecisionTreeClassifier(params.depth);
        score = kFoldCrossValidation(creator, X_train_scaled, y_train, { depth: option }, 5);
      } else {
        const creator = (params: { iter: number }) => new LogisticRegression(params.iter, 0.05, 0.1);
        score = kFoldCrossValidation(creator, X_train_scaled, y_train, { iter: option }, 5);
      }

      tempLogs.push({ param: option, score });
      setLogs([...tempLogs]);
    }

    // Determine Best Param
    tempLogs.sort((a, b) => b.score - a.score);
    const optimalVal = tempLogs[0].param;
    setBestParam(optimalVal);

    // Train final tuned estimator and test
    let testAcc = 0;
    if (bestModelName === "KNN") {
      const tunedModel = new KNeighborsClassifier(optimalVal);
      tunedModel.fit(X_train_scaled, y_train);
      const pred = tunedModel.predict(X_test_scaled);
      testAcc = evaluateModel(y_test, pred).accuracy;
    } else if (bestModelName === "Decision Tree") {
      const tunedModel = new DecisionTreeClassifier(optimalVal);
      tunedModel.fit(X_train_scaled, y_train);
      const pred = tunedModel.predict(X_test_scaled);
      testAcc = evaluateModel(y_test, pred).accuracy;
    } else {
      const tunedModel = new LogisticRegression(optimalVal, 0.05, 0.1);
      tunedModel.fit(X_train_scaled, y_train);
      const pred = tunedModel.predict(X_test_scaled);
      testAcc = evaluateModel(y_test, pred).accuracy;
    }

    setFinalAccuracy(testAcc);
    setIsTuning(false);
  };

  // SVG coordinate calculations for line chart plotting
  const svgLinePlotPoints = useMemo(() => {
    if (logs.length === 0) return "";
    
    // Find min and max score for scaling heights
    const scores = logs.map(l => l.score);
    const minScores = Math.min(...scores);
    const maxScores = Math.max(...scores);
    const margin = 0.01; // padding bounds
    const lowY = minScores - margin;
    const hiY = maxScores + margin;
    const dy = hiY - lowY || 1;

    const width = 450;
    const height = 140;

    return logs.map((l, idx) => {
      // X maps evenly across logs
      const x = (idx / (logs.length - 1)) * (width - 40) + 20;
      // Y maps inversely (high score is close to 0 in SVG coords)
      const y = height - ((l.score - lowY) / dy) * (height - 30) - 15;
      return `${x},${y}`;
    }).join(" ");
  }, [logs]);

  return (
    <div className="bg-white border border-slate-100 rounded-2xl p-6 md:p-8 shadow-sm space-y-8">
      {/* Step Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-6 pb-6 border-b border-slate-100">
        <div className="space-y-1">
          <span className="inline-block text-[10px] font-bold text-red-600 bg-red-50 px-2 py-0.5 rounded uppercase tracking-wider">
            STEP 9 • GRIDSEARCHCV
          </span>
          <h2 id="tuning-title" className="text-xl md:text-2xl font-bold text-slate-800 tracking-tight">
            Hyperparameter Optimization (Tuning)
          </h2>
          <p className="text-sm text-slate-500">
            Tune critical parameters on the winning candidate (<span className="font-semibold text-slate-700">{bestModelName}</span>) using 5-fold cross-validation.
          </p>
        </div>

        <button
          onClick={executeGridSearch}
          disabled={isTuning || X_train_scaled.length === 0}
          id="btn-run-grid-search"
          className="flex items-center gap-2 px-5 py-2.5 bg-slate-900 hover:bg-slate-850 disabled:bg-slate-300 text-white font-medium text-xs rounded-xl transition shadow-sm"
        >
          {isTuning ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin text-red-400" />
              Sweeping parameter grid...
            </>
          ) : (
            <>
              <Play className="w-4 h-4 text-red-400 fill-red-400" />
              Run 5-Fold GridSearchCV
            </>
          )}
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Left Column: CV Sweep results line plot */}
        <div className="lg:col-span-7 space-y-6">
          <h3 className="text-xs font-bold text-slate-700 uppercase tracking-wider flex items-center gap-1.5">
            <Sliders className="w-4 h-4 text-slate-500" />
            Cross-Validation Score Space (μ accuracy per parameter)
          </h3>

          {logs.length > 0 ? (
            <div className="bg-slate-50 p-4 rounded-xl border border-slate-100 space-y-4">
              {/* Responsive SVG line plot */}
              <div className="relative">
                <svg viewBox="0 0 450 140" className="w-full h-auto overflow-visible select-none">
                  {/* Grid Lines */}
                  <line x1="20" y1="15" x2="430" y2="15" stroke="rgba(100,116,139,0.1)" strokeDasharray="3" />
                  <line x1="20" y1="125" x2="430" y2="125" stroke="rgba(100,116,139,0.1)" strokeDasharray="3" />

                  {/* Draw main line connecting scores */}
                  <polyline
                    fill="none"
                    stroke="#ef4444"
                    strokeWidth="2.5"
                    points={svgLinePlotPoints}
                  />

                  {/* Draw dots with values */}
                  {logs.map((l, lgIdx) => {
                    const scores = logs.map(item => item.score);
                    const minS = Math.min(...scores);
                    const maxS = Math.max(...scores);
                    const dy = (maxS - minS - 0.02) || 1;
                    const x = (lgIdx / (logs.length - 1)) * 410 + 20;
                    const y = 140 - ((l.score - (minS - 0.01)) / (dy === 0 ? 1 : dy)) * 110 - 15;
                    const isBest = l.param === bestParam;

                    return (
                      <g key={l.param}>
                        <circle
                          cx={x}
                          cy={y}
                          r={isBest ? "5" : "3.5"}
                          className={`${isBest ? "fill-emerald-500 stroke-emerald-600 animate-pulse stroke-2" : "fill-red-500 hover:fill-red-650"}`}
                        />
                        <text
                          x={x}
                          y={y - 8}
                          textAnchor="middle"
                          className="font-mono text-[9px] font-bold fill-slate-700"
                        >
                          {(l.score * 100).toFixed(1)}%
                        </text>
                        <text
                          x={x}
                          y="136"
                          textAnchor="middle"
                          className="font-sans text-[9.5px] fill-slate-500 font-semibold"
                        >
                          {config.paramName}={l.param}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              </div>

              <div className="text-[10px] text-slate-400 text-center leading-normal">
                Line plots cross-validation accuracies against hyperparameters. Green marker illustrates maximum Gini/accuracy density peak.
              </div>
            </div>
          ) : (
            <div className="h-[180px] bg-slate-50 border border-slate-100 border-dashed rounded-xl flex items-center justify-center text-slate-400 text-xs p-4 text-center">
              Click "Run 5-Fold GridSearchCV" to begin simulated hyperparameter cross-validation sweep in real-time.
            </div>
          )}

          <div>
            <pre className="bg-slate-900 text-slate-300 p-3 rounded-lg overflow-x-auto font-mono text-[10px] leading-relaxed select-all">
{`# Colab GridSearchCV code equivalences
from sklearn.model_selection import GridSearchCV

params = { '${config.paramName}': ${JSON.stringify(config.options)} }
grid = GridSearchCV(${bestModelName === "KNN" ? "KNeighborsClassifier()" : bestModelName === "Decision Tree" ? "DecisionTreeClassifier(random_state=42)" : "LogisticRegression(max_iter=1000)"}, params, cv=5, scoring='accuracy')
grid.fit(X_train_scaled, y_train)

# Best parameter and score results
print("Best Params:", grid.best_params_)
print("Best CV Validation Score:", grid.best_score_)`}
            </pre>
          </div>
        </div>

        {/* Right Column: Sweep logs lists and Tuned Highlight */}
        <div className="lg:col-span-5 space-y-6">
          <div className="space-y-4">
            <h3 className="text-xs font-bold text-slate-700 uppercase tracking-wider">Parameters Sweep Iteration Log</h3>
            <div className="border border-slate-150 rounded-xl divide-y divide-slate-150 overflow-hidden text-xs bg-white">
              {config.options.map(opt => {
                const log = logs.find(l => l.param === opt);
                const isWinner = log && log.param === bestParam;
                return (
                  <div className={`p-3 flex items-center justify-between transition ${isWinner ? "bg-emerald-50/25 font-bold text-emerald-850" : ""}`} key={opt}>
                    <span className="font-semibold text-slate-600 font-mono">
                      {config.paramName} = <span className="text-slate-800 font-bold">{opt}</span>
                    </span>
                    <span className="font-mono text-slate-500 font-bold flex items-center gap-1.5">
                      {log ? (
                        <>
                          CV Acc: {(log.score * 100).toFixed(2)}%
                          {isWinner && (
                            <Sparkles className="w-3.5 h-3.5 text-emerald-600 fill-emerald-100" />
                          )}
                        </>
                      ) : (
                        <span className="text-slate-300 font-normal">Pending split fold...</span>
                      )}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Tuned accuracy comparison dashboard */}
          {bestParam !== null && finalAccuracy !== null && (
            <div className="bg-slate-900 text-slate-100 p-5 rounded-2xl space-y-4 shadow-sm border border-slate-850">
              <span className="text-[10px] text-teal-400 font-bold uppercase tracking-wider block font-sans">OPTIMIZED ESTIMATOR</span>
              
              <div className="space-y-1">
                <span className="text-xs text-slate-400">Winning Parameter Configuration</span>
                <div className="text-sm font-bold text-slate-100 font-mono">
                  {config.paramName} : <span className="text-red-400 text-base">{bestParam}</span>
                </div>
              </div>

              <div className="w-full bg-slate-850 border border-slate-800 p-3 rounded-xl grid grid-cols-2 gap-4">
                <div className="text-center border-r border-slate-800">
                  <span className="text-[9px] text-slate-400 uppercase tracking-wider">Avg CV Score</span>
                  <span className="text-base font-bold text-teal-400 font-mono block mt-1">
                    {(logs.find(l => l.param === bestParam)?.score ? logs.find(l => l.param === bestParam)!.score * 100 : 0).toFixed(1)}%
                  </span>
                </div>
                <div className="text-center">
                  <span className="text-[9px] text-slate-400 uppercase tracking-wider">Tuned Test Acc</span>
                  <span className="text-base font-bold text-pink-400 font-mono block mt-1">
                    {(finalAccuracy * 100).toFixed(1)}%
                  </span>
                </div>
              </div>

              <p className="text-[10.5px] text-slate-400 leading-normal font-sans">
                Notice hyperparameter tuning helps fine-tune generalizability. It maximizes cross-validation margins and controls overfitting by finding balance points (e.g. correct $K$ to prevent local neighborhood noise, or correct Max Depth to prevent Decision Tree branch memorization!).
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
