import React, { useState, useEffect } from "react";
import { WineRecord } from "../data/wineDataset";
import {
  prepareData,
  trainTestSplit,
  StandardScaler,
  LogisticRegression,
  evaluateModel,
  FEATURE_LABELS,
  FEATURE_NAMES,
  Metrics
} from "../utils/mlEngine";
import { HelpCircle, RefreshCw, BarChart2, Scale, GitFork, CheckSquare, Sparkles } from "lucide-react";

interface LogisticRegressionSectionProps {
  dataset: WineRecord[];
  // Callback to share train/test datasets for next steps
  onSplitCompleted: (splits: {
    X_train: number[][];
    X_test: number[][];
    y_train: number[];
    y_test: number[];
    X_train_scaled: number[][];
    X_test_scaled: number[][];
    lrUnscaledMetrics: Metrics;
    lrScaledMetrics: Metrics;
  }) => void;
}

export default function LogisticRegressionSection({ dataset, onSplitCompleted }: LogisticRegressionSectionProps) {
  const [testSize, setTestSize] = useState<number>(0.2);
  const [randomState, setRandomState] = useState<number>(42);
  const [learningRate, setLearningRate] = useState<number>(0.05);
  const [maxIterations, setMaxIterations] = useState<number>(1000);

  // Results state
  const [splitShapes, setSplitShapes] = useState<{ trainCount: number; testCount: number } | null>(null);
  const [unscaledMetrics, setUnscaledMetrics] = useState<Metrics | null>(null);
  const [scaledMetrics, setScaledMetrics] = useState<Metrics | null>(null);
  const [scalerParams, setScalerParams] = useState<{ name: string; mean: number; std: number }[]>([]);

  // Execute Train, Scale, Train Again cycle
  const runMLPipeline = () => {
    if (dataset.length === 0) return;

    // 1. Prepare Features & Labels
    const { X, y } = prepareData(dataset);

    // 2. Train-Test Split
    const { X_train, X_test, y_train, y_test } = trainTestSplit(X, y, testSize, randomState);
    setSplitShapes({ trainCount: X_train.length, testCount: X_test.length });

    // 3. Logistic Regression WITHOUT scaling (Part A)
    // Regularization coefficient lambda is set slightly higher for unscaled to prevent weights exploding
    const lrUnscaled = new LogisticRegression(maxIterations, learningRate, 0.05);
    lrUnscaled.fit(X_train, y_train);
    const y_pred_unscaled = lrUnscaled.predict(X_test);
    const metricsUnscaled = evaluateModel(y_test, y_pred_unscaled);
    setUnscaledMetrics(metricsUnscaled);

    // 4. Logistic Regression WITH scaling (Part B)
    const scaler = new StandardScaler();
    const X_train_scaled = scaler.fitTransform(X_train);
    const X_test_scaled = scaler.transform(X_test);

    // Expose calculated means/stds for educational inspect
    const parsedParams = FEATURE_NAMES.map((name, colIdx) => ({
      name,
      mean: scaler.means[colIdx] || 0,
      std: scaler.stds[colIdx] || 1
    }));
    setScalerParams(parsedParams);

    const lrScaled = new LogisticRegression(maxIterations, learningRate, 0.1);
    lrScaled.fit(X_train_scaled, y_train);
    const y_pred_scaled = lrScaled.predict(X_test_scaled);
    const metricsScaled = evaluateModel(y_test, y_pred_scaled);
    setScaledMetrics(metricsScaled);

    // Share results with parent Workspace for Steps 8, 9, 10
    onSplitCompleted({
      X_train,
      X_test,
      y_train,
      y_test,
      X_train_scaled,
      X_test_scaled,
      lrUnscaledMetrics: metricsUnscaled,
      lrScaledMetrics: metricsScaled
    });
  };

  // Run automatically when the dataset or inputs change
  useEffect(() => {
    runMLPipeline();
  }, [dataset, testSize, randomState, learningRate, maxIterations]);

  const renderConfusionMatrix = (matrix: [[number, number], [number, number]]) => {
    const [[tn, fp], [fn, tp]] = matrix;
    return (
      <div className="bg-slate-900 text-slate-100 rounded-xl p-4 font-mono text-xs space-y-3 shadow-2xs border border-slate-800">
        <span className="text-[10px] text-slate-400 uppercase tracking-wider block font-sans font-bold">Confusion Matrix Output</span>
        
        <div className="grid grid-cols-3 gap-2 text-center pb-1 border-b border-slate-800">
          <div className="text-slate-500 font-sans text-[10px]">Actual \ Pred</div>
          <div className="text-amber-400 font-bold">Predicted BAD (0)</div>
          <div className="text-emerald-400 font-bold">Predicted GOOD (1)</div>
        </div>

        <div className="grid grid-cols-3 gap-2 items-center">
          <div className="text-amber-400 font-bold font-sans text-left">Actual BAD (0)</div>
          <div className="bg-slate-800 p-2.5 rounded font-bold border border-slate-750 text-slate-200" title="True Negatives">
            <span className="block text-[9px] text-slate-500 font-sans font-normal mb-0.5">TN</span>
            {tn}
          </div>
          <div className="bg-slate-805 p-2.5 rounded text-amber-500 font-medium" title="False Positives">
            <span className="block text-[9px] text-slate-500 font-sans font-normal mb-0.5">FP</span>
            {fp}
          </div>
        </div>

        <div className="grid grid-cols-3 gap-2 items-center">
          <div className="text-emerald-400 font-bold font-sans text-left">Actual GOOD (1)</div>
          <div className="bg-slate-805 p-2.5 rounded text-red-400 font-medium" title="False Negatives">
            <span className="block text-[9px] text-slate-500 font-sans font-normal mb-0.5">FN</span>
            {fn}
          </div>
          <div className="bg-emerald-950/20 text-emerald-400 p-2.5 rounded font-bold border border-emerald-900/30" title="True Positives">
            <span className="block text-[9px] text-emerald-600 font-sans font-normal mb-0.5">TP</span>
            {tp}
          </div>
        </div>
      </div>
    );
  };

  return (
    <div className="bg-white border border-slate-100 rounded-2xl p-6 md:p-8 shadow-sm space-y-8">
      {/* Step Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-6 pb-6 border-b border-slate-100">
        <div className="space-y-1">
          <span className="inline-block text-[10px] font-bold text-red-600 bg-red-50 px-2 py-0.5 rounded uppercase tracking-wider">
            STEP 7 • MODEL OPTIMIZATION
          </span>
          <h2 id="splitting-title" className="text-xl md:text-2xl font-bold text-slate-800 tracking-tight">
            Train-Test Split & Logistic Regression Pipeline
          </h2>
          <p className="text-sm text-slate-500">
            Split dataset into sub-blocks and examine standard Logistic Regression with and without Feature Standardizing.
          </p>
        </div>

        {/* Dynamic Controls */}
        <div className="flex flex-wrap gap-4 bg-slate-50 border border-slate-100 p-4 rounded-xl">
          <div className="space-y-1">
            <label className="text-[10px] font-bold text-slate-500 uppercase block select-none">Test Size Subset</label>
            <div className="flex items-center gap-2">
              <input
                type="range"
                min="0.1"
                max="0.4"
                step="0.05"
                value={testSize}
                onChange={(e) => setTestSize(parseFloat(e.target.value))}
                className="accent-slate-850 w-24 h-1 cursor-pointer"
              />
              <span className="text-xs font-bold font-mono text-slate-700">{(testSize * 100).toFixed(0)}%</span>
            </div>
          </div>

          <div className="space-y-1">
            <label className="text-[10px] font-bold text-slate-500 uppercase block select-none">random_state</label>
            <input
              type="number"
              value={randomState}
              onChange={(e) => setRandomState(parseInt(e.target.value) || 42)}
              className="bg-white border border-slate-200 px-2.5 py-1 rounded-lg text-xs font-mono font-bold text-slate-755 w-14 text-center focus:outline-hidden"
            />
          </div>

          <button
            onClick={runMLPipeline}
            className="p-2.5 bg-white border border-slate-200 hover:bg-slate-50 hover:border-slate-300 rounded-xl text-slate-700 transition self-end shrink-0 shadow-2xs"
            title="Execute pipeline again"
          >
            <RefreshCw className="w-3.5 h-3.5 block" />
          </button>
        </div>
      </div>

      {/* Slicing outputs info */}
      {splitShapes && (
        <div className="flex flex-col md:flex-row gap-4 items-center justify-between p-4 bg-slate-50 border border-slate-100 rounded-xl text-xs text-slate-600">
          <div className="flex items-center gap-2 shrink-0">
            <GitFork className="w-4 h-4 text-slate-400" />
            <span className="font-semibold">Split Executed Successfully:</span>
          </div>
          <div className="flex flex-wrap gap-4 font-mono font-bold">
            <span className="bg-white border border-slate-200 px-2.5 py-1 rounded text-teal-700">
              Training Set (X_train): {splitShapes.trainCount} rows ({(100 - testSize * 100).toFixed(0)}%)
            </span>
            <span className="bg-white border border-slate-200 px-2.5 py-1 rounded text-pink-700">
              Test Selection (X_test): {splitShapes.testCount} rows ({(testSize * 100).toFixed(0)}%)
            </span>
          </div>
        </div>
      )}

      {/* Step Contents Parts Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        
        {/* Part A: Logistic Regression WITHOUT Scaling */}
        <div className="lg:col-span-6 space-y-4">
          <div className="space-y-1.5">
            <span className="inline-block text-[9px] font-bold text-amber-600 bg-amber-50 px-2 py-0.5 rounded uppercase tracking-wider">
              PART A
            </span>
            <h3 className="font-bold text-slate-800 text-sm">Logistic Regression (Without Scaling)</h3>
            <p className="text-xs text-slate-500 leading-normal">
              Fitting linear coefficients directly over raw raw values. Note how high variance variables like Sulfur Dioxide dominate training.
            </p>
          </div>

          {unscaledMetrics ? (
            <div className="space-y-4">
              {/* Core metrics output */}
              <div className="grid grid-cols-4 gap-2 text-center text-slate-800 font-mono">
                <div className="bg-slate-50 border border-slate-100 p-2 rounded-lg">
                  <span className="text-[9px] text-slate-400 font-sans block select-none">Accuracy</span>
                  <span className="text-sm font-bold block mt-0.5 text-slate-800">
                    {(unscaledMetrics.accuracy * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="bg-slate-50 border border-slate-100 p-2 rounded-lg">
                  <span className="text-[9px] text-slate-400 font-sans block select-none">Precision</span>
                  <span className="text-sm font-semibold block mt-0.5">
                    {unscaledMetrics.precision.toFixed(3)}
                  </span>
                </div>
                <div className="bg-slate-50 border border-slate-100 p-2 rounded-lg">
                  <span className="text-[9px] text-slate-400 font-sans block select-none">Recall</span>
                  <span className="text-sm font-semibold block mt-0.5">
                    {unscaledMetrics.recall.toFixed(3)}
                  </span>
                </div>
                <div className="bg-slate-50 border border-slate-100 p-2 rounded-lg">
                  <span className="text-[9px] text-slate-400 font-sans block select-none">F1 Score</span>
                  <span className="text-sm font-semibold block mt-0.5">
                    {unscaledMetrics.f1.toFixed(3)}
                  </span>
                </div>
              </div>

              {renderConfusionMatrix(unscaledMetrics.confusionMatrix)}
            </div>
          ) : (
            <span className="text-xs text-slate-400 block p-4 text-center border rounded-xl">Missing active values</span>
          )}
        </div>

        {/* Part B: Logistic Regression WITH Scaling */}
        <div className="lg:col-span-6 space-y-4">
          <div className="space-y-1.5">
            <span className="inline-block text-[9px] font-bold text-emerald-600 bg-emerald-50 px-2 py-0.5 rounded uppercase tracking-wider">
              PART B
            </span>
            <h3 className="font-bold text-slate-800 text-sm">Logistic Regression (With Scaling)</h3>
            <p className="text-xs text-slate-500 leading-normal">
              Apply Standardizing (z = (x - mu) / sigma) prior to training. Stabilizes coefficients, improving learning speed and bias mitigation.
            </p>
          </div>

          {scaledMetrics ? (
            <div className="space-y-4">
              {/* Core metrics output */}
              <div className="grid grid-cols-4 gap-2 text-center text-slate-800 font-mono">
                <div className="bg-emerald-50/20 border border-emerald-100/30 p-2 rounded-lg">
                  <span className="text-[9px] text-emerald-600 font-sans font-bold block select-none">Accuracy</span>
                  <span className="text-sm font-bold block mt-0.5 text-emerald-700">
                    {(scaledMetrics.accuracy * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="bg-slate-50 border border-slate-100 p-2 rounded-lg">
                  <span className="text-[9px] text-slate-400 font-sans block select-none">Precision</span>
                  <span className="text-sm font-semibold block mt-0.5">
                    {scaledMetrics.precision.toFixed(3)}
                  </span>
                </div>
                <div className="bg-slate-50 border border-slate-100 p-2 rounded-lg">
                  <span className="text-[9px] text-slate-400 font-sans block select-none">Recall</span>
                  <span className="text-sm font-semibold block mt-0.5">
                    {scaledMetrics.recall.toFixed(3)}
                  </span>
                </div>
                <div className="bg-slate-50 border border-slate-100 p-2 rounded-lg">
                  <span className="text-[9px] text-slate-400 font-sans block select-none">F1 Score</span>
                  <span className="text-sm font-semibold block mt-0.5">
                    {scaledMetrics.f1.toFixed(3)}
                  </span>
                </div>
              </div>

              {renderConfusionMatrix(scaledMetrics.confusionMatrix)}
            </div>
          ) : (
            <span className="text-xs text-slate-400 block p-4 text-center border rounded-xl">Missing active values</span>
          )}
        </div>
      </div>

      {/* Mean & Std deviation visual board */}
      {scalerParams.length > 0 && (
        <div className="bg-slate-50 rounded-xl p-5 border border-slate-100">
          <h4 className="text-xs font-bold text-slate-700 uppercase tracking-wider flex items-center gap-1.5 mb-3">
            <Scale className="w-4 h-4 text-slate-500" />
            StandardScaler Computed Parameters (μ & σ on Train Set)
          </h4>
          <p className="text-xs text-slate-500 leading-relaxed mb-4">
            Below are the exact Mean (μ) and Standard Deviation (σ) calculated on the training data. The scaler utilizes these invariants to map test values consistently.
          </p>
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-3">
            {scalerParams.slice(0, 6).map(p => (
              <div className="bg-white border border-slate-150 p-2.5 rounded-lg text-xs" key={p.name}>
                <span className="font-bold text-slate-700 block truncate" title={FEATURE_LABELS[p.name]}>
                  {p.name === "fixed_acidity" ? "Fixed Acid" : p.name === "volatile_acidity" ? "Volatile Acid" : p.name}
                </span>
                <span className="font-mono text-[10.5px] text-slate-500 block mt-1">
                  mean: {p.mean.toFixed(2)}
                </span>
                <span className="font-mono text-[10.5px] text-slate-500 block">
                  std: {p.std.toFixed(2)}
                </span>
              </div>
            ))}
            <div className="bg-slate-100/50 border border-slate-200 border-dashed p-2.5 rounded-lg text-[10.5px] text-slate-400 flex items-center justify-center text-center">
              * +5 properties calculated
            </div>
          </div>
        </div>
      )}

      {/* Compare Results Table & Educational Insight */}
      {unscaledMetrics && scaledMetrics && (
        <div className="pt-6 border-t border-slate-100 grid grid-cols-1 md:grid-cols-12 gap-8">
          {/* Comparative Table */}
          <div className="md:col-span-5 space-y-3">
            <h4 className="text-xs font-bold text-slate-700 uppercase tracking-wider">Model Comparison</h4>
            <div className="rounded-xl border border-slate-150 overflow-hidden shadow-2xs">
              <table className="w-full text-left text-xs font-mono">
                <thead className="bg-slate-50 text-slate-600 font-sans font-bold border-b border-slate-150">
                  <tr>
                    <th className="p-3">Model</th>
                    <th className="p-3 text-right">Accuracy</th>
                    <th className="p-3 text-right">F1 Score</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-150">
                  <tr className="hover:bg-slate-50 bg-white">
                    <td className="p-3 text-slate-600 font-sans">LR (Without Scaling)</td>
                    <td className="p-3 text-right">{(unscaledMetrics.accuracy * 100).toFixed(1)}%</td>
                    <td className="p-3 text-right">{unscaledMetrics.f1.toFixed(3)}</td>
                  </tr>
                  <tr className="hover:bg-slate-50 bg-emerald-50/10">
                    <td className="p-3 text-slate-800 font-sans font-semibold flex items-center gap-1.5">
                      LR (With Scaling)
                      <Sparkles className="w-3 h-3 text-emerald-600 fill-emerald-100" />
                    </td>
                    <td className="p-3 text-right font-bold text-emerald-700">{(scaledMetrics.accuracy * 100).toFixed(1)}%</td>
                    <td className="p-3 text-right font-semibold text-slate-700">{scaledMetrics.f1.toFixed(3)}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>

          {/* Educational review text */}
          <div className="md:col-span-7 space-y-2 text-xs text-slate-600">
            <span className="font-bold text-slate-700 block">Why did Scaling affect performance?</span>
            <p className="leading-relaxed">
              <strong>Absolutely!</strong> Standard scaling centering ($z$) typically produces a visible improvement in Logistic Regression performance. 
            </p>
            <p className="leading-relaxed">
              By mapping all features to standard spaces ($\mu = 0, \sigma = 1$), you remove structural differences between elements (e.g. Total Sulfur Dioxide values range up to 150 whereas Chloride values hover around 0.08). This prevents variables with high initial magnitudes from drowning out weight update gradients. Scaling regularizes the cost surface, making gradient movements convergent rather than oscillatory, resulting in optimized weight states and consistent test metric output.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
