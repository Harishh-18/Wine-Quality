import React, { useState } from "react";
import { WineRecord, WINE_DATASET } from "./data/wineDataset";
import { Metrics } from "./utils/mlEngine";
import DatasetLoader from "./components/DatasetLoader";
import DataAnalysis from "./components/DataAnalysis";
import CorrelationAnalysis from "./components/CorrelationAnalysis";
import BinaryTargetCreation from "./components/BinaryTargetCreation";
import LogisticRegressionSection from "./components/LogisticRegressionSection";
import ModelComparisonSection from "./components/ModelComparisonSection";
import HyperparameterTuningSection from "./components/HyperparameterTuningSection";
import FeatureImportanceSection from "./components/FeatureImportanceSection";
import ReportAndConclusion from "./components/ReportAndConclusion";

import { Wine, Brain, Sparkles, Award } from "lucide-react";
import { motion } from "motion/react";

export default function App() {
  // Ingested data source
  const [dataset, setDataset] = useState<WineRecord[]>(WINE_DATASET);

  // States computed in Step 7 and shared down to Steps 8, 9, 10
  const [XTrainScaled, setXTrainScaled] = useState<number[][]>([]);
  const [XTestScaled, setXTestScaled] = useState<number[][]>([]);
  const [yTrain, setYTrain] = useState<number[]>([]);
  const [yTest, setYTest] = useState<number[]>([]);
  const [lrUnscaledMetrics, setLrUnscaledMetrics] = useState<Metrics | null>(null);
  const [lrScaledMetrics, setLrScaledMetrics] = useState<Metrics | null>(null);

  // States computed in Step 8 and shared down to Step 9
  const [bestModelName, setBestModelName] = useState<string>("");
  const [comparisonMetrics, setComparisonMetrics] = useState<Record<string, Metrics> | null>(null);

  // States computed in Step 9 and shared down to Conclusion
  const [tuningCVAccuracy, setTuningCVAccuracy] = useState<number | null>(null);
  const [tunedAccuracyOnTest, setTunedAccuracyOnTest] = useState<number | null>(null);

  // Active workspace scrolling step helper
  const [activeStep, setActiveStep] = useState<number>(1);

  const handleDatasetLoaded = (newDataset: WineRecord[]) => {
    setDataset(newDataset);
    // Reset secondary step states to trigger complete fresh training cycle
    setXTrainScaled([]);
    setXTestScaled([]);
    setYTrain([]);
    setYTest([]);
    setLrUnscaledMetrics(null);
    setLrScaledMetrics(null);
    setBestModelName("");
    setComparisonMetrics(null);
    setTuningCVAccuracy(null);
    setTunedAccuracyOnTest(null);
  };

  const handleSplitAndLRCompleted = (splits: {
    X_train: number[][];
    X_test: number[][];
    y_train: number[];
    y_test: number[];
    X_train_scaled: number[][];
    X_test_scaled: number[][];
    lrUnscaledMetrics: Metrics;
    lrScaledMetrics: Metrics;
  }) => {
    setXTrainScaled(splits.X_train_scaled);
    setXTestScaled(splits.X_test_scaled);
    setYTrain(splits.y_train);
    setYTest(splits.y_test);
    setLrUnscaledMetrics(splits.lrUnscaledMetrics);
    setLrScaledMetrics(splits.lrScaledMetrics);
  };

  const handleComparisonCompleted = (bestModel: string, comparison: Record<string, Metrics>) => {
    setBestModelName(bestModel);
    setComparisonMetrics(comparison);
  };

  const handleTuningCompleted = (optimalParam: number, cvScore: number, finalAcc: number) => {
    setTuningCVAccuracy(cvScore);
    setTunedAccuracyOnTest(finalAcc);
  };

  const stepsList = [
    { id: 1, label: "Ingestion" },
    { id: 2, label: "Basic EDA" },
    { id: 4, label: "Correlations" },
    { id: 5, label: "Targets" },
    { id: 7, label: "Regressions" },
    { id: 8, label: "Tournaments" },
    { id: 9, label: "Tuning" },
    { id: 10, label: "Importances" },
    { id: 11, label: "Conclusion" }
  ];

  return (
    <div className="min-h-screen bg-slate-50/50 pb-20 font-sans selection:bg-red-100 selection:text-red-900">
      
      {/* Immersive Red Wine Theme Header Banner */}
      <header className="bg-slate-900 text-white relative overflow-hidden shadow-md">
        {/* Subtle background graphics */}
        <div className="absolute inset-0 bg-linear-to-r from-red-950/40 via-slate-950/80 to-slate-900 opacity-90 z-0" />
        <div className="absolute right-0 top-0 w-96 h-96 bg-red-900/10 rounded-full blur-3xl" />

        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 md:py-12 relative z-10">
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-6">
            <div className="space-y-2 md:max-w-2xl">
              <div className="inline-flex items-center gap-1.5 px-3 py-1 bg-red-500/15 border border-red-500/35 text-red-300 rounded-full text-xs font-semibold tracking-wide">
                <Brain className="w-3.5 h-3.5 text-red-400" />
                University Lab Workbook Unit 4
              </div>
              <h1 className="text-2xl md:text-4xl font-extrabold tracking-tight font-display text-slate-100 leading-tight">
                Wine Quality Classification using Machine Learning
              </h1>
              <p className="text-slate-400 text-sm leading-relaxed">
                Learn the absolute end-to-end Machine Learning pipeline: Standardizing features, regularized linear training, non-linear classification models, and GridSearch cross-validation.
              </p>
            </div>

            {/* Quick stats panel */}
            <div className="flex gap-4 shrink-0 bg-white/5 border border-white/10 backdrop-blur-md p-4 rounded-2xl">
              <div className="space-y-0.5 text-center px-2">
                <span className="text-[10px] uppercase font-bold tracking-wider text-slate-400">Loaded Rows</span>
                <span className="text-xl font-black text-red-400 block font-mono">{dataset.length}</span>
              </div>
              <div className="w-px bg-white/10" />
              <div className="space-y-0.5 text-center px-2">
                <span className="text-[10px] uppercase font-bold tracking-wider text-slate-400">Class champion</span>
                <span className="text-xs font-bold text-emerald-400 block pt-1 uppercase">
                  {bestModelName || "In Progress"}
                </span>
              </div>
            </div>
          </div>
        </div>
      </header>

      {/* Primary Workbook Stack Content */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 mt-10">
        <div className="grid grid-cols-1 gap-10">
          
          {/* Step 1: Ingest CSV */}
          <section id="step-1" className="scroll-mt-10">
            <DatasetLoader dataset={dataset} onDatasetLoaded={handleDatasetLoaded} />
          </section>

          {/* Steps 2 & 3: EDA & Null integrity */}
          <section id="step-2" className="scroll-mt-10">
            <DataAnalysis dataset={dataset} />
          </section>

          {/* Step 4: Pearson Correlation scale heatmap */}
          <section id="step-4" className="scroll-mt-10">
            <CorrelationAnalysis dataset={dataset} />
          </section>

          {/* Steps 5 & 6: Binary conversion & Features separation */}
          <section id="step-5" className="scroll-mt-10">
            <BinaryTargetCreation dataset={dataset} />
          </section>

          {/* Step 7: Train-test splitting & Logistic regressions comparisons */}
          <section id="step-7" className="scroll-mt-10">
            <LogisticRegressionSection dataset={dataset} onSplitCompleted={handleSplitAndLRCompleted} />
          </section>

          {/* Part 8: Model comparison tourney */}
          {XTrainScaled.length > 0 && (
            <motion.section
              initial={{ opacity: 0, y: 15 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.4 }}
              id="step-8"
              className="scroll-mt-10"
            >
              <ModelComparisonSection
                X_train_scaled={XTrainScaled}
                X_test_scaled={XTestScaled}
                y_train={yTrain}
                y_test={yTest}
                onComparisonCompleted={handleComparisonCompleted}
              />
            </motion.section>
          )}

          {/* Step 9: GridSearchCV hyperparameter optimization */}
          {XTrainScaled.length > 0 && bestModelName && (
            <motion.section
              initial={{ opacity: 0, y: 15 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.4 }}
              id="step-9"
              className="scroll-mt-10"
            >
              <HyperparameterTuningSection
                bestModelName={bestModelName}
                X_train_scaled={XTrainScaled}
                X_test_scaled={XTestScaled}
                y_train={yTrain}
                y_test={yTest}
              />
            </motion.section>
          )}

          {/* Step 10: Relative Feature Importance splits analysis */}
          {XTrainScaled.length > 0 && (
            <motion.section
              initial={{ opacity: 0, y: 15 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.4 }}
              id="step-10"
              className="scroll-mt-10"
            >
              <FeatureImportanceSection
                dataset={dataset}
                X_train_scaled={XTrainScaled}
                y_train={yTrain}
              />
            </motion.section>
          )}

          {/* Step 11/Conclusion: Academic Report Sandbox */}
          <section id="conclusion" className="scroll-mt-10">
            <ReportAndConclusion
              datasetLength={dataset.length}
              bestModelName={bestModelName}
              tuningAccuracy={tuningCVAccuracy || (comparisonMetrics && comparisonMetrics[bestModelName]?.accuracy) || null}
              lrUnscaledAccuracy={lrUnscaledMetrics?.accuracy ?? null}
              lrScaledAccuracy={lrScaledMetrics?.accuracy ?? null}
            />
          </section>

        </div>
      </main>

      {/* Floating progression banner inside frame footer */}
      <footer className="mt-20 py-8 border-t border-slate-100 bg-white text-center text-slate-400 text-xs flex flex-col items-center justify-center gap-2">
        <div className="flex items-center gap-1">
          <Wine className="w-4 h-4 text-red-600" />
          <span className="font-semibold text-slate-700">Wine Quality Classification Laboratory Workbench</span>
        </div>
        <p className="text-[11px] text-slate-400 max-w-sm">
          A fully compliant end-to-end Machine Learning simulation running mathematically true matrices directly in your browser.
        </p>
      </footer>
    </div>
  );
}
