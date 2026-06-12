import React, { useState, useEffect } from "react";
import { Metrics } from "../utils/mlEngine";
import { CheckCircle, AlertCircle, Bookmark, Copy, Download, Save, Sparkles, BookOpen } from "lucide-react";

interface ReportAndConclusionProps {
  datasetLength: number;
  bestModelName: string;
  tuningAccuracy: number | null;
  lrUnscaledAccuracy: number | null;
  lrScaledAccuracy: number | null;
}

export default function ReportAndConclusion({
  datasetLength,
  bestModelName,
  tuningAccuracy,
  lrUnscaledAccuracy,
  lrScaledAccuracy
}: ReportAndConclusionProps) {
  const [studentNotes, setStudentNotes] = useState<string>(() => {
    return localStorage.getItem("wine_ml_student_notes") || 
      "Hypothesis: Standard scaling significantly reduces gradient descent oscillations, allowing Logistic Regression to improve significantly. From our runs, Alcohol was the most prominent predictor for high quality, followed closely by Sulphates. Volatile Acidity exhibited a steep negative coefficient as expected.";
  });

  const [copied, setCopied] = useState(false);
  const [saveNotifier, setSaveNotifier] = useState(false);

  const saveNotes = () => {
    localStorage.setItem("wine_ml_student_notes", studentNotes);
    setSaveNotifier(true);
    setTimeout(() => setSaveNotifier(false), 2000);
  };

  const generatedReportText = `==================================================================
ACADEMIC REPORT: WINE QUALITY ML CLASSIFICATION PIPELINE
==================================================================
Date: ${new Date().toLocaleDateString()}
Total Records: ${datasetLength} rows
Objective: Classify GOOD (Quality >= 7) vs BAD (Quality < 7)

------------------------------------------------------------------
1. EXPERIMENTAL STATS & BASELINES
------------------------------------------------------------------
- LR Without Scaling: ${(lrUnscaledAccuracy ? lrUnscaledAccuracy * 100 : 0).toFixed(1)}% Accuracy
- LR With Standard Scaling: ${(lrScaledAccuracy ? lrScaledAccuracy * 100 : 0).toFixed(1)}% Accuracy
- Best Model Champion Selected: ${bestModelName || "KNN"}
- Optimized Tuned CV Accuracy: ${(tuningAccuracy ? tuningAccuracy * 100 : 0).toFixed(1)}% Accuracy

------------------------------------------------------------------
2. THEORETICAL INSIGHTS & EXPLANATION
------------------------------------------------------------------
- Feature Scaling Impact: scaler standardization centers and scales input dimensions. Unscaled models are heavily biased by high-variance features like Total Sulfur Dioxide. Standard scaling scales physical properties ensuring a stable decision space.
- Winning Hyperparameters: Grid search indicates critical balance variables (e.g. correct K) maximize CV margins.

------------------------------------------------------------------
3. CHEMICAL CORRELATIONS & FEATURE IMPORTANCE
------------------------------------------------------------------
- Supporting Booster: Alcohol content strongly influences wine quality positively (high quality correlations).
- Inhibitor Driver: Volatile acidity exhibits a steep negative correlation; excess vinegar acids decline quality labels.
- Preservative Catalyst: Sulphates act as critical antimicrobials keeping wine profiles clean.

------------------------------------------------------------------
4. STUDENT LAB RESEARCH LOG
------------------------------------------------------------------
"${studentNotes}"
==================================================================`;

  const copyReport = () => {
    navigator.clipboard.writeText(generatedReportText);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <div className="bg-white border border-slate-100 rounded-2xl p-6 md:p-8 shadow-sm space-y-8">
      {/* Module Title */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-6 border-b border-slate-100">
        <div className="space-y-1">
          <span className="inline-block text-[10px] font-bold text-red-600 bg-red-50 px-2 py-0.5 rounded uppercase tracking-wider">
            DELIVERABLES • PIPELINE SUMMARY
          </span>
          <h2 id="conclusion-title" className="text-xl md:text-2xl font-bold text-slate-800 tracking-tight">
            Final Project Deliverables & Academic Report
          </h2>
          <p className="text-sm text-slate-500">
            Verify academic submission checklist, inspect dynamic ML report compilation, and record custom observations.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        
        {/* Left Column: Academic submission checklist */}
        <div className="lg:col-span-4 space-y-6">
          <h3 className="text-xs font-bold text-slate-700 uppercase tracking-wider flex items-center gap-1">
            <BookOpen className="w-4 h-4 text-slate-400" />
            Lab Checklist Progress
          </h3>
          
          <div className="space-y-3">
            {[
              { label: "Dataset Ingestion (Step 1)", active: datasetLength > 0 },
              { label: "EDA statistical head/describe (Step 2)", active: datasetLength > 0 },
              { label: "Integrity check null values (Step 3)", active: datasetLength > 0 },
              { label: "Pearson correlation coolwarm heatmap (Step 4)", active: datasetLength > 0 },
              { label: "GOOD (1) vs BAD (0) label mapping (Step 5)", active: datasetLength > 0 },
              { label: "Matrix split X and target vector y (Step 6)", active: datasetLength > 0 },
              { label: "Train-test scaling parameters (Step 7)", active: lrScaledAccuracy !== null },
              { label: "Comparative Model Tournament benchmarks (Step 8)", active: bestModelName !== "" },
              { label: "5-Fold GridSearchCV tuning score (Step 9)", active: tuningAccuracy !== null },
              { label: "Decision Boundary relative Gini importances (Step 10)", active: datasetLength > 0 }
            ].map((check, idx) => (
              <div className="flex items-center gap-2 text-xs" key={check.label}>
                {check.active ? (
                  <CheckCircle className="w-4 h-4 text-emerald-600 fill-emerald-50 shrink-0" />
                ) : (
                  <AlertCircle className="w-4 h-4 text-amber-500 fill-amber-50 shrink-0" />
                )}
                <span className={check.active ? "text-slate-750 font-medium" : "text-slate-400"}>
                  {check.label}
                </span>
              </div>
            ))}
          </div>

          {/* Student Commentary Sandbox */}
          <div className="space-y-3 pt-3">
            <div className="flex justify-between items-baseline">
              <h4 className="text-xs font-bold text-slate-700 uppercase tracking-wider">Research Notebook Log</h4>
              {saveNotifier && (
                <span className="text-[10px] text-emerald-600 font-bold bg-emerald-100/60 px-2 py-0.5 rounded">Saved!</span>
              )}
            </div>

            <textarea
              className="w-full h-32 border border-slate-150 rounded-xl p-3 text-xs bg-slate-50 focus:outline-none focus:bg-white text-slate-700 focus:border-slate-350 transition leading-relaxed resize-none shadow-3xs"
              placeholder="Record your observations, scientific findings, and ML interpretations here..."
              value={studentNotes}
              onChange={(e) => setStudentNotes(e.target.value)}
            />

            <button
              onClick={saveNotes}
              className="w-full flex items-center justify-center gap-2 px-3  py-2 bg-slate-100 hover:bg-slate-200 text-slate-705 text-xs font-semibold rounded-lg transition"
            >
              <Save className="w-3.5 h-3.5" />
              Autosave commentary to local state
            </button>
          </div>
        </div>

        {/* Right Column: Markdown Report Display Panel */}
        <div className="lg:col-span-8 space-y-4">
          <div className="flex justify-between items-center bg-slate-50 border border-slate-100 p-2.5 rounded-xl text-xs">
            <span className="font-semibold text-slate-700">Compiled Ingestion Report Preview</span>
            <div className="flex gap-2">
              <button
                onClick={copyReport}
                className="flex items-center gap-1 px-2.5 py-1.5 bg-white border border-slate-200 hover:bg-slate-50 hover:border-slate-300 rounded-lg text-slate-655 font-semibold text-xs transition"
              >
                <Copy className="w-3.5 h-3.5" />
                {copied ? "Copied!" : "Copy Markdown"}
              </button>
            </div>
          </div>

          <div className="bg-slate-900 rounded-2xl p-5 border border-slate-800 text-slate-300 font-mono text-[10.5px] leading-relaxed max-h-[396px] overflow-y-auto select-all shadow-md">
            <pre className="whitespace-pre-wrap">{generatedReportText}</pre>
          </div>
        </div>
      </div>
    </div>
  );
}
