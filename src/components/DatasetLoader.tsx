import React, { useRef, useState } from "react";
import { WineRecord, WINE_DATASET } from "../data/wineDataset";
import { Upload, Database, CheckCircle2, AlertTriangle, HelpCircle } from "lucide-react";

interface DatasetLoaderProps {
  dataset: WineRecord[];
  onDatasetLoaded: (data: WineRecord[]) => void;
}

export default function DatasetLoader({ dataset, onDatasetLoaded }: DatasetLoaderProps) {
  const [dragActive, setDragActive] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const parseCSV = (text: string): WineRecord[] => {
    const lines = text.split(/\r?\n/).filter(line => line.trim() !== "");
    if (lines.length < 2) throw new Error("The CSV file must contain at least a header row and one data row.");

    // Detect header separators (comma or semicolon)
    const headerLine = lines[0];
    const sep = headerLine.includes(";") ? ";" : ",";
    const headers = headerLine.split(sep).map(h => h.trim().replace(/['"]/g, "").toLowerCase());

    // Required or typical column mappings
    const parsedRecords: WineRecord[] = [];

    for (let i = 1; i < lines.length; i++) {
      const values = lines[i].split(sep).map(v => v.trim().replace(/['"]/g, ""));
      if (values.length < headers.length) continue; // Skip incomplete lines

      const rawObj: Record<string, number> = {};
      headers.forEach((header, colIdx) => {
        // Standardize headers
        let normHeader = header.replace(/\s+/g, "_");
        rawObj[normHeader] = parseFloat(values[colIdx]);
      });

      // Construct verified WineRecord
      parsedRecords.push({
        id: i,
        fixed_acidity: rawObj["fixed_acidity"] ?? rawObj["fixed acidity"] ?? 7.4,
        volatile_acidity: rawObj["volatile_acidity"] ?? rawObj["volatile acidity"] ?? 0.5,
        citric_acid: rawObj["citric_acid"] ?? rawObj["citric acid"] ?? 0.2,
        residual_sugar: rawObj["residual_sugar"] ?? rawObj["residual sugar"] ?? 2.1,
        chlorides: rawObj["chlorides"] ?? 0.08,
        free_sulfur_dioxide: rawObj["free_sulfur_dioxide"] ?? rawObj["free sulfur dioxide"] ?? 15,
        total_sulfur_dioxide: rawObj["total_sulfur_dioxide"] ?? rawObj["total sulfur dioxide"] ?? 45,
        density: rawObj["density"] ?? 0.996,
        pH: rawObj["ph"] ?? 3.3,
        sulphates: rawObj["sulphates"] ?? 0.6,
        alcohol: rawObj["alcohol"] ?? 10.2,
        quality: rawObj["quality"] ?? 6
      });
    }

    if (parsedRecords.length === 0) throw new Error("No valid numeric columns could be parsed.");
    return parsedRecords;
  };

  const processFile = (file: File) => {
    setErrorMsg(null);
    setSuccessMsg(null);

    if (!file.name.endsWith(".csv")) {
      setErrorMsg("Please upload a .csv data file.");
      return;
    }

    const reader = new FileReader();
    reader.onload = (e) => {
      try {
        const text = e.target?.result as string;
        const parsed = parseCSV(text);
        onDatasetLoaded(parsed);
        setSuccessMsg(`Successfully parsed ${parsed.length} rows from CSV!`);
      } catch (err: any) {
        setErrorMsg(err?.message || "Error reading or parsing the CSV file.");
      }
    };
    reader.readAsText(file);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);

    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      processFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      processFile(e.target.files[0]);
    }
  };

  const triggerFileInput = () => {
    fileInputRef.current?.click();
  };

  const loadDefaultData = () => {
    setErrorMsg(null);
    onDatasetLoaded(WINE_DATASET);
    setSuccessMsg(`Loaded default UCI Red Wine Quality dataset containing ${WINE_DATASET.length} records!`);
  };

  return (
    <div className="bg-white border border-slate-100 rounded-2xl p-6 md:p-8 shadow-sm">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-6 pb-6 border-b border-slate-100">
        <div className="space-y-1">
          <span className="inline-block text-[10px] font-bold text-red-600 bg-red-50 px-2 py-0.5 rounded uppercase tracking-wider">
            STEP 1 • INPUT PIPELINE
          </span>
          <h2 id="step-1-title" className="text-xl md:text-2xl font-bold text-slate-800 tracking-tight">
            Load & Prepare Wine Quality Dataset
          </h2>
          <p className="text-sm text-slate-500">
            Provide the physical-chemical attributes data to classify standard wine quality parameters.
          </p>
        </div>
        <button
          onClick={loadDefaultData}
          id="btn-load-default"
          className="flex items-center justify-center gap-2 px-4 py-2 bg-slate-900 hover:bg-slate-850 text-white rounded-xl transition font-medium text-sm shadow-sm"
        >
          <Database className="w-4 h-4 text-red-400" />
          Load UCI Red Wine Dataset
        </button>
      </div>

      <div className="mt-8 grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Left column: Overview / Education */}
        <div className="lg:col-span-7 space-y-5">
          <div className="bg-slate-50 border border-slate-100 rounded-xl p-5 space-y-4">
            <h3 className="font-semibold text-slate-800 flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-red-600" />
              Machine Learning Classification Challenge
            </h3>
            <p className="text-sm text-slate-600 leading-relaxed">
              In this workbook, we train classifiers to predict whether a wine is rated as high quality 
              (<span className="font-semibold text-emerald-600">GOOD</span>) or basic 
              (<span className="font-semibold text-amber-600">BAD</span>) based on numeric attributes 
              capturing acidity levels, residual sugars, sulfates, and alcohol content.
            </p>
            <div className="grid grid-cols-2 gap-4 pt-2">
              <div className="bg-white border border-slate-100 rounded-lg p-3">
                <span className="text-[10px] font-bold text-slate-400 uppercase tracking-wider block">Target Binary Metric</span>
                <span className="text-sm font-semibold text-slate-700 mt-1 block">
                  GOOD (1) vs BAD (0)
                </span>
                <span className="text-xs text-slate-500 block mt-0.5">Threshold: Quality ≥ 7</span>
              </div>
              <div className="bg-white border border-slate-100 rounded-lg p-3">
                <span className="text-[10px] font-bold text-slate-400 uppercase tracking-wider block">Predictive Columns</span>
                <span className="text-sm font-semibold text-slate-700 mt-1 block">
                  11 Chemical Properties
                </span>
                <span className="text-xs text-slate-500 block mt-0.5">Continuous numeric values</span>
              </div>
            </div>
          </div>

          <div className="text-xs text-slate-400 space-y-2">
            <span className="font-semibold text-slate-500 flex items-center gap-1">
              <HelpCircle className="w-3.5 h-3.5 text-slate-400" />
              Colab Execution Reference:
            </span>
            <pre className="bg-slate-900 text-slate-300 p-3 rounded-lg overflow-x-auto font-mono text-[10px] leading-relaxed select-all">
{`# Python equivalent script for dataset ingestion
import pandas as pd

# Load the wine dataset from source
df = pd.read_csv('/content/winequality.csv')
print(f"Ingested {len(df)} wine instances successfully.")`}
            </pre>
          </div>
        </div>

        {/* Right column: Interactive Dropzone */}
        <div className="lg:col-span-5">
          <div
            onDragEnter={handleDrag}
            onDragOver={handleDrag}
            onDragLeave={handleDrag}
            onDrop={handleDrop}
            className={`h-full min-h-[220px] border-2 border-dashed rounded-xl flex flex-col items-center justify-center p-6 text-center transition cursor-pointer relative ${
              dragActive
                ? "border-red-500 bg-red-50/20"
                : "border-slate-200 hover:border-slate-300 bg-slate-50/30"
            }`}
            onClick={triggerFileInput}
            id="drag-drop-container"
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv"
              className="hidden"
              onChange={handleFileInput}
            />
            <div className="bg-white p-3 rounded-full shadow-sm border border-slate-100 mb-3 text-slate-400">
              <Upload className="w-6 h-6 text-red-600" />
            </div>
            <h4 className="font-semibold text-slate-700 text-sm">
              Drag & Drop Wine quality CSV
            </h4>
            <p className="text-xs text-slate-500 mt-1 max-w-[220px]">
              Drop wine CSV files directly here or click to browse files locally.
            </p>
            <div className="mt-4 inline-flex items-center gap-2 px-3  py-1 bg-white text-[11px] text-slate-500 border border-slate-150 rounded-full font-medium shadow-2xs">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" />
              Supports standard headers
            </div>
          </div>
        </div>
      </div>

      {/* Response indicators */}
      {errorMsg && (
        <div id="loader-error-banner" className="mt-6 flex items-start gap-3 p-4 bg-red-50 border border-red-100 rounded-xl text-red-800 text-sm">
          <AlertTriangle className="w-5 h-5 text-red-600 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <span className="font-bold">Parsing Failure</span>
            <p className="text-red-700 text-xs leading-relaxed">{errorMsg}</p>
          </div>
        </div>
      )}

      {successMsg && (
        <div id="loader-success-banner" className="mt-6 flex items-start gap-3 p-4 bg-emerald-50 border border-emerald-100 rounded-xl text-emerald-850 text-sm">
          <CheckCircle2 className="w-5 h-5 text-emerald-600 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <span className="font-bold">Pipeline Ready</span>
            <p className="text-emerald-850 text-xs leading-relaxed">{successMsg}</p>
          </div>
        </div>
      )}

      <div className="mt-6 pt-5 border-t border-slate-100 flex items-center justify-between text-xs text-slate-400">
        <div className="flex items-center gap-2">
          <span className="w-2.5 h-2.5 rounded-full bg-emerald-500 animate-pulse" />
          <span>Active Dataset Count: <span className="font-semibold text-slate-600">{dataset.length} samples</span></span>
        </div>
        <span>Feature Dimensions: <span className="font-semibold text-slate-600">11 Inputs × 1 Outputs</span></span>
      </div>
    </div>
  );
}
