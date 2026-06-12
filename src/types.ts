import { WineRecord } from "./data/wineDataset";
import { Metrics, StandardScaler } from "./utils/mlEngine";

export interface MLWorkspaceState {
  dataset: WineRecord[];
  // Preprocessing
  binaryConverted: boolean;
  X: number[][];
  y: number[];
  
  // Train/Test parameters
  testSize: number;
  randomState: number;
  
  // Train/Test Split
  X_train: number[][];
  X_test: number[][];
  y_train: number[];
  y_test: number[];
  
  // Train/Test Split (Scaled)
  scaler: StandardScaler | null;
  X_train_scaled: number[][];
  X_test_scaled: number[][];

  // Step results
  lrUnscaledMetrics: Metrics | null;
  lrScaledMetrics: Metrics | null;
  
  // Comparisons (Step 8)
  bestModelName: string;
  comparisonMetrics: {
    "Logistic Regression": Metrics;
    "KNN": Metrics;
    "Decision Tree": Metrics;
  } | null;

  // Hyperparameter configs (Step 9)
  knn_k_options: number[];
  dt_depth_options: number[];
  tuningLogs: { param: string; score: number }[];
  tuningActive: boolean;
  bestParamValue: number;
  tunedAccuracy: number | null;
}
