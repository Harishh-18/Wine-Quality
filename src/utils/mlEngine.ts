// Full-featured ML Algorithms engine in TypeScript for client-side execution.
// Supports StandardScaler, Logistic Regression, KNN, Decision Tree, and GridSearchCV cross-validation.

import { WineRecord } from "../data/wineDataset";

export const FEATURE_NAMES = [
  "fixed_acidity",
  "volatile_acidity",
  "citric_acid",
  "residual_sugar",
  "chlorides",
  "free_sulfur_dioxide",
  "total_sulfur_dioxide",
  "density",
  "pH",
  "sulphates",
  "alcohol"
];

export const FEATURE_LABELS: Record<string, string> = {
  fixed_acidity: "Fixed Acidity",
  volatile_acidity: "Volatile Acidity",
  citric_acid: "Citric Acid",
  residual_sugar: "Residual Sugar",
  chlorides: "Chlorides",
  free_sulfur_dioxide: "Free Sulfur Dioxide",
  total_sulfur_dioxide: "Total Sulfur Dioxide",
  density: "Density",
  pH: "pH",
  sulphates: "Sulphates",
  alcohol: "Alcohol"
};

export type Matrix = number[][];
export type Vector = number[];

// Helper to convert array of objects into features Matrix and target Vector
export function prepareData(records: WineRecord[]): { X: Matrix; y: Vector } {
  const X: Matrix = [];
  const y: Vector = [];

  for (const record of records) {
    const row: number[] = [];
    for (const key of FEATURE_NAMES) {
      row.push((record as any)[key]);
    }
    X.push(row);
    // Objective: GOOD (1) -> Quality >= 7, else BAD (0)
    y.push(record.quality >= 7 ? 1 : 0);
  }

  return { X, y };
}

// 1. StandardScaler implementation
export class StandardScaler {
  means: number[] = [];
  stds: number[] = [];

  fit(X: Matrix): void {
    const numFeatures = X[0]?.length || 0;
    const numSamples = X.length;
    this.means = new Array(numFeatures).fill(0);
    this.stds = new Array(numFeatures).fill(0);

    if (numSamples === 0) return;

    // Calculate means
    for (let j = 0; j < numFeatures; j++) {
      let sum = 0;
      for (let i = 0; i < numSamples; i++) {
        sum += X[i][j];
      }
      this.means[j] = sum / numSamples;
    }

    // Calculate stds (standard deviations)
    for (let j = 0; j < numFeatures; j++) {
      let sumSqDiff = 0;
      for (let i = 0; i < numSamples; i++) {
        sumSqDiff += Math.pow(X[i][j] - this.means[j], 2);
      }
      // Add a tiny epsilon (1e-8) to prevent division by zero for constant features
      this.stds[j] = Math.sqrt(sumSqDiff / numSamples) || 1e-8;
    }
  }

  transform(X: Matrix): Matrix {
    return X.map(row =>
      row.map((val, j) => (val - this.means[j]) / this.stds[j])
    );
  }

  fitTransform(X: Matrix): Matrix {
    this.fit(X);
    return this.transform(X);
  }
}

// Train/Test Split
export function trainTestSplit(
  X: Matrix,
  y: Vector,
  testSize: number = 0.2,
  randomState: number = 42
): { X_train: Matrix; X_test: Matrix; y_train: Vector; y_test: Vector } {
  const n = X.length;
  const indices = Array.from({ length: n }, (_, i) => i);

  // Simple seeded pseudo-random number generator for reproducibility (similar to random_state=42)
  const random = (seed: number) => {
    let s = seed;
    return () => {
      s = Math.sin(s) * 10000;
      return s - Math.floor(s);
    };
  };

  const nextRand = random(randomState);

  // Fisher-Yates Shuffle with custom seed
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(nextRand() * (i + 1));
    const temp = indices[i];
    indices[i] = indices[j];
    indices[j] = temp;
  }

  const splitIdx = Math.floor(n * (1 - testSize));
  const trainIndices = indices.slice(0, splitIdx);
  const testIndices = indices.slice(splitIdx);

  return {
    X_train: trainIndices.map(i => X[i]),
    X_test: testIndices.map(i => X[i]),
    y_train: trainIndices.map(i => y[i]),
    y_test: testIndices.map(i => y[i])
  };
}

// 2. Logistic Regression
export class LogisticRegression {
  weights: number[] = [];
  bias: number = 0;
  maxIter: number;
  learningRate: number;
  lambda: number; // L2 Regularization coefficient to prevent unscaled blowups

  constructor(maxIter = 1000, learningRate = 0.1, lambda = 0.01) {
    this.maxIter = maxIter;
    this.learningRate = learningRate;
    this.lambda = lambda;
  }

  private sigmoid(z: number): number {
    return 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z)))); // Clip z to prevent numerical overflow
  }

  fit(X: Matrix, y: Vector): void {
    if (X.length === 0) return;
    const numSamples = X.length;
    const numFeatures = X[0].length;

    // Initialize weights to zero
    this.weights = new Array(numFeatures).fill(0);
    this.bias = 0;

    // Gradient descent optimization
    for (let iter = 0; iter < this.maxIter; iter++) {
      const dWeights = new Array(numFeatures).fill(0);
      let dBias = 0;

      for (let i = 0; i < numSamples; i++) {
        const x = X[i];
        let z = this.bias;
        for (let j = 0; j < numFeatures; j++) {
          z += x[j] * this.weights[j];
        }

        const prediction = this.sigmoid(z);
        const error = prediction - y[i];

        dBias += error;
        for (let j = 0; j < numFeatures; j++) {
          dWeights[j] += error * x[j];
        }
      }

      // Update parameters with gradients & L2 weight decay (regularization)
      this.bias -= (this.learningRate * dBias) / numSamples;
      for (let j = 0; j < numFeatures; j++) {
        const regTerm = this.lambda * this.weights[j];
        this.weights[j] -= (this.learningRate * (dWeights[j] / numSamples + regTerm));
      }
    }
  }

  predictProbabilities(X: Matrix): number[] {
    return X.map(row => {
      let z = this.bias;
      for (let j = 0; j < row.length; j++) {
        z += row[j] * this.weights[j];
      }
      return this.sigmoid(z);
    });
  }

  predict(X: Matrix, threshold = 0.5): Vector {
    return this.predictProbabilities(X).map(p => (p >= threshold ? 1 : 0));
  }
}

// 3. K-Nearest Neighbors Classifier
export class KNeighborsClassifier {
  X_train: Matrix = [];
  y_train: Vector = [];
  k: number;

  constructor(k = 5) {
    this.k = k;
  }

  fit(X: Matrix, y: Vector): void {
    this.X_train = X;
    this.y_train = y;
  }

  private euclideanDistance(pt1: number[], pt2: number[]): number {
    let sum = 0;
    for (let i = 0; i < pt1.length; i++) {
      sum += Math.pow(pt1[i] - pt2[i], 2);
    }
    return Math.sqrt(sum);
  }

  predict(X: Matrix): Vector {
    return X.map(targetRow => {
      // Compute dist to all train indices
      const distances = this.X_train.map((trainRow, idx) => ({
        distance: this.euclideanDistance(targetRow, trainRow),
        label: this.y_train[idx]
      }));

      // Sort by distance ascending
      distances.sort((a, b) => a.distance - b.distance);

      // Take standard majority vote among K nearest
      const kVotes = distances.slice(0, Math.min(this.k, distances.length));
      let countOnes = 0;
      kVotes.forEach(vote => {
        if (vote.label === 1) countOnes++;
      });

      return countOnes >= kVotes.length / 2 ? 1 : 0;
    });
  }
}

// 4. Decision Tree Classifier (Gini Impurity)
interface TreeNode {
  isLeaf?: boolean;
  featureIndex?: number;
  splitValue?: number;
  left?: TreeNode;
  right?: TreeNode;
  predictionClass?: number;
}

export class DecisionTreeClassifier {
  maxDepth: number;
  minSamplesSplit: number;
  root: TreeNode | null = null;
  // Accumulated metric mapping feature index to relative importance
  featureImportances: number[] = [];

  constructor(maxDepth = 5, minSamplesSplit = 2) {
    this.maxDepth = maxDepth;
    this.minSamplesSplit = minSamplesSplit;
  }

  private calculateGini(labels: Vector): number {
    const total = labels.length;
    if (total === 0) return 0;

    let ones = 0;
    for (const val of labels) {
      if (val === 1) ones++;
    }
    const p1 = ones / total;
    const p0 = 1 - p1;

    return 1 - (p0 * p0 + p1 * p1);
  }

  fit(X: Matrix, y: Vector): void {
    const numFeatures = X[0]?.length || 0;
    this.featureImportances = new Array(numFeatures).fill(0);
    this.root = this.buildTree(X, y, 0);

    // Normalize feature importance values so they sum up to 1
    const sum = this.featureImportances.reduce((a, b) => a + b, 0);
    if (sum > 0) {
      this.featureImportances = this.featureImportances.map(v => v / sum);
    }
  }

  private buildTree(X: Matrix, y: Vector, depth: number): TreeNode {
    const numSamples = X.length;
    const numFeatures = X[0]?.length || 0;

    // Base conditions: homogenous class, threshold reached, etc.
    const allSame = y.every(val => val === y[0]);
    if (
      allSame ||
      depth >= this.maxDepth ||
      numSamples < this.minSamplesSplit
    ) {
      let ones = 0;
      y.forEach(val => { if (val === 1) ones++; });
      return {
        isLeaf: true,
        predictionClass: ones >= numSamples / 2 ? 1 : 0
      };
    }

    const currentGini = this.calculateGini(y);
    let bestGiniGain = -1;
    let bestFeature = -1;
    let bestSplitValue = -1;
    let bestLeftIndices: number[] = [];
    let bestRightIndices: number[] = [];

    // Try splits for each feature
    for (let featureIdx = 0; featureIdx < numFeatures; featureIdx++) {
      // Get all unique values for this feature to test splits
      const featureVals = X.map(row => row[featureIdx]);
      const uniqueVals = Array.from(new Set(featureVals)).sort((a, b) => a - b);

      // Try split points at midpoints of sequential unique values
      for (let i = 0; i < uniqueVals.length - 1; i++) {
        const splitVal = (uniqueVals[i] + uniqueVals[i + 1]) / 2;

        const leftIndices: number[] = [];
        const rightIndices: number[] = [];

        for (let sIdx = 0; sIdx < numSamples; sIdx++) {
          if (X[sIdx][featureIdx] <= splitVal) {
            leftIndices.push(sIdx);
          } else {
            rightIndices.push(sIdx);
          }
        }

        if (leftIndices.length === 0 || rightIndices.length === 0) continue;

        const leftLabels = leftIndices.map(idx => y[idx]);
        const rightLabels = rightIndices.map(idx => y[idx]);

        const leftGini = this.calculateGini(leftLabels);
        const rightGini = this.calculateGini(rightLabels);

        const splitGini =
          (leftIndices.length / numSamples) * leftGini +
          (rightIndices.length / numSamples) * rightGini;

        const giniGain = currentGini - splitGini;

        if (giniGain > bestGiniGain) {
          bestGiniGain = giniGain;
          bestFeature = featureIdx;
          bestSplitValue = splitVal;
          bestLeftIndices = leftIndices;
          bestRightIndices = rightIndices;
        }
      }
    }

    // If no gain was achieved, turn into a leaf node
    if (bestGiniGain <= 0 || bestFeature === -1) {
      let ones = 0;
      y.forEach(val => { if (val === 1) ones++; });
      return {
        isLeaf: true,
        predictionClass: ones >= numSamples / 2 ? 1 : 0
      };
    }

    // Accumulate weighted Gini gain for importance calculation
    this.featureImportances[bestFeature] += bestGiniGain * numSamples;

    // Recursively build child nodes
    const leftX = bestLeftIndices.map(idx => X[idx]);
    const leftY = bestLeftIndices.map(idx => y[idx]);
    const rightX = bestRightIndices.map(idx => X[idx]);
    const rightY = bestRightIndices.map(idx => y[idx]);

    return {
      featureIndex: bestFeature,
      splitValue: bestSplitValue,
      left: this.buildTree(leftX, leftY, depth + 1),
      right: this.buildTree(rightX, rightY, depth + 1)
    };
  }

  private traverseNode(row: number[], node: TreeNode): number {
    if (node.isLeaf) {
      return node.predictionClass ?? 0;
    }

    const val = row[node.featureIndex!];
    if (val <= node.splitValue!) {
      return this.traverseNode(row, node.left!);
    } else {
      return this.traverseNode(row, node.right!);
    }
  }

  predict(X: Matrix): Vector {
    if (!this.root) return new Array(X.length).fill(0);
    return X.map(row => this.traverseNode(row, this.root!));
  }
}

// 5. Model Evaluation Metrics
export interface Metrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  confusionMatrix: [[number, number], [number, number]]; // [[TN, FP], [FN, TP]]
}

export function evaluateModel(y_true: Vector, y_pred: Vector): Metrics {
  const total = y_true.length;
  if (total === 0) {
    return {
      accuracy: 0,
      precision: 0,
      recall: 0,
      f1: 0,
      confusionMatrix: [[0, 0], [0, 0]]
    };
  }

  let tp = 0; // True Positive
  let fp = 0; // False Positive
  let tn = 0; // True Negative
  let fn = 0; // False Negative

  for (let i = 0; i < total; i++) {
    const actual = y_true[i];
    const predicted = y_pred[i];

    if (actual === 1 && predicted === 1) tp++;
    else if (actual === 0 && predicted === 1) fp++;
    else if (actual === 0 && predicted === 0) tn++;
    else if (actual === 1 && predicted === 0) fn++;
  }

  const accuracy = (tp + tn) / total;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  return {
    accuracy,
    precision,
    recall,
    f1,
    confusionMatrix: [
      [tn, fp],
      [fn, tp]
    ]
  };
}

// Correlation Matrix Calculator
export function calculateCorrelationMatrix(X: Matrix): Matrix {
  const numFeatures = X[0]?.length || 0;
  const numSamples = X.length;
  if (numFeatures === 0 || numSamples === 0) return [];

  // Initialize empty matrix
  const corr: Matrix = Array.from({ length: numFeatures }, () =>
    new Array(numFeatures).fill(0)
  );

  // Get column lists
  const cols: Matrix = Array.from({ length: numFeatures }, (_, colIdx) =>
    X.map(row => row[colIdx])
  );

  // Calculate means
  const means = cols.map(col => col.reduce((sum, v) => sum + v, 0) / numSamples);

  // Calculate standard deviations
  const stds = cols.map((col, idx) => {
    const mean = means[idx];
    const sumSq = col.reduce((sum, v) => sum + Math.pow(v - mean, 2), 0);
    return Math.sqrt(sumSq) || 1e-8; // Avoid division by zero
  });

  // Computer Pearson correlation coefficients
  for (let i = 0; i < numFeatures; i++) {
    for (let j = 0; j < numFeatures; j++) {
      if (i === j) {
        corr[i][j] = 1.0;
        continue;
      }

      let covariance = 0;
      for (let sIdx = 0; sIdx < numSamples; sIdx++) {
        covariance += (cols[i][sIdx] - means[i]) * (cols[j][sIdx] - means[j]);
      }

      corr[i][j] = covariance / (numSamples * stds[i] * stds[j]);
    }
  }

  return corr;
}

// 6. Cross-Validation (K-Fold) Simulator (GridSearchCV replica)
export function kFoldCrossValidation(
  modelCreator: (params: any) => { fit: (X: Matrix, y: Vector) => void; predict: (X: Matrix) => Vector },
  X: Matrix,
  y: Vector,
  params: any,
  kFolds = 5,
  seed = 42
): number {
  const n = X.length;
  if (n < kFolds) return 0;

  // Split indices into K folds
  const indices = Array.from({ length: n }, (_, i) => i);
  // Simple seedable shuffle for consistent cross validation splits
  const random = (seedVal: number) => {
    let s = seedVal;
    return () => {
      s = Math.sin(s) * 10000;
      return s - Math.floor(s);
    };
  };
  const randFunc = random(seed);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(randFunc() * (i + 1));
    const temp = indices[i];
    indices[i] = indices[j];
    indices[j] = temp;
  }

  const foldSize = Math.floor(n / kFolds);
  let accuraciesSum = 0;

  for (let fold = 0; fold < kFolds; fold++) {
    // Determine val and train indices
    const valStart = fold * foldSize;
    const valEnd = fold === kFolds - 1 ? n : (fold + 1) * foldSize;

    const valIndicesSet = new Set(indices.slice(valStart, valEnd));
    const trainIdxs = indices.filter(idx => !valIndicesSet.has(idx));
    const valIdxs = indices.slice(valStart, valEnd);

    const X_train = trainIdxs.map(i => X[i]);
    const y_train = trainIdxs.map(i => y[i]);
    const X_val = valIdxs.map(i => X[i]);
    const y_val = valIdxs.map(i => y[i]);

    // Create a new instance of model for this fold
    const model = modelCreator(params);
    model.fit(X_train, y_train);
    const predictions = model.predict(X_val);

    let tpAndTn = 0;
    for (let j = 0; j < valIdxs.length; j++) {
      if (predictions[j] === y_val[j]) tpAndTn++;
    }
    accuraciesSum += tpAndTn / valIdxs.length;
  }

  return accuraciesSum / kFolds;
}
