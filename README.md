# High-Dimensional Classification: KNN vs. Logistic Regression Benchmark

## About
High-dimensional consumer classification engine using Python, Pandas, and Scikit-Learn to benchmark geometry-based neighborhood distance models (KNN) against linear probability modeling (Logistic Regression), achieving up to 96% predictive accuracy.

- python
- data-science
- machine-learning
- scikit-learn
- pandas
- seaborn
- k-nearest-neighbors
- logistic-regression
- binary-classification

---

## 📈 High-Dimensional Classification: Algorithmic Benchmarking Project

## 🗂️ Project Overview
This project evaluates and compares the predictive performance of a distance-based non-linear model (K-Nearest Neighbors) against a parametric linear probability model (Logistic Regression) on a high-dimensional, anonymized consumer dataset. The goal is to establish a robust classification framework that accurately predicts consumer intent using optimized hyperparameter tuning and spatial feature engineering. By benchmarking these two distinct algorithmic approaches, the company can determine the most efficient architecture for real-time customer data processing and segmentation.

## 🚀 Key Insights from Exploratory Data Analysis (EDA)
* **Clean Cluster Formation**: The pairwise scatter grid matrix (`sns.pairplot`) reveals that our continuous variables form highly concentrated, dense geographic clusters for Class 0 and Class 1 [sports]. 
* **Geometric Separability**: The clean boundary lines between categories indicate a strong predictive signal, proving that the data does not suffer from random overlapping noise.
* **Scale Variations**: While feature interactions display clear visual patterns, the numerical scales vary drastically across different columns. This layout warns us that running a distance-based model without scale normalization would cause large numbers to completely overpower small ones.

## 🛠️ Data Profile & Preprocessing Strategy
The operational dataset contains 1,000 baseline consumer behavior footprints. Because the features are fully anonymized to protect customer privacy, traditional qualitative feature engineering was bypassed in favor of unified geometric scaling.

The machine learning pipeline processes the following mathematical vectors:
* **`WTT`, `PTI`, `EQW`, `SBI`, `LQE`, `QWG`, `FDJ`, `PJF`, `HQE`, `NXJ`**: Anonymized, continuous independent consumer features (X).
* **`TARGET CLASS`**: The categorical classification target variable (y) indicating the true user profile (0 or 1).

### 📐 Hypersphere Standardization Engine
Because distance-based algorithms calculate spatial proximity using Euclidean metrics, variations in numerical scales can distort the geometry. We deploy `StandardScaler` to normalize the data matrix, centering all features around 0 with an equal mathematical weight. This process converts the raw data table into a pure NumPy array, ensuring every column carries the same geometric weight during distance computations.

## 📊 Model Evaluation Results
The standardized data coordinates were segmented using a standard 70/30 train/test split, isolating exactly 300 unseen consumer observations for out-of-sample benchmarking.

### 🟢 Model 1: Optimized K-Nearest Neighbors (\(K=17\))
To prevent the model from suffering from local noise at \(K=1\), the spatial **Elbow Method** loop was utilized from \(K=1\) to \(K=39\). This dynamic cycle identified **\(K=17\)** as the optimal, non-locked sweet spot where the boundary generalizes beautifully without voting deadlocks.

**1. KNN Confusion Matrix**
```text
[[153   6]
 [  9 132]]
```

**2. KNN Classification Report**
```text
              precision    recall  f1-score   support

           0       0.94      0.96      0.95       159
           1       0.96      0.94      0.95       141

    accuracy                           0.95       300
```
* **Overall KNN Accuracy**: **95%** — Successfully resolved the true outcome for 285 out of 300 unseen test profiles, dropping total errors from 23 (at \(K=1\)) down to just 15 instances.

---

### 🔵 Model 2: Parametric Logistic Regression
A traditional Logistic Regression model was trained on the identical split boundaries to measure linear threshold effectiveness against the neighborhood distance geometry.

**1. Logistic Regression Confusion Matrix**
```text
[[155   4]
 [  9 132]]
```

**2. Logistic Regression Classification Report**
```text
              precision    recall  f1-score   support

           0       0.95      0.97      0.96       159
           1       0.97      0.94      0.95       141

    accuracy                           0.96       300
```
* **Overall Logistic Regression Accuracy**: **96%** — Successfully resolved the true outcome for 287 out of 300 unseen test profiles.

---

### 🏁 Algorithmic Race Summary
While both classification architectures perform at an elite level, **Logistic Regression outpaced the optimized KNN model by a margin of +1% total accuracy**. Logistic Regression successfully minimized false positives (reducing Class 1 errors to just 4 instances), proving that the underlying data distribution fits an optimal mathematical sigmoid boundary layer.

## 💡 Final Conclusions & Business Recommendations
* **Production Model Selection**: For enterprise production environments, **Logistic Regression** is selected as the definitive choice. It delivers the highest overall accuracy (96%) and minimizes false alarms.
* **Architectural Advantage**: Logistic Regression has zero computational weight during real-time use. KNN must continuously store and calculate matrix distances for every new transaction, while Logistic Regression uses an instantaneous mathematical equation.
* **Architecture Scalability**: The clean structure of this pipeline makes the code fully optimized to be containerized using **Docker** and deployed as a lightweight Python **FastAPI** microservice, integrated directly into cloud native enterpise software environments.
