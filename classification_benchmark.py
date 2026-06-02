#!/usr/bin/env python
# coding: utf-8

# # High-Dimensional Classification: KNN vs. Logistic Regression Benchmark
# 
# ## Project Overview
# This project evaluates and compares the predictive performance of a distance-based non-linear model (K-Nearest Neighbors) against a parametric linear probability model (Logistic Regression) on a high-dimensional, anonymized consumer dataset. The goal is to establish a robust classification framework that accurately predicts consumer intent using optimized hyperparameter tuning and spatial feature engineering. By benchmarking these two distinct algorithmic approaches, the company can determine the most efficient architecture for real-time customer data processing and segmentation.
# 
# ---
# ### Phase 1: Environment Setup & Library Imports
# We begin by importing the essential libraries for data analysis, numerical computing, and data visualization.
# 

# # High-Dimensional Classification: KNN vs. Logistic Regression Benchmark
# 
# ## Project Overview
# This project evaluates and compares the predictive performance of a distance-based non-linear model (K-Nearest Neighbors) against a parametric linear probability model (Logistic Regression) on a high-dimensional, anonymized consumer dataset. The goal is to establish a robust classification framework that accurately predicts consumer intent using optimized hyperparameter tuning and spatial feature engineering. By benchmarking these two distinct algorithmic approaches, the company can determine the most efficient architecture for real-time customer data processing and segmentation.
# 
# ---
# ### Phase 1: Environment Setup & Library Imports
# We begin by importing the essential libraries for data analysis, numerical computing, and data visualization.
# 
# 

# In[3]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

get_ipython().run_line_magic('matplotlib', 'inline')


# ### Phase 2: Data Acquisition & Initial Exploration
# 
# We read the anonymized customer dataset into a Pandas DataFrame and perform baseline statistical checks (`.head()`, `.info()`, and `.describe()`) to analyze the high-dimensional data structure, verify cleanliness, and observe initial numerical variations.
# 

# In[5]:


df = pd.read_csv('Classified Data', index_col=0)


# In[6]:


df.head()


# In[7]:


df.info()


# In[8]:


df.describe()


# ### Phase 3: Exploratory Data Analysis (EDA)
# 
# We deploy statistical visualization layers using Seaborn to audit the spatial topology of the high-dimensional data grid. Since the feature columns are obfuscated (`WTT`, `PTI`, etc.), standard qualitative intuition is baseline-null. Instead, we execute a comprehensive geometric examination to map how variations in these continuous coordinates dictate the separation boundaries between `Class 0` and `Class 1`.
# 

# In[9]:


sns.set_style('whitegrid')
sns.pairplot(df, hue='TARGET CLASS', palette='coolwarm')


# **🔍 Operational Insights & Spatial Architecture (Pairplot Matrix)**
# 
# * **Isotropic Hypersphere Suitability**: The pairwise scatter grid matrix reveals highly concentrated, isolated geographic clusters rather than diffuse, chaotic noise. This structural density signals that the features contain clean, deterministic signals capable of defining crisp mathematical boundaries.
# 
# * **Geometric Separation Vector**: `Class 0` (cool blue) and `Class 1` (warm red) exhibit clean, unmixed interface zones across multiple projection cells. Because the color-coded clusters demonstrate low overlapping entropy, proximity-based learning models are heavily favored to achieve near-optimal recall metrics.
# 
# * **Variance Discrepancy Matrix**: While class clustering is visually localized, the variance distributions across the margins confirm diverse numerical magnitude ranges. This layout acts as an architectural warning: feeding these coordinate inputs into a distance calculator without global scale harmonization would cause high-magnitude columns to completely suffocate fractional vectors.
# 

# ### Phase 4: Data Preparation & Feature Engineering
# 
# We normalize our anonymized variables to establish a balanced coordinate baseline before training. Because distance calculation algorithms rely on pure spatial geometry, large numbers will automatically dominate small fractions, distorting the model's accuracy.
# 
# **1. Scaler Logic & Hypersphere Creation**  
# We initialize the standard scaling engine to measure the mathematical spread of our dataset and compress all features into a unified multi-dimensional sphere centered at zero.
# 
# 
# 

# In[18]:


# Import: Load StandardScaler from Scikit-Learn
from sklearn.preprocessing import StandardScaler

# Create: Make the empty scaler object
scaler = StandardScaler()

# Fit: Let the computer calculate how to scale the columns
scaler.fit(df.drop('TARGET CLASS', axis=1))

# Transform: Actually change the raw numbers to the new scaled values
scaled_features = scaler.transform(df.drop('TARGET CLASS', axis=1))
# 💡 NOTE: At this exact point, our raw data coordinates are successfully 
# compressed and fitted inside a balanced multi-dimensional sphere centered at 0.
# ⚠️ WARNING: 'scaled_features' is now a raw NumPy array, which means all column names are lost!


# **2. Rebuilding the DataFrame & Data Verification**  
# Because the previous transformation converts our data into a raw NumPy array, all column headers are lost. We reconstruct a standard Pandas DataFrame to verify that our numbers are successfully scaled.
# 
# 
# 

# In[19]:


# Convert the raw array back to a DataFrame and paste back the feature names (excluding TARGET CLASS)
df_feat = pd.DataFrame(scaled_features, columns=df.columns[:-1])

# Check the head of the new dataframe to visually audit that the scaling worked
df_feat.head()
# 💡 NOTE: Look at the values below — notice how all columns now have small, balanced numbers 
# tightly clustered around 0 (mostly between -3 and +3). The sphere is officially ready.



# ### Phase 5: Train/Test Split Segmentation
# 
# We partition our standardized data points and categorical target labels into separate training and testing subsets using a 70/30 ratio. This layout ensures the model learns on one isolated section of the data and can be independently evaluated on unseen profiles to verify true predictive power.
# 
# **1. Data Splitting & Reproducibility Anchor**  
# We isolate our independent features (`X`) and our classification targets (`y`), then shuffle and split them to secure clean data chunks for out-of-sample validation.
# 

# In[21]:


# Import: Load the train/test split utility from Scikit-Learn
from sklearn.model_selection import train_test_split

# Define X (the standardized features) and y (the target classification column)
X = scaled_features
y = df['TARGET CLASS']

# Split the dataset into 70% training data and 30% testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=101)
# 💡 NOTE: At this point, 700 points stay inside the sphere with open coordinates and labels (train).
# ⚠️ WARNING: 300 points (X_test) have open coordinates, but their true 0/1 colors (y_test) are locked away for the exam.


# ### Phase 6: Baseline Model Deployment & Initial Evaluation
# 
# We instantiate and train a baseline K-Nearest Neighbors classifier to establish an initial performance benchmark. This phase evaluates how well the algorithm generalizes out-of-sample when executing predictions using only a single neighborhood anchor.
# 
# **1. Model Initialization & Training (K=1)**  
# We load the KNN classifier engine, configure it to evaluate exactly one closest neighbor, and pass our training data to build the spatial map.
# 
# 

# In[22]:


# Import: Load the K-Nearest Neighbors classifier from Scikit-Learn
from sklearn.neighbors import KNeighborsClassifier

# Create: Initialize the model with exactly 1 neighbor
knn = KNeighborsClassifier(n_neighbors=1)

# Fit: Let the model memorize the coordinates and colors of the 700 training points
knn.fit(X_train, y_train)
# 💡 NOTE: The model is now trained. It acts as a "lazy learner," simply storing 
# the map of our 700 labeled points inside the sphere, waiting for new inputs.


# **2. Generating Predictions & Metric Evaluation**  
# We unleash the trained model on our 300 unseen testing points (`X_test`) and audit the results against the locked-away true answers (`y_test`) using a Confusion Matrix and a Classification Report.
# 

# In[23]:


# Predict: Let the model look at the 300 test coordinates and guess their colors
pred = knn.predict(X_test)

# Import: Load evaluation metrics from Scikit-Learn
from sklearn.metrics import classification_report, confusion_matrix

# Print: Output the baseline performance results
print("--- BASELINE MODEL WITH K=1 ---")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, pred))
print("\nClassification Report:")
print(classification_report(y_test, pred))


# **💡 Baseline Conclusion**  
# 
# The $K=1$ baseline model proves that our scaled features hold a highly predictive signal, capturing 92% of the test cases correctly. However, a single-neighbor approach is naturally prone to overfitting because it reacts to every single outlier inside the sphere. To minimize the remaining 23 errors, our next structural goal is to shift from this superficial analysis toward a more stable voting system by testing larger neighborhood counts.
# 

# ### Phase 7: Hyperparameter Tuning (The Elbow Method)
# 
# We execute an automated testing cycle using a `for` loop to evaluate 39 different configurations of the KNN classifier (from $K=1$ to $K=39$). This framework calculates the exact average error rate for each configuration, allowing us to find the optimal neighborhood size before deployment.
# 
# **1. Automated Loop Testing & Error Calculations**  
# We create an empty list container, run the iterative testing cycle across 39 neighbor steps, and measure where the predictions deviate from the true answers.
# 

# In[ ]:


# Create: Initialize an empty list to store the error rate coefficients
error_rate = []

# Loop: Run the classification engine 39 times with growing neighbor counts
for i in range(1, 40):

    # 1. knn stores a Scikit-Learn Classifier OBJECT (the trained algorithmic machine)
    knn = KNeighborsClassifier(n_neighbors=i)

    # 2. Train the model using the stable 700 training points
    knn.fit(X_train, y_train)

    # 3. pred_i stores a NumPy ARRAY containing exactly 300 binary predicted values (0s and 1s)
    pred_i = knn.predict(X_test)

    # 4. Calculate the average error rate coefficient and append it to our list
    error_rate.append(np.mean(pred_i != y_test))

# 💡 NOTE: The loop is complete. 'error_rate' now contains exactly 39 error rate coefficients,
# each representing the global mistake percentage for that specific K value.



# 
