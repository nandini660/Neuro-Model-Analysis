# Neuro Model Analysis

A machine learning and statistical analysis project focused on predicting **Neuro Behaviour Understanding (0–100)** using demographic, neurological, physiological, therapy-related, and AI-related features.

The project combines **exploratory data analysis, statistical regression, machine learning, neural networks, ensemble learning, hyperparameter tuning, model evaluation, and feature importance analysis**.

---

## Project Overview

The objective of this project is to investigate whether available NeuroAI-related variables can be used to predict a continuous target variable:

> **Neuro Behaviour Understanding (0–100)**

This project follows a complete data science and machine learning workflow:

```text
Raw Data
   ↓
Data Cleaning
   ↓
Missing Value Treatment
   ↓
Outlier Analysis
   ↓
Exploratory Data Analysis
   ↓
Categorical Encoding
   ↓
Feature Selection
   ↓
Optional PCA
   ↓
Train/Test Split
   ↓
Statistical & Machine Learning Models
   ↓
Ensemble Learning
   ↓
Hyperparameter Tuning
   ↓
Model Evaluation
   ↓
Feature Importance
   ↓
Cross-Validation
```

---

## Objectives

The main objectives of this project are:

* Explore and understand the NeuroAI dataset.
* Identify and handle missing values.
* Detect and treat potential outliers.
* Analyze numerical and categorical variables.
* Explore relationships between features and the target variable.
* Encode categorical variables for machine learning.
* Perform feature selection and multicollinearity analysis.
* Explore Principal Component Analysis (PCA).
* Build statistical regression models.
* Build and compare multiple machine learning models.
* Develop a Multi-Layer Perceptron (MLP) neural network.
* Explore ensemble learning methods.
* Tune model hyperparameters.
* Evaluate model performance using multiple metrics.
* Analyze model residuals and prediction errors.
* Identify important predictive features.
* Validate model performance using cross-validation.

---

## Dataset

The project uses a NeuroAI-related dataset containing demographic, neurological, physiological, therapy-related, and AI-related variables.

The target variable is:

```text
Neuro Behaviour Understanding (0–100)
```

In the notebook, the target is renamed to:

```text
target
```

The dataset contains different types of variables, including numerical and categorical features.

Examples of feature categories explored in the project include:

* Demographic information
* AI Empathy Score
* Trauma Language Recognition
* Affective Misclassification
* HRV RMSSD
* Cortisol Level
* Therapy Sessions Completed
* Neural Synchrony Index
* Amygdala Reactivity
* Cognitive Load
* Trauma Severity
* AI Model Confidence
* AI Response Latency
* Neurological diagnosis
* Education level
* Geographic region
* Therapy modality
* Session mode

> **Note:** Dataset availability depends on data-sharing and privacy requirements. Sensitive or personally identifiable data should not be committed to a public repository.

---

## Technologies and Libraries

The project is implemented in Python using the following libraries:

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* SciPy
* Statsmodels
* XGBoost
* OpenPyXL
* Jupyter Notebook

---

## Data Preprocessing

The preprocessing workflow includes:

### 1. Data Loading

The dataset is loaded from an Excel file using Pandas.

### 2. Column Renaming

Long column names are simplified to make them easier to use in Python.

For example:

```text
DV: Neuro Behaviour Understanding (0–100)
```

is renamed to:

```text
target
```

### 3. Missing Value Handling

Missing values are identified and analyzed.

The project uses:

* Median imputation for numerical variables.
* Mode imputation for categorical variables.
* Removal of rows where the target value is missing.

### 4. Data Type Conversion

Variables intended to be numerical are converted to numeric data types. Invalid values are converted to missing values for further processing.

### 5. Outlier Treatment

Potential outliers are identified using the Interquartile Range (IQR) method.

The project applies IQR-based capping to limit extreme values.

### 6. Categorical Encoding

Categorical variables are converted into numerical representations.

The project uses:

* Ordinal encoding for ordered categories such as education level.
* One-hot encoding for categorical variables.

---

## Exploratory Data Analysis

Exploratory Data Analysis (EDA) is performed to understand the structure and distribution of the data.

The analysis includes:

* Missing value analysis
* Descriptive statistics
* Histograms
* Feature distributions
* Target distribution
* Categorical variable distributions
* Correlation analysis
* Correlation heatmaps
* Skewness analysis
* Outlier analysis

These analyses help identify patterns, relationships, unusual observations, and potential data quality issues.

---

## Feature Selection

Several feature selection and dimensionality techniques are explored.

### Variance Filtering

Features with very low variance are considered for removal because they provide limited variation.

### Correlation Filtering

Features with very weak linear correlation with the target are considered for removal.

### Multicollinearity Analysis

Highly correlated predictors are analyzed to reduce redundancy between features.

### PCA

Principal Component Analysis (PCA) is explored as an optional dimensionality reduction technique.

PCA transforms the original variables into a smaller number of principal components while attempting to retain important variation in the data.

---

## Statistical Analysis

The project includes statistical regression using **Ordinary Least Squares (OLS)**.

The OLS analysis investigates:

* Regression coefficients
* P-values
* Confidence intervals
* Statistical significance
* Residuals
* Model diagnostics
* Multicollinearity
* Variance Inflation Factor (VIF)

Additional model comparison includes:

* Adjusted R²
* AIC
* BIC

Forward feature selection is also explored to identify a smaller set of statistically useful predictors.

---

## Machine Learning Models

The project compares several regression and classification approaches.

### 1. Linear Regression / OLS

Used to investigate linear relationships between predictors and the target.

### 2. Logistic Regression

A binary version of the target is created using the median target value to provide a classification baseline.

### 3. Support Vector Regression (SVR)

SVR is used to model potentially nonlinear relationships using an RBF kernel.

### 4. Random Forest

A collection of decision trees is trained and combined to improve predictive performance and reduce variance.

### 5. XGBoost

Extreme Gradient Boosting is used to model complex nonlinear relationships through sequential boosting of decision trees.

### 6. Multi-Layer Perceptron (MLP)

A neural network regression model is developed using hidden layers with the architecture:

```text
Input
  ↓
128 neurons
  ↓
64 neurons
  ↓
32 neurons
  ↓
Output
```

The MLP uses ReLU activation, Adam optimization, and early stopping.

---

## Ensemble Learning

The project also investigates ensemble approaches.

### Voting Regressor

Combines predictions from multiple base models, including:

* SVR
* Random Forest
* XGBoost

### Bagging

Uses multiple decision tree models trained on bootstrap samples.

### Gradient Boosting

Builds models sequentially, where later models attempt to improve upon previous errors.

### Stacking

Combines predictions from multiple base models using a meta-model.

The stacking approach explored in the project combines:

* SVR
* Random Forest
* XGBoost
* MLP

with Ridge Regression as the meta-learner.

---

## Model Evaluation

The models are evaluated using multiple metrics.

### RMSE

Root Mean Squared Error measures the magnitude of prediction errors while giving greater weight to larger errors.

Lower RMSE is better.

### MAE

Mean Absolute Error measures the average absolute difference between actual and predicted values.

Lower MAE is better.

### R²

R-squared measures the proportion of target variation explained by the model.

Higher R² is generally better.

### MAPE

Mean Absolute Percentage Error measures prediction error in percentage terms.

Lower MAPE is generally better, although it can be sensitive when actual target values are close to zero.

---

## Hyperparameter Tuning

Hyperparameter optimization is performed using `RandomizedSearchCV`.

The project explores hyperparameters for models such as:

* XGBoost
* Random Forest

Examples of tuned parameters include:

* Number of estimators
* Learning rate
* Maximum tree depth
* Subsampling
* Feature subsampling
* Regularization parameters
* Minimum samples per split
* Minimum samples per leaf

Five-fold cross-validation is used during hyperparameter search.

---

## Model Interpretation

The project explores model interpretability using:

### OLS Coefficients

Used to understand the estimated relationship between predictors and the target.

### Statistical Significance

P-values and confidence intervals are used to evaluate statistical evidence for individual predictors within the OLS framework.

### Random Forest Feature Importance

Used to identify features that contribute to tree-based predictions.

### Permutation Feature Importance

A feature is randomly shuffled and the resulting change in model performance is measured.

A larger decrease in model performance indicates greater predictive importance for that feature under the evaluated model.

---

## Residual and Prediction Analysis

The project examines model residuals and prediction errors.

The analysis includes:

* Residual vs fitted plots
* Residual distributions
* Actual vs predicted plots
* Prediction error distributions

The objective is to understand how the model behaves and whether systematic prediction errors are present.

---

## Cross-Validation

Five-fold cross-validation is used to provide a more robust estimate of model performance.

The dataset is divided into five folds.

Each fold is used as a validation set once while the remaining folds are used for training.

The final performance is summarized using the mean and standard deviation of the cross-validation RMSE values.

---

## Project Structure

```text
Neuro-Model-Analysis/
│
├── README.md
├── Neuro_Model_Analysis.ipynb
├── requirements.txt
├── .gitignore
│
├── data/
│   └── README.md
│
├── images/
│   ├── correlation_heatmap.png
│   ├── model_comparison.png
│   ├── actual_vs_predicted.png
│   └── feature_importance.png
│
└── results/
    └── model_results.csv
```

> The exact files and folders may vary depending on which outputs are included in the repository.

---

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Neuro-Model-Analysis.git
```

### 2. Navigate to the project directory

```bash
cd Neuro-Model-Analysis
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

#### Windows

```bash
venv\Scripts\activate
```

#### macOS/Linux

```bash
source venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
Neuro_Model_Analysis.ipynb
```

and execute the notebook cells sequentially.

---

## Important Notes

The notebook references intermediate data files used during the analysis workflow. Before running the notebook from a fresh environment, make sure the required input dataset is available and that the file path in the notebook matches the local dataset location.

If the dataset contains private, sensitive, medical, or personally identifiable information, it should not be uploaded to a public GitHub repository.

---

## Limitations

Some methodological considerations should be kept in mind:

* Feature selection and preprocessing should ideally be performed within a training-only pipeline to minimize potential data leakage.
* Outlier thresholds should ideally be learned from the training set and then applied to the test set.
* PCA, when used, should be fitted only on training data.
* Scaling is particularly important for models such as SVR and neural networks.
* Correlation-based feature filtering may remove variables that have nonlinear predictive relationships.
* Statistical significance does not imply causation.
* Feature importance represents predictive usefulness within a model and should not automatically be interpreted as causal importance.
* MAPE may be unstable when actual target values are close to zero.

---

## Key Learning Outcomes

This project demonstrates practical experience with:

* Python for data science
* Pandas and NumPy
* Data cleaning and preprocessing
* Exploratory data analysis
* Statistical analysis
* OLS regression
* Hypothesis testing
* P-values and confidence intervals
* Multicollinearity and VIF
* Feature selection
* PCA
* Supervised machine learning
* Regression and classification
* Random Forest
* XGBoost
* Support Vector Regression
* Neural Networks
* Ensemble learning
* Hyperparameter tuning
* Cross-validation
* Model evaluation
* Residual analysis
* Model interpretation
* Permutation feature importance

---

## Conclusion

This project presents an end-to-end approach to analyzing NeuroAI-related data and predicting Neuro Behaviour Understanding scores.

It combines statistical methods with traditional machine learning, neural networks, and ensemble techniques. The workflow demonstrates how raw data can be transformed into a machine learning-ready dataset, multiple predictive models can be trained and compared, and the final models can be evaluated and interpreted using statistical and machine learning techniques.

The project also highlights important considerations around preprocessing, model validation, feature importance, and the distinction between statistical association and predictive performance.

---

## Author

**Nandini**

* GitHub: `https://github.com/nandini660`

---

## License

This project is for educational and research purposes.

If the dataset is subject to separate licensing or privacy restrictions, those restrictions take precedence over the repository license.
