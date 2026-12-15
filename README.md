

# 🏠 Indian Real Estate Smart Valuator (Regression & Classification)

An end-to-end Machine Learning system built from scratch and verified with Scikit-Learn to estimate fair residential property prices and classify undervalued ("Good Deal") listings.

## 🚀 Key Highlights & ML Pipeline
1. **Data Cleaning & Feature Engineering:**
   - Parsed text dimensions (`BHK`, range `total_sqft` values) into clean numerical features.
   - Handled missing values using median imputation and engineered `sqft_per_bhk`.
   - Applied Z-Score Feature Scaling (`StandardScaler`) and One-Hot Encoding for locations.
2. **Price Estimation (Regression):**
   - Implemented vectorized **Gradient Descent** from scratch in NumPy and verified convergence against `Scikit-Learn` `LinearRegression`.
   - Evaluated Degree-2 Polynomial + **L2 Regularization (`Ridge`)** vs. Simple Linear Regression—selected the linear model following **Occam's Razor** as the Test $R^2$ difference was only `0.001`.
3. **Deal Classifier (Logistic Regression):**
   - Built a binary classifier predicting `is_good_deal` probabilities using Sigmoid activation and Log Loss.
   - Visualized the 2D **Decision Boundary** separating undervalued deals from overpriced listings.
4. **Interactive Predictor:**
   - Built a live `ipywidgets` valuation dashboard inside Google Colab for real-time property evaluation.

## 📊 Model Performance
- **Regression Test $R^2$ Score:** `[Apna R2 score likhein, e.g., 0.89]`
- **Average Price Error (MAE):** `±₹[Apna MAE likhein, e.g., 9.5] Lakhs`
- **Classification Test Accuracy:** `[Apni Accuracy likhein, e.g., 97.5]%`

## 🛠️ Tech Stack
- **Language:** Python
- **Libraries:** NumPy, Pandas, Matplotlib, Scikit-Learn, IPyWidgets
- **Environment:** Google Colab
