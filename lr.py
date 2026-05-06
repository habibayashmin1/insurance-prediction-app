import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# 1. Load the dataset
df = pd.read_csv('insurance.csv')

# 2. Preprocessing
df_encoded = pd.get_dummies(df, drop_first=True)

# 3. Define Features (X) and Target (y)
X = df_encoded.drop('charges', axis=1)
y = df_encoded['charges']

# 4. Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Evaluate
y_pred = model.predict(X_test)
print("--- Model Performance Metrics ---")
print(f"R-squared Score: {r2_score(y_test, y_pred):.4f}")
print(f"Mean Absolute Error (MAE): ${mean_absolute_error(y_test, y_pred):.2f}")

# 7. Visualization (Graphs)

# Graph 1: Feature Importance
plt.figure(figsize=(10, 5))
coeffs = pd.Series(model.coef_, index=X.columns).sort_values()
coeffs.plot(kind='barh', color='teal')
plt.title('Feature Importance (Model Coefficients)')
plt.xlabel('Impact on Insurance Cost')
plt.ylabel('Features')
plt.tight_layout()

plt.savefig('feature_importance.png') 
plt.show()

# Graph 2: Regression Trend
plt.figure(figsize=(10, 5))
sns.regplot(x='age', y='charges', data=df, line_kws={"color": "red"})
plt.title('Impact of Age on Insurance Charges')
plt.xlabel('Age')
plt.ylabel('Charges')

plt.savefig('age_trend.png') 
plt.show()

# 8. Save the processed data
df_encoded.to_csv('insurance_processed_output.csv', index=False)
print("\nSuccess: Graphs saved as 'feature_importance.png' and 'age_trend.png'")