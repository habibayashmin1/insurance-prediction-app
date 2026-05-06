import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Insurance Predictor", layout="centered")

@st.cache_data 
def load_and_train():
    df = pd.read_csv('insurance.csv')
    df_encoded = pd.get_dummies(df, drop_first=True)
    X = df_encoded.drop('charges', axis=1)
    y = df_encoded['charges']
    model = LinearRegression()
    model.fit(X, y)
    return df, model, X.columns

df, model, feature_columns = load_and_train()

st.title("🏥 Insurance Bill Predictor")
st.write("Enter your details below to see the predicted insurance cost.")

with st.sidebar:
    st.header("User Input")
    age = st.slider("Age", 18, 100, 30)
    bmi = st.number_input("BMI", 10.0, 50.0, 25.0)
    children = st.selectbox("Children", [0, 1, 2, 3, 4, 5])
    gender = st.radio("Gender", ["Male", "Female"])
    smoker = st.radio("Smoker?", ["Yes", "No"])
    region = st.selectbox("Region", ["Northwest", "Southeast", "Southwest", "Northeast"])

# --- PREDICTION LOGIC ---
is_smoker = 1 if smoker == "Yes" else 0
is_male = 1 if gender == "Male" else 0

# Region logic
nw, se, sw = 0, 0, 0
if region == "Northwest": nw = 1
elif region == "Southeast": se = 1
elif region == "Southwest": sw = 1

# Prepare Input
user_input = [[age, bmi, children, is_male, is_smoker, nw, se, sw]]
prediction = model.predict(user_input)[0]
if prediction < 0: prediction = 1000

# --- DISPLAY RESULT ---
st.success(f"### Predicted Bill: ${prediction:,.2f}")

# --- VISUALIZATION (Straight Line & Divider) ---
st.divider()
st.subheader("Visualizing Your Position")

fig, ax = plt.subplots(figsize=(10, 6))
# Plot background dots
sns.scatterplot(x=df['age'], y=df['charges'], alpha=0.3, ax=ax, label="Other People")
# Plot the "Divider" line
sns.regplot(x=df['age'], y=df['charges'], scatter=False, color='black', 
            line_kws={"linewidth": 3, "label": "The Trend Line"}, ax=ax)
# Plot User's prediction as a Red Star
ax.scatter(age, prediction, color='red', s=250, marker='*', label="Your Prediction", edgecolor='black')

plt.legend()
st.pyplot(fig)

st.write("The black line represents the average trend. Dots far above the line are mostly smokers.")
st.divider()
st.subheader("💡 Key Insights from Model")
st.write("""
- **Smoking is the biggest factor:** Smoking can increase the bill by over $23,000.
- **Age & BMI:** Both show a steady linear increase in costs.
- **The Divider Line:** The straight line shows the 'average' risk. People far above this line are high-risk cases for the company.
""")