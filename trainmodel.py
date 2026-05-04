import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib

np.random.seed(42)
n = 1000

age            = np.random.randint(18, 61, n)
weight_kg      = np.round(np.random.uniform(50, 120, n), 1)
height_cm      = np.round(np.random.uniform(150, 190, n), 1)
gender         = np.random.randint(0, 2, n)
activity_level = np.random.randint(1, 5, n)

bmr = (
    10 * weight_kg
    + 6.25 * height_cm
    - 5   * age
    + np.where(gender == 1, 5, -161)
)

activity_map = {1: 1.2, 2: 1.375, 3: 1.55, 4: 1.725}
activity_factor = np.vectorize(activity_map.get)(activity_level)

daily_calories = np.round(bmr * activity_factor + np.random.normal(0, 50, n), 0)

df = pd.DataFrame({
    "Age"            : age,
    "Weight_kg"      : weight_kg,
    "Height_cm"      : height_cm,
    "Gender"         : gender,
    "Activity_Level" : activity_level,
    "Daily_Calories" : daily_calories,
})

print(f"Dataset shape : {df.shape}")
print(df.head())

X = df[["Age", "Weight_kg", "Height_cm", "Gender", "Activity_Level"]]
y = df["Daily_Calories"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae    = mean_absolute_error(y_test, y_pred)
print(f"\nMean Absolute Error (MAE): {mae:.2f} kcal")

joblib.dump(model, "model.pkl")
print("\nModel saved → model.pkl")