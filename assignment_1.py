import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("student-mat.csv", sep=';')
df.head()

df.isnull().sum()
df = df.dropna()

le = LabelEncoder()

for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col])

scaler = StandardScaler()
df[df.columns] = scaler.fit_transform(df[df.columns])

df.hist(figsize=(12,10))
plt.show()

plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=False, cmap='coolwarm')
plt.show()

sns.scatterplot(x='studytime', y='G3', data=df)
plt.show()

X = df.drop('G3', axis=1)
y = df['G3']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model1 = LinearRegression()
model1.fit(X_train, y_train)

y_pred1 = model1.predict(X_test)

model2 = DecisionTreeRegressor()
model2.fit(X_train, y_train)

y_pred2 = model2.predict(X_test)

print("Linear Regression MSE:", mean_squared_error(y_test, y_pred1))
print("Linear Regression R2:", r2_score(y_test, y_pred1))

print("Decision Tree MSE:", mean_squared_error(y_test, y_pred2))
print("Decision Tree R2:", r2_score(y_test, y_pred2))