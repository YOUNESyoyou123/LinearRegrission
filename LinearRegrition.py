# 1️⃣ Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt


dataset = pd.read_csv("salary_data.csv")

X = dataset[['YearsExperience']]  # feature
y = dataset['Salary']             # target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=1/3, random_state=123
)

regressor = LinearRegression()
regressor.fit(X_train, y_train)

y_pred = regressor.predict(X_test)

result = pd.DataFrame({
    'Experience': X_test['YearsExperience'],
    'Salary_Real': y_test,
    'Salary_Predicted': y_pred
})
print(result)

plt.scatter(X_train, y_train, color='red')
plt.plot(X_train, regressor.predict(X_train), color='blue')
plt.title('Salary vs Experience (Training set)')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()

plt.scatter(X_test, y_test, color='red')
plt.plot(X_train, regressor.predict(X_train), color='blue')  # use training line
plt.title('Salary vs Experience (Test set)')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()