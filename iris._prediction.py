# Iris Flower Prediction

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

dataset = pd.read_csv(r"C:\Users\Anjali\Downloads\IRIS.csv")
print(dataset.head(3))
print(dataset.describe())

sns.pairplot(dataset, hue='species', markers=["o", "s", "D"])
plt.show()

x=dataset.iloc[:, :-1]
y=dataset.iloc[:, -1]

# Calculate average of each feature for all classes
feature_columns = dataset.columns[:-1]
class_averages = dataset.groupby('species')[feature_columns].mean()
print("\nAverage of each feature for each class:")
print(class_averages)

# Plot the average values for each feature by class

fig, ax = plt.subplots(figsize=(8, 6))
class_averages.T.plot(kind='bar', ax=ax)
ax.set_title('Average Feature Values by Iris Class')
ax.set_ylabel('Average Value')
ax.set_xlabel('Features')
plt.xticks(rotation=45)
ax.legend(title='Species')
plt.tight_layout()
plt.show()

# Split the data to train and test dataset.
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

from sklearn.svm import SVC
import pickle

svn = SVC()
print(svn.fit(x_train, y_train))

#Saving model to disk
model_path = "iris_svm_model.pkl"
with open(model_path, "wb") as file:
    pickle.dump(svn, file)
print(f"Model saved to {model_path}")

# Predict from the test dataset
predictions = svn.predict(x_test)

# Calculate the accuracy
from sklearn.metrics import accuracy_score
print(accuracy_score(y_test, predictions)*100)#96.66666666666667


#Classification report
from sklearn.metrics import classification_report
print(classification_report(y_test, predictions))

X_new = np.array([[3, 2, 1, 0.2], [  4.9, 2.2, 3.8, 1.1 ], [  5.3, 2.5, 4.6, 1.9 ]])
#Prediction of the species from the input vector
prediction = svn.predict(X_new)
print("Prediction of Species: {}".format(prediction))





