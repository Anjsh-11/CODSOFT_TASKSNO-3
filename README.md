# 🌸 Iris Flower Prediction

## 📌 Project Overview

This project predicts the species of an Iris flower using its sepal and petal measurements. A **Support Vector Machine (SVM)** classifier is trained to classify flowers into **Setosa, Versicolor, and Virginica**.

## 🎯 Objective

* Analyze the Iris dataset using Exploratory Data Analysis.
* Compare average feature values across Iris species.
* Train an SVM classification model.
* Evaluate model performance.
* Save the trained model using Pickle.
* Predict the species of new Iris flowers.

## 🛠️ Technologies Used

* Python
* Pandas & NumPy
* Matplotlib & Seaborn
* Scikit-learn
* Pickle

## 📂 Dataset

The dataset contains four input features:

* `sepal_length`
* `sepal_width`
* `petal_length`
* `petal_width`

**Target:** `species`

The model classifies flowers into:

* 🌱 Setosa
* 🌸 Versicolor
* 🌺 Virginica

## 🤖 Machine Learning Model

**Algorithm:** Support Vector Classifier (SVC)

The dataset is divided into:

* 80% Training Data**
* 20% Testing Data**

### 📈 Model Performance

**Accuracy: 96.67%**

The classification report is also generated to evaluate **precision, recall, and F1-score** for each Iris species.

## 🔮 Sample Prediction

The model predicts species for new flower measurements:

python
X_new = np.array([
    [3, 2, 1, 0.2],
    [4.9, 2.2, 3.8, 1.1],
    [5.3, 2.5, 4.6, 1.9]
])

The trained SVM model then predicts the corresponding Iris species.

## 💾 Model Saving

The trained model is saved as:

iris_svm_model.pkl

This allows the trained model to be reused without training it again.

## 📊 Visualizations

The project includes:

* Pair plot showing relationships between Iris features.
* Bar chart comparing average feature values across species.


