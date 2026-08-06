#Titanic Survival prediction

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

dataset=pd.read_csv(r"C:\Users\Anjali\Downloads\Titanic-Dataset.csv")
print(dataset.head(3))

print(dataset.shape)#(891, 12)
print(dataset.isnull().sum())#checking for null values

#Visualization of the survival and death count
# Combined pie + bar chart for survival vs dead

survival_counts = dataset['Survived'].value_counts().sort_index()
labels = ['Dead', 'Survived']
colors = ["#9F1F2C", '#66b3ff']
explode = (0.05, 0.05)

plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.pie(survival_counts, labels=labels, colors=colors, autopct='%1.1f%%', startangle=140, explode=explode, shadow=True)
plt.title('Titanic Survival vs Dead')
plt.axis('equal')

plt.subplot(1, 2, 2)
ax = sns.barplot(x=labels, y=survival_counts.values, palette=colors)
ax.set_title('Titanic Survival vs Dead (Counts)')
ax.set_xlabel('Outcome')
ax.set_ylabel('Count')
for index, value in enumerate(survival_counts.values):
   ax.text(index, value + 5, str(value), ha='center')

plt.tight_layout()
plt.show()


# New separate graph: survivors by sex
survivors_by_sex = dataset[dataset['Survived'] == 1].groupby('Sex').size()
sex_survival = dataset.groupby(['Sex', 'Survived']).size().reset_index(name='Count')
sex_survival['Outcome'] = sex_survival['Survived'].map({0: 'Deceased', 1: 'Survived'})

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
ax_surv = sns.barplot(x=survivors_by_sex.index, y=survivors_by_sex.values, palette=['#66b3ff', '#ff9999'])
ax_surv.set_title('Survivors by Sex')
ax_surv.set_xlabel('Sex')
ax_surv.set_ylabel('Number of Survivors')
for index, value in enumerate(survivors_by_sex.values):
     ax_surv.text(index, value + 5, str(value), ha='center')

plt.subplot(1, 2, 2)
ax = sns.barplot(x='Sex', y='Count', hue='Outcome', hue_order=['Deceased', 'Survived'], data=sex_survival, palette=['#1f77b4', '#66b3ff'])
ax.set_title('Survivors and Deceased by Sex')
ax.set_xlabel('Sex')
ax.set_ylabel('Count')
for p in ax.patches:
     ax.text(p.get_x() + p.get_width() / 2, p.get_height() + 5, int(p.get_height()), ha='center')
plt.legend(title='Outcome')

plt.tight_layout()
plt.show()

x = dataset.fillna({"Embarked": "S"}).drop(columns=['Cabin', 'Ticket'])
y = dataset['Survived']
print(x.head(63))



# Age grouping after the existing setup

dataset['Age'] = dataset['Age'].fillna(dataset['Age'].median())
age_bins = [-1, 0, 5, 12, 18, 24, 35, 60, np.inf]
age_labels = ['Unknown', 'Baby', 'Child', 'Teenager','Student', 'Young Adult', 'Adult', 'Senior']
dataset['AgeGroup'] = pd.cut(dataset['Age'], bins=age_bins, labels=age_labels, right=False)

dataset['Title'] = dataset['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
dataset['Title'] = dataset['Title'].replace({'Mlle': 'Miss','Ms': 'Miss','Mme': 'Mrs','Lady': 'Other','Countess': 'Other',
                    'Capt': 'Other','Col': 'Other','Don': 'Other','Dr': 'Other','Major': 'Other','Rev': 'Other','Sir': 'Other','Jonkheer': 'Other','Dona': 'Other'})

title_order = ['Mr', 'Miss', 'Mrs', 'Master', 'Other']
dataset['Title'] = dataset['Title'].where(dataset['Title'].isin(title_order), 'Other')
dataset['TitleCode'] = dataset['Title'].map({'Mr': 1,'Miss': 2,'Mrs': 3,'Master': 4,'Other': 5}).astype(int)

x = dataset.drop(columns=['Survived'])
y = dataset['Survived']

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

print(dataset[['Age', 'AgeGroup', 'Title', 'TitleCode']].head(10))
print(x_train[['Name', 'TitleCode', 'AgeGroup']].head())
print(x_test[['Name', 'TitleCode', 'AgeGroup']].head())


#Now we are filling missing AgeGroup values based on title codes
age_title_mapping = {1: "Young Adult", 2: "Student", 3: "Adult", 4: "Baby", 5: "Adult"}

x_train.loc[x_train['AgeGroup'].isna(), 'AgeGroup'] = x_train.loc[x_train['AgeGroup'].isna(), 'TitleCode'].map(age_title_mapping)
x_test.loc[x_test['AgeGroup'].isna(), 'AgeGroup'] = x_test.loc[x_test['AgeGroup'].isna(), 'TitleCode'].map(age_title_mapping)

print(x_train[['Name', 'TitleCode', 'AgeGroup']].head())
print(x_test[['Name', 'TitleCode', 'AgeGroup']].head())
print('Unknown AgeGroup in x_train:', x_train['AgeGroup'].isna().sum())
print('Unknown AgeGroup in x_test:', x_test['AgeGroup'].isna().sum())


x_train = x_train.drop(columns=['Name'])
x_test = x_test.drop(columns=['Name'])

print(x_train.isnull().sum())


# Drop unnecessary columns
x_train = x_train.drop(columns=['PassengerId'])
x_test = x_test.drop(columns=['PassengerId'])


# Convert categorical variables into numeric
x_train = pd.get_dummies(x_train, drop_first=True)
x_test = pd.get_dummies(x_test, drop_first=True)

# Make both datasets have the same columns
x_train, x_test = x_train.align(x_test,join='left',axis=1,fill_value=0)


# Fit the training data along with its output
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

rf = RandomForestClassifier(n_estimators=500, random_state=42)
rf.fit(x_train, y_train)
y_pred = rf.predict(x_test)
print("Accuracy :", accuracy_score(y_test, y_pred) * 100)


# Generate predictions on the test set
predictions_df = pd.DataFrame({'PassengerId': dataset.loc[x_test.index, 'PassengerId'], 'Survived': y_pred})
predictions_df = predictions_df.iloc[1:].reset_index(drop=True)
predictions_df.to_csv(r"C:\Users\Anjali\Desktop\CODE SOFT\titanic_predictions.csv", index=False)
print("\nPredictions saved to titanic_predictions.csv")
print(predictions_df.head(20))





