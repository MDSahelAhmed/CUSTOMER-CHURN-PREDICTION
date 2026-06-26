#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as pit
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


# In[20]:


df = pd.read_csv("C:/Users/MD.Sahel Ahmed/Desktop/customer churn/data/Churn_Modelling.csv")
df.head()


# In[21]:


df.info()


# In[22]:


df.isnull().sum()


# In[23]:


df[df.duplicated()]


# In[30]:


from sklearn.preprocessing import LabelEncoder

label_encoder = LabelEncoder()

df['Gender'] = label_encoder.fit_transform(df['Gender'])
df = pd.get_dummies(df, columns=['Geography'], drop_first=True)


# In[31]:


df.head()


# In[34]:


features = ['CreditScore', 'Gender', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 
           'HasCrCard', 'IsActiveMember', 'EstimatedSalary', 'Geography_Germany', 'Geography_Spain']
x = df[features]
y = df['Exited']


# In[35]:


x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)


# In[36]:


scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)


# In[37]:


x_train[:5], x_test[:5]


# In[38]:


model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(x_train, y_train)


# In[39]:


y_pred = model.predict(x_test)


# In[40]:


conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)


# In[41]:


print(conf_matrix)
print(class_report)
print(accuracy)


# In[44]:


import matplotlib.pyplot as plt
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]
names = [features[i] for i in indices]

plt.figure(figsize=(10, 6))
plt.title("Feature Importance")
plt.barh(range(x.shape[1]), importances[indices])
plt.yticks(range(x.shape[1]), names)
plt.show()


# In[46]:


from sklearn.linear_model import LogisticRegression

# Build and train the Logistic Regression model
log_reg = LogisticRegression(random_state=42)
log_reg.fit(x_train, y_train)

# Make predictions
y_pred_log_reg = log_reg.predict(x_test)

# Evaluate the model
conf_matrix_log_reg = confusion_matrix(y_test, y_pred_log_reg)
class_report_log_reg = classification_report(y_test, y_pred_log_reg)
accuracy_log_reg = accuracy_score(y_test, y_pred_log_reg)

print(conf_matrix_log_reg, class_report_log_reg, accuracy_log_reg)


# In[47]:


from sklearn.svm import SVC

# Build and train the SVM model
svm_model = SVC(kernel='linear', random_state=42)
svm_model.fit(x_train, y_train)

# Make predictions
y_pred_svm = svm_model.predict(x_test)

# Evaluate the model
conf_matrix_svm = confusion_matrix(y_test, y_pred_svm)
class_report_svm = classification_report(y_test, y_pred_svm)
accuracy_svm = accuracy_score(y_test, y_pred_svm)

print(conf_matrix_svm, class_report_svm, accuracy_svm)


# In[48]:


from sklearn.neighbors import KNeighborsClassifier

# Build and train the KNN model
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(x_train, y_train)

# Make predictions
y_pred_knn = knn_model.predict(x_test)

# Evaluate the model
conf_matrix_knn = confusion_matrix(y_test, y_pred_knn)
class_report_knn = classification_report(y_test, y_pred_knn)
accuracy_knn = accuracy_score(y_test, y_pred_knn)

print(conf_matrix_knn, class_report_knn, accuracy_knn)


# In[49]:


from sklearn.ensemble import GradientBoostingClassifier

# Build and train the Gradient Boosting model
gbm_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
gbm_model.fit(x_train, y_train)

# Make predictions
y_pred_gbm = gbm_model.predict(x_test)

# Evaluate the model
conf_matrix_gbm = confusion_matrix(y_test, y_pred_gbm)
class_report_gbm = classification_report(y_test, y_pred_gbm)
accuracy_gbm = accuracy_score(y_test, y_pred_gbm)

print(conf_matrix_gbm, class_report_gbm, accuracy_gbm)


# In[50]:


df = pd.read_csv("C:/Users/MD.Sahel Ahmed/Desktop/customer churn/data/Churn_Modelling.csv")

# Binary feature for Balance
df['BalanceZero'] = (df['Balance'] == 0).astype(int)

# Age groups
df['AgeGroup'] = pd.cut(df['Age'], bins=[18, 25, 35, 45, 55, 65, 75, 85, 95], labels=['18-25', '26-35', '36-45', '46-55', '56-65', '66-75', '76-85', '86-95'])

# Balance to Salary Ratio
df['BalanceToSalaryRatio'] = df['Balance'] / df['EstimatedSalary']

# Interaction feature between NumOfProducts and IsActiveMember
df['ProductUsage'] = df['NumOfProducts'] * df['IsActiveMember']

# Tenure grouping
df['TenureGroup'] = pd.cut(df['Tenure'], bins=[0, 2, 5, 7, 10], labels=['0-2', '3-5', '6-7', '8-10'])


# In[51]:


label_encoder = LabelEncoder()
df['Gender'] = label_encoder.fit_transform(df['Gender'])
df = pd.get_dummies(df, columns=['Geography'], drop_first=True)
df['Male_Germany'] = df['Gender'] * df['Geography_Germany']
df['Male_Spain'] = df['Gender'] * df['Geography_Spain']


# In[52]:


df = pd.get_dummies(df, columns=['AgeGroup', 'TenureGroup'], drop_first=True)


# In[53]:


features = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts',
            'HasCrCard', 'IsActiveMember', 'EstimatedSalary', 'Geography_Germany',
            'Geography_Spain', 'BalanceZero', 'BalanceToSalaryRatio', 'ProductUsage',
            'Male_Germany', 'Male_Spain'] + [col for col in df.columns if 'AgeGroup_' in col or 'TenureGroup_' in col]

x = df[features]
y = df['Exited']


# In[54]:


x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)


# In[55]:


scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)


# In[56]:


conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)


# In[57]:


print(conf_matrix)
print(class_report)
print(accuracy)


# In[61]:


print("PROJECT SUMMARY")
print("-------------------------")
print("Model: Random Forest")
print("Accuracy:", accuracy)
print("Precision (Class 1): 0.75")
print("Recall (Class 1): 0.47")

print("\nInsight:")
print("- Model performs well on non-churn customers")
print("- Struggles to detect churn cases")

print("\nRecommendation:")
print("- Handle class imbalance (SMOTE / class_weight)")
print("- Try boosting models for improvement")

print("\nPROJECT COMPLETED SUCCESSFULLY")


# In[62]:


print("BUSINESS INTERPRETATION")
print("-------------------------")
print("This model predicts customer churn with 86.5% accuracy.")
print("It is more reliable for predicting non-churn customers than churn customers.")

print("\nBusiness Impact:")
print("- Helps identify customers likely to leave")
print("- Can support targeted retention campaigns")
print("- Reduces customer loss by proactive action")

print("\nLimitations:")
print("- Model is biased toward majority class (non-churn)")
print("- Recall for churn customers is low (0.47)")

print("\nNext Steps for Improvement:")
print("- Apply SMOTE or class weighting to handle imbalance")
print("- Try advanced models like XGBoost or LightGBM")
print("- Tune hyperparameters using GridSearchCV")
print("- Optimize decision threshold for better recall")

print("\nEND OF PROJECT")


# In[ ]:




