#PART A:Understanding the dataset
#Q.1.Dataset overview 

import pandas as pd
df = pd.read_csv("agriculture_yield_dataset.csv")
print(df.shape)  # number of rows and columns present 
print(df.columns.tolist())  # names of columns 
print(df.head(10))  # display the first 10 records

#Q.2.Dataset types and missing values 
print(df.type())  #the data type of each columns 
print(df.isnull())  #identify the missing value

#Q.3.Discriptive statistics
print(df.describe())  # used to calculate thee mean and standard deviation

#PART B: Exploratory data analysis(EDA)
#Q.4. Distribution analysis
import matplotlib.pyplot as plt
features = ["rainfall_mm","temperature_c","fertilizer_kg","yield_ton_per_hectare"]
for col in features:
    df[col].hist(bins=30)
    plt.title(col)
    plt.show()

#Q.5. Crop type analysis
print(df['crop_type'].value_counts())
import seaborn as sns
sns.countplot(x='crop_type', data=df)
#most frequent crop: soyabean

#Q.6.Soil type analysis
print(df['soil_type'].value_counts())
sns.countplot(x='soil_type', data=df)
#most common soli type:Loamy

#Q.7.yield distribution
df['yield_ton_per_hectare'].hist(bins=30)

#Q.8.scatter plot analysis
sns.scatterplot(x='rainfall_mm', y='yield_ton_per_hectare', data=df)
sns.scatterplot(x='fertilizer_kg', y='yield_ton_per_hectare', data=df)

#Q.9.Correlation analysis 
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, cmap='coolwarm')
#top 3 features with most correlated crop yield
# fertilizer_kg
# rainfall_mm
# irritation_hours 

#Q.10.Group-based analysis
print(df.groupby('crop_type')['yield_ton_per_hectare'].mean())
print(df.groupby('soil_type')['yield_ton_per_hectare'].mean()) 
#crop with highest average yield = Rice
#soil with highest average yield = Clay 

#Q.11.Feature encoding
df_encoded = pd.get_dummies(df, columns=['crop_type','soil_type'])
print(df_encoded.head())

#Q.12. Feature selection
X = df_encoded.drop('yield_ton_per_hectare', axis=1)
y = df_encoded['yield_ton_per_hectare']

#Q.13. Train-Test split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)
#x-train:(=80%rows, features)
#x-test:(=20% rows, features)
#y-train,y-test accordingly

#Q.14.Linear regreession model 
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
#feature with highest positive coefficient - fertilizer_kg