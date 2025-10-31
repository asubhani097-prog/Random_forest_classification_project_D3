# its mean to understand themachine to identifiy things(1;27)(guess value from  given value)
# regresion (guess the next value by previous increasing or decreasing order

#cache use to store data(it is important decorator)
# this method help us howwe can live prediction project on streamlit


import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

@st.cache_data
def load_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    return df, iris.target_names

df, target_names = load_data()

# Create and train model
model = RandomForestClassifier()
model.fit(df.iloc[:, :-1], df['species'])

# Streamlit UI
st.title("Iris Flower Classification")

sepal_length = st.sidebar.slider(
    "Sepal length (cm)",
    float(df['sepal length (cm)'].min()),
    float(df['sepal length (cm)'].max())
)

sepal_width = st.sidebar.slider(
    "Sepal width (cm)",
    float(df['sepal width (cm)'].min()),
    float(df['sepal width (cm)'].max())
)

petal_length = st.sidebar.slider(
    "Petal length (cm)",
    float(df['petal length (cm)'].min()),
    float(df['petal length (cm)'].max())
)

petal_width = st.sidebar.slider(
    "Petal width (cm)",
    float(df['petal width (cm)'].min()),
    float(df['petal width (cm)'].max())
)

# Make prediction
# First prediction
prediction = model.predict([[sepal_length, sepal_width, petal_length, petal_width]])

st.subheader("Predicted Species:")
st.write(target_names[prediction[0]])

# Prepare input data correctly (2D array)
input_data = [[sepal_length, sepal_width, petal_length, petal_width]]

# Second prediction
prediction = model.predict(input_data)
prediction_special = target_names[prediction[0]]

st.write('Prediction')
st.write(f"The predicted species is : {prediction_special}")

