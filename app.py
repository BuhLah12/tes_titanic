import streamlit as st
import pandas as pd
import joblib

@st.cache_resource
def load_model(path):
    return joblib.load(path)

model = load_model('model/titanic_model.joblib')

result_map={
0:'Tidak Selamat',
1:'Selamat'
}

filter ={
    'C':'Cheerbourg',
    'Q':'Queenstown',
    'S':'Southampton'
}

st.title('Tes Model Titanic')
st.caption('Ini adalah percobaan')

pclass=st.number_input('Pclass',1,3)
gender=st.radio('Gender',['male','female'])
age=st.number_input('Umur',1,100)
sibsp=st.number_input('SibSp',1,10)
parch=st.number_input('Parch',1,6)
fare=-st.number_input('Fare',1,550)
embarked=st.radio('Embarked',options=filter.keys(),format_func=filter.get)

button = st.button('Predict')

if button:
    data=pd.DataFrame({
        'Pclass':[pclass],
        'Sex':[gender],
        'Age':[age],
        'SibSp':[sibsp],
        'Parch':[parch],
        'Fare':[fare],
        'Embarked':[embarked],
    })

    pred = model.predict(data)
    result = pred[0]

    if result==0:
        st.error(f'Hasil Prediksi: {result_map.get(result)}')
    else:
        st.success(f'Hasi Prediksi: {result_map.get(result)}')
