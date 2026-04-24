
# Importar librerías necesarias
import numpy as np
import streamlit as st
import pandas as pd

# Insertamos título
st.write(''' # ODS 6: Agua limpia y saneamiento ''')

# Insertamos texto con formato
st.markdown("""
Esta aplicación utiliza **Machine Learning** para predecir la tasa de enfermedades hídricas
a partir del porcentaje de hogares con acceso a agua potable segura, alineado con el 
**ODS 6: Agua limpia y saneamiento**.

El objetivo de esta herramienta es mostrar cómo el acceso al agua limpia puede influir
en la salud pública de una comunidad.
""")

# Opcional: insertar imagen si tienes una
st.image("aguapotable.jpg", caption="Importancia del acceso al agua potable segura.")

# Definimos cómo ingresará los datos el usuario
# Usaremos un deslizador
st.sidebar.header("Parámetros de acceso al agua")

# Definimos los parámetros de nuestro deslizador:
# Límite inferior: 45%. Representa comunidades con bajo acceso a agua potable segura.
# Límite superior: 100%. Representa acceso completo o casi completo a agua potable segura.
# Valor inicial: 75%. Representa un nivel intermedio de acceso.
agua_input = st.sidebar.slider(
    "Hogares con acceso a agua potable segura (%)",
    45.0,
    100.0,
    75.0
)

# Cargamos el archivo con los datos (.csv)
df = pd.read_csv('dataset_ods6_regresion_lineal.csv')

# Seleccionamos las variables
X = df[['acceso_agua_potable_pct']]
y = df['enfermedades_hidricas_por_100k']

# Creamos y entrenamos el modelo
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=0
)

LR = LinearRegression()
LR.fit(X_train, y_train)

# Hacemos la predicción con el modelo y el porcentaje seleccionado por el usuario
b1 = LR.coef_
b0 = LR.intercept_
prediccion = b0 + b1[0] * agua_input

# Presentamos los resultados
st.subheader('Predicción de enfermedades hídricas')

st.write(f'Acceso a agua potable segura seleccionado: {agua_input:.2f}%')

st.write(
    f'El modelo estima aproximadamente {prediccion:.2f} casos de enfermedades hídricas '
    f'por cada 100,000 habitantes.'
)

st.caption(
    "Nota: este resultado es una tasa por cada 100,000 habitantes, no el tamaño total de la población."
)

if prediccion < 40:
    st.success("Estado: Riesgo bajo")
elif prediccion < 80:
    st.warning("Estado: Riesgo moderado")
else:
    st.error("Estado: Riesgo alto")
