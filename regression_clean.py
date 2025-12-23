import streamlit as st
st.title("PRONOSTICO DE PRECIOS DE CARROS USANDO REGRESION")
st.sidebar.header("Dataset de Precios de Carros")
# coding: utf-8

# Un conjunto de datos para practicar regresión prediciendo los precios de diferentes coches.

# Tu notebook debe contener los siguientes pasos:
# 
# Realizar limpieza y pre-procesamiento de datos. ¿Qué pasos utilizaste en este proceso y cómo limpiaste tus datos? Realizar análisis exploratorio de datos en el conjunto de datos proporcionado. Explicar cada uno de los gráficos que realices. Entrenar un modelo de machine learning y evaluarlo utilizando diferentes métricas. ¿Por qué elegiste ese modelo en particular?
from gettext import install
# Asegúrate de instalar los paquetes necesarios antes de ejecutar este script:
# pip install pandas seaborn numpy scikit-learn statsmodels matplotlib


import pandas as pd

df = pd.read_csv('car_price_prediction.csv')

# Mostrar información básica del DataFrame
print("Dimensiones del DataFrame:", df.shape)
print("Columnas:", df.columns.tolist())
print("Tipos de datos iniciales:")
print(df.dtypes)
print("Valores nulos por columna:")
print(df.isnull().sum())
print(df.head())




print(f"Filas antes de eliminar duplicados: {len(df)}")
df.drop_duplicates(inplace=True)
print(f"Filas después de eliminar duplicados: {len(df)}")




df


# ### Pre-procesamiento de columnas 'Levy', 'Engine volume' y 'Mileage'
# 
# Estas columnas se identificaron como tipo 'object' pero deberían ser numéricas. Para poder calcular promedios y rellenar valores, es necesario convertirlas a un tipo numérico.
# 
# #### Columna 'Levy'
# 
# La columna 'Levy' contiene el carácter '-' para valores faltantes. Se reemplazará '-' con `NaN` y luego se convertirá la columna a tipo numérico.



import numpy as np

# Reemplazar '-' por NaN en 'Levy' y convertir a numérico
df['Levy'] = df['Levy'].replace('-', np.nan).astype(float)

# Rellenar NaN con la media de la columna 'Levy'
mean_levy = df['Levy'].mean()
df['Levy'] = df['Levy'].fillna(mean_levy)

print(f"Media de 'Levy' utilizada para rellenar: {mean_levy:.2f}")
print(f"Valores nulos en 'Levy' después de rellenar: {df['Levy'].isnull().sum()}")


# #### Columna 'Engine volume'
# 
# La columna 'Engine volume' contiene el volumen del motor y a veces incluye la palabra 'Turbo'. Se extraerá solo el valor numérico y se convertirá la columna a tipo numérico. Luego, se rellenarán los `NaN` con la media.



# Extraer solo el valor numérico de 'Engine volume' y convertir a float
df['Engine volume'] = df['Engine volume'].str.extract('([0-9.]+)', expand=False).astype(float)

# Rellenar NaN con la media de la columna 'Engine volume'
mean_engine_volume = df['Engine volume'].mean()
df['Engine volume'] = df['Engine volume'].fillna(mean_engine_volume)

print(f"Media de 'Engine volume' utilizada para rellenar: {mean_engine_volume:.2f}")
print(f"Valores nulos en 'Engine volume' después de rellenar: {df['Engine volume'].isnull().sum()}")


# #### Columna 'Mileage'
# 
# La columna 'Mileage' contiene el kilometraje seguido de ' km'. Se eliminará ' km' y se convertirá la columna a tipo numérico. Luego, se rellenarán los `NaN` con la media.



# Eliminar ' km' de 'Mileage' y convertir a numérico
df['Mileage'] = df['Mileage'].str.replace(' km', '', regex=False)

# Convertir 'Mileage' a tipo numérico, forzando errores a NaN si hay valores no numéricos
df['Mileage'] = pd.to_numeric(df['Mileage'], errors='coerce')

# Rellenar NaN con la media de la columna 'Mileage'
mean_mileage = df['Mileage'].mean()
df['Mileage'] = df['Mileage'].fillna(mean_mileage).astype(int)

print(f"Media de 'Mileage' utilizada para rellenar: {mean_mileage:.2f}")
print(f"Valores nulos en 'Mileage' después de rellenar: {df['Mileage'].isnull().sum()}")


# ### Verificar tipos de datos y valores nulos después del pre-procesamiento
# 
# Para confirmar que las columnas se han convertido correctamente y que no quedan valores nulos en ellas.



df.info()




df.info()




df


import seaborn as sns # type: ignore
import matplotlib.pyplot as plt # type: ignore

# Definir las características numéricas para la matriz de correlación
numerical_features = ['Prod. year', 'Levy', 'Engine volume', 'Mileage', 'Cylinders', 'Airbags']

# Seleccionar solo las características numéricas del DataFrame
corr_matrix = df[numerical_features].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
plt.title('Matriz de Correlación de Variables Numéricas')
plt.show()




from sklearn.model_selection import train_test_split
import pandas as pd

# Definir la variable dependiente (target)
y = df['Price']

# Definir las características independientes (features)
numerical_features = ['Prod. year', 'Levy', 'Engine volume', 'Mileage', 'Cylinders', 'Airbags']
categorical_features = ['Manufacturer', 'Category', 'Leather interior', 'Fuel type', 'Gear box type', 'Drive wheels', 'Wheel', 'Color']

features = numerical_features + categorical_features
X = df[features]

# Aplicar One-Hot Encoding a las variables categóricas
X = pd.get_dummies(X, columns=categorical_features, drop_first=True)




from statsmodels.stats.outliers_influence import variance_inflation_factor # type: ignore
from statsmodels.tools import add_constant # type: ignore
import pandas as pd

# Añadir una constante al conjunto de características (necesario para el cálculo del VIF)
X_with_const = add_constant(X)

# Convertir todas las columnas de X_with_const a tipo numérico para evitar el TypeError
X_numeric = X_with_const.astype(float)

# Calcular el VIF para cada característica
vif_data = pd.DataFrame()
vif_data["feature"] = X_numeric.columns
vif_data["VIF"] = [variance_inflation_factor(X_numeric.values, i)
                   for i in range(len(X_numeric.columns))]

# Excluir la constante del resultado final si se desea
vif_data = vif_data[vif_data['feature'] != 'const']

# Ordenar por VIF de forma descendente
vif_data = vif_data.sort_values(by="VIF", ascending=False)

print("Factor de Inflación de la Varianza (VIF) de las variables predictoras:")
print(vif_data)









from sklearn.model_selection import train_test_split
import pandas as pd

# Identificar y eliminar variables con VIF >= 10
# 'vif_data' se asume que está disponible del cálculo anterior
high_vif_features = vif_data[vif_data['VIF'] >= 10]['feature'].tolist()

# Asegurarse de que las características existen en X y que 'const' no se elimine
features_to_drop = [f for f in high_vif_features if f in X.columns and f != 'const']

print(f"Variables a eliminar debido a un VIF >= 10: {features_to_drop}")

# Eliminar las características identificadas de X
X = X.drop(columns=features_to_drop, errors='ignore')

# Dividir los datos en conjuntos de entrenamiento y prueba
# Usaremos un 80% para entrenamiento y un 20% para prueba, con un random_state para reproducibilidad
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Dimensiones de X_train después de eliminar variables de alto VIF: {X_train.shape}")
print(f"Dimensiones de X_test después de eliminar variables de alto VIF: {X_test.shape}")
print(f"Dimensiones de y_train: {y_train.shape}")
print(f"Dimensiones de y_test: {y_test.shape}")







# ### Distribución de la variable objetivo: 'Price'
# 
# Es fundamental entender la distribución de la variable que queremos predecir ('Price'). Un histograma nos ayudará a visualizar esto.


import matplotlib.pyplot as plt # type: ignore
import seaborn as sns # type: ignore

plt.figure(figsize=(10, 6))
sns.histplot(df['Price'], bins=50, kde=True)
plt.title('Distribución de los Precios de los Coches')
plt.xlabel('Precio')
plt.ylabel('Frecuencia')
st.pyplot(plt.gcf())  # Show the plot in Streamlit
plt.clf()  # Clear the figure for the next plot


# #### Explicación del gráfico de 'Price'
# 
# El histograma muestra la frecuencia de los coches en diferentes rangos de precios. La forma de la distribución (si es sesgada a la derecha, normal, etc.) nos da información crucial sobre la concentración de los precios. La línea KDE (Estimación de Densidad del Kernel) suaviza la distribución para mostrar la forma general de los datos. Como observamos previamente, es probable que esta distribución esté sesgada a la derecha, lo que significa que la mayoría de los coches tienen precios bajos, con algunos coches de precios muy altos.

# ## Entrenamiento y Evaluación del Modelo: Random Forest Regressor
# 
# Dado el bajo rendimiento del modelo de Regresión Lineal Múltiple, vamos a probar con un **Random Forest Regressor**. Este es un modelo de ensamble que utiliza múltiples árboles de decisión para mejorar la precisión y controlar el sobreajuste. Es muy eficaz para manejar relaciones no lineales y la interacción entre características.



from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Inicializar el modelo Random Forest Regressor
# Se pueden ajustar los hiperparámetros como n_estimators, max_depth, etc.
# Aquí usamos una configuración básica para empezar.
random_forest_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)

# Entrenar el modelo con los datos de entrenamiento (después de eliminar variables de alto VIF)
random_forest_model.fit(X_train, y_train)

# Realizar predicciones en el conjunto de prueba
y_pred_rf = random_forest_model.predict(X_test)

# Evaluar el rendimiento del modelo
mae_rf = mean_absolute_error(y_test, y_pred_rf)
mse_rf = mean_squared_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mse_rf)
r2_rf = r2_score(y_test, y_pred_rf)

print(f"\nMétricas de evaluación del modelo Random Forest Regressor (con variables de bajo VIF):")
print(f"Error Absoluto Medio (MAE): {mae_rf:.2f}")
print(f"Error Cuadrático Medio (MSE): {mse_rf:.2f}")
print(f"Raíz del Error Cuadrático Medio (RMSE): {rmse_rf:.2f}")
print(f"Coeficiente de Determinación (R^2): {r2_rf:.2f}")


# ### Explicación del modelo y resultados del Random Forest Regressor
# 
# **Random Forest Regressor:**
# 
# El Random Forest es un modelo de aprendizaje automático de tipo *ensamble* que construye múltiples árboles de decisión durante el entrenamiento y genera la salida que es el promedio de las predicciones de los árboles individuales. Esto ayuda a reducir el sobreajuste y mejorar la precisión y robustez del modelo.
# 
# **Métricas de evaluación:**
# 
# Se utilizarán las mismas métricas que para la regresión lineal para poder comparar el rendimiento:
# 
# *   **Error Absoluto Medio (MAE)**: Indica la magnitud promedio de los errores en las predicciones, sin considerar su dirección.
# *   **Error Cuadrático Medio (MSE)**: Penaliza más los errores grandes. Es útil para ver cómo de grandes son las desviaciones del modelo.
# *   **Raíz del Error Cuadrático Medio (RMSE)**: Está en las mismas unidades que la variable objetivo, lo que facilita su interpretación directa.
# *   **Coeficiente de Determinación (R^2)**: Mide la proporción de la varianza en la variable dependiente que es predecible a partir de las variables independientes. Un R^2 más alto (más cercano a 1) indica un mejor ajuste del modelo a los datos.

# After model evaluation
st.subheader("Métricas de evaluación del modelo Random Forest Regressor (con variables de bajo VIF):")
st.write(f"Error Absoluto Medio (MAE): {mae_rf:.2f}")
st.write(f"Error Cuadrático Medio (MSE): {mse_rf:.2f}")
st.write(f"Raíz del Error Cuadrático Medio (RMSE): {rmse_rf:.2f}")
st.write(f"Coeficiente de Determinación (R^2): {r2_rf:.2f}")
st.subheader("Factor de Inflación de la Varianza (VIF) de las variables predictoras:")
st.dataframe(vif_data)
