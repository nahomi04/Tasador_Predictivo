import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score

def ejecutar_tasacion():
    print("   MOTOR DE TASACIÓN: REGRESIÓN LINEAL MÚLTIPLE CON ONE-HOT ENCODING")

    try:
        df = pd.read_csv('dataset_real_laptops.csv')
        print("[✓] Dataset histórico cargado.")
    except FileNotFoundError:
        print("[X] Error: No se encontró 'dataset_real_laptops.csv'.")
        return

    X = df[['Marca', 'Tipo_Chasis', 'Memoria_RAM_GB', 'GPU_Dedicada']]
    y = df['Precio_USD']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    transformador = ColumnTransformer(
        transformers=[
            ('binarizacion', OneHotEncoder(drop='first', handle_unknown='ignore'), ['Marca', 'Tipo_Chasis', 'GPU_Dedicada'])
        ],
        remainder='passthrough'
    )

    modelo = Pipeline(steps=[
        ('preprocesador', transformador),
        ('algoritmo', LinearRegression())
    ])

    print(" Entrenando modelo ...")
    modelo.fit(X_train, y_train) # <- AQUÍ OCURRE EL ENTRENAMIENTO
    print("Modelo entrenado exitosamente.\n")

    predicciones = modelo.predict(X_test)
    r2 = r2_score(y_test, predicciones)
    print(f"--- Precisión General del Modelo (R^2): {r2:.4f} ---\n")

    print("   MODO DE CONSULTA INTERACTIVA (Escribe 'salir' para terminar)")
    
    while True:
        print("\n--- NUEVA TASACIÓN ---")
        marca_input = input("1. Ingrese la Marca (ej. Apple, Asus, HP, Dell, Lenovo, Acer) o 'salir': ")
        if marca_input.lower() == 'salir':
            print("Cerrando el sistema de tasación.")
            break
            
        chasis_input = input("2. Ingrese el Tipo de Chasis (ej. Ultrabook, Notebook, Gaming): ")
        
        try:
            ram_input = int(input("3. Ingrese la Memoria RAM en GB: "))
        except ValueError:
            print("[ERROR] La RAM debe ser un número entero. Intente de nuevo.")
            continue
            
        gpu_input = input("4. ¿Tiene Tarjeta Gráfica Dedicada? Si/No: ")

        registro_usuario = pd.DataFrame({
            'Marca': [marca_input],
            'Tipo_Chasis': [chasis_input],
            'Memoria_RAM_GB': [ram_input],
            'GPU_Dedicada': [gpu_input]
        })
        
        # El modelo predice usando los datos ingresados
        precio_calculado = modelo.predict(registro_usuario)
        print(f"\n>> PRECIO ESTIMADO CALCULADO POR EL ALGORITMO: ${precio_calculado[0]:.2f} USD <<")

if __name__ == "__main__":
    ejecutar_tasacion()