import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import mlflow
import mlflow.sklearn

# 1. Configuração do MLflow
mlflow.set_experiment("Sorveteria_Gelato_Magico")

def treinar_modelo():
    # 2. Criando dados sintéticos (Temperatura vs Vendas)
    # Simulando 100 dias de operação
    np.random.seed(42)
    temperaturas = np.random.uniform(15, 40, 100).reshape(-1, 1)
    vendas = (temperaturas * 3) + np.random.normal(0, 5, 100).reshape(-1, 1)

    X_train, X_test, y_train, y_test = train_test_split(temperaturas, vendas, test_size=0.2)

    # 3. Iniciando o monitoramento do MLflow
    with mlflow.start_run(run_name="Treino_Linear_Simples"):
        # Treinamento
        modelo = LinearRegression()
        modelo.fit(X_train, y_train)
        
        # Previsões e Métricas
        previsoes = modelo.predict(X_test)
        mse = mean_squared_error(y_test, previsoes)
        r2 = r2_score(y_test, previsoes)

        print(f"Modelo Treinado! MSE: {mse:.2f}, R2: {r2:.2f}")

        # 4. Registrando informações no MLflow
        mlflow.log_param("algoritmo", "Regressão Linear")
        mlflow.log_param("n_amostras", len(temperaturas))
        mlflow.log_metric("mse", mse)
        mlflow.log_metric("r2", r2)
        
        # Salvando o modelo para deploy futuro
        mlflow.sklearn.log_model(modelo, "modelo_sorvete")
        
        print("Logs registrados com sucesso no MLflow!")

if __name__ == "__main__":
    treinar_modelo()