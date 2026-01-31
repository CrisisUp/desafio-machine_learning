import mlflow.sklearn
import numpy as np
import os

def prever_demanda():
    # 1. Definimos o ID da execução que vimos no seu print do MLflow
    run_id = "a6c8e7e1a48c4e60ac8b46ec3c78b974"
    
    # 2. Usamos o formato de URI oficial do MLflow (mais seguro que caminhos de pasta)
    # O nome 'modelo_sorvete' aqui deve bater com o que você usou no mlflow.sklearn.log_model
    model_uri = f"runs:/{run_id}/modelo_sorvete"

    print(f"🔍 Solicitando modelo ao MLflow Tracking: {model_uri}")

    try:
        # Carregando o modelo de forma nativa
        model = mlflow.sklearn.load_model(model_uri)
        print("✅ SUCESSO! Modelo carregado e pronto para uso.")

        # 3. Interação com o usuário
        print("\n--- GELATO MÁGICO: PREVISÃO DE VENDAS ---")
        temp = float(input("Digite a temperatura prevista para amanhã (°C): "))
        
        # O modelo espera um array 2D
        predicao = model.predict(np.array([[temp]]))
        
        resultado = int(np.ceil(predicao[0][0]))
        
        print("\n" + "="*35)
        print(f"🌡️  Temperatura: {temp}°C")
        print(f"🍦 Vendas Estimadas: {resultado} sorvetes")
        print("="*35)
        
    except Exception as e:
        print(f"\n❌ Erro técnico: {e}")
        print("\n💡 DICA DE TROUBLESHOOTING:")
        print("Se o erro persistir, execute o comando 'mlflow ui' em outro terminal")
        print("antes de rodar este script para garantir que o Tracking Server está ativo.")

if __name__ == "__main__":
    prever_demanda()