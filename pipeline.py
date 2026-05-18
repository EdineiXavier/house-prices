import pandas as pd
import numpy as np
import joblib
import os
from sklearn.metrics import mean_squared_log_error


def prever_precos(caminho_arquivo_teste):
    """
    Função obrigatória para o corretor automático.
    Lê o arquivo de teste, aplica o pré-processamento e retorna as predições em dólares.

    Parâmetros:
        caminho_arquivo_teste (str): Caminho para o CSV de teste.

    Retorna:
        np.array: Predições de preços em dólares, na mesma ordem das linhas do CSV.
    """

    df_teste = pd.read_csv(caminho_arquivo_teste)

    if 'Id' in df_teste.columns:
        df_teste = df_teste.drop(columns=['Id'])

    if 'SalePrice' in df_teste.columns:
        df_teste = df_teste.drop(columns=['SalePrice'])

    caminho_modelo = os.path.join(os.path.dirname(__file__), 'modelo.pkl')
    if not os.path.exists(caminho_modelo):
        raise FileNotFoundError(
            f"Arquivo do modelo não encontrado em: '{caminho_modelo}'"
        )

    modelo = joblib.load(caminho_modelo)

    pred_log = modelo.predict(df_teste)


    predicoes_finais = np.expm1(pred_log)


    predicoes_finais = np.clip(predicoes_finais, a_min=0, a_max=None)

    return predicoes_finais


if __name__ == "__main__":
    arquivo_teste = 'teste_publico.csv'

    print("--- Executando Validação Local do Pipeline ---")

    if not os.path.exists(arquivo_teste):
        print(f"[Aviso] Arquivo '{arquivo_teste}' não encontrado.")
        print("Coloque o teste_publico.csv na mesma pasta que este script.")
    else:
        try:
            resultados = prever_precos(arquivo_teste)

            print("\n Sucesso! O pipeline rodou corretamente.")
            print("-" * 40)
            print(f"Total de predições: {len(resultados)}")
            print("Primeiras 5 predições:")
            for i, v in enumerate(resultados[:5]):
                print(f"  [{i}] ${v:,.0f}")
            print("-" * 40)
            print(f"Faixa: ${resultados.min():,.0f} — ${resultados.max():,.0f}")

            df_val = pd.read_csv(arquivo_teste)
            if 'SalePrice' in df_val.columns:
                rmsle = np.sqrt(mean_squared_log_error(df_val['SalePrice'], resultados))
                print(f"\nRMSLE Local: {rmsle:.5f}")
                print(f"Baseline professor: 0.17543")
                if rmsle < 0.17543:
                    print("Supera o baseline")
                else:
                    print("Nao supera o baseline")
            else:
                print("\n[Nota] SalePrice não encontrado no CSV — RMSLE não calculado.")

        except Exception as e:
            print(f"\n Erro no pipeline:")
            print(str(e))