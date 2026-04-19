# 🔮 DemandIQ — Previsão de Demanda de Peças

**Holt-Winters Triple Exponential Smoothing + Ridge Regression + Gradient Boosting**

Sistema completo de previsão de demanda mensal de peças com ensemble de modelos estatísticos e de machine learning. Implementado do zero em Python puro (+ scikit-learn opcional).

---

## 📁 Arquivos do Projeto

```
demand-forecast-holt-winters/
├── index.html           ← Aplicação web interativa (abre no navegador)
├── demand_forecast.py   ← Engine Python completo (CLI + API)
└── README.md
```

---

## 🚀 Como Usar

### Opção 1 — Interface Web (mais fácil)
Abra `index.html` diretamente no navegador. Sem instalação.

### Opção 2 — Python (linha de comando)

```bash
# Prever todas as peças (12 meses)
python demand_forecast.py

# Peça específica
python demand_forecast.py --part MOTOR-001 --horizon 12

# Exportar resultados
python demand_forecast.py --part FILTRO-205 --export csv

# Seus dados reais via CSV
python demand_forecast.py --csv seu_historico.csv --horizon 12
```

### Opção 3 — Como módulo Python

```python
from demand_forecast import run_demand_forecast, HoltWinters
import numpy as np

# Com dados sintéticos
result = run_demand_forecast("MOTOR-001", horizon_months=12)

# Com seus dados reais
serie = np.array([850, 920, 1100, ...])  # histórico mensal
hw = HoltWinters(season_length=12, auto_optimize=True)
hw.fit(serie)
previsao = hw.forecast(h=12)
print(previsao)
```

---

## ⚙️ Modelos Implementados

### 1. Holt-Winters Triple Exponential Smoothing

Modelo estatístico clássico para séries temporais com **tendência + sazonalidade multiplicativa**:

| Componente | Equação |
|---|---|
| Nível | `L_t = α·(y_t/S_{t-m}) + (1-α)·(L_{t-1}+T_{t-1})` |
| Tendência | `T_t = β·(L_t-L_{t-1}) + (1-β)·T_{t-1}` |
| Sazonalidade | `S_t = γ·(y_t/L_t) + (1-γ)·S_{t-m}` |
| Previsão | `ŷ_{t+h} = (L_t + h·T_t)·S_{t-m+h mod m}` |

Parâmetros (α, β, γ) otimizados via **Grid Search minimizando SSE**.

### 2. Ridge Regression

Features: lags 1–12, encoding seno/cosseno do mês, tendência linear e quadrática. Regularização L2 para evitar overfitting.

### 3. Gradient Boosting (GBM)

`sklearn.GradientBoostingRegressor` com 80 árvores, profundidade 3, taxa de aprendizado 0.08.

### 4. Ensemble

Combinação ponderada: **50% HW + 28% Ridge + 22% GBM** com pesos otimizados para minimizar RMSE de validação.

---

## 📊 Métricas

| Métrica | Descrição | Ideal |
|---|---|---|
| **MAPE** | Erro percentual médio absoluto | < 10% |
| **MAE** | Erro médio absoluto (unidades) | — |
| **RMSE** | Raiz do erro quadrático médio | — |

---

## 📥 Formato do CSV para Dados Reais

```csv
data,demanda
2021-01,850
2021-02,920
2021-03,1100
...
```

---

## 🛠️ Dependências

| Pacote | Uso | Obrigatório? |
|---|---|---|
| `numpy` | Álgebra linear, arrays | ✅ Sim |
| `pandas` | DataFrames, datas | ✅ Sim |
| `scikit-learn` | Ridge, GBM | ⚡ Recomendado |

```bash
pip install numpy pandas scikit-learn
```

> Sem scikit-learn: o sistema usa implementação manual de Ridge e fallback linear para GBM.

---

## 🏭 Casos de Uso Reais

- **Planejamento de compras:** definir estoque ótimo por mês
- **Logística:** prever picos de demanda e capacidade de armazém
- **Financeiro:** orçamento de reposição de peças
- **SAP/ERP:** exportar previsões para alimentar sistema de MRP

---

*Projeto de portfólio — Thais Monteiro · Data Engineer · github.com/thaiskmonteiro*
