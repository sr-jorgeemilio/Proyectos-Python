import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tabulate import tabulate
import scipy.stats as stats
import seaborn as sns

# --- Parámetros de la simulación ---
np.random.seed(20260319) # Para reproducibilidad
num_activos = 2
num_dias = 1000 # Días de simulación
num_simulaciones = 10000 # Número de trayectorias de Montecarlo
horizonte = 1 # Horizonte de 1 día

# Activo 1: Mayor riesgo, mayor retorno esperado
mu1 = 0.0005 # Retorno diario esperado (ej. 0.05%)
sigma1 = 0.015 # Volatilidad diaria (ej. 1.5%)

# Activo 2: Menor riesgo, menor retorno
mu2 = 0.0002 # Retorno diario esperado (0.02%)
sigma2 = 0.008 # Volatilidad diaria (0.8%)

# Correlación entre activos (¡la clave del riesgo consolidado!)
rho = 0.3 # Correlación positiva moderada
# rho = -0.3 # Para probar correlación negativa y ver el efecto diversificador

# Matriz de covarianza
cov_matrix = np.array([[sigma1**2, rho * sigma1 * sigma2],
                       [rho * sigma1 * sigma2, sigma2**2]])

#Gráfico: Mapa de calor 
sns.heatmap(cov_matrix, annot = True, cmap='YlOrRd')
plt.title('Mapa de calor: covarianza entre activos')
plt.show()

# Pesos de la cartera (50% en cada activo)
pesos = np.array([0.5, 0.5])

# --- Simulación de Montecarlo ---
# 1. Simular retornos para los activos (distribución normal multivariante)
retornos_simulados = np.random.multivariate_normal([mu1, mu2], cov_matrix, num_simulaciones)

# 2. Calcular el retorno de la cartera para cada simulación
retornos_cartera_simulados = np.dot(retornos_simulados, pesos)

# 3. Calcular la Pérdida y Ganancia (P&L) asumiendo una inversión de $1,000,000
inversion_inicial = 1_000_000
pnl_simulado = inversion_inicial * retornos_cartera_simulados

# --- Cálculo de métricas de riesgo ---
nivel_confianza = 0.95

# VaR (histórico): Es el percentil (1 - nivel_confianza) de las pérdidas.
# Como queremos el VaR como una cantidad positiva (la pérdida), tomamos el valor absoluto del percentil bajo.
var_95 = -np.percentile(pnl_simulado, (1 - nivel_confianza) * 100)

# CVaR (Expected Shortfall): Es el promedio de las pérdidas que superan el VaR.
perdidas_extremas = pnl_simulado[pnl_simulado <= -var_95]
cvar_95 = -np.mean(perdidas_extremas)

# --- Visualización ---
plt.figure(figsize=(12, 6))
count, bins, patches = plt.hist(pnl_simulado, bins=100, density=True, alpha=0.6, color='skyblue', edgecolor='black', label='Distribución de P&L Simulada')

# Marcar el VaR
plt.axvline(-var_95, color='orange', linestyle='dashed', linewidth=2, label=f'VaR 95%: ${var_95:,.0f}')

# Marcar el área del CVaR (la cola extrema)
cola_cvar = pnl_simulado[pnl_simulado <= -var_95]
for i in range(len(bins)-1):
    if bins[i] <= -var_95:
        patches[i].set_facecolor('red')
        patches[i].set_alpha(0.8)

# Marcar la media de la cola (CVaR)
plt.axvline(-cvar_95, color='darkred', linestyle='dashed', linewidth=2, label=f'CVaR 95%: ${cvar_95:,.0f}')

plt.title('Simulación de Montecarlo: Distribución de P&L de la Cartera')
plt.xlabel('Pérdidas y Ganancias ($)')
plt.ylabel('Densidad de Probabilidad')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# --- Output de resultados ---
tabla = [
    ["Correlación entre activos (ρ)", f"{rho:.2f}"],
    ["Retorno diario esperado", f"${np.mean(pnl_simulado):,.2f}"],
    ["Volatilidad diaria (Desv. Est.)", f"${np.std(pnl_simulado):,.2f}"],
    ["VaR (Valor en Riesgo)", f"${var_95:,.0f}"],
    ["CVaR (Pérdida promedio más allá del VaR)", f"${cvar_95:,.0f}"]
]

print(tabulate(tabla, headers=["Métrica", "Valor"], tablefmt="fancy_grid"))
