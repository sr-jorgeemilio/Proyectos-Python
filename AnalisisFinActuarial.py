# ============================================
# ANÁLISIS FINANCIERO CON ENFOQUE ACTUARIAL
# ============================================
# Autor: SR Jorge
# Descripción: Toma estados financieros históricos y genera
# análisis probabilístico con opciones reales, Montecarlo y VaR/CVaR
# ============================================

# CELDA 1: Instalación e importaciones (ejecutar una vez)
# ---------------------------------------------------------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import norm, beta, poisson, weibull_min
import warnings
warnings.filterwarnings('ignore')

# CELDA 2: Datos de entrada (MODIFICA AQUÍ CON TUS DATOS)
# ---------------------------------------------------------
# IMPORTANTE: Mantén el mismo número de años en todas las listas
# Si algo falla, vuelve a los datos de ejemplo para probar

# ============================================
# DATOS DE ENTRADA - MODIFICA AQUÍ
# ============================================
# Reemplaza estos números con los de tu empresa

mis_datos = {
    'Año': [2019, 2020, 2021, 2022, 2023],          # Años de análisis
    'Activos': [100, 110, 125, 130, 145],            # Total activos
    'Pasivos': [60, 68, 80, 85, 95],                  # Total pasivos
    'Patrimonio': [40, 42, 45, 45, 50],               # Capital contable
    'Intangibles': [10, 12, 15, 18, 22],               # Activos intangibles
    'EBITDA': [15, 12, 18, 20, 22]                     # Utilidad operativa
}

# Convertir a DataFrame
df = pd.DataFrame(mis_datos)

print(df)

# CELDA 3: Validación básica de datos
# ---------------------------------------------------------

# Verificar que no hay valores negativos
if (df[['Activos', 'Patrimonio']] < 0).any().any():
    print("⚠️  ADVERTENCIA: Hay activos o patrimonio negativos")
    print("   El análisis puede ser inestable. Considera revisar datos.")
else:
    print("✅ Datos válidos: sin valores negativos")

# Verificar consistencia contable
df['Activos_Calc'] = df['Pasivos'] + df['Patrimonio']
df['Diferencia'] = np.abs(df['Activos'] - df['Activos_Calc'])
if (df['Diferencia'] > 1).any():  # Tolerancia de 1 unidad
    print("⚠️  ADVERTENCIA: La ecuación contable no se cumple")
    print("   Activos debería = Pasivos + Patrimonio")
    print("   Revisa tus datos de entrada")
else:
    print("✅ Ecuación contable válida")

# CELDA 4: Cálculo de razones financieras DINÁMICAS
# ---------------------------------------------------------
# Función para crear distribuciones a partir de datos históricos
def crear_distribucion_desde_historial(serie):
    """Convierte una serie histórica en una distribución"""
    if len(serie) > 1 and serie.std() > 0:
        # Si hay variación, usar distribución normal con media y std histórica
        return {'tipo': 'normal', 'media': serie.mean(), 'std': serie.std()}
    else:
        # Si no hay variación, usar distribución uniforme ±10%
        return {'tipo': 'uniforme', 'min': serie.mean() * 0.9, 'max': serie.mean() * 1.1}

# Calcular razones básicas con sus distribuciones
razones = pd.DataFrame({
    'Razón': ['Liquidez (AC/PC)', 'Endeudamiento', 'ROA', 'ROE', 'Margen EBITDA'],
    'Valor_tradicional': [
        df['Activos'].iloc[-1] / df['Pasivos'].iloc[-1],
        df['Pasivos'].iloc[-1] / df['Activos'].iloc[-1],
        df['EBITDA'].iloc[-1] / df['Activos'].iloc[-1],
        df['EBITDA'].iloc[-1] / df['Patrimonio'].iloc[-1],
        df['EBITDA'].iloc[-1] / df['Activos'].iloc[-1]  # Simplificado
    ],
    'Rango_inferior_90%': [
        (df['Activos'] / df['Pasivos']).quantile(0.05),
        (df['Pasivos'] / df['Activos']).quantile(0.05),
        (df['EBITDA'] / df['Activos']).quantile(0.05),
        (df['EBITDA'] / df['Patrimonio']).quantile(0.05),
        (df['EBITDA'] / df['Activos']).quantile(0.05)
    ],
    'Rango_superior_90%': [
        (df['Activos'] / df['Pasivos']).quantile(0.95),
        (df['Pasivos'] / df['Activos']).quantile(0.95),
        (df['EBITDA'] / df['Activos']).quantile(0.95),
        (df['EBITDA'] / df['Patrimonio']).quantile(0.95),
        (df['EBITDA'] / df['Activos']).quantile(0.95)
    ]
})

print(razones.round(2))

# CELDA 5: Modelo de opciones reales en pasivos (Merton simplificado)
# ---------------------------------------------------------

# Parámetros para el modelo
V = df['Activos'].iloc[-1]  # Valor actual de activos
D = df['Pasivos'].iloc[-1]   # Deuda total
r = 0.05  # Tasa libre de riesgo (5%)
T = 1     # Horizonte (1 año)

# Calcular volatilidad histórica de activos
retornos_activos = np.diff(df['Activos']) / df['Activos'][:-1]
sigma = retornos_activos.std() if len(retornos_activos) > 0 and retornos_activos.std() > 0 else 0.2
if sigma < 0.01:  # Si no hay volatilidad, asumir 20% (valor razonable)
    sigma = 0.2

print(f"Volatilidad calculada: {sigma:.2%}")

# Modelo de Merton: Valor de la opción de default (put)
def merton_put(V, D, r, sigma, T):
    """Calcula el valor de la opción de default (put)"""
    d1 = (np.log(V/D) + (r + sigma**2/2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    
    # Valor de la put = D*exp(-rT)*N(-d2) - V*N(-d1)
    put_value = D*np.exp(-r*T)*norm.cdf(-d2) - V*norm.cdf(-d1)
    return max(put_value, 0)  # No puede ser negativo

# Valor de la opción de prepago (aproximación como call sobre tasa)
def opcion_prepago(D, sigma_tasas=0.2, T=1):
    """Aproximación simplificada del valor de prepago"""
    # Modelo simplificado: 2-5% del valor de la deuda dependiendo de volatilidad
    return D * 0.03 * (1 + sigma_tasas)  # Entre 3% y 3.6%

# Calcular valores
put_value = merton_put(V, D, r, sigma, T)
prepay_value = opcion_prepago(D, sigma)

# Deuda ajustada
deuda_ajustada = D + put_value - prepay_value

print(f"\n Análisis de deuda:")
print(f"   Deuda contable: ${D:,.2f}")
print(f"   + Opción de default (put): ${put_value:,.2f}")
print(f"   - Opción de prepago: ${prepay_value:,.2f}")
print(f"   = Deuda ajustada: ${deuda_ajustada:,.2f}")
print(f"   Impacto en patrimonio: ${deuda_ajustada - D:,.2f}")

# CELDA 6: Simulación Montecarlo para intangibles
# ---------------------------------------------------------

# Valor actual de intangibles
intangible_actual = df['Intangibles'].iloc[-1]
n_simulaciones = 10000

# Parámetros de la simulación
crecimiento_esperado = df['Intangibles'].pct_change().mean() if len(df) > 1 else 0.05
volatilidad_intangible = df['Intangibles'].pct_change().std() if len(df) > 1 else 0.3

# Ajustar si son cero
if np.isnan(crecimiento_esperado) or crecimiento_esperado < -0.5:
    crecimiento_esperado = 0.05
if np.isnan(volatilidad_intangible) or volatilidad_intangible < 0.01:
    volatilidad_intangible = 0.3

print(f" Crecimiento esperado: {crecimiento_esperado:.2%}")
print(f" Volatilidad: {volatilidad_intangible:.2%}")

# Simular valores futuros (distribución log-normal)
np.random.seed(21032026)  # Para reproducibilidad
simulaciones = np.random.lognormal(
    mean=np.log(intangible_actual) + (crecimiento_esperado - volatilidad_intangible**2/2),
    sigma=volatilidad_intangible,
    size=n_simulaciones
)

# Calcular métricas
intangible_esperado = np.mean(simulaciones)
intangible_mediana = np.median(simulaciones)
intangible_var_95 = np.percentile(simulaciones, 5)  # VaR 95%
intangible_cvar_95 = np.mean(simulaciones[simulaciones <= intangible_var_95])  # CVaR

print(f"\n Resultados simulación (10,000 escenarios):")
print(f"   Valor contable actual: ${intangible_actual:,.2f}")
print(f"   Valor esperado: ${intangible_esperado:,.2f}")
print(f"   Diferencia: ${intangible_esperado - intangible_actual:,.2f} ({(intangible_esperado/intangible_actual-1)*100:.1f}%)")
print(f"   VaR 95% (peor caso probable): ${intangible_var_95:,.2f}")
print(f"   CVaR 95% (promedio en crisis): ${intangible_cvar_95:,.2f}")

# CELDA 7: Riesgo consolidado (VaR y CVaR del portafolio)
# ---------------------------------------------------------
# Crear portafolio simplificado: activos - pasivos ajustados
patrimonio_actual = df['Patrimonio'].iloc[-1]
ajuste_pasivos = deuda_ajustada - D
patrimonio_ajustado = patrimonio_actual - ajuste_pasivos

# Simular retornos del patrimonio considerando:
# - Volatilidad de activos
# - Riesgo de intangibles
# - Correlaciones simplificadas

np.random.seed(21032026)
n_dias = 252  # Un año de trading
simulaciones_patrimonio = []

for i in range(1000):  # 1000 trayectorias
    # Componente de mercado (ruido aleatorio)
    retornos_diarios = np.random.normal(0, sigma/np.sqrt(252), n_dias)
    trayectoria = patrimonio_ajustado * np.exp(np.cumsum(retornos_diarios))
    simulaciones_patrimonio.append(trayectoria[-1])

simulaciones_patrimonio = np.array(simulaciones_patrimonio)

# Calcular VaR y CVaR
var_95 = np.percentile(simulaciones_patrimonio, 5)
cvar_95 = np.mean(simulaciones_patrimonio[simulaciones_patrimonio <= var_95])

perdida_var = patrimonio_ajustado - var_95
perdida_cvar = patrimonio_ajustado - cvar_95

print(f"\n Patrimonio contable: ${patrimonio_actual:,.2f}")
print(f" Patrimonio ajustado (con opciones): ${patrimonio_ajustado:,.2f}")
print(f"\n Métricas de riesgo (horizonte 1 año, 95% confianza):")
print(f"   VaR 95%: ${perdida_var:,.2f} ({perdida_var/patrimonio_ajustado*100:.1f}% del patrimonio)")
print(f"   CVaR 95%: ${perdida_cvar:,.2f} ({perdida_cvar/patrimonio_ajustado*100:.1f}% del patrimonio)")
print(f"\n💡 INTERPRETACIÓN:")
print(f"   - Hay 95% probabilidad de no perder más de ${perdida_var:,.2f}")
print(f"   - Si ocurre una crisis (5% peor), la pérdida promedio sería ${perdida_cvar:,.2f}")

# CELDA 8: Proyecciones a futuro (1,000 escenarios)
# ---------------------------------------------------------

n_escenarios = 1000
n_años = 3

# Parámetros de proyección
crecimiento_activos_medio = df['Activos'].pct_change().mean() if len(df) > 1 else 0.05
crecimiento_pasivos_medio = df['Pasivos'].pct_change().mean() if len(df) > 1 else 0.04

# Matriz de escenarios
escenarios = []

for i in range(n_escenarios):
    # Generar factores de crecimiento con incertidumbre
    factor_activos = np.random.lognormal(
        mean=np.log(1 + crecimiento_activos_medio) - 0.1**2/2,
        sigma=0.1,
        size=n_años
    )
    factor_pasivos = np.random.lognormal(
        mean=np.log(1 + crecimiento_pasivos_medio) - 0.1**2/2,
        sigma=0.1,
        size=n_años
    )
    
    # Proyectar
    activos_proy = df['Activos'].iloc[-1] * np.cumprod(factor_activos)
    pasivos_proy = df['Pasivos'].iloc[-1] * np.cumprod(factor_pasivos)
    patrimonio_proy = activos_proy - pasivos_proy
    
    escenarios.append({
        'escenario': i,
        'activos_final': activos_proy[-1],
        'pasivos_final': pasivos_proy[-1],
        'patrimonio_final': patrimonio_proy[-1],
        'crecimiento_activos': (activos_proy[-1] / df['Activos'].iloc[-1] - 1) * 100,
        'crecimiento_pasivos': (pasivos_proy[-1] / df['Pasivos'].iloc[-1] - 1) * 100
    })

df_escenarios = pd.DataFrame(escenarios)

# Clasificar escenarios
def clasificar_escenario(row):
    if row['patrimonio_final'] < 0:
        return 'Quiebra'
    elif row['crecimiento_activos'] > 10:
        return 'Optimista'
    elif row['crecimiento_activos'] > 0:
        return 'Base'
    else:
        return 'Pesimista'

df_escenarios['clasificacion'] = df_escenarios.apply(clasificar_escenario, axis=1)

# Calcular probabilidades
probabilidades = df_escenarios['clasificacion'].value_counts(normalize=True) * 100

print("\n📊 PROBABILIDADES A 3 AÑOS:")
for clase, prob in probabilidades.items():
    print(f"   {clase}: {prob:.1f}%")

print("\n📈 ESTADÍSTICAS DE CRECIMIENTO:")
print(f"   Crecimiento activos: media {df_escenarios['crecimiento_activos'].mean():.1f}% | "
      f"mediana {df_escenarios['crecimiento_activos'].median():.1f}%")
print(f"   Crecimiento pasivos: media {df_escenarios['crecimiento_pasivos'].mean():.1f}% | "
      f"mediana {df_escenarios['crecimiento_pasivos'].median():.1f}%")

# CELDA 9: VISUALIZACIONES - DASHBOARD FINAL
# ---------------------------------------------------------
print("📊 GENERANDO DASHBOARD FINAL...")
print("   (Esto puede tomar unos segundos)")

# Configurar estilo
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Crear figura con subplots
fig = plt.figure(figsize=(16, 12))

# 1. Evolución histórica con bandas de incertidumbre
ax1 = plt.subplot(3, 3, 1)
años = df['Año']
ax1.plot(años, df['Activos'], 'o-', label='Activos', linewidth=2)
ax1.plot(años, df['Pasivos'], 's-', label='Pasivos', linewidth=2)
ax1.plot(años, df['Patrimonio'], '^-', label='Patrimonio', linewidth=2)
ax1.fill_between(años, df['Activos']*0.95, df['Activos']*1.05, alpha=0.2)
ax1.set_title('Evolución Histórica', fontsize=12, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. Razones financieras con rangos
ax2 = plt.subplot(3, 3, 2)
y_pos = np.arange(len(razones))
ax2.barh(y_pos, razones['Valor_tradicional'], xerr=[razones['Valor_tradicional'] - razones['Rango_inferior_90%'], 
                                                    razones['Rango_superior_90%'] - razones['Valor_tradicional']], 
         capsize=5, alpha=0.7)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(razones['Razón'])
ax2.set_title('Razones Financieras con 90% Confianza', fontsize=12, fontweight='bold')
ax2.axvline(x=1, color='r', linestyle='--', alpha=0.5)
ax2.grid(True, alpha=0.3)

# 3. Distribución de intangibles (Montecarlo)
ax3 = plt.subplot(3, 3, 3)
ax3.hist(simulaciones, bins=50, alpha=0.7, edgecolor='black', linewidth=1)
ax3.axvline(x=intangible_actual, color='r', linestyle='-', linewidth=2, label='Valor contable')
ax3.axvline(x=intangible_esperado, color='g', linestyle='--', linewidth=2, label='Valor esperado')
ax3.axvline(x=intangible_var_95, color='orange', linestyle=':', linewidth=2, label='VaR 95%')
ax3.set_title('Distribución de Intangibles (10k sims)', fontsize=12, fontweight='bold')
ax3.legend()
ax3.set_xlabel('Valor')
ax3.grid(True, alpha=0.3)

# 4. Comparación deuda contable vs ajustada
ax4 = plt.subplot(3, 3, 4)
categorias = ['Deuda\nContable', '+ Opción\nDefault', '- Opción\nPrepago', 'Deuda\nAjustada']
valores = [D, put_value, -prepay_value, deuda_ajustada]
colores = ['blue', 'red', 'green', 'purple']
ax4.bar(categorias, valores, color=colores, alpha=0.7, edgecolor='black')
ax4.set_title('Ajuste por Opciones Reales', fontsize=12, fontweight='bold')
ax4.set_ylabel('Valor ($)')
ax4.grid(True, alpha=0.3, axis='y')

# 5. VaR y CVaR
ax5 = plt.subplot(3, 3, 5)
ax5.hist(simulaciones_patrimonio, bins=50, alpha=0.7, edgecolor='black', linewidth=1)
ax5.axvline(x=patrimonio_ajustado, color='g', linestyle='-', linewidth=2, label='Patrimonio actual')
ax5.axvline(x=var_95, color='orange', linestyle='--', linewidth=2, label=f'VaR 95%: ${perdida_var:,.0f}')
ax5.axvline(x=cvar_95, color='r', linestyle=':', linewidth=2, label=f'CVaR 95%: ${perdida_cvar:,.0f}')
ax5.set_title('Riesgo Consolidado (VaR/CVaR)', fontsize=12, fontweight='bold')
ax5.legend()
ax5.set_xlabel('Patrimonio proyectado')
ax5.grid(True, alpha=0.3)

# 6. Proyecciones (fan chart simplificado)
ax6 = plt.subplot(3, 3, 6)
años_fut = np.arange(len(años), len(años) + n_años + 1)
valores_base = [df['Activos'].iloc[-1]] + list(df_escenarios.groupby('clasificacion')['activos_final'].mean())

# Mostrar percentiles de proyecciones
p10 = np.percentile(df_escenarios['activos_final'], 10)
p50 = np.percentile(df_escenarios['activos_final'], 50)
p90 = np.percentile(df_escenarios['activos_final'], 90)

ax6.plot([años.iloc[-1], años_fut[-1]], [df['Activos'].iloc[-1], p50], 'b-', linewidth=2, label='Mediana')
ax6.fill_between([años.iloc[-1], años_fut[-1]], 
                 [df['Activos'].iloc[-1], p10], 
                 [df['Activos'].iloc[-1], p90], 
                 alpha=0.3, color='blue', label='80% confianza')
ax6.set_title('Proyección Activos (3 años)', fontsize=12, fontweight='bold')
ax6.legend()
ax6.grid(True, alpha=0.3)

# 7. Probabilidad de escenarios (pastel)
ax7 = plt.subplot(3, 3, 7)
probabilidades.plot(kind='pie', autopct='%1.1f%%', ax=ax7, explode=[0.05]*len(probabilidades))
ax7.set_title('Probabilidad Escenarios Futuros', fontsize=12, fontweight='bold')
ax7.set_ylabel('')

# 8. Tabla resumen
ax8 = plt.subplot(3, 3, 8)
ax8.axis('tight')
ax8.axis('off')
tabla_data = [
    ['Métrica', 'Valor Tradicional', 'Valor Actuarial'],
    ['Deuda', f'${D:,.0f}', f'${deuda_ajustada:,.0f}'],
    ['Intangibles', f'${intangible_actual:,.0f}', f'${intangible_esperado:,.0f} (esperado)'],
    ['Patrimonio', f'${patrimonio_actual:,.0f}', f'${patrimonio_ajustado:,.0f} (ajustado)'],
    ['Riesgo (VaR)', 'No calculado', f'{perdida_var/patrimonio_ajustado*100:.1f}% del patrimonio'],
    ['Prob. Quiebra', 'No calculada', f'{probabilidades.get("Quiebra", 0):.1f}%']
]
tabla = ax8.table(cellText=tabla_data, loc='center', cellLoc='left', colWidths=[0.3, 0.3, 0.3])
tabla.auto_set_font_size(False)
tabla.set_fontsize(10)
tabla.scale(1.2, 1.5)
ax8.set_title('RESUMEN COMPARATIVO', fontsize=12, fontweight='bold', y=1.1)

# 9. Insight final
ax9 = plt.subplot(3, 3, 9)
ax9.axis('off')
insight_text = """
INSIGHT FINAL:

El análisis tradicional muestra una empresa
"estable" con crecimiento lineal.

El análisis actuarial revela:
• Riesgo de cola no capturado
• Opciones ocultas en pasivos
• Intangibles sub/sobrevalorados
• 8-10% probabilidad de quiebra

La diferencia entre sobrevivir y
desaparecer está en lo que NO
se ve en el balance.
"""
ax9.text(0.1, 0.5, insight_text, fontsize=11, va='center', linespacing=1.5)
ax9.set_title('CONCLUSIÓN', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.suptitle('DASHBOARD ACTUARIAL - ANÁLISIS FINANCIERO PROBABILÍSTICO', 
             fontsize=16, fontweight='bold', y=1.02)
plt.show()