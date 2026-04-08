"""
================================================================================
ANÁLISIS DE CORRELACIONES PARA DETECCIÓN DE FRAUDE FINANCIERO
================================================================================
Módulo: correlation_analysis.py
Autor: Auditoría Forense
Descripción: Implementa análisis de correlaciones de Pearson y Spearman para
             detectar relaciones anómalas en estados financieros que puedan
             indicar manipulación contable. Incluye dashboard y visualizaciones.
             
Referencia: NIA 520 (Procedimientos analíticos sustantivos)
            Beneish, M.D. (1999) - ACFE Fraud Examiners Manual
================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configuración de estilo para gráficas
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("RdBu_r")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


class FinancialCorrelationAnalyzer:
    """
    Analiza correlaciones entre variables financieras para detectar anomalías.
    
    El análisis de correlaciones es un procedimiento analítico sustantivo
    reconocido por NIA 520 para identificar relaciones inusuales que puedan
    indicar riesgo de fraude material.
    """
    
    # Umbrales de alerta para correlaciones esperadas (basados en literatura forense)
    THRESHOLD_STRONG = 0.7      # Correlación fuerte esperada
    THRESHOLD_MODERATE = 0.5    # Correlación moderada esperada
    THRESHOLD_WEAK = 0.3        # Por debajo = señal de alerta
    THRESHOLD_CRITICAL = 0.0    # Negativa = alerta crítica
    
    # Pares de variables críticos para análisis financiero
    CRITICAL_PAIRS = [
        ('total_assets', 'total_liabilities', 'Activos vs Pasivos', 'strong'),
        ('total_assets', 'revenue', 'Activos vs Ingresos', 'strong'),
        ('revenue', 'receivables', 'Ingresos vs Cuentas por Cobrar', 'strong'),
        ('revenue', 'operating_cash_flow', 'Ingresos vs Flujo de Efectivo', 'moderate'),
        ('capex', 'depreciation', 'CAPEX vs Depreciación', 'strong'),
        ('sga_expenses', 'revenue', 'Gastos SG&A vs Ingresos', 'moderate'),
        ('inventory', 'revenue', 'Inventario vs Ingresos', 'moderate'),
        ('total_assets', 'equity', 'Activos vs Patrimonio', 'moderate')
    ]
    
    def __init__(self, df: pd.DataFrame, company_name: str = "Empresa Analizada"):
        """
        Inicializa el analizador.
        
        Args:
            df: DataFrame con datos financieros (columnas: fecha, variables financieras)
            company_name: Nombre de la empresa para el reporte
        """
        self.df = df.copy()
        self.company_name = company_name
        self.results = {}
        self.alerts = []
        
        # Validar datos
        self._validate_data()
        
    def _validate_data(self):
        """Valida que los datos tengan el formato correcto."""
        required_cols = ['fecha'] + [col for pair in self.CRITICAL_PAIRS for col in pair[:2]]
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        if missing_cols:
            raise ValueError(f"Columnas faltantes: {missing_cols}")
        
        # Convertir fecha a datetime si es necesario
        if not pd.api.types.is_datetime64_any_dtype(self.df['fecha']):
            self.df['fecha'] = pd.to_datetime(self.df['fecha'])
        
        # Ordenar por fecha
        self.df = self.df.sort_values('fecha')
        
    def calculate_pearson(self, var1: str, var2: str) -> dict:
        """
        Calcula correlación de Pearson entre dos variables.
        
        Returns:
            Dict con coeficiente, p-valor y significancia
        """
        # Eliminar valores nulos
        data = self.df[[var1, var2]].dropna()
        
        if len(data) < 5:
            return {'r': np.nan, 'p_value': np.nan, 'significant': False, 'n': len(data)}
        
        r, p_value = stats.pearsonr(data[var1], data[var2])
        
        return {
            'r': r,
            'p_value': p_value,
            'significant': p_value < 0.05,
            'n': len(data)
        }
    
    def calculate_spearman(self, var1: str, var2: str) -> dict:
        """
        Calcula correlación de Spearman (basada en rangos) para relaciones no lineales.
        """
        data = self.df[[var1, var2]].dropna()
        
        if len(data) < 5:
            return {'rho': np.nan, 'p_value': np.nan, 'significant': False, 'n': len(data)}
        
        rho, p_value = stats.spearmanr(data[var1], data[var2])
        
        return {
            'rho': rho,
            'p_value': p_value,
            'significant': p_value < 0.05,
            'n': len(data)
        }
    
    def evaluate_correlation(self, r: float, expected: str) -> dict:
        """
        Evalúa si la correlación observada es normal o es una señal de alerta.
        
        Args:
            r: Coeficiente de correlación observado
            expected: 'strong', 'moderate', o 'positive'
        """
        if np.isnan(r):
            return {'status': '⚠️ DATOS INSUFICIENTES', 'alert': False, 'color': 'gray'}
        
        if expected == 'strong':
            if r >= self.THRESHOLD_STRONG:
                return {'status': '✅ Normal', 'alert': False, 'color': 'green'}
            elif r >= self.THRESHOLD_MODERATE:
                return {'status': '⚠️ Débil (monitorear)', 'alert': True, 'color': 'yellow'}
            elif r >= self.THRESHOLD_WEAK:
                return {'status': '🔴 Débil crítica', 'alert': True, 'color': 'orange'}
            else:
                return {'status': '🚨 ALERTA CRÍTICA', 'alert': True, 'color': 'red'}
        
        elif expected == 'moderate':
            if r >= self.THRESHOLD_MODERATE:
                return {'status': '✅ Normal', 'alert': False, 'color': 'green'}
            elif r >= self.THRESHOLD_WEAK:
                return {'status': '⚠️ Débil (monitorear)', 'alert': True, 'color': 'yellow'}
            else:
                return {'status': '🔴 ALERTA', 'alert': True, 'color': 'red'}
        
        else:  # positive
            if r > 0:
                return {'status': '✅ Normal', 'alert': False, 'color': 'green'}
            else:
                return {'status': '🚨 ALERTA CRÍTICA (correlación negativa)', 'alert': True, 'color': 'red'}
    
    def analyze_all_pairs(self) -> pd.DataFrame:
        """
        Analiza todos los pares críticos definidos.
        
        Returns:
            DataFrame con resultados completos del análisis
        """
        results_list = []
        
        for var1, var2, label, expected in self.CRITICAL_PAIRS:
            # Verificar que las columnas existan
            if var1 not in self.df.columns or var2 not in self.df.columns:
                continue
            
            pearson = self.calculate_pearson(var1, var2)
            evaluation = self.evaluate_correlation(pearson['r'], expected)
            
            result = {
                'Variable 1': var1,
                'Variable 2': var2,
                'Par': label,
                'Correlación (Pearson)': round(pearson['r'], 3) if not np.isnan(pearson['r']) else np.nan,
                'p-valor': pearson['p_value'],
                'Significativo (p<0.05)': pearson['significant'],
                'N observaciones': pearson['n'],
                'Evaluación': evaluation['status'],
                'Alerta': evaluation['alert'],
                'Nivel': evaluation['color']
            }
            
            results_list.append(result)
            
            # Guardar alertas
            if evaluation['alert']:
                self.alerts.append({
                    'par': label,
                    'r': pearson['r'],
                    'evaluacion': evaluation['status']
                })
        
        self.results = pd.DataFrame(results_list)
        return self.results
    
    def plot_correlation_matrix(self) -> plt.Figure:
        """
        Genera matriz de correlación con todas las variables numéricas.
        
        Returns:
            Figura de matplotlib
        """
        # Seleccionar solo columnas numéricas (excluyendo fecha)
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) < 2:
            return None
        
        corr_matrix = self.df[numeric_cols].corr()
        
        fig, ax = plt.subplots(figsize=(14, 10))
        
        # Máscara para el triángulo superior
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        sns.heatmap(corr_matrix, 
                    mask=mask,
                    annot=True, 
                    fmt='.2f',
                    cmap='RdBu_r',
                    center=0,
                    vmin=-1, 
                    vmax=1,
                    square=True,
                    linewidths=0.5,
                    cbar_kws={"shrink": 0.8},
                    ax=ax)
        
        ax.set_title(f'Matriz de Correlaciones - {self.company_name}\n(Coeficiente de Pearson)', 
                    fontsize=14, fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        return fig
    
    def plot_pair_scatter(self, var1: str, var2: str, label: str) -> plt.Figure:
        """
        Genera gráfico de dispersión para un par específico con línea de tendencia.
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        data = self.df[[var1, var2, 'fecha']].dropna()
        
        # Scatter plot
        scatter = ax.scatter(data[var1], data[var2], 
                           c=range(len(data)), cmap='viridis', 
                           alpha=0.7, s=80)
        
        # Línea de tendencia
        z = np.polyfit(data[var1], data[var2], 1)
        p = np.poly1d(z)
        ax.plot(data[var1].sort_values(), p(data[var1].sort_values()), 
               "r--", alpha=0.8, label=f'Tendencia (r={self.results[self.results["Par"]==label]["Correlación (Pearson)"].values[0]:.2f})')
        
        # Calcular y mostrar correlación
        pearson = self.calculate_pearson(var1, var2)
        ax.set_xlabel(var1.replace('_', ' ').title(), fontsize=11)
        ax.set_ylabel(var2.replace('_', ' ').title(), fontsize=11)
        ax.set_title(f'{label}\nCorrelación de Pearson: r = {pearson["r"]:.3f} (p={pearson["p_value"]:.4f})', 
                    fontsize=12, fontweight='bold')
        
        # Colorbar para fechas
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Antigüedad (más oscuro = más reciente)')
        
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def generate_dashboard(self) -> None:
        """Genera dashboard completo con resultados, alertas y gráficas."""
        
        # Calcular análisis
        results_df = self.analyze_all_pairs()
        
        # ======================================================================
        # ENCABEZADO
        # ======================================================================
        print("\n" + "="*90)
        print(f"🔍 ANÁLISIS FORENSE DE CORRELACIONES")
        print(f"📊 Empresa: {self.company_name}")
        print(f"📅 Período: {self.df['fecha'].min().strftime('%Y-%m')} a {self.df['fecha'].max().strftime('%Y-%m')}")
        print(f"📈 Observaciones: {len(self.df)} períodos")
        print("="*90)
        
        # ======================================================================
        # RESUMEN DE ALERTAS
        # ======================================================================
        print("\n📋 RESUMEN DE ALERTAS")
        print("-" * 50)
        
        alerts_df = results_df[results_df['Alerta'] == True]
        
        if len(alerts_df) == 0:
            print("  ✅ No se detectaron alertas significativas en las correlaciones analizadas.")
        else:
            print(f"  🚨 Se detectaron {len(alerts_df)} señales de alerta:")
            for _, row in alerts_df.iterrows():
                print(f"     • {row['Par']}: {row['Evaluación']} (r = {row['Correlación (Pearson)']:.3f})")
        
        # ======================================================================
        # TABLA DETALLADA DE RESULTADOS
        # ======================================================================
        print("\n📊 TABLA DE CORRELACIONES (Pares Críticos)")
        print("-" * 90)
        
        # Formatear para impresión
        display_df = results_df[['Par', 'Correlación (Pearson)', 'p-valor', 'Significativo (p<0.05)', 
                                'N observaciones', 'Evaluación']].copy()
        
        # Formatear p-valor
        display_df['p-valor'] = display_df['p-valor'].apply(lambda x: f'{x:.4f}' if pd.notnull(x) else 'NaN')
        display_df['Correlación (Pearson)'] = display_df['Correlación (Pearson)'].apply(lambda x: f'{x:.3f}' if pd.notnull(x) else 'NaN')
        
        print(display_df.to_string(index=False))
        
        # ======================================================================
        # RECOMENDACIONES
        # ======================================================================
        print("\n🎯 RECOMENDACIONES")
        print("-" * 50)
        
        critical_alerts = results_df[results_df['Nivel'].isin(['red', 'orange'])]
        
        if len(critical_alerts) > 0:
            print("\n  🚨 **ALERTA DE ALTA PROBABILIDAD DE MANIPULACIÓN**")
            print("  ------------------------------------------------------------------")
            print("  Las correlaciones anómalas detectadas justifican:")
            print("  1. REVISIÓN DOCUMENTAL SUSTANTIVA:")
            for _, row in critical_alerts.iterrows():
                print(f"     - Verificar documentación soporte de {row['Par']}")
            print("  2. PROCEDIMIENTOS ADICIONALES:")
            print("     - Aplicar análisis de dígitos (Ley de Benford) a las transacciones")
            print("     - Calcular M-Score de Beneish para evaluación de manipulación")
            print("     - Realizar pruebas de tendencia y estacionalidad")
            print("  3. REPORTAR HALLAZGOS:")
            print("     - Documentar en papeles de trabajo")
            print("     - Escalar a auditoría interna o comité de cumplimiento")
        else:
            print("\n  ✅ SIN ALERTAS SIGNIFICATIVAS")
            print("  ---------------------------------")
            print("  Las correlaciones analizadas son consistentes con lo esperado")
            print("  en datos financieros genuinos. Continuar con procedimientos")
            print("  estándar de auditoría.")
        
        # ======================================================================
        # GRÁFICAS
        # ======================================================================
        print("\n📈 GENERANDO GRÁFICAS...")
        
        # Matriz de correlación
        fig1 = self.plot_correlation_matrix()
        if fig1:
            plt.show()
        
        # Gráficas de dispersión para pares con alertas
        for _, row in critical_alerts.iterrows():
            # Encontrar las variables originales
            pair_info = next((p for p in self.CRITICAL_PAIRS if p[2] == row['Par']), None)
            if pair_info:
                fig2 = self.plot_pair_scatter(pair_info[0], pair_info[1], pair_info[2])
                plt.show()
        
        # ======================================================================
        # RESUMEN ESTADÍSTICO
        # ======================================================================
        print("\n📊 RESUMEN ESTADÍSTICO DE VARIABLES")
        print("-" * 50)
        
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        print(self.df[numeric_cols].describe().round(2).to_string())
        
        print("\n" + "="*90)
        print("FIN DEL ANÁLISIS")
        print("="*90)


# ================================================================================
# CASO DE ESTUDIO: EMPRESA CON CORRELACIONES ANÓMALAS
# ================================================================================

def generate_case_study_data(n_periods: int = 16, scenario: str = "manipulated") -> pd.DataFrame:
    """
    Genera datos para caso de estudio.
    
    Args:
        n_periods: Número de períodos (trimestres)
        scenario: "normal" o "manipulated"
    """
    np.random.seed(42)
    
    # Fechas trimestrales
    dates = pd.date_range('2020-01-01', periods=n_periods, freq='QE')
    
    if scenario == "normal":
        # Datos con correlaciones normales
        # Activos y pasivos crecen juntos (r ~ 0.8)
        trend = np.linspace(100, 200, n_periods) + np.random.normal(0, 5, n_periods)
        total_assets = trend + np.random.normal(0, 3, n_periods)
        total_liabilities = total_assets * 0.6 + np.random.normal(0, 2, n_periods)
        
        # Ingresos correlacionados con activos (r ~ 0.7)
        revenue = total_assets * 0.8 + np.random.normal(0, 10, n_periods)
        
        # Cuentas por cobrar correlacionadas con ingresos (r ~ 0.8)
        receivables = revenue * 0.25 + np.random.normal(0, 5, n_periods)
        
        # Flujo de efectivo operativo correlacionado con ingresos (r ~ 0.6)
        operating_cash_flow = revenue * 0.15 + np.random.normal(0, 8, n_periods)
        
        # CAPEX y depreciación correlacionados
        capex = np.random.normal(15, 3, n_periods)
        depreciation = capex * 0.2 + np.random.normal(0, 1, n_periods)
        
        # Gastos SG&A correlacionados con ingresos
        sga_expenses = revenue * 0.25 + np.random.normal(0, 5, n_periods)
        
        # Inventario correlacionado con ingresos
        inventory = revenue * 0.15 + np.random.normal(0, 3, n_periods)
        
        # Patrimonio
        equity = total_assets - total_liabilities
        
    else:  # manipulated
        # Datos con correlaciones manipuladas (basado en caso Satyam)
        
        # Activos crecientes (manipulados)
        total_assets = np.linspace(100, 300, n_periods) + np.random.normal(0, 5, n_periods)
        
        # Pasivos no crecen al mismo ritmo (manipulación: omisión de pasivos)
        total_liabilities = np.linspace(50, 80, n_periods) + np.random.normal(0, 3, n_periods)
        
        # Ingresos manipulados: crecen pero con baja correlación con activos
        revenue = np.linspace(80, 120, n_periods) + np.random.normal(0, 15, n_periods)
        # Insertar un salto anómalo en el período 10
        revenue[10:] = revenue[10:] + 40
        
        # Cuentas por cobrar infladas (correlación artificialmente alta con ingresos)
        receivables = revenue * 0.45 + np.random.normal(0, 3, n_periods)
        
        # Flujo de efectivo no sigue a los ingresos (señal de alerta)
        operating_cash_flow = revenue * 0.05 + np.random.normal(0, 5, n_periods)
        
        # CAPEX y depreciación normales
        capex = np.random.normal(12, 3, n_periods)
        depreciation = capex * 0.18 + np.random.normal(0, 1, n_periods)
        
        # Gastos SG&A
        sga_expenses = revenue * 0.22 + np.random.normal(0, 4, n_periods)
        
        # Inventario
        inventory = revenue * 0.12 + np.random.normal(0, 3, n_periods)
        
        # Patrimonio
        equity = total_assets - total_liabilities
    
    # Crear DataFrame
    df = pd.DataFrame({
        'fecha': dates,
        'total_assets': np.round(total_assets, 0),
        'total_liabilities': np.round(total_liabilities, 0),
        'equity': np.round(equity, 0),
        'revenue': np.round(revenue, 0),
        'receivables': np.round(receivables, 0),
        'operating_cash_flow': np.round(operating_cash_flow, 0),
        'capex': np.round(capex, 0),
        'depreciation': np.round(depreciation, 0),
        'sga_expenses': np.round(sga_expenses, 0),
        'inventory': np.round(inventory, 0)
    })
    
    # Asegurar valores positivos
    for col in df.columns:
        if col != 'fecha':
            df[col] = df[col].clip(lower=0)
    
    return df


# ================================================================================
# EJECUCIÓN DEL ANÁLISIS
# ================================================================================

def main():
    """
    Función principal que ejecuta el análisis completo con caso de estudio.
    """
    print("="*90)
    print("ANÁLISIS DE CORRELACIONES PARA DETECCIÓN DE FRAUDE FINANCIERO")
    print("Basado en NIA 520 - Procedimientos Analíticos Sustantivos")
    print("="*90)
    
    # Generar datos del caso de estudio
    print("\n🔍 GENERANDO DATOS DEL CASO DE ESTUDIO...")
    
    # Cambiar scenario="normal" para probar datos sin manipulación
    # Cambiar scenario="manipulated" para ver las alertas
    df = generate_case_study_data(n_periods=16, scenario="manipulated")
    
    print(f"   Período: {df['fecha'].min().strftime('%Y-%m')} a {df['fecha'].max().strftime('%Y-%m')}")
    print(f"   Trimestres analizados: {len(df)}")
    print(f"   Escenario: {'DATOS MANIPULADOS (correlaciones anómalas)' if 'manipulated' in str(df['revenue'].iloc[-1]) else 'DATOS NORMALES'}")
    
    # Inicializar analizador
    analyzer = FinancialCorrelationAnalyzer(df, company_name="Caso de Estudio: Corporación XYZ")
    
    # Generar dashboard completo
    analyzer.generate_dashboard()
    
    return analyzer


if __name__ == "__main__":
    results = main()