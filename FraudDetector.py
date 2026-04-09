"""
================================================================================
DETECTOR INTEGRADO DE FRAUDE FINANCIERO - MÉTODOS FORENSES
================================================================================
Módulo: FraudDetector.py
Autor: Jorge Suárez
Descripción: Implementa 5 métodos de detección de fraude financiero:
             - Ley de Benford (primer dígito)
             - Análisis de últimos dígitos
             - Z-Score (detección de outliers)
             - M-Score de Beneish (manipulación de resultados)
             - Correlaciones (relaciones rotas)
             
             Genera puntaje consolidado de riesgo, dashboard y gráficas.
             
Referencias: Beneish (1999), Nigrini (1996), NIA 520, ACFE Fraud Examiners Manual
================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from typing import Dict, Any, List, Tuple, Optional
from types import SimpleNamespace
import warnings
warnings.filterwarnings('ignore')

# Configuración de gráficas
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("RdBu_r")
plt.rcParams['figure.figsize'] = (12, 8)


class FraudDetector:
    # Pesos para puntaje consolidado (basados en poder predictivo)
    WEIGHTS = {
        'benford': 0.20,
        'last_digit': 0.15,
        'zscore': 0.15,
        'mscore': 0.30,
        'correlations': 0.20
    }
    
    # Umbrales de riesgo
    RISK_THRESHOLDS = {
        'critical': 0.70,
        'moderate': 0.40,
        'low': 0.20
    }
    
    # Distribución teórica de Benford para primer dígito
    BENFORD_EXPECTED = {d: np.log10(1 + 1/d) for d in range(1, 10)}
    
    # Distribución esperada para últimos dígitos (uniforme)
    LAST_DIGIT_EXPECTED = {d: 0.10 for d in range(10)}
    
    # Umbrales para últimos dígitos
    LAST_DIGIT_THRESHOLDS = {
        'termination_0': 0.12,
        'termination_0_5': 0.25,
        'termination_00': 0.10
    }
    
    # Coeficientes del M-Score (Beneish, 1999)
    M_COEF = {
        'intercept': -4.84,
        'DSRI': 0.920,
        'GMI': 0.528,
        'AQI': 0.404,
        'SGI': 0.892,
        'DEPI': 0.115,
        'SGAI': -0.172,
        'LVGI': -0.327,
        'TATA': 4.679
    }
    M_THRESHOLD = -2.22
    
    # Umbrales de correlación
    CORRELATION_THRESHOLDS = {
        'strong': 0.70,
        'moderate': 0.50,
        'weak': 0.30
    }
    
    def __init__(self, time_series_data: pd.DataFrame, cross_sectional_data: SimpleNamespace,
                 company_name: str = "Empresa Analizada"):
        """
        Inicializa el detector.
        
        Args:
            time_series_data: DataFrame con columnas: 'fecha', 'total_assets', 'revenue', 
                             'operating_cash_flow', 'receivables'
            cross_sectional_data: Objeto SimpleNamespace con datos de año actual y anterior
            company_name: Nombre de la empresa
        """
        self.ts_data = time_series_data.copy()
        self.cs_data = cross_sectional_data
        self.company_name = company_name
        self.results = {}
        self.alerts = []
        self.risk_score = 0.0
        self.risk_level = "NORMAL"
        
        # Validar datos
        self._validate_time_series()
        
    def _validate_time_series(self):
        """Valida los datos de series temporales."""
        required_cols = ['fecha', 'total_assets', 'revenue', 'operating_cash_flow', 'receivables']
        missing = [c for c in required_cols if c not in self.ts_data.columns]
        if missing:
            raise ValueError(f"Columnas faltantes en time_series_data: {missing}")
        
        if not pd.api.types.is_datetime64_any_dtype(self.ts_data['fecha']):
            self.ts_data['fecha'] = pd.to_datetime(self.ts_data['fecha'])
        
        self.ts_data = self.ts_data.sort_values('fecha')
    
    # =========================================================================
    # 1. LEY DE BENFORD (Primer Dígito)
    # =========================================================================
    
    def analyze_benford(self, column: str = 'revenue') -> Dict[str, Any]:
        """
        Aplica la Ley de Benford a una columna numérica.
        
        Args:
            column: Nombre de la columna a analizar
            
        Returns:
            Diccionario con resultados y alerta
        """
        # Extraer primer dígito
        data = self.ts_data[column].dropna()
        data = data[data > 0]  # Eliminar ceros y negativos
        
        if len(data) < 50:
            return {'status': 'Datos insuficientes (mínimo 50 observaciones)', 
                    'alert': False, 'p_value': np.nan}
        
        # Obtener primer dígito
        first_digit = data.astype(str).str.replace('.', '').str[0]
        first_digit = first_digit[first_digit.str.isdigit()].astype(int)
        first_digit = first_digit[first_digit >= 1]
        
        # Frecuencias observadas
        observed = first_digit.value_counts().sort_index().to_dict()
        n = len(first_digit)
        
        # Calcular Chi-cuadrado
        obs_list = [observed.get(d, 0) for d in range(1, 10)]
        exp_list = [self.BENFORD_EXPECTED[d] * n for d in range(1, 10)]
        
        chi2, p_value = stats.chisquare(f_obs=obs_list, f_exp=exp_list)
        
        # Evaluar alerta
        alert = p_value < 0.01
        alert_level = "CRÍTICA" if p_value < 0.001 else "MODERADA" if p_value < 0.05 else "NINGUNA"
        
        result = {
            'method': 'Ley de Benford',
            'chi2': chi2,
            'p_value': p_value,
            'alert': alert,
            'alert_level': alert_level,
            'n_observations': n,
            'observed': observed
        }
        
        if alert:
            self.alerts.append(result)
        
        return result
    
    # =========================================================================
    # 2. ANÁLISIS DE ÚLTIMOS DÍGITOS
    # =========================================================================
    
    def analyze_last_digits(self, column: str = 'revenue') -> Dict[str, Any]:
        """
        Analiza la distribución de últimos dígitos.
        
        Args:
            column: Nombre de la columna a analizar
            
        Returns:
            Diccionario con resultados y alerta
        """
        data = self.ts_data[column].dropna()
        data = data[data > 0]
        
        if len(data) < 50:
            return {'status': 'Datos insuficientes', 'alert': False}
        
        # Extraer último dígito
        last_digit = data.astype(str).str.replace('.', '').str[-1]
        last_digit = last_digit[last_digit.str.isdigit()].astype(int)
        
        observed = last_digit.value_counts().sort_index().to_dict()
        n = len(last_digit)
        
        # Prueba Chi-cuadrado
        obs_list = [observed.get(d, 0) for d in range(10)]
        exp_list = [self.LAST_DIGIT_EXPECTED[d] * n for d in range(10)]
        
        chi2, p_value = stats.chisquare(f_obs=obs_list, f_exp=exp_list)
        
        # Análisis de terminaciones específicas
        termination_0_pct = observed.get(0, 0) / n
        termination_5_pct = observed.get(5, 0) / n
        termination_0_5_pct = termination_0_pct + termination_5_pct
        
        # Evaluar alertas
        alerts_triggered = []
        if termination_0_pct > self.LAST_DIGIT_THRESHOLDS['termination_0']:
            alerts_triggered.append(f"terminación '0' ({termination_0_pct:.1%})")
        if termination_0_5_pct > self.LAST_DIGIT_THRESHOLDS['termination_0_5']:
            alerts_triggered.append(f"terminaciones '0 o 5' ({termination_0_5_pct:.1%})")
        
        alert = p_value < 0.05 or len(alerts_triggered) > 0
        alert_level = "CRÍTICA" if p_value < 0.01 else "MODERADA" if alert else "NINGUNA"
        
        result = {
            'method': 'Análisis de últimos dígitos',
            'chi2': chi2,
            'p_value': p_value,
            'alert': alert,
            'alert_level': alert_level,
            'termination_0_pct': termination_0_pct,
            'termination_5_pct': termination_5_pct,
            'termination_0_5_pct': termination_0_5_pct,
            'specific_alerts': alerts_triggered,
            'n_observations': n,
            'observed': observed
        }
        
        if alert:
            self.alerts.append(result)
        
        return result
    
    # =========================================================================
    # 3. Z-SCORE (Outliers)
    # =========================================================================
    
    def analyze_zscore(self, column: str = 'revenue', threshold: float = 3.0) -> Dict[str, Any]:
        """
        Detecta outliers en series temporales usando Z-Score robusto.
        
        Args:
            column: Columna a analizar
            threshold: Umbral para considerar outlier (default: 3.0)
            
        Returns:
            Diccionario con resultados y alerta
        """
        data = self.ts_data[column].dropna()
        
        if len(data) < 5:
            return {'status': 'Datos insuficientes (mínimo 5 observaciones)', 
                    'alert': False}
        
        # Z-Score robusto (basado en mediana y MAD)
        median = data.median()
        mad = np.median(np.abs(data - median))
        
        if mad == 0:
            return {'status': 'Sin variabilidad en datos', 'alert': False}
        
        z_scores = 0.6745 * (data - median) / mad
        outliers = np.abs(z_scores) > threshold
        
        n_outliers = outliers.sum()
        alert = n_outliers > 0
        alert_level = "CRÍTICA" if n_outliers > 2 else "MODERADA" if n_outliers > 0 else "NINGUNA"
        
        # Identificar outliers
        outlier_points = data[outliers].to_dict() if n_outliers > 0 else {}
        
        result = {
            'method': 'Z-Score',
            'threshold': threshold,
            'n_outliers': n_outliers,
            'outlier_pct': n_outliers / len(data),
            'alert': alert,
            'alert_level': alert_level,
            'outliers': outlier_points,
            'z_scores': z_scores.to_dict(),
            'n_observations': len(data)
        }
        
        if alert:
            self.alerts.append(result)
        
        return result
    
    # =========================================================================
    # 4. M-SCORE DE BENEISH
    # =========================================================================
    
    def calculate_m_score(self) -> Dict[str, Any]:
        """
        Calcula el M-Score de Beneish para detectar manipulación de resultados.
        
        Returns:
            Diccionario con M-Score, componentes y alerta
        """
        d = self.cs_data
        
        # 1. DSRI (Days Sales in Receivables Index)
        dsri = (d.receivables_t / d.revenue_t) / (d.receivables_t1 / d.revenue_t1) if d.revenue_t1 != 0 else 1.0
        
        # 2. GMI (Gross Margin Index)
        gm_t = (d.revenue_t - d.cogs_t) / d.revenue_t if d.revenue_t != 0 else 0
        gm_t1 = (d.revenue_t1 - d.cogs_t1) / d.revenue_t1 if d.revenue_t1 != 0 else 0
        gmi = gm_t1 / gm_t if gm_t != 0 else 1.0
        
        # 3. AQI (Asset Quality Index)
        hard_t = d.current_assets_t + d.ppe_t + d.securities_t
        hard_t1 = d.current_assets_t1 + d.ppe_t1 + d.securities_t1
        aq_t = 1 - (hard_t / d.total_assets_t) if d.total_assets_t != 0 else 0
        aq_t1 = 1 - (hard_t1 / d.total_assets_t1) if d.total_assets_t1 != 0 else 0
        aqi = aq_t / aq_t1 if aq_t1 != 0 else 1.0
        
        # 4. SGI (Sales Growth Index)
        sgi = d.revenue_t / d.revenue_t1 if d.revenue_t1 != 0 else 1.0
        
        # 5. DEPI (Depreciation Index)
        dep_t = d.depreciation_t / (d.ppe_t + d.depreciation_t) if (d.ppe_t + d.depreciation_t) != 0 else 0
        dep_t1 = d.depreciation_t1 / (d.ppe_t1 + d.depreciation_t1) if (d.ppe_t1 + d.depreciation_t1) != 0 else 0
        depi = dep_t1 / dep_t if dep_t != 0 else 1.0
        
        # 6. SGAI (SGA Expenses Index)
        sgai = (d.sga_t / d.revenue_t) / (d.sga_t1 / d.revenue_t1) if d.revenue_t1 != 0 else 1.0
        
        # 7. LVGI (Leverage Index)
        lev_t = (d.current_liabilities_t + d.lt_debt_t) / d.total_assets_t if d.total_assets_t != 0 else 0
        lev_t1 = (d.current_liabilities_t1 + d.lt_debt_t1) / d.total_assets_t1 if d.total_assets_t1 != 0 else 0
        lvgi = lev_t / lev_t1 if lev_t1 != 0 else 1.0
        
        # 8. TATA (Total Accruals to Total Assets)
        tata = (d.net_income_t - d.ocf_t) / d.total_assets_t if d.total_assets_t != 0 else 0
        
        # Calcular M-Score
        m_score = (self.M_COEF['intercept'] +
                  self.M_COEF['DSRI'] * dsri +
                  self.M_COEF['GMI'] * gmi +
                  self.M_COEF['AQI'] * aqi +
                  self.M_COEF['SGI'] * sgi +
                  self.M_COEF['DEPI'] * depi +
                  self.M_COEF['SGAI'] * sgai +
                  self.M_COEF['LVGI'] * lvgi +
                  self.M_COEF['TATA'] * tata)
        
        # Evaluar alerta
        alert = m_score > self.M_THRESHOLD
        alert_level = "CRÍTICA" if m_score > -1.5 else "MODERADA" if alert else "NINGUNA"
        
        result = {
            'method': 'M-Score (Beneish)',
            'm_score': m_score,
            'threshold': self.M_THRESHOLD,
            'components': {
                'DSRI': dsri, 'GMI': gmi, 'AQI': aqi, 'SGI': sgi,
                'DEPI': depi, 'SGAI': sgai, 'LVGI': lvgi, 'TATA': tata
            },
            'alert': alert,
            'alert_level': alert_level
        }
        
        if alert:
            self.alerts.append(result)
        
        return result
    
    # =========================================================================
    # 5. ANÁLISIS DE CORRELACIONES
    # =========================================================================
    
    def analyze_correlations(self) -> Dict[str, Any]:
        """
        Analiza correlaciones clave en series temporales.
        
        Pares analizados:
        - Activos ↔ Pasivos
        - Ingresos ↔ Flujo de efectivo
        - Activos ↔ Ingresos
        - Ingresos ↔ Cuentas por cobrar
        
        Returns:
            Diccionario con resultados y alertas
        """
        df = self.ts_data
        
        # Definir pares a analizar
        pairs = [
            ('total_assets', 'total_liabilities', 'Activos vs Pasivos', 'strong'),
            ('revenue', 'operating_cash_flow', 'Ingresos vs Flujo de Efectivo', 'moderate'),
            ('total_assets', 'revenue', 'Activos vs Ingresos', 'strong'),
            ('revenue', 'receivables', 'Ingresos vs Cuentas por Cobrar', 'strong')
        ]
        
        results = []
        alerts_triggered = 0
        
        for var1, var2, label, expected in pairs:
            if var1 not in df.columns or var2 not in df.columns:
                continue
            
            data = df[[var1, var2]].dropna()
            
            if len(data) < 5:
                continue
            
            # Calcular correlación de Pearson
            r, p_value = stats.pearsonr(data[var1], data[var2])
            
            # Evaluar alerta según expectativa
            alert = False
            if expected == 'strong' and r < self.CORRELATION_THRESHOLDS['weak']:
                alert = True
            elif expected == 'moderate' and r < self.CORRELATION_THRESHOLDS['moderate']:
                alert = True
            elif r < 0:  # Correlación negativa donde se espera positiva
                alert = True
            
            if alert:
                alerts_triggered += 1
            
            results.append({
                'pair': label,
                'correlation': r,
                'p_value': p_value,
                'expected': expected,
                'alert': alert
            })
        
        alert = alerts_triggered > 0
        alert_level = "CRÍTICA" if alerts_triggered >= 2 else "MODERADA" if alert else "NINGUNA"
        
        result = {
            'method': 'Correlaciones',
            'pairs': results,
            'n_alerts': alerts_triggered,
            'alert': alert,
            'alert_level': alert_level
        }
        
        if alert:
            self.alerts.append(result)
        
        return result
    
    # =========================================================================
    # PUNTAJE CONSOLIDADO DE RIESGO
    # =========================================================================
    
    def compute_risk_score(self) -> Tuple[float, str]:
        """
        Calcula puntaje consolidado de riesgo basado en todas las alertas.
        
        Returns:
            Tuple con (puntaje, nivel_riesgo)
        """
        if not self.results:
            self.run_all_analyses()
        
        total_weighted_score = 0
        total_weight = 0
        
        method_results = {
            'benford': self.results.get('benford', {}),
            'last_digit': self.results.get('last_digit', {}),
            'zscore': self.results.get('zscore', {}),
            'mscore': self.results.get('mscore', {}),
            'correlations': self.results.get('correlations', {})
        }
        
        for method, result in method_results.items():
            weight = self.WEIGHTS.get(method, 0)
            if not result or result.get('alert') is None:
                continue
            
            alert_level = result.get('alert_level', 'NINGUNA')
            
            # Convertir nivel de alerta a puntaje
            if alert_level == 'CRÍTICA':
                score = 1.0
            elif alert_level == 'MODERADA':
                score = 0.5
            else:
                score = 0.0
            
            total_weighted_score += weight * score
            total_weight += weight
        
        if total_weight == 0:
            return 0.0, "SIN DATOS"
        
        risk_score = total_weighted_score / total_weight
        
        # Determinar nivel de riesgo
        if risk_score >= self.RISK_THRESHOLDS['critical']:
            risk_level = "🔴 CRÍTICO"
        elif risk_score >= self.RISK_THRESHOLDS['moderate']:
            risk_level = "🟡 MODERADO"
        elif risk_score >= self.RISK_THRESHOLDS['low']:
            risk_level = "🟠 BAJO"
        else:
            risk_level = "🟢 NORMAL"
        
        self.risk_score = risk_score
        self.risk_level = risk_level
        
        return risk_score, risk_level
    
    # =========================================================================
    # EJECUCIÓN COMPLETA
    # =========================================================================
    
    def run_all_analyses(self) -> Dict[str, Any]:
        """
        Ejecuta todos los análisis forenses.
        
        Returns:
            Diccionario con todos los resultados
        """
        self.results['benford'] = self.analyze_benford('revenue')
        self.results['last_digit'] = self.analyze_last_digits('revenue')
        self.results['zscore'] = self.analyze_zscore('revenue')
        self.results['mscore'] = self.calculate_m_score()
        self.results['correlations'] = self.analyze_correlations()
        
        self.compute_risk_score()
        
        return self.results
    
    # =========================================================================
    # DASHBOARD Y GRÁFICAS
    # =========================================================================
    
    def plot_benford_diagnostic(self) -> plt.Figure:
        """Genera gráfico de diagnóstico de la Ley de Benford."""
        result = self.results.get('benford', {})
        if not result or 'observed' not in result:
            return None
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        digits = range(1, 10)
        observed_pct = [result['observed'].get(d, 0) / result['n_observations'] * 100 for d in digits]
        expected_pct = [self.BENFORD_EXPECTED[d] * 100 for d in digits]
        
        x = np.arange(len(digits))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, observed_pct, width, label='Observado', color='steelblue')
        bars2 = ax.bar(x + width/2, expected_pct, width, label='Esperado (Benford)', color='coral', alpha=0.7)
        
        ax.set_xlabel('Primer Dígito', fontsize=11)
        ax.set_ylabel('Frecuencia (%)', fontsize=11)
        ax.set_title(f'Ley de Benford - {self.company_name}\np-valor = {result["p_value"]:.4f}', fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(digits)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Anotar alerta
        if result.get('alert'):
            ax.text(0.5, 0.95, 'ALERTA: Desviación significativa', 
                   transform=ax.transAxes, ha='center', fontsize=12,
                   bbox=dict(boxstyle='round', facecolor='red', alpha=0.3))
        
        plt.tight_layout()
        return fig
    
    def plot_last_digits_diagnostic(self) -> plt.Figure:
        """Genera gráfico de diagnóstico de últimos dígitos."""
        result = self.results.get('last_digit', {})
        if not result or 'observed' not in result:
            return None
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        digits = range(10)
        observed_pct = [result['observed'].get(d, 0) / result['n_observations'] * 100 for d in digits]
        expected_pct = [10] * 10  # Uniforme al 10%
        
        x = np.arange(len(digits))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, observed_pct, width, label='Observado', color='steelblue')
        bars2 = ax.bar(x + width/2, expected_pct, width, label='Esperado (Uniforme)', color='coral', alpha=0.7)
        
        # Resaltar dígitos 0 y 5
        for i, d in enumerate(digits):
            if d in [0, 5] and observed_pct[i] > expected_pct[i]:
                bars1[i].set_color('darkred')
        
        ax.set_xlabel('Último Dígito', fontsize=11)
        ax.set_ylabel('Frecuencia (%)', fontsize=11)
        ax.set_title(f'Análisis de Últimos Dígitos - {self.company_name}\np-valor = {result["p_value"]:.4f}', fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(digits)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Anotar alertas específicas
        if result.get('specific_alerts'):
            alert_text = ' | '.join(result['specific_alerts'])
            ax.text(0.5, 0.95, f'{alert_text}', transform=ax.transAxes, ha='center', fontsize=10,
                   bbox=dict(boxstyle='round', facecolor='orange', alpha=0.3))
        
        plt.tight_layout()
        return fig
    
    def plot_correlation_matrix(self) -> plt.Figure:
        """Genera matriz de correlación."""
        numeric_cols = self.ts_data.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) < 2:
            return None
        
        corr_matrix = self.ts_data[numeric_cols].corr()
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f',
                   cmap='RdBu_r', center=0, vmin=-1, vmax=1,
                   square=True, linewidths=0.5, ax=ax)
        
        ax.set_title(f'Matriz de Correlaciones - {self.company_name}', fontsize=12, fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        return fig
    
    def generate_dashboard(self) -> None:
        """Genera dashboard completo con todos los resultados."""
        
        # Asegurar que los análisis estén ejecutados
        if not self.results:
            self.run_all_analyses()
        
        # ======================================================================
        # ENCABEZADO
        # ======================================================================
        print("\n" + "="*90)
        print(f"DETECTOR INTEGRADO DE FRAUDE FINANCIERO")
        print(f"Empresa: {self.company_name}")
        print(f"Período: {self.ts_data['fecha'].min().strftime('%Y-%m')} a {self.ts_data['fecha'].max().strftime('%Y-%m')}")
        print(f"Observaciones: {len(self.ts_data)} períodos")
        print("="*90)
        
        # ======================================================================
        # PUNTAJE CONSOLIDADO DE RIESGO
        # ======================================================================
        print("\n PUNTAJE CONSOLIDADO DE RIESGO")
        print("-" * 50)
        print(f"  Puntaje: {self.risk_score:.2%}")
        print(f"  Nivel: {self.risk_level}")
        
        # ======================================================================
        # RESUMEN DE ALERTAS POR MÉTODO
        # ======================================================================
        print("\n ALERTAS POR MÉTODO")
        print("-" * 50)
        
        methods = [
            ('benford', 'Ley de Benford'),
            ('last_digit', 'Últimos dígitos'),
            ('zscore', 'Z-Score'),
            ('mscore', 'M-Score'),
            ('correlations', 'Correlaciones')
        ]
        
        for key, name in methods:
            result = self.results.get(key, {})
            alert = result.get('alert', False)
            level = result.get('alert_level', 'NINGUNA')
            
            icon = "🔴" if level == "CRÍTICA" else "🟡" if level == "MODERADA" else "✅" if not alert else "⚠️"
            print(f"  {icon} {name}: {level}")
        
        # ======================================================================
        # DETALLE DE ALERTAS
        # ======================================================================
        if self.alerts:
            print("\n DETALLE DE ALERTAS")
            print("-" * 50)
            for alert in self.alerts:
                method = alert.get('method', 'Método')
                level = alert.get('alert_level', '')
                print(f"\n  {method} ({level}):")
                
                if method == 'Ley de Benford':
                    print(f"    • p-valor = {alert['p_value']:.6f}")
                elif method == 'Análisis de últimos dígitos':
                    print(f"    • p-valor = {alert['p_value']:.6f}")
                    if alert.get('specific_alerts'):
                        print(f"    • Terminaciones anómalas: {', '.join(alert['specific_alerts'])}")
                elif method == 'Z-Score':
                    print(f"    • {alert['n_outliers']} outliers detectados ({alert['outlier_pct']:.1%})")
                elif method == 'M-Score (Beneish)':
                    print(f"    • M-Score = {alert['m_score']:.3f} (umbral: {alert['threshold']})")
                elif method == 'Correlaciones':
                    print(f"    • {alert['n_alerts']} correlaciones anómalas detectadas")
                    for pair in alert.get('pairs', []):
                        if pair.get('alert'):
                            print(f"      - {pair['pair']}: r = {pair['correlation']:.3f}")
        else:
            print("\n NO SE DETECTARON ALERTAS")
            print("-" * 50)
            print("  La empresa no presenta señales de alerta significativas según")
            print("  los 5 métodos forenses aplicados.")
        
        # ======================================================================
        # RECOMENDACIONES
        # ======================================================================
        print("\n  RECOMENDACIONES")
        print("-" * 50)
        
        if "CRÍTICO" in self.risk_level:
            print("**REVISIÓN FORENSE INMEDIATA**")
            print("  ------------------------------------------------------------------")
            print("  1. Realizar revisión documental sustantiva de transacciones sospechosas")
            print("  2. Solicitar confirmaciones externas de saldos críticos")
            print("  3. Ampliar procedimientos de auditoría en áreas identificadas")
            print("  4. Evaluar reporte ante unidad de cumplimiento o autoridades (UIF/SAT)")
        elif "MODERADO" in self.risk_level:
            print(" **AMPLIAR PROCEDIMIENTOS DE AUDITORÍA**")
            print("  ------------------------------------------------------------------")
            print("  1. Revisar documentación soporte de partidas con alertas")
            print("  2. Aplicar pruebas de detalle en transacciones seleccionadas")
            print("  3. Monitorear indicadores en períodos siguientes")
        elif "BAJO" in self.risk_level:
            print(" **MONITOREAR INDICADORES**")
            print("  ------------------------------------------------------------------")
            print("  1. Sin acciones inmediatas requeridas")
            print("  2. Continuar con procedimientos estándar de auditoría")
            print("  3. Recalcular en siguiente período para detectar cambios")
        else:
            print(" **CONTINUAR CON PROCEDIMIENTOS ESTÁNDAR**")
            print("  ------------------------------------------------------------------")
            print("  No se requieren procedimientos adicionales por riesgo de fraude.")
        
        # ======================================================================
        # GRÁFICAS
        # ======================================================================
        print("\n GENERANDO GRÁFICAS...")
        
        fig1 = self.plot_benford_diagnostic()
        if fig1:
            plt.show()
        
        fig2 = self.plot_last_digits_diagnostic()
        if fig2:
            plt.show()
        
        fig3 = self.plot_correlation_matrix()
        if fig3:
            plt.show()
        
        # Serie temporal de ingresos con outliers
        fig4, ax = plt.subplots(figsize=(12, 6))
        ax.plot(self.ts_data['fecha'], self.ts_data['revenue'], 'o-', color='steelblue', linewidth=2, markersize=8)
        ax.set_xlabel('Fecha', fontsize=11)
        ax.set_ylabel('Ingresos', fontsize=11)
        ax.set_title(f'Serie Temporal de Ingresos - {self.company_name}', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        # Resaltar outliers si existen
        zscore_result = self.results.get('zscore', {})
        if zscore_result.get('outliers'):
            outlier_dates = [self.ts_data.loc[self.ts_data['revenue'] == val, 'fecha'].iloc[0] 
                           for val in zscore_result['outliers'].values()]
            outlier_values = list(zscore_result['outliers'].values())
            ax.scatter(outlier_dates, outlier_values, color='red', s=150, zorder=5, 
                      label=f'Outliers (Z > {zscore_result["threshold"]})')
            ax.legend()
        
        plt.tight_layout()
        plt.show()
        
        print("\n" + "="*90)
        print("FIN DEL ANÁLISIS")
        print("="*90)


# ================================================================================
# CASO DE ESTUDIO: EMPRESA CON SEÑALES DE FRAUDE
# ================================================================================

def generate_case_study() -> Tuple[pd.DataFrame, SimpleNamespace, str]:
    """
    Genera datos para caso de estudio basado en el fraude de Satyam Computer Services.
    
    Returns:
        Tuple con (time_series_data, cross_sectional_data, company_name)
    """
    np.random.seed(42)
    
    # Series temporales (16 trimestres, 4 años)
    n_periods = 16
    dates = pd.date_range('2020-01-01', periods=n_periods, freq='QE')
    
    # Ingresos con crecimiento normal y luego un salto manipulado
    revenue = np.linspace(80, 120, n_periods) + np.random.normal(0, 5, n_periods)
    revenue[10:] = revenue[10:] + 40  # Salto anómalo en período 11
    
    # Activos correlacionados con ingresos (pero con baja correlación)
    total_assets = np.linspace(100, 300, n_periods) + np.random.normal(0, 8, n_periods)
    
    # Pasivos no crecen al mismo ritmo (manipulación)
    total_liabilities = np.linspace(50, 80, n_periods) + np.random.normal(0, 5, n_periods)
    
    # Cuentas por cobrar infladas
    receivables = revenue * 0.45 + np.random.normal(0, 5, n_periods)
    
    # Flujo de efectivo no sigue a los ingresos (señal de alerta)
    operating_cash_flow = revenue * 0.05 + np.random.normal(0, 8, n_periods)
    
    ts_data = pd.DataFrame({
        'fecha': dates,
        'total_assets': np.round(total_assets, 0),
        'total_liabilities': np.round(total_liabilities, 0),
        'revenue': np.round(revenue, 0),
        'receivables': np.round(receivables, 0),
        'operating_cash_flow': np.round(operating_cash_flow, 0)
    })
    
    # Datos transversales para M-Score (año actual vs anterior)
    # Usando SimpleNamespace en lugar de dataclass
    cs_data = SimpleNamespace(
        revenue_t=float(ts_data['revenue'].iloc[-1]),
        receivables_t=float(ts_data['receivables'].iloc[-1]),
        cogs_t=float(ts_data['revenue'].iloc[-1] * 0.65),
        current_assets_t=float(ts_data['total_assets'].iloc[-1] * 0.4),
        ppe_t=float(ts_data['total_assets'].iloc[-1] * 0.3),
        securities_t=float(ts_data['total_assets'].iloc[-1] * 0.05),
        total_assets_t=float(ts_data['total_assets'].iloc[-1]),
        depreciation_t=float(ts_data['total_assets'].iloc[-1] * 0.05),
        sga_t=float(ts_data['revenue'].iloc[-1] * 0.22),
        current_liabilities_t=float(ts_data['total_liabilities'].iloc[-1] * 0.6),
        lt_debt_t=float(ts_data['total_liabilities'].iloc[-1] * 0.4),
        net_income_t=float(ts_data['revenue'].iloc[-1] * 0.12),
        ocf_t=float(ts_data['operating_cash_flow'].iloc[-1]),
        total_liabilities_t=float(ts_data['total_liabilities'].iloc[-1]),
        
        revenue_t1=float(ts_data['revenue'].iloc[-2]),
        receivables_t1=float(ts_data['receivables'].iloc[-2]),
        cogs_t1=float(ts_data['revenue'].iloc[-2] * 0.65),
        current_assets_t1=float(ts_data['total_assets'].iloc[-2] * 0.4),
        ppe_t1=float(ts_data['total_assets'].iloc[-2] * 0.3),
        securities_t1=float(ts_data['total_assets'].iloc[-2] * 0.05),
        total_assets_t1=float(ts_data['total_assets'].iloc[-2]),
        depreciation_t1=float(ts_data['total_assets'].iloc[-2] * 0.05),
        sga_t1=float(ts_data['revenue'].iloc[-2] * 0.22),
        current_liabilities_t1=float(ts_data['total_liabilities'].iloc[-2] * 0.6),
        lt_debt_t1=float(ts_data['total_liabilities'].iloc[-2] * 0.4),
        net_income_t1=float(ts_data['revenue'].iloc[-2] * 0.12),
        ocf_t1=float(ts_data['operating_cash_flow'].iloc[-2]),
        total_liabilities_t1=float(ts_data['total_liabilities'].iloc[-2])
    )
    
    return ts_data, cs_data, "Caso de Estudio: Corporación XYZ (Satyam-style)"


# ================================================================================
# EJECUCIÓN PRINCIPAL
# ================================================================================

def main():
    """Función principal que ejecuta el detector con caso de estudio."""
    
    print("="*90)
    print("DETECTOR INTEGRADO DE FRAUDE FINANCIERO")
    print("Métodos: Ley de Benford | Últimos dígitos | Z-Score | M-Score | Correlaciones")
    print("="*90)
    
    # Generar caso de estudio
    print("\n GENERANDO CASO DE ESTUDIO...")
    ts_data, cs_data, company_name = generate_case_study()
    
    print(f"   Empresa: {company_name}")
    print(f"   Período: {ts_data['fecha'].min().strftime('%Y-%m')} a {ts_data['fecha'].max().strftime('%Y-%m')}")
    print(f"   Trimestres: {len(ts_data)}")
    
    # Inicializar detector
    detector = FraudDetector(
        time_series_data=ts_data,
        cross_sectional_data=cs_data,
        company_name=company_name
    )
    
    # Ejecutar análisis
    detector.run_all_analyses()
    
    # Generar dashboard
    detector.generate_dashboard()
    
    return detector


if __name__ == "__main__":
    results = main()