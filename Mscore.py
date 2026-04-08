"""
================================================================================
M-SCORE DE BENEISH - DETECTOR DE MANIPULACIÓN DE RESULTADOS
================================================================================
Módulo: beneish_m_score.py
Autor: Auditoría Forense
Descripción: Implementa el modelo Beneish M-Score para detectar manipulación
             de estados financieros según Beneish (1999). Incluye dashboard
             interactivo y generación de alertas.
             
Referencia: Beneish, M.D. (1999). "The Detection of Earnings Manipulation."
            Financial Analysts Journal, 55(5), 24-36.
================================================================================
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore')


@dataclass
class FinancialData:
    """Estructura de datos para los estados financieros."""
    # Período actual (año t)
    revenue_t: float
    receivables_t: float
    cogs_t: float
    current_assets_t: float
    ppe_t: float
    securities_t: float
    total_assets_t: float
    depreciation_t: float
    sga_t: float
    current_liabilities_t: float
    lt_debt_t: float
    net_income_t: float
    ocf_t: float  # Operating Cash Flow
    
    # Período anterior (año t-1)
    revenue_t1: float
    receivables_t1: float
    cogs_t1: float
    current_assets_t1: float
    ppe_t1: float
    securities_t1: float
    total_assets_t1: float
    depreciation_t1: float
    sga_t1: float
    current_liabilities_t1: float
    lt_debt_t1: float
    net_income_t1: float
    ocf_t1: float


class BeneishMScore:
    """
    Calcula el M-Score de Beneish para detección de manipulación financiera.
    
    El modelo utiliza 8 ratios ponderados con coeficientes derivados de
    análisis probit sobre empresas manipuladoras vs. no manipuladoras.
    """
    
    # Coeficientes del modelo (Beneish, 1999)
    COEF_DSRI = 0.920
    COEF_GMI = 0.528
    COEF_AQI = 0.404
    COEF_SGI = 0.892
    COEF_DEPI = 0.115
    COEF_SGAI = -0.172
    COEF_LVGI = -0.327
    COEF_TATA = 4.679
    INTERCEPT = -4.840
    
    # Umbrales de clasificación
    THRESHOLD_MANIPULATOR = -2.22  # > -2.22 indica probable manipulación
    THRESHOLD_WARNING = -2.50       # Rango de advertencia
    
    def __init__(self, data: FinancialData, company_name: str = "Empresa Analizada"):
        """
        Inicializa el calculador con los datos financieros.
        
        Args:
            data: Objeto FinancialData con datos de año actual y anterior
            company_name: Nombre de la empresa para el reporte
        """
        self.data = data
        self.company_name = company_name
        self.variables: Dict[str, float] = {}
        self.m_score: Optional[float] = None
        
    def calculate_dsri(self) -> float:
        """
        Days Sales in Receivables Index (DSRI)
        
        Mide si las cuentas por cobrar crecen más rápido que las ventas.
        Valores > 1 indican posible inflación de ingresos.
        """
        try:
            ratio_t = self.data.receivables_t / self.data.revenue_t
            ratio_t1 = self.data.receivables_t1 / self.data.revenue_t1
            return ratio_t / ratio_t1 if ratio_t1 != 0 else 1.0
        except ZeroDivisionError:
            return 1.0
    
    def calculate_gmi(self) -> float:
        """
        Gross Margin Index (GMI)
        
        Mide el deterioro del margen bruto. GMI > 1 indica márgenes en caída,
        lo cual crea incentivos para manipular resultados.
        """
        try:
            gm_t = (self.data.revenue_t - self.data.cogs_t) / self.data.revenue_t
            gm_t1 = (self.data.revenue_t1 - self.data.cogs_t1) / self.data.revenue_t1
            return gm_t1 / gm_t if gm_t != 0 else 1.0
        except ZeroDivisionError:
            return 1.0
    
    def calculate_aqi(self) -> float:
        """
        Asset Quality Index (AQI)
        
        Mide la proporción de activos "blandos" (intangibles, activos diferidos)
        donde es más fácil ocultar gastos capitalizados. AQI > 1 es señal de alerta.
        """
        try:
            # Activos duros (hard assets) = Activo circulante + PPE + Valores negociables
            hard_assets_t = (self.data.current_assets_t + self.data.ppe_t + 
                           self.data.securities_t)
            hard_assets_t1 = (self.data.current_assets_t1 + self.data.ppe_t1 + 
                            self.data.securities_t1)
            
            # Calidad de activos = 1 - (activos duros / activo total)
            aq_t = 1 - (hard_assets_t / self.data.total_assets_t)
            aq_t1 = 1 - (hard_assets_t1 / self.data.total_assets_t1)
            
            return aq_t / aq_t1 if aq_t1 != 0 else 1.0
        except ZeroDivisionError:
            return 1.0
    
    def calculate_sgi(self) -> float:
        """
        Sales Growth Index (SGI)
        
        Mide el crecimiento de ventas. Crecimiento acelerado crea presión
        para mantener expectativas del mercado.
        """
        try:
            return self.data.revenue_t / self.data.revenue_t1
        except ZeroDivisionError:
            return 1.0
    
    def calculate_depi(self) -> float:
        """
        Depreciation Index (DEPI)
        
        Mide cambios en la tasa de depreciación. DEPI > 1 indica depreciación
        más lenta, lo cual infla artificialmente las ganancias.
        """
        try:
            dep_rate_t = self.data.depreciation_t / (self.data.ppe_t + self.data.depreciation_t)
            dep_rate_t1 = self.data.depreciation_t1 / (self.data.ppe_t1 + self.data.depreciation_t1)
            return dep_rate_t1 / dep_rate_t if dep_rate_t != 0 else 1.0
        except ZeroDivisionError:
            return 1.0
    
    def calculate_sgai(self) -> float:
        """
        SGA Expenses Index (SGAI)
        
        Mide cambios en gastos administrativos y de ventas relativos a ventas.
        """
        try:
            ratio_t = self.data.sga_t / self.data.revenue_t
            ratio_t1 = self.data.sga_t1 / self.data.revenue_t1
            return ratio_t / ratio_t1 if ratio_t1 != 0 else 1.0
        except ZeroDivisionError:
            return 1.0
    
    def calculate_lvgi(self) -> float:
        """
        Leverage Index (LVGI)
        
        Mide cambios en el apalancamiento. LVGI > 1 indica mayor deuda,
        lo que aumenta riesgo de incumplir covenants.
        """
        try:
            lev_t = ((self.data.current_liabilities_t + self.data.lt_debt_t) / 
                    self.data.total_assets_t)
            lev_t1 = ((self.data.current_liabilities_t1 + self.data.lt_debt_t1) / 
                     self.data.total_assets_t1)
            return lev_t / lev_t1 if lev_t1 != 0 else 1.0
        except ZeroDivisionError:
            return 1.0
    
    def calculate_tata(self) -> float:
        """
        Total Accruals to Total Assets (TATA)
        
        El predictor MÁS PODEROSO del modelo (coeficiente 4.679).
        Mide la diferencia entre ganancias contables y flujo de efectivo real.
        Valores altos indican que las ganancias no se están convirtiendo en efectivo.
        """
        try:
            total_accruals = self.data.net_income_t - self.data.ocf_t
            return total_accruals / self.data.total_assets_t
        except ZeroDivisionError:
            return 0.0
    
    def calculate_all_variables(self) -> Dict[str, float]:
        """Calcula todos los 8 componentes del M-Score."""
        self.variables = {
            'DSRI': self.calculate_dsri(),
            'GMI': self.calculate_gmi(),
            'AQI': self.calculate_aqi(),
            'SGI': self.calculate_sgi(),
            'DEPI': self.calculate_depi(),
            'SGAI': self.calculate_sgai(),
            'LVGI': self.calculate_lvgi(),
            'TATA': self.calculate_tata()
        }
        return self.variables
    
    def compute_m_score(self) -> float:
        """Calcula el M-Score final aplicando los coeficientes ponderados."""
        if not self.variables:
            self.calculate_all_variables()
        
        self.m_score = (
            self.INTERCEPT +
            self.COEF_DSRI * self.variables['DSRI'] +
            self.COEF_GMI * self.variables['GMI'] +
            self.COEF_AQI * self.variables['AQI'] +
            self.COEF_SGI * self.variables['SGI'] +
            self.COEF_DEPI * self.variables['DEPI'] +
            self.COEF_SGAI * self.variables['SGAI'] +
            self.COEF_LVGI * self.variables['LVGI'] +
            self.COEF_TATA * self.variables['TATA']
        )
        return self.m_score
    
    def get_classification(self) -> Dict[str, Any]:
        """
        Clasifica la empresa según el M-Score.
        
        Returns:
            Diccionario con clasificación, nivel de riesgo y recomendación
        """
        if self.m_score is None:
            self.compute_m_score()
        
        if self.m_score > self.THRESHOLD_MANIPULATOR:
            return {
                'status': '🔴 ALTA PROBABILIDAD DE MANIPULACIÓN',
                'risk_level': 'CRÍTICO',
                'recommendation': ('Revisión forense inmediata. '
                                  'Solicitar documentación soporte de transacciones. '
                                  'Ampliar procedimientos sustantivos.'),
                'color': 'red'
            }
        elif self.m_score > self.THRESHOLD_WARNING:
            return {
                'status': '⚠️ ZONA DE ADVERTENCIA',
                'risk_level': 'MODERADO',
                'recommendation': ('Monitorear indicadores clave. '
                                  'Revisar partidas con mayor contribución al M-Score.'),
                'color': 'yellow'
            }
        else:
            return {
                'status': '✅ BAJA PROBABILIDAD DE MANIPULACIÓN',
                'risk_level': 'BAJO',
                'recommendation': ('Estados financieros probablemente confiables. '
                                  'Continuar con procedimientos de auditoría estándar.'),
                'color': 'green'
            }
    
    def generate_dashboard(self) -> None:
        """Genera un dashboard completo con todos los resultados del análisis."""
        if self.m_score is None:
            self.compute_m_score()
        
        classification = self.get_classification()
        
        # ======================================================================
        # ENCABEZADO DEL DASHBOARD
        # ======================================================================
        print("\n" + "="*80)
        print(f"🔍 ANÁLISIS FORENSE: M-SCORE DE BENEISH")
        print(f"📊 Empresa: {self.company_name}")
        print("="*80)
        
        # ======================================================================
        # RESUMEN EJECUTIVO
        # ======================================================================
        print("\n📋 RESUMEN EJECUTIVO")
        print("-" * 50)
        print(f" M")