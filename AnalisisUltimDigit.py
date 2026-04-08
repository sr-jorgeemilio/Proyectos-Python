"""
================================================================================
ANÁLISIS DE ÚLTIMOS DÍGITOS - DETECCIÓN DE FRAUDE FINANCIERO
================================================================================
Módulo: terminal_digit_analysis.py
Autor: Auditoría Forense - Ley de Benford
Descripción: Implementa el análisis estadístico de últimos dígitos para detectar
             patrones de redondeo artificial, evasión de umbrales y manipulación
             de datos financieros según los estándares de la ACFE, NIA 520 y
             lineamientos de la UIF.
================================================================================
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class TerminalDigitAnalyzer:
       
    # Umbrales de alerta según estándares forenses
    UMBRAL_TERMINACION_0 = 0.12      # 12% - ACFE/Nigrini
    UMBRAL_TERMINACION_0_5 = 0.25     # 25% - ACFE/Nigrini
    UMBRAL_TERMINACION_00 = 0.10      # 10% - Estándar forense
    UMBRAL_TERMINACION_50 = 0.12      # 12% - Estándar forense
    
    # Distribución teórica esperada para el segundo dígito (Nigrini)
    ESPERADO_SEGUNDO_DIGITO = {
        0: 0.1197, 1: 0.1139, 2: 0.1088, 3: 0.1043, 4: 0.1003,
        5: 0.0967, 6: 0.0934, 7: 0.0904, 8: 0.0876, 9: 0.0850
    }
    
    # Distribución teórica para el último dígito (uniforme)
    ESPERADO_ULTIMO_DIGITO = {i: 0.10 for i in range(10)}
    
    def __init__(self, data, monto_column, identificador_column=None):
        
        self.data = data.copy()
        self.monto_column = monto_column
        self.identificador_column = identificador_column
        self.resultados = {}
        self.alertas = []
        
        # Validaciones iniciales
        self._validar_datos()
        
    def _validar_datos(self):
        
        if self.monto_column not in self.data.columns:
            raise ValueError(f"La columna '{self.monto_column}' no existe en los datos.")
        
        # Eliminar valores nulos y negativos (se analizan valores absolutos)
        self.data = self.data.dropna(subset=[self.monto_column])
        self.data['monto_abs'] = self.data[self.monto_column].abs()
        
        # Filtrar valores cero (no aportan información al análisis de dígitos)
        self.data = self.data[self.data['monto_abs'] > 0]
        
        if len(self.data) < 100:
            self.alertas.append("⚠️ ADVERTENCIA: Muestra pequeña (<100 observaciones). "
                                "Los resultados pueden no ser estadísticamente confiables.")
    
    def _extraer_digitos(self):
        """Extrae los dígitos relevantes de cada monto."""
        # Convertir a string para extraer dígitos
        self.data['monto_str'] = self.data['monto_abs'].astype(str).str.replace('.', '')
        
        # Último dígito (unidades)
        self.data['ultimo_digito'] = self.data['monto_str'].str[-1].astype(int)
        
        # Segundo dígito (decenas) - para números con al menos 2 dígitos
        self.data['segundo_digito'] = self.data['monto_str'].str[-2]
        self.data['segundo_digito'] = pd.to_numeric(self.data['segundo_digito'], errors='coerce')
        
        # Últimos dos dígitos (para análisis de "00", "50", etc.)
        self.data['ultimos_dos'] = self.data['monto_str'].str[-2:].astype(int)
        
        # Extraer si termina en 0 o 5
        self.data['termina_en_0'] = (self.data['ultimo_digito'] == 0).astype(int)
        self.data['termina_en_5'] = (self.data['ultimo_digito'] == 5).astype(int)
        self.data['termina_en_0_o_5'] = ((self.data['ultimo_digito'] == 0) | 
                                          (self.data['ultimo_digito'] == 5)).astype(int)
        
        # Extraer terminaciones específicas
        self.data['termina_en_00'] = (self.data['ultimos_dos'] == 0).astype(int)
        self.data['termina_en_50'] = (self.data['ultimos_dos'] == 50).astype(int)
    
    def _prueba_chi_cuadrado(self, observado, esperado, nombre_prueba):
        # Asegurar que ambos diccionarios tienen las mismas claves
        claves = sorted(set(observado.keys()) | set(esperado.keys()))
        obs = []
        esp = []
        # Primero, recolectar todas las observaciones
        for k in claves:
            obs.append(observado.get(k, 0))
            total_obs = sum(obs)
        # Calcular los esperados usando el total_obs correcto
        for k in claves:
            esp_proporcion = esperado.get(k, 0)
            esp.append(esp_proporcion * total_obs)
    
        # Normalizar para garantizar que la suma de esperados sea exactamente igual a total_obs
        total_esp = sum(esp)
        if abs(total_esp - total_obs) > 1e-10:
            factor = total_obs / total_esp
            esp = [e * factor for e in esp]
    
        # Ejecutar la prueba
        chi2, p_valor = stats.chisquare(f_obs=obs, f_exp=esp)
    
        # Determinar significancia
        if p_valor < 0.01:
            significancia = "ALTAMENTE SIGNIFICATIVA (p < 0.01)"
            alerta = True
        elif p_valor < 0.05:
            significancia = "SIGNIFICATIVA (p < 0.05)"
            alerta = True
        else:
            significancia = "NO SIGNIFICATIVA (p ≥ 0.05)"
            alerta = False
    
        return {
            'chi2': chi2,
            'p_valor': p_valor,
            'grados_libertad': len(claves) - 1,
            'significancia': significancia,
            'alerta': alerta
        }
    
    def analizar_ultimo_digito(self):
        
        print("\n" + "="*70)
        print("ANÁLISIS DE ÚLTIMO DÍGITO (UNIDADES)")
        print("="*70)
        
        # Frecuencias observadas
        obs = self.data['ultimo_digito'].value_counts().sort_index().to_dict()
        n = len(self.data)
        
        print(f"\n📊 Distribución observada (n = {n}):")
        print("-" * 50)
        for d in range(10):
            obs_count = obs.get(d, 0)
            obs_pct = (obs_count / n) * 100
            esp_pct = self.ESPERADO_ULTIMO_DIGITO[d] * 100
            print(f"Dígito {d}: {obs_count:6d} ({obs_pct:5.2f}%) | Esperado: {esp_pct:5.2f}%")
        
        # Prueba Chi-cuadrado
        resultado_chi2 = self._prueba_chi_cuadrado(
            obs, 
            self.ESPERADO_ULTIMO_DIGITO, 
            "Último dígito"
        )
        
        print(f"\n📈 Prueba Chi-cuadrado:")
        print(f"   χ² = {resultado_chi2['chi2']:.4f}")
        print(f"   gl = {resultado_chi2['grados_libertad']}")
        print(f"   p-valor = {resultado_chi2['p_valor']:.6f}")
        print(f"   Significancia: {resultado_chi2['significancia']}")
        
        # Análisis de terminaciones específicas
        term_0_pct = (self.data['termina_en_0'].sum() / n) * 100
        term_5_pct = (self.data['termina_en_5'].sum() / n) * 100
        term_0_5_pct = (self.data['termina_en_0_o_5'].sum() / n) * 100
        
        print(f"\n🎯 Análisis de terminaciones críticas:")
        print(f"   Terminación '0': {term_0_pct:.2f}% (Umbral alerta: {self.UMBRAL_TERMINACION_0*100}%)")
        print(f"   Terminación '5': {term_5_pct:.2f}%")
        print(f"   Terminaciones '0' o '5': {term_0_5_pct:.2f}% (Umbral alerta: {self.UMBRAL_TERMINACION_0_5*100}%)")
        
        # Generar alertas específicas
        alertas_ultimo = []
        if term_0_pct / 100 > self.UMBRAL_TERMINACION_0:
            alertas_ultimo.append(f"🔴 ALERTA: {term_0_pct:.2f}% de terminaciones en '0' excede el umbral del {self.UMBRAL_TERMINACION_0*100}%")
        
        if term_0_5_pct / 100 > self.UMBRAL_TERMINACION_0_5:
            alertas_ultimo.append(f"🔴 ALERTA: {term_0_5_pct:.2f}% de terminaciones en '0' o '5' excede el umbral del {self.UMBRAL_TERMINACION_0_5*100}%")
        
        if resultado_chi2['alerta']:
            alertas_ultimo.append(f"🔴 ALERTA: Chi-cuadrado {resultado_chi2['significancia']} indica desviación en la distribución")
        
        self.resultados['ultimo_digito'] = {
            'observado': obs,
            'chi2': resultado_chi2,
            'terminacion_0_pct': term_0_pct / 100,
            'terminacion_5_pct': term_5_pct / 100,
            'terminacion_0_5_pct': term_0_5_pct / 100,
            'alertas': alertas_ultimo
        }
        
        return resultado_chi2
    
    def analizar_segundo_digito(self):
        
        print("\n" + "="*70)
        print("ANÁLISIS DE SEGUNDO DÍGITO (DECENAS)")
        print("="*70)
        
        # Filtrar valores con al menos 2 dígitos
        datos_con_dos = self.data.dropna(subset=['segundo_digito'])
        n = len(datos_con_dos)
        
        if n == 0:
            print("⚠️ No hay suficientes números con al menos 2 dígitos para este análisis.")
            return None
        
        # Frecuencias observadas
        obs = datos_con_dos['segundo_digito'].value_counts().sort_index().to_dict()
        
        print(f"\n📊 Distribución observada (n = {n}):")
        print("-" * 50)
        for d in range(10):
            obs_count = obs.get(d, 0)
            obs_pct = (obs_count / n) * 100
            esp_pct = self.ESPERADO_SEGUNDO_DIGITO[d] * 100
            print(f"Dígito {d}: {obs_count:6d} ({obs_pct:5.2f}%) | Esperado: {esp_pct:5.2f}%")
        
        # Prueba Chi-cuadrado
        resultado_chi2 = self._prueba_chi_cuadrado(
            obs, 
            self.ESPERADO_SEGUNDO_DIGITO, 
            "Segundo dígito"
        )
        
        print(f"\n📈 Prueba Chi-cuadrado:")
        print(f"   χ² = {resultado_chi2['chi2']:.4f}")
        print(f"   gl = {resultado_chi2['grados_libertad']}")
        print(f"   p-valor = {resultado_chi2['p_valor']:.6f}")
        print(f"   Significancia: {resultado_chi2['significancia']}")
        
        self.resultados['segundo_digito'] = {
            'observado': obs,
            'chi2': resultado_chi2,
            'n_muestras': n,
            'alertas': ["🔴 ALERTA: Chi-cuadrado significativo" if resultado_chi2['alerta'] else None]
        }
        
        return resultado_chi2
    
    def analizar_terminaciones_especificas(self):
        
        print("\n" + "="*70)
        print("ANÁLISIS DE TERMINACIONES ESPECÍFICAS (ALTO RIESGO)")
        print("="*70)
        
        n = len(self.data)
        
        term_00_count = self.data['termina_en_00'].sum()
        term_50_count = self.data['termina_en_50'].sum()
        term_00_pct = (term_00_count / n) * 100
        term_50_pct = (term_50_count / n) * 100
        
        print(f"\n📊 Terminaciones de alto riesgo (n = {n}):")
        print("-" * 50)
        print(f"Terminación '00': {term_00_count:6d} ({term_00_pct:.2f}%) | Umbral: {self.UMBRAL_TERMINACION_00*100}%")
        print(f"Terminación '50': {term_50_count:6d} ({term_50_pct:.2f}%) | Umbral: {self.UMBRAL_TERMINACION_50*100}%")
        
        alertas = []
        if term_00_pct / 100 > self.UMBRAL_TERMINACION_00:
            alertas.append(f"🔴 ALERTA CRÍTICA: {term_00_pct:.2f}% de terminaciones en '00' excede el umbral del {self.UMBRAL_TERMINACION_00*100}%")
        
        if term_50_pct / 100 > self.UMBRAL_TERMINACION_50:
            alertas.append(f"🔴 ALERTA: {term_50_pct:.2f}% de terminaciones en '50' excede el umbral del {self.UMBRAL_TERMINACION_50*100}%")
        
        self.resultados['terminaciones_especificas'] = {
            'terminacion_00_pct': term_00_pct / 100,
            'terminacion_50_pct': term_50_pct / 100,
            'alertas': alertas
        }
        
        return alertas
    
    def generar_reporte_final(self):
        
        print("\n" + "="*70)
        print("REPORTE FINAL DE ANÁLISIS FORENSE")
        print("="*70)
        
        # Recopilar todas las alertas
        todas_alertas = []
        
        if 'ultimo_digito' in self.resultados:
            todas_alertas.extend(self.resultados['ultimo_digito']['alertas'])
        
        if 'segundo_digito' in self.resultados and self.resultados['segundo_digito'].get('alertas'):
            todas_alertas.extend([a for a in self.resultados['segundo_digito']['alertas'] if a])
        
        if 'terminaciones_especificas' in self.resultados:
            todas_alertas.extend(self.resultados['terminaciones_especificas']['alertas'])
        
        # Evaluar nivel de riesgo
        alertas_criticas = [a for a in todas_alertas if "ALERTA CRÍTICA" in a or "ALTAMENTE SIGNIFICATIVA" in a]
        
        print("\n📋 RESUMEN DE ALERTAS:")
        print("-" * 50)
        
        if todas_alertas:
            for alerta in todas_alertas:
                print(f"  {alerta}")
        else:
            print("  ✅ No se detectaron alertas significativas.")
        
        print("\n🎯 CONCLUSIONES:")
        print("-" * 50)
        
        # Determinación de nivel de riesgo y recomendaciones
        if alertas_criticas or any(
            self.resultados.get('ultimo_digito', {}).get('chi2', {}).get('p_valor', 1) < 0.01
        ):
            print("\n  🚨 **ALERTA DE ALTA PROBABILIDAD DE MANIPULACIÓN (p-valor < 0.01)**")
            print("  ------------------------------------------------------------------")
            print("  Las desviaciones estadísticas detectadas son altamente significativas.")
            print("  Este patrón es consistente con:")
            print("  • Redondeo artificial de montos")
            print("  • Evasión de umbrales de control interno")
            print("  • Posible manipulación deliberada de datos financieros")
            print("\n  📌 **RECOMENDACIONES INMEDIATAS:**")
            print("  1. REALIZAR REVISIÓN ESTADÍSTICA COMPLEMENTARIA:")
            print("     - Aplicar análisis de primer dígito (Ley de Benford)")
            print("     - Realizar prueba de duplicados y coincidencias exactas")
            print("     - Calcular estadístico Z por dígito para identificar patrones específicos")
            print("  2. REALIZAR REVISIÓN DOCUMENTAL SUSTANTIVA:")
            print("     - Seleccionar muestra de transacciones con terminaciones sospechosas")
            print("     - Verificar documentación soporte (facturas, contratos, autorizaciones)")
            print("     - Entrevistar a personal involucrado en el registro")
            print("  3. DOCUMENTAR HALLAZGOS:")
            print("     - Preparar papeles de trabajo con evidencia estadística")
            print("     - Reportar a la unidad de auditoría interna o cumplimiento")
            print("     - Considerar reporte ante autoridades (UIF/SAT) según corresponda")
            
        elif any(
            self.resultados.get('ultimo_digito', {}).get('chi2', {}).get('p_valor', 1) < 0.05
        ) or todas_alertas:
            print("\n  ⚠️ **SEÑALES DE ALERTA DETECTADAS (p-valor < 0.05)**")
            print("  ----------------------------------------------------")
            print("  Se han detectado desviaciones estadísticas significativas que justifican")
            print("  procedimientos de auditoría ampliados.")
            print("\n  📌 **RECOMENDACIONES:**")
            print("  1. Realizar revisión estadística complementaria (análisis de primer dígito)")
            print("  2. Ampliar procedimientos sustantivos en áreas con mayor concentración")
            print("  3. Mantener documentación de alertas para revisiones futuras")
            
        else:
            print("\n  ✅ **SIN ALERTAS SIGNIFICATIVAS**")
            print("  ---------------------------------")
            print("  La distribución de dígitos es consistente con lo esperado en datos")
            print("  financieros genuinos. No se requieren procedimientos adicionales.")
        
        print("\n" + "="*70)
        print("FIN DEL ANÁLISIS")
        print("="*70)
        
        return todas_alertas


# ================================================================================
# EJEMPLO DE USO CON DATOS DE ENTRADA
# ================================================================================

def generar_datos_ejemplo(tipo="real", n=500):
    
    np.random.seed(42)
    
    if tipo == "real":
        # Datos con distribución natural (sin manipulación)
        # Los montos siguen una distribución log-normal con terminaciones aleatorias
        montos = np.random.lognormal(mean=10, sigma=2, size=n)
        # Añadir aleatoriedad en los últimos dígitos
        montos = montos + np.random.uniform(0, 0.99, size=n)
        tipo_desc = "DATOS REALES (SIN MANIPULACIÓN)"
    else:
        # Datos manipulados: redondeo artificial a 0 y 5
        montos = np.random.lognormal(mean=10, sigma=2, size=n)
        # Introducir redondeo sistemático: 40% terminan en 0 o 5
        for i in range(n):
            if np.random.random() < 0.40:
                # Redondear a 0 o 5
                ultimo = np.random.choice([0, 5])
                montos[i] = np.floor(montos[i] / 10) * 10 + ultimo
        tipo_desc = "DATOS MANIPULADOS (REDONDEO ARTIFICIAL DETECTABLE)"
    
    # Crear DataFrame
    df = pd.DataFrame({
        'factura_id': [f'F-{i+1:06d}' for i in range(n)],
        'monto': np.round(montos, 2),
        'fecha': pd.date_range('2024-01-01', periods=n, freq='D'),
        'proveedor': np.random.choice(['Proveedor A', 'Proveedor B', 'Proveedor C'], size=n)
    })
    
    return df, tipo_desc


# ================================================================================
# EJECUCIÓN DEL ANÁLISIS
# ================================================================================

def main():
    """
    Función principal que ejecuta el análisis completo.
    """
    print("="*70)
    print("ANÁLISIS FORENSE DE ÚLTIMOS DÍGITOS")
    print("Versión 1.0 - Estándares ACFE/NIA 520")
    print("="*70)
    
    # Opción 1: Usar datos generados automáticamente
    # Cambiar tipo="real" o tipo="manipulado" para probar ambos escenarios
    
    print("\n🔍 GENERANDO DATOS DE PRUEBA...")
    df, tipo_desc = generar_datos_ejemplo(tipo="real", n=500)  # <-- Cambiar aquí para probar datos reales
    
    print(f"\n📁 DATOS CARGADOS: {tipo_desc}")
    print(f"   Total de registros: {len(df):,}")
    print(f"   Rango de montos: ${df['monto'].min():,.2f} - ${df['monto'].max():,.2f}")
    
    # Opción 2: Cargar datos desde archivo (descomentar para usar)
    """
    df = pd.read_excel('transacciones.xlsx')
    df = pd.read_csv('transacciones.csv')
    """
    
    # Inicializar el analizador
    analyzer = TerminalDigitAnalyzer(
        data=df,
        monto_column='monto',
        identificador_column='factura_id'
    )
    
    # Extraer dígitos
    analyzer._extraer_digitos()
    
    # Realizar análisis
    print("\n" + "="*70)
    print("INICIANDO ANÁLISIS ESTADÍSTICO")
    print("="*70)
    
    # Análisis 1: Último dígito
    resultado_ultimo = analyzer.analizar_ultimo_digito()
    
    # Análisis 2: Segundo dígito
    resultado_segundo = analyzer.analizar_segundo_digito()
    
    # Análisis 3: Terminaciones específicas
    alertas_terminaciones = analyzer.analizar_terminaciones_especificas()
    
    # Generar reporte final con alerta condicional a p-valor < 0.01
    todas_alertas = analyzer.generar_reporte_final()
    
    # Verificación explícita de alerta por p-valor < 0.01
    p_valor_ultimo = analyzer.resultados.get('ultimo_digito', {}).get('chi2', {}).get('p_valor', 1)
    
    if p_valor_ultimo < 0.01:
        print("\n" + "!"*70)
        print("🚨🚨🚨 ALERTA CRÍTICA DEL SISTEMA 🚨🚨🚨")
        print("!"*70)
        print(f"El p-valor obtenido ({p_valor_ultimo:.6f}) es MENOR a 0.01.")
        print("\nEsto indica una **ALTA PROBABILIDAD DE MANIPULACIÓN DELIBERADA** de los datos.")
        print("\n📌 ACCIONES OBLIGATORIAS SEGÚN PROTOCOLO:")
        print("   1. CONTINUAR CON REVISIÓN ESTADÍSTICA COMPLEMENTARIA:")
        print("      - Análisis de primer dígito (Ley de Benford)")
        print("      - Análisis de coincidencias exactas y duplicados")
        print("      - Análisis de desviación por estadístico Z por dígito")
        print("   2. REALIZAR REVISIÓN DOCUMENTAL SUSTANTIVA:")
        print("      - Solicitar documentación soporte de transacciones sospechosas")
        print("      - Verificar autorizaciones y flujos de aprobación")
        print("      - Realizar entrevistas con personal clave")
        print("   3. DOCUMENTAR EN PAPELES DE TRABAJO:")
        print("      - Registrar hallazgos con evidencia estadística")
        print("      - Escalar a auditoría interna o comité de cumplimiento")
        print("   4. CONSIDERAR REPORTE EXTERNO:")
        print("      - Evaluar obligaciones de reporte ante UIF/SAT")
        print("      - Preparar documentación para posibles acciones legales")
        print("!"*70)
    
    return analyzer


if __name__ == "__main__":
    resultados = main()