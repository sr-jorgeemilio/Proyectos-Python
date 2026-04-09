# Detector Integrado de Fraude | Jorge Suárez
## **Informe del Proyecto: Detector Integrado de Fraude Financiero (DIFF)**

### **1. Descripción del Proyecto**

El Detector Integrado de Fraude Financiero es una herramienta analítica desarrollada en Python que combina cinco métodos forenses cuantitativos —Ley de Benford, Análisis de Últimos Dígitos, Z-Score, M-Score de Beneish y Análisis de Correlaciones— en un solo sistema automatizado. 

El proyecto nace de la necesidad de democratizar el acceso a técnicas de auditoría forense que tradicionalmente están reservadas para grandes firmas o agencias gubernamentales. El detector procesa estados financieros históricos (series temporales) y datos transversales (comparación año contra año) para generar un puntaje consolidado de riesgo, un nivel de alerta (Normal, Bajo, Moderado o Crítico) y un conjunto de gráficas diagnósticas que permiten visualizar exactamente dónde se encuentran las anomalías. La herramienta está diseñada para ser ejecutada en entornos accesibles como Google Colab o Jupyter Notebook, requiriendo únicamente un navegador web y conocimientos básicos de manejo de datos.

### **2. Funcionalidad**

El sistema ofrece cinco módulos de análisis independientes pero integrados en un flujo de trabajo unificado: 

    1. El primer módulo aplica la Ley de Benford a la columna de ingresos o cualquier otra variable numérica, calculando la distribución observada del primer dígito, comparándola con la distribución teórica mediante una prueba de Chi-cuadrado y generando una alerta cuando el p-valor es inferior a 0.01. 

    2. El segundo módulo analiza los últimos dígitos de las mismas transacciones, identificando frecuencias anómalas de terminaciones en 0, 5, 00 o 50, que son señales clásicas de redondeo artificial por intervención humana.

    3. El tercer módulo calcula un Z-Score robusto basado en mediana y desviación absoluta mediana (MAD) para detectar outliers en series temporales, señalando cualquier valor que supere las tres desviaciones estándar. 

    4. El cuarto módulo implementa el modelo probit de Beneish con sus ocho componentes (DSRI, GMI, AQI, SGI, DEPI, SGAI, LVGI y TATA), produciendo un M-Score que, si supera -2.22, activa una alerta de manipulación de resultados. 

    5. El quinto módulo calcula correlaciones de Pearson para pares críticos como activos-pasivos, ingresos-flujo de efectivo e ingresos-cuentas por cobrar, comparándolas con umbrales predefinidos. 

Finalmente, el sistema consolida todas las alertas en un puntaje ponderado (con peso del 30% para el M-Score, 20% para Benford y correlaciones, y 15% para Z-Score y últimos dígitos), genera un dashboard ejecutivo y produce gráficas automáticas de diagnóstico.

### **3. Objetivo del Proyecto**

El objetivo principal es proporcionar una herramienta de acceso abierto que permita a auditores, analistas financieros, inversionistas y reguladores detectar señales tempranas de manipulación contable y fraude financiero utilizando métodos estadísticos validados empíricamente. El proyecto busca reducir la asimetría de información entre grandes corporaciones que pueden pagar costosos sistemas forenses y pequeños inversionistas o auditores independientes que carecen de esos recursos. Un objetivo secundario es educar al mercado sobre la existencia y aplicación de técnicas cuantitativas de detección de fraude, demostrando que la matemática puede complementar —y en muchos casos superar— al juicio subjetivo en la identificación de irregularidades. El proyecto también pretende establecer un estándar de "mínimo ético analítico" para el análisis de estados financieros, similar a lo que el análisis de ratios representa hoy en día.

### **4. Problemas que Resuelve**

El detector aborda cuatro problemas fundamentales en el análisis financiero tradicional. 

    1. La incapacidad del ojo humano para procesar grandes volúmenes de datos y detectar patrones estadísticos sutiles; mientras un auditor puede revisar cientos de facturas, el detector analiza miles de transacciones en segundos. 

    2. La falta de herramientas accesibles: los softwares forenses especializados como ACL o IDEA cuentan con licencias que superan los miles de dólares anuales, mientras que nuestra solución es completamente gratuita y de código abierto. 
    
    3. La tendencia de los fraudes a evolucionar y volverse más sofisticados; al combinar cinco métodos que atacan dimensiones diferentes del fraude (distribución de dígitos, redondeo, outliers, acumulaciones anómalas y relaciones rotas), el detector reduce significativamente la probabilidad de falsos negativos. 
    
    4. La falta de estandarización: cada analista aplica su propio criterio, mientras que el detector ofrece una metodología reproducible, documentada y alineada con estándares internacionales como las NIA 240 y 520, el Código Fiscal Mexicano y las guías de la ACFE.

### **5. Mercados a los que está Dirigido**

El proyecto está dirigido a cinco mercados principales. 

    I. El mercado de valores y análisis de inversiones, donde fondos de cobertura, gestores de activos e inversionistas individuales pueden utilizar el detector para filtrar empresas con alta probabilidad de manipulación antes de realizar inversiones, así como para monitorear carteras existentes. 
    
    II. El mercado de auditoría externa e interna, donde firmas contables y departamentos de auditoría corporativa pueden emplear la herramienta como procedimiento analítico sustantivo dentro de sus planes de auditoría, cumpliendo con los requerimientos de las NIA. 
    
    III. Sector público y la fiscalización superior, incluyendo entidades como la Auditoría Superior de la Federación en México, la Government Accountability Office en Estados Unidos y la Oficina Europea de Lucha contra el Fraude (OLAF), que pueden utilizar el detector para revisar el ejercicio de recursos públicos y detectar desviaciones en contrataciones y gasto. 
    
    IV. El sistema financiero y de prevención de lavado de dinero, donde bancos, casas de cambio y otras entidades sujetas a la LFPIORPI pueden implementar el detector como parte de sus sistemas de monitoreo algorítmico para identificar operaciones inusuales o estructuradas. 
    
    V. El académico y de capacitación, donde universidades y centros de formación profesional pueden utilizar el código como material didáctico para enseñar técnicas forenses cuantitativas a futuros auditores y analistas.

### **6. Especificaciones Técnicas y de Implementación**

El detector está desarrollado en Python 3.8 o superior y utiliza las siguientes librerías: 

    - pandas para manipulación de datos
    - numpy para cálculos numéricos
    - scipy.stats para pruebas estadísticas (Chi-cuadrado, correlación de Pearson)
    - matplotlib y seaborn para visualizaciones. 

La estructura de entrada requiere un DataFrame con columnas específicas: fecha (en formato datetime), total_assets, total_liabilities, revenue, receivables y operating_cash_flow, con un mínimo recomendado de *12 observaciones trimestrales* (3 años) para que los tests estadísticos tengan potencia suficiente. Para el M-Score, se requiere un objeto FinancialData con datos del año actual y anterior. 

El detector produce un puntaje de riesgo entre 0 y 1, donde valores superiores a 0.70 indican nivel crítico, entre 0.40 y 0.69 nivel moderado, entre 0.20 y 0.39 nivel bajo, e inferiores a 0.20 nivel normal. 

Las gráficas generadas incluyen el diagnóstico de Benford (barras comparativas entre distribución observada y esperada), el diagnóstico de últimos dígitos (con resaltado automático de dígitos 0 y 5 anómalos), la matriz de correlaciones de todas las variables numéricas y la serie temporal de ingresos con outliers marcados en rojo. 

El tiempo de ejecución para un conjunto de datos de 50 transacciones es inferior a 2 segundos en hardware estándar. El proyecto se distribuye bajo licencia MIT, permitiendo uso comercial y modificación sin restricciones.

### **7. Limitaciones y Consideraciones**

El detector tiene limitaciones importantes que el usuario debe conocer. No es aplicable a instituciones financieras (bancos, aseguradoras) porque su modelo de negocio altera las relaciones entre variables como activos, pasivos e ingresos. Tampoco es confiable para empresas de alto crecimiento legítimo, donde índices como SGI (Sales Growth Index) pueden elevarse por razones operativas y no fraudulentas, generando falsos positivos. 

El detector requiere un mínimo de 5 observaciones para el Z-Score y 50 para los análisis de dígitos; muestras más pequeñas producen resultados estadísticamente no significativos. 

El M-Score está calibrado para empresas que cotizan en bolsa; su aplicación a pequeñas y medianas empresas debe hacerse con cautela y preferiblemente con benchmarks sectoriales. 

**Finalmente, el detector es una herramienta de señales de alerta, no una prueba concluyente de fraude; cualquier alerta debe ser seguida de una revisión documental sustantiva, entrevistas y procedimientos de auditoría adicionales, tal como lo establecen las NIA 240 y 520.**

