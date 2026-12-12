# gci-world-final-project

**[English](#english) | [Español](#español)**

---

## English

# Customer Churn Retention Proposal with Machine Learning (Proof of Concept)

**GCI World 2026 – Final Project** | Micaela Abril Camiña | November 2026

A data-driven proposal to help a telecom company decide **which customers are about to leave and who to contact first**, using an XGBoost churn model and a simulated business-impact analysis.

**Presentation:** [`MicaelaAbril.pdf`](MicaelaAbril.pdf)
**Notebook:** [`MicaelaAbril.ipynb`](MicaelaAbril.ipynb)

### Problem

The company has 100,000 customers and 100 variables (usage, billing, handset and account data). **49.6% of customers churned within 31–60 days, taking 49% of monthly revenue with them.** In a saturated market, keeping customers is worth more than winning new ones.

**Business question:** which customers are about to leave, and who should we contact first?
**ML task:** binary classification (target = `churn`). Main metric: AUC, because the goal is to *rank* customers by risk.

### Approach

1. **Data:** join `Client.csv` and `Record.csv` on `Customer_ID` (1-to-1, 100,000 rows × 100 columns).
2. **EDA:** missing values, churn by handset age, tenure, handset price, usage, customer-care calls and income.
3. **Feature engineering:** 4 new variables built from the EDA findings:
   - `eq_to_tenure`: handset age relative to time as a customer
   - `mou_trend3`: recent usage vs. historical usage
   - `rev_trend3`: recent revenue vs. historical revenue
   - `eq_over_300`: flag for handsets older than 300 days
4. **Modeling:** stratified 70/30 train/test split (`random_state=42`). XGBoost (300 trees, learning rate 0.05, depth 6) compared against a logistic regression baseline.
5. **Evaluation:** AUC, accuracy, confusion matrix, feature importance and decile (lift) analysis.
6. **Business simulation:** net benefit of contacting the top 10% at risk under a conservative and an optimistic scenario.

### Key results

| Model | AUC | Accuracy |
|---|---|---|
| **XGBoost (selected)** | **0.695** | **0.639** |
| Logistic regression (baseline) | 0.640 | 0.599 |
| Random guess | 0.500 | 0.500 |

- **Risk ranking:** the top 10% highest-risk customers churn **79%** of the time vs. **18%** for the lowest 10% (lift of 1.59 for the top group).
- **Clearest warning signs:** a handset older than ~300 days (churn rises from ~40% to 55–60%) and the first year as a customer (peak at months 12–14, likely a contract-renewal window).
- **Demographics explain almost nothing:** income is nearly flat (48–50% churn) and no single variable has a correlation above 0.12 with churn, so behaviour matters more than profile.
- **Top drivers (XGBoost gain):** handset age, months as a customer, refurbished handset and recent usage trend.

### Proposal

A **low-cost offer to the top 5–10% at risk**, in two steps:

1. Message or app notification to the highest-risk customers.
2. Handset-upgrade offer only for those who respond.

It must be **validated in a pilot with a control group** before scaling.

| Scenario | Monthly churn | Offer success | Net benefit per 100,000 customers |
|---|---|---|---|
| Conservative | 1% | 10% | ≈ break-even (USD −1,035) |
| Optimistic | 2.7% | 30% | ≈ USD 22,324 |

Own assumptions: 30% margin, 12 months retained, USD 1 per contact. Success rates are based on the share of at-risk customers who say they would stay for an offer (34–47%), discounted.

### Limitations

- The data is **balanced to ~50% churn** and comes from a different market (customer areas are US cities); Argentine figures are used only as market context. Results must be re-checked on real company data.
- Impact depends on assumptions (success rate, margin, contact cost).
- Contacting the wrong customers can backfire: in a study of 65,000 South American mobile users, proactive contact raised churn from 6% to 10%.
- The model is modest as an individual predictor (AUC 0.695), but good enough to **prioritise whom to contact**.

### Next steps

- Run a pilot with a control group on the top 5–10%.
- Replace assumptions with the company's actual costs and offer results.
- Retrain on real churn rates and test other levers (price plans, service quality).

### How to run

The notebook was developed in **Google Colab**.

1. Get the course dataset (`Client.csv` and `Record.csv`) and place them in a `telecom/` folder next to the notebook:
   ```
   .
   ├── MicaelaAbril.ipynb
   └── telecom/
       ├── Client.csv
       └── Record.csv
   ```
2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost
   ```
3. Open the notebook. If you are **not** on Colab, skip the Google Drive cells (`drive.mount` and the `%cd` to the Drive folder).

**Tech stack:** Python · pandas · NumPy · matplotlib · seaborn · scikit-learn · XGBoost

### A note on the data

The dataset belongs to the GCI World 2026 course material ("Company A Dataset Overview") and is **not included** in this repository.

### References

- Gallo, A. (2014). *The Value of Keeping the Right Customers.* Harvard Business Review.
- Columbia Business School (2015). *Some customers are best left alone.*
- Simon-Kucher (2026). *Global Telecom Study 2026.*
- INDEC (2025). *Acceso y uso de tecnologías de la información y la comunicación.* EPH, cuarto trimestre de 2024.
- GCI World 2026 Winter. *Company A Dataset Overview* (course material).

### Author

**Micaela Abril Camiña**
[LinkedIn](https://www.linkedin.com/in/TU-PERFIL) · [GitHub](https://github.com/TU-USUARIO)

---

## Español

# Propuesta de retención de clientes con Machine Learning (prueba de concepto)

**GCI World 2026 – Proyecto final** | Micaela Abril Camiña | Noviembre 2026

Una propuesta basada en datos para ayudar a una empresa de telecomunicaciones a decidir **qué clientes están por irse y a quiénes contactar primero**, usando un modelo XGBoost de abandono (*churn*) y una simulación del impacto de negocio.

**Presentación:** [`MicaelaAbril.pdf`](MicaelaAbril.pdf)
**Notebook:** [`MicaelaAbril.ipynb`](MicaelaAbril.ipynb)

### El problema

La empresa tiene 100.000 clientes y 100 variables (uso, facturación, equipo y cuenta). **El 49.6% de los clientes se fue entre los 31 y 60 días, llevándose el 49% de los ingresos mensuales.** En un mercado saturado, conservar clientes vale más que conseguir nuevos.

**Pregunta de negocio:** ¿qué clientes están por irse y a quiénes deberíamos contactar primero?
**Tarea de ML:** clasificación binaria (objetivo = `churn`). Métrica principal: AUC, porque el objetivo es *ordenar* a los clientes por riesgo.

### Enfoque

1. **Datos:** unión de `Client.csv` y `Record.csv` por `Customer_ID` (1 a 1, 100.000 filas × 100 columnas).
2. **Análisis exploratorio (EDA):** valores faltantes, abandono según antigüedad del equipo, antigüedad como cliente, precio del equipo, uso, llamadas a atención al cliente e ingresos.
3. **Creación de variables:** 4 variables nuevas a partir de lo encontrado en el EDA:
   - `eq_to_tenure`: antigüedad del equipo relativa al tiempo como cliente
   - `mou_trend3`: uso reciente vs. uso histórico
   - `rev_trend3`: facturación reciente vs. histórica
   - `eq_over_300`: marca de equipos con más de 300 días
4. **Modelado:** división estratificada 70/30 en entrenamiento y prueba (`random_state=42`). XGBoost (300 árboles, tasa de aprendizaje 0.05, profundidad 6) comparado con una regresión logística como base.
5. **Evaluación:** AUC, accuracy, matriz de confusión, importancia de variables y análisis por deciles (*lift*).
6. **Simulación de negocio:** beneficio neto de contactar al 10% de mayor riesgo en un escenario conservador y otro optimista.

### Resultados principales

| Modelo | AUC | Accuracy |
|---|---|---|
| **XGBoost (elegido)** | **0.695** | **0.639** |
| Regresión logística (base) | 0.640 | 0.599 |
| Azar | 0.500 | 0.500 |

- **Ranking de riesgo:** el 10% de clientes con mayor riesgo se va el **79%** de las veces, contra el **18%** del 10% de menor riesgo (*lift* de 1.59 para el grupo de mayor riesgo).
- **Señales de alerta más claras:** un equipo con más de ~300 días (el abandono sube de ~40% a 55–60%) y el primer año como cliente (pico entre los meses 12 y 14, probablemente una ventana de renovación de contrato).
- **Los datos demográficos explican casi nada:** el ingreso es casi plano (48–50% de abandono) y ninguna variable tiene una correlación mayor a 0.12 con el abandono; importa más el comportamiento que el perfil.
- **Principales factores (ganancia de XGBoost):** antigüedad del equipo, meses como cliente, equipo reacondicionado y tendencia de uso reciente.

### Propuesta

Una **oferta de bajo costo para el 5–10% de mayor riesgo**, en dos pasos:

1. Mensaje o notificación en la app a los clientes de mayor riesgo.
2. Oferta de cambio de equipo solo para quienes respondan.

Debe **validarse con un piloto con grupo de control** antes de escalar.

| Escenario | Abandono mensual | Éxito de la oferta | Beneficio neto cada 100.000 clientes |
|---|---|---|---|
| Conservador | 1% | 10% | ≈ punto de equilibrio (USD −1,035) |
| Optimista | 2.7% | 30% | ≈ USD 22,324 |

Supuestos propios: 30% de margen, 12 meses de retención, USD 1 por contacto. Las tasas de éxito se basan en la proporción de clientes en riesgo que dicen que se quedarían ante una oferta (34–47%), con un descuento.

### Limitaciones

- Los datos están **balanceados a ~50% de abandono** y provienen de otro mercado (las áreas de los clientes son ciudades de EE. UU.); las cifras de Argentina se usan solo como contexto de mercado. Los resultados deben verificarse con datos reales de la empresa.
- El impacto depende de supuestos (tasa de éxito, margen, costo de contacto).
- Contactar a los clientes equivocados puede ser contraproducente: en un estudio con 65.000 usuarios móviles sudamericanos, el contacto proactivo subió el abandono del 6% al 10%.
- El modelo es modesto como predictor individual (AUC 0.695), pero suficiente para **priorizar a quién contactar**.

### Próximos pasos

- Hacer un piloto con grupo de control sobre el 5–10% de mayor riesgo.
- Reemplazar los supuestos con los costos y resultados reales de ofertas de la empresa.
- Reentrenar con tasas reales de abandono y probar otras palancas (planes de precio, calidad de servicio).

### Cómo ejecutarlo

El notebook fue desarrollado en **Google Colab**.

1. Conseguí el dataset del curso (`Client.csv` y `Record.csv`) y ponelos en una carpeta `telecom/` junto al notebook:
   ```
   .
   ├── MicaelaAbril.ipynb
   └── telecom/
       ├── Client.csv
       └── Record.csv
   ```
2. Instalá las dependencias:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost
   ```
3. Abrí el notebook. Si **no** usás Colab, salteá las celdas de Google Drive (`drive.mount` y el `%cd` a la carpeta de Drive).

**Tecnologías:** Python · pandas · NumPy · matplotlib · seaborn · scikit-learn · XGBoost

### Sobre los datos

El dataset pertenece al material del curso GCI World 2026 ("Company A Dataset Overview") y **no está incluido** en este repositorio.

### Referencias

- Gallo, A. (2014). *The Value of Keeping the Right Customers.* Harvard Business Review.
- Columbia Business School (2015). *Some customers are best left alone.*
- Simon-Kucher (2026). *Global Telecom Study 2026.*
- INDEC (2025). *Acceso y uso de tecnologías de la información y la comunicación.* EPH, cuarto trimestre de 2024.
- GCI World 2026 Winter. *Company A Dataset Overview* (material del curso).

### Autora

**Micaela Abril Camiña**
[LinkedIn](https://www.linkedin.com/in/TU-PERFIL) · [GitHub](https://github.com/TU-USUARIO)
