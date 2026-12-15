# Riesgo de crédito: econometría y aprendizaje automático

**¿En qué medida XGBoost mejora la predicción del incumplimiento frente al modelo Logit-WoE?**

Trabajo final de *Economía Aplicada*, Licenciatura en Economía, Escuela de Economía y Negocios, Universidad Nacional de San Martín (UNSAM), noviembre de 2026.

**Autores:** Federico Cardenes y Yuri Pedro Sittner.

📄 [Leer el trabajo completo (PDF)](paper/Riesgo_de_credito_Cardenes_Sittner_2026.pdf)

---

## Pregunta y motivación

Los bancos necesitan identificar a los prestatarios con mayor probabilidad de incumplimiento (PD) y, al mismo tiempo, usar modelos que se puedan explicar y auditar. Bajo información asimétrica, el *credit scoring* es la herramienta central de *screening* en el crédito personal sin garantía.

Comparamos dos enfoques sobre los mismos datos, la misma variable dependiente y la misma partición:

- **Logit-WoE:** regresión logística con transformación *Weight of Evidence*, selección por *Information Value* y depuración de signos invertidos y multicolinealidad. Es el estándar de la industria y de la regulación.
- **XGBoost:** árboles potenciados por gradiente con hiperparámetros elegidos por optimización bayesiana (Optuna), interpretado con valores **SHAP**.

Hipótesis contrastadas:

1. **H1, discriminación:** XGBoost supera significativamente al Logit-WoE en AUC, Gini y KS.
2. **H2, calibración:** el Logit-WoE logra una calibración competitiva (ECE menor a 1 p.p.) con mucha menor complejidad.
3. **H3, convergencia explicativa:** ambos enfoques coinciden en los determinantes principales del riesgo.

## Datos

- **Fuente:** microdatos públicos de préstamos aceptados de LendingClub, 2007 a 2018 (archivo `accepted_2007_to_2018Q4.csv`, 2.260.701 operaciones), en la versión publicada en Kaggle: [All Lending Club loan data](https://www.kaggle.com/datasets/wordsforthewise/lending-club).
- **Muestra:** contratos finalizados (*Fully Paid*, *Charged Off*, *Default*). Muestra estratificada del 8%: **107.628 contratos**, tasa de incumplimiento de **19,97%**.
- **Partición:** 70% entrenamiento (75.339) y 30% testeo (32.289), estratificada, semilla 42. El testeo es el mismo cliente por cliente en ambos modelos.
- **Variables:** 17 regresores observables al momento de la solicitud (sin información posterior al otorgamiento): `loan_amnt`, `term`, `int_rate`, `installment`, `sub_grade`, `emp_length`, `home_ownership`, `annual_inc`, `verification_status`, `purpose`, `dti`, `fico_range_low`, `open_acc`, `revol_util`, `inq_last_6mths`, `delinq_2yrs`, `pub_rec`.

> **Los datos no se incluyen en este repositorio.** El archivo pesa alrededor de 1,6 GB y su redistribución depende de los términos de la fuente. Hay que descargarlo desde Kaggle (ver *Cómo reproducirlo*).

## Métodos

| | Logit-WoE | XGBoost |
|---|---|---|
| Tratamiento de variables | Quintiles + WoE, tramo propio para faltantes | Escala original, categóricas nativas, faltantes nativos |
| Selección | IV ≥ 0,02 y eliminación iterativa de signos invertidos y no significativos (5%) | Regularización L1/L2 y *early stopping* |
| Estimación | Máxima verosimilitud, errores robustos HC1 | Optuna (TPE, 30 pruebas), CV estratificada de 5 folds dentro de train |
| Interpretación | Coeficientes, estadístico z, *odds ratios*, IV | Valores SHAP (TreeSHAP) |
| Especificación final | 10 variables | 1.064 árboles de profundidad 3 |

Métricas fuera de muestra: AUC, Gini, KS, Brier Score, error de calibración esperado (ECE) por deciles y *lift*.

## Resultados principales (conjunto de testeo)

| Métrica | Logit-WoE | XGBoost | Diferencia |
|---|---|---|---|
| AUC | 0,7098 | 0,7178 | +0,0080 |
| Gini | 0,4197 | 0,4357 | +0,0160 |
| KS | n.d. | 0,3184 | |
| Brier Score | 0,1450 | 0,1439 | −0,0011 |
| ECE | 0,47 p.p. | 0,33 p.p. | −0,14 p.p. |

- **H1, no respaldada a nivel de significancia:** XGBoost discrimina mejor, pero con el contraste conservador (ρ = 0) la diferencia de AUC no es significativa (z = 1,54; p = 0,123). Pasa a ser significativa si la correlación entre ambos AUC es de 0,5 o más.
- **H2, respaldada:** ambos modelos están muy bien calibrados. La ventaja del Logit-WoE es la parsimonia (11 coeficientes frente a 1.064 árboles), no una mayor estabilidad: XGBoost no muestra sobreajuste relevante (brecha de AUC train-test de 0,02).
- **H3, convergencia:** la calificación crediticia (`sub_grade`), el plazo y la tenencia de vivienda encabezan el ranking tanto en el Logit como en SHAP. La tasa de interés resulta redundante con la calificación en ambos enfoques.

**Conclusión:** el aprendizaje automático puede complementar al modelo econométrico tradicional, pero sus ganancias en este caso son moderadas y deben evaluarse junto con la interpretabilidad, la parsimonia y las exigencias de validación bancaria.

## Estructura del repositorio

```
.
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_logit_woe.ipynb       # Modelo econométrico: WoE, IV, multicolinealidad, Logit final y calibración
│   └── 02_xgboost_shap.ipynb    # XGBoost: Optuna, AUC/Gini/KS, calibración, SHAP
└── paper/
    └── Riesgo_de_credito_Cardenes_Sittner_2026.pdf
```

## Cómo reproducirlo

Los notebooks fueron escritos para **Google Colab**.

1. Descargar `accepted_2007_to_2018Q4.csv` desde [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) y descomprimirlo.
2. Subir el CSV a cualquier carpeta de tu Google Drive. Los notebooks montan Drive y buscan el archivo por nombre dentro de `MyDrive`.
3. Abrir los notebooks en Colab y ejecutarlos en orden. `02_xgboost_shap.ipynb` instala `shap` y `optuna` en la primera celda.

Para correrlos localmente, instalar las dependencias con `pip install -r requirements.txt` y reemplazar la celda de montaje de Drive por la ruta local del CSV.

Notas:

- Todas las fuentes de aleatoriedad usan la semilla 42, y ambos notebooks construyen la misma muestra y la misma partición.
- En `01_logit_woe.ipynb`, las celdas del modelo final (selección por IV, depuración de signos, estimación con HC1 y calibración) no tienen salidas guardadas. Sus resultados están en las tablas 4.2, 5.1 y 5.6 del paper.

---

## English summary

**Credit risk: econometrics vs. machine learning.** Final paper for *Applied Economics* (BA in Economics, UNSAM, Argentina, November 2026) by Federico Cardenes and Yuri Pedro Sittner.

We compare a Weight-of-Evidence logistic regression (the industry and regulatory standard scorecard) with XGBoost for predicting default on LendingClub personal loans (2007 to 2018; stratified 8% sample of 107,628 finished loans, 19.97% default rate, 70/30 split, same test set for both models). XGBoost is tuned with Optuna (5-fold CV) and explained with SHAP.

XGBoost reaches a test AUC of 0.7178 against 0.7098 for Logit-WoE, but the difference is not statistically significant under a conservative test (p = 0.123). Both models are well calibrated (Brier 0.1439 vs. 0.1450), and both rank credit grade, loan term and home ownership as the top drivers of default. Machine learning complements rather than replaces the traditional scorecard; the gains are moderate and must be weighed against interpretability and regulatory validation.

The data is not included; download it from [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club). Notebooks are written for Google Colab. The full paper (in Spanish) is in [`paper/`](paper/Riesgo_de_credito_Cardenes_Sittner_2026.pdf).
