# Alzheimer's Disease Dataset - Lab. ML y Deep Learning

Luciana Hoyos Pérez, Juan José Gómez Velez y Santiago Manco Maya

## 1. Análisis Preliminar del problema

a. Este dataset corresponde a un problema de clasificación, ya que la variable objetivo (target) Diagnosis indica si un paciente fue diagnosticado con Alzheimer o no. Es decir, el modelo debe aprender a clasificar a los individuos en dos categorías: pacientes sanos y pacientes con Alzheimer. Por lo tanto, no se busca predecir un valor numérico continuo (como en regresión), sino asignar cada observación a una clase definida.

b.
```
NUMÉRICAS:
 - PatientID
 - Age
 - Ethnicity
 - EducationLevel
 - BMI
 - AlcoholConsumption
 - PhysicalActivity
 - DietQuality
 - SleepQuality
 - SystolicBP
 - DiastolicBP
 - CholesterolTotal
 - CholesterolLDL
 - CholesterolHDL
 - CholesterolTriglycerides
 - MMSE
 - FunctionalAssessment
 - ADL

CATEGÓRICAS:
 - DoctorInCharge

BINARIAS:
 - Gender
 - Smoking
 - FamilyHistoryAlzheimers
 - CardiovascularDisease
 - Diabetes
 - Depression
 - HeadInjury
 - Hypertension
 - MemoryComplaints
 - BehavioralProblems
 - Confusion
 - Disorientation
 - PersonalityChanges
 - DifficultyCompletingTasks
 - Forgetfulness
 - Diagnosis

ORDINALES:
 - EducationalLevel
```

c. El dataset de Alzheimer de Rabie El Kharoua es un dataset sintético generado con fines educativos. Los datos no provienen de pacientes reales, lo que elimina los problemas de privacidad y ética típicos de los estudios clínicos.

Las variables incluyen datos demográficos (edad, género, nivel educativo), puntuaciones cognitivas como el MMSE, síntomas clínicos (quejas de memoria, confusión, etc.), y condiciones médicas. Probablemente se generaron valores plausibles que imitan un estudio real, aunque esto no se confirma en la descripción del dataset.

Tampoco está claro cómo se asigna exactamente el diagnóstico (Diagnosis) en el conjunto sintético — si se basa en reglas definidas, umbrales o combinación de puntuaciones — ni si el dataset incluye variación temporal o solo instantánea. Por lo tanto, aunque el dataset es útil para propósitos didácticos y para entrenamiento de modelos, debe usarse con cuidado si se pretende sacar conclusiones clínicas reales.

## 2. Análisis exploratorio de datos (EDA)

**El código que sustenta estas respuestas se encuentra en la sección Code del repositorio**

El análisis de las distribuciones muestra que el dataset está compuesto por una mezcla de variables demográficas, clínicas y cognitivas. La mayoría de los pacientes tienen edades entre 60 y 90 años, con una distribución bastante uniforme en este rango. La variable de género está equilibrada entre hombres y mujeres, mientras que la etnia y el nivel educativo presentan cierto desbalance hacia unas pocas categorías predominantes. En cuanto al estilo de vida, la mayoría de los pacientes no fuman y el consumo de alcohol, actividad física, calidad de dieta y sueño aparecen como variables continuas con valores únicos para cada individuo. En los antecedentes médicos, la mayor parte de los pacientes no presenta enfermedades como hipertensión, diabetes, depresión o lesiones en la cabeza. En los síntomas cognitivos y funcionales, se observa una mezcla entre pacientes que presentan o no quejas de memoria, problemas conductuales y dificultades en tareas diarias, siendo estas variables binarias. Finalmente, la variable objetivo (Diagnosis) indica que hay más pacientes sanos que enfermos, reflejando un desbalance moderado en el conjunto de datos.

```
Estadísticas descriptivas para variables numéricas continuas:
                                mean         std         min         25%  \
Age                        74.908795    8.990221   60.000000   67.000000   
Ethnicity                   0.697534    0.996128    0.000000    0.000000   
EducationLevel              1.286645    0.904527    0.000000    1.000000   
BMI                        27.655697    7.217438   15.008851   21.611408   
AlcoholConsumption         10.039442    5.757910    0.002003    5.139810   
PhysicalActivity            4.920202    2.857191    0.003616    2.570626   
DietQuality                 4.993138    2.909055    0.009385    2.458455   
SleepQuality                7.051081    1.763573    4.002629    5.482997   
SystolicBP                134.264774   25.949352   90.000000  112.000000   
DiastolicBP                89.847836   17.592496   60.000000   74.000000   
CholesterolTotal          225.197519   42.542233  150.093316  190.252963   
CholesterolLDL            124.335944   43.366584   50.230707   87.195798   
CholesterolHDL             59.463533   23.139174   20.003434   39.095698   
CholesterolTriglycerides  228.281496  101.986721   50.407194  137.583222   
MMSE                       14.755132    8.613151    0.005312    7.167602   
FunctionalAssessment        5.080055    2.892743    0.000460    2.566281   
ADL                         4.982958    2.949775    0.001288    2.342836   

                                 50%         75%         max  
Age                        75.000000   83.000000   90.000000  
Ethnicity                   0.000000    1.000000    3.000000  
EducationLevel              1.000000    2.000000    3.000000  
BMI                        27.823924   33.869778   39.992767  
AlcoholConsumption          9.934412   15.157931   19.989293  
PhysicalActivity            4.766424    7.427899    9.987429  
DietQuality                 5.076087    7.558625    9.998346  
SleepQuality                7.115646    8.562521    9.999840  
SystolicBP                134.000000  157.000000  179.000000  
DiastolicBP                91.000000  105.000000  119.000000  
CholesterolTotal          225.086430  262.031657  299.993352  
CholesterolLDL            123.342593  161.733733  199.965665  
CholesterolHDL             59.768237   78.939050   99.980324  
CholesterolTriglycerides  230.301983  314.839046  399.941862  
MMSE                       14.441660   22.161028   29.991381  
FunctionalAssessment        5.094439    7.546981    9.996467  
ADL                         5.038973    7.581490    9.999747  


Estadísticas descriptivas para variables binarias:
                           count  mean (proporción de 1s)  zeros  ones
Gender                      2149                 0.506282   1061  1088
Smoking                     2149                 0.288506   1529   620
FamilyHistoryAlzheimers     2149                 0.252210   1607   542
CardiovascularDisease       2149                 0.144253   1839   310
Diabetes                    2149                 0.150768   1825   324
Depression                  2149                 0.200558   1718   431
HeadInjury                  2149                 0.092601   1950   199
Hypertension                2149                 0.148906   1829   320
MemoryComplaints            2149                 0.208004   1702   447
BehavioralProblems          2149                 0.156817   1812   337
Confusion                   2149                 0.205212   1708   441
Disorientation              2149                 0.158213   1809   340
PersonalityChanges          2149                 0.150768   1825   324
DifficultyCompletingTasks   2149                 0.158678   1808   341
Forgetfulness               2149                 0.301536   1501   648
Diagnosis                   2149                 0.353653   1389   760
```

Los datos muestran que la población analizada es mayoritariamente adulta mayor (edad promedio ~75 años) con un índice de masa corporal dentro de rango sobrepeso (BMI ~27.6). La calidad del sueño y de la dieta se concentran en valores intermedios-altos, mientras que la actividad física y el consumo de alcohol varían ampliamente entre individuos. En cuanto a los factores de riesgo clínicos, se observa una baja prevalencia de hipertensión, diabetes, depresión y enfermedades cardiovasculares, aunque un cuarto de los pacientes presenta antecedentes familiares de Alzheimer. A nivel cognitivo y funcional, las puntuaciones en MMSE, evaluación funcional y ADL muestran una gran dispersión, indicando coexistencia de pacientes con deterioro severo y otros con alto nivel de independencia. Finalmente, en las variables binarias se destaca que casi un tercio de los individuos presenta problemas de memoria o conductuales, y alrededor del 35% de los casos ya tienen diagnóstico confirmado, lo que refleja una proporción significativa de pacientes afectados dentro del conjunto.

```
Correlación de cada variable con Diagnosis:
Diagnosis                    1.000000
MemoryComplaints             0.306742
BehavioralProblems           0.224350
CholesterolHDL               0.042584
Hypertension                 0.035080
CardiovascularDisease        0.031490
BMI                          0.026343
CholesterolTriglycerides     0.022672
DifficultyCompletingTasks    0.009069
DietQuality                  0.008506
CholesterolTotal             0.006394
PhysicalActivity             0.005945
DiastolicBP                  0.005293
Forgetfulness               -0.000354
Smoking                     -0.004865
Age                         -0.005488
Depression                  -0.005893
AlcoholConsumption          -0.007618
Ethnicity                   -0.014782
SystolicBP                  -0.015615
Confusion                   -0.019186
PersonalityChanges          -0.020627
Gender                      -0.020975
HeadInjury                  -0.021411
Disorientation              -0.024648
Diabetes                    -0.031508
CholesterolLDL              -0.031976
FamilyHistoryAlzheimers     -0.032900
EducationLevel              -0.043966
SleepQuality                -0.056548
MMSE                        -0.237126
ADL                         -0.332346
FunctionalAssessment        -0.364898
```

<img width="678" height="682" alt="image" src="https://github.com/user-attachments/assets/86484fd0-9172-49e6-be68-3e8d6fb3d7be" />

Los resultados de correlación muestran que las variables más asociadas positivamente con el diagnóstico de Alzheimer son quejas de memoria (0.31) y problemas de comportamiento (0.22), lo que indica que estos síntomas suelen presentarse con mayor frecuencia en pacientes diagnosticados. En contraste, las correlaciones negativas más destacadas aparecen en variables relacionadas con la funcionalidad y el rendimiento cognitivo, como evaluación funcional (-0.36), actividades de la vida diaria (-0.33) y MMSE (-0.24), lo cual confirma que un peor desempeño en estas escalas está vinculado a un mayor riesgo de diagnóstico. La mayoría de las variables clínicas y de estilo de vida (como presión arterial, colesterol, consumo de alcohol o tabaquismo) muestran correlaciones muy bajas, lo que sugiere que en este conjunto de datos no tienen un papel predictivo relevante frente al diagnóstico de Alzheimer.

<img width="1647" height="900" alt="image" src="https://github.com/user-attachments/assets/440d1069-b958-4381-af61-e33d1b3e94e0" />

La matriz de correlación refleja que la mayoría de las variables numéricas presentan correlaciones muy bajas entre sí, lo que indica que aportan información relativamente independiente al problema de predicción. Sin embargo, se destacan algunas asociaciones relevantes: las variables MMSE, evaluación funcional (FunctionalAssessment) y actividades de la vida diaria (ADL) muestran correlaciones negativas moderadas con el diagnóstico, lo que confirma que un mayor deterioro cognitivo y funcional está relacionado con la presencia de Alzheimer. Por otro lado, variables como quejas de memoria y problemas de comportamiento presentan correlaciones positivas moderadas con el diagnóstico, reforzando su papel como síntomas clínicos clave. En general, el mapa sugiere que los factores más predictivos en este dataset no son tanto los biomarcadores clínicos (colesterol, presión arterial, IMC), sino los relacionados directamente con el desempeño cognitivo y los síntomas conductuales.

## 3. Procesamiento de datos

Variables numéricas: ['Age', 'Gender', 'Ethnicity', 'EducationLevel', 'BMI', 'Smoking', 'AlcoholConsumption', 'PhysicalActivity', 'DietQuality', 'SleepQuality', 'FamilyHistoryAlzheimers', 'CardiovascularDisease', 'Diabetes', 'Depression', 'HeadInjury', 'Hypertension', 'SystolicBP', 'DiastolicBP', 'CholesterolTotal', 'CholesterolLDL', 'CholesterolHDL', 'CholesterolTriglycerides', 'MMSE', 'FunctionalAssessment', 'MemoryComplaints', 'BehavioralProblems', 'ADL', 'Confusion', 'Disorientation', 'PersonalityChanges', 'DifficultyCompletingTasks', 'Forgetfulness']
Variables categóricas: []
Tamaño de X_train: (1504, 32), y_train: (1504,)
Tamaño de X_val: (322, 32), y_val: (322,)
Tamaño de X_test: (323, 32), y_test: (323,)

## 4. Entrenamiento de modelos

```
          Modelo     Dataset  Accuracy  F1 Score
0           k-NN       Train  0.807181  0.769217
1           k-NN  Validation  0.720497  0.643033
2           k-NN        Test  0.752322  0.689811
3  Random Forest       Train  0.973404  0.970686
4  Random Forest  Validation  0.906832  0.892380
5  Random Forest        Test  0.931889  0.924507
6            DNN       Train  0.954787  0.984603
7            DNN  Validation  0.863354  0.843772
8            DNN        Test  0.832817  0.814699
```

<img width="507" height="455" alt="image" src="https://github.com/user-attachments/assets/5fff4c68-81c2-4e0d-ad84-cac1410e1e17" />

<img width="507" height="455" alt="image" src="https://github.com/user-attachments/assets/35b9e8ad-e12f-4448-8239-544c8550578d" />

<img width="507" height="455" alt="image" src="https://github.com/user-attachments/assets/8fee88ae-8e6d-464e-b75e-33d216b671c3" />

<img width="507" height="455" alt="image" src="https://github.com/user-attachments/assets/9deb0c59-d22a-4d7c-a0d3-0e51d524cdf6" />

<img width="507" height="455" alt="image" src="https://github.com/user-attachments/assets/80c4e848-1dff-42ee-8924-f370fa9aba86" />

<img width="507" height="455" alt="image" src="https://github.com/user-attachments/assets/d17d78f6-0977-443b-bd37-2f6b7d7ad85e" />


▪ ¿Cuál modelo tuvo mejor desempeño?  
El **Random Forest** fue el modelo con mejor desempeño:  
- En **test** alcanzó **0.93 de accuracy y 0.92 de F1 Score**, superando tanto al k-NN como al DNN.

▪ ¿Alguno presentó overfitting o underfitting? ¿Cómo lo detectó?  
- **k-NN**: mostró cierto **underfitting**. Sus métricas son relativamente bajas en entrenamiento (0.80 de accuracy y 0.76 de F1) y también bajas en validación/test (0.72 y 0.64 en validación). Esto indica que **no logra capturar bien la complejidad del problema**.  
- **Random Forest**: tiene un **muy alto rendimiento en entrenamiento (0.97 / 0.97)** y una ligera caída en validación (0.90 y 0.89). Esto sugiere que hay **algo de overfitting**, pero controlado, porque aún generaliza muy bien.  
- **DNN**: alcanzó **0.95 / 0.98 en train** pero bajó bastante en test (**0.83 / 0.81**). Esto es señal de **overfitting más fuerte**: el modelo aprendió muy bien los datos de entrenamiento, pero perdió capacidad de generalización.  

▪ ¿Cuál seleccionaría para producción y por qué?  
Seleccionaría el **Random Forest** porque:  
- Tiene el mejor **balance entre rendimiento y generalización**.  
- Es más **robusto frente a overfitting** que la DNN en este caso.
- Su rendimiento en test (0.93 accuracy y 0.92 F1) es suficientemente alto y consistente para un entorno productivo.

## 5. Prueba con muestra artificial

```
Age: 72.0
Gender: 0.0
Ethnicity: 0.0
EducationLevel: 0.0
BMI: 27.5
Smoking: 0.0
AlcoholConsumption: 10.0
PhysicalActivity: 4.0
DietQuality: 3.0
SleepQuality: 4.0
FamilyHistoryAlzheimers: 1.0
CardiovascularDisease: 0.0
Diabetes: 1.0
Depression: 0.0
HeadInjury: 0.0
Hypertension: 1.0
SystolicBP: 140.0
DiastolicBP: 90.0
CholesterolTotal: 220.0
CholesterolLDL: 140.0
CholesterolHDL: 40.0
CholesterolTriglycerides: 180.0
MMSE: 20.0
FunctionalAssessment: 5.0
MemoryComplaints: 1.0
BehavioralProblems: 1.0
ADL: 10.0
Confusion: 1.0
Disorientation: 1.0
PersonalityChanges: 0.0
DifficultyCompletingTasks: 1.0
Forgetfulness: 1.0

Predicción del Random Forest para la muestra artificial:
Tiene Alzheimer
```

**Análisis de la predicción**

**¿El resultado tiene sentido?**
En esta muestra artificial aparecen varios factores que en el dataset están muy asociados con el diagnóstico de Alzheimer:  

- **Edad avanzada (72 años)** y **antecedentes familiares de Alzheimer**.  
- **MMSE = 20**, que indica deterioro cognitivo moderado.  
- **FunctionalAssessment bajo (5)** y **ADL elevado (10)**, lo que refleja limitaciones en actividades de la vida diaria.  
- Síntomas como **MemoryComplaints, Confusion, Disorientation, Forgetfulness y BehavioralProblems** están activos (=1).  

Estos elementos combinados forman un perfil clínico claro de riesgo alto, por lo que es coherente que el modelo Random Forest prediga **Alzheimer (1)**.  

**¿Qué pasaría si modificara una o más variables?**

1. **Si se reducen los síntomas cognitivos**  
   - Ejemplo: poner `MemoryComplaints = 0`, `Confusion = 0`, `Disorientation = 0`, etc.  
   - El modelo probablemente prediga **sano (0)**, porque en el dataset esos síntomas tienen mayor peso que factores de riesgo aislados.  

2. **Si mejora la evaluación funcional (FunctionalAssessment más alto, ADL más bajo)**  
   - Esto indicaría que el paciente todavía es independiente.  
   - El modelo tendería a clasificarlo como **sano (0)**, no directamente Alzheimer.

3. **Si se empeoran aún más los síntomas (bajar MMSE a <15, aumentar ADL a 15, más variables =1)**  
   - El modelo clasificaría con mayor seguridad en **Alzheimer (1)**.

## 6. Investigación Estrategias

**K-Fold Cross Validation**
El método **K-Fold Cross Validation** consiste en dividir el conjunto de datos en *K particiones (folds)* de igual tamaño. El modelo se entrena *K veces*, utilizando en cada iteración *K-1 particiones* para entrenamiento y la partición restante para validación. Al final, se promedian las métricas obtenidas en cada iteración.  
- **Ventajas**: ofrece una estimación más estable y confiable del rendimiento del modelo, ya que todos los datos participan tanto en el entrenamiento como en la validación.  
- **Desventajas**: es más costoso computacionalmente porque el modelo debe entrenarse varias veces.  

**Leave-One-Out Cross Validation (LOOCV)**
Es un caso extremo del K-Fold en el que **K es igual al número de instancias del dataset**. En cada iteración, se usa un solo dato para validación y todos los demás para entrenamiento.  
- **Ventajas**: aprovecha al máximo los datos disponibles para entrenamiento y ofrece una evaluación casi imparcial.  
- **Desventajas**: tiene un costo computacional muy alto y puede generar alta varianza si el dataset contiene ruido.  

**Aplicabilidad al dataset elegido**
El dataset de Alzheimer utilizado contiene un número moderado de instancias (no es ni extremadamente grande ni demasiado pequeño). Por ello:  
- **K-Fold Cross Validation (por ejemplo con K=5 o K=10)** es **aplicable y recomendable**, ya que permite obtener una mejor estimación del rendimiento de los modelos sin perder demasiada eficiencia computacional.  
- **LOOCV** también sería aplicable, pero debido a su elevado costo computacional y posible sensibilidad al ruido, no es la mejor opción en este caso.  

**Beneficios frente al esquema tradicional (train/val/test)**
- **Mayor uso de los datos**: en lugar de dejar fija una partición de validación, cada observación se usa tanto para entrenar como para validar.  
- **Estimación más robusta**: se reducen las variaciones debidas a cómo se haya dividido el dataset.  
- **Mejor comparación entre modelos**: al tener métricas más estables, se facilita la selección del mejor modelo de manera objetiva.  

En conclusión, para el dataset de Alzheimer, **K-Fold Cross Validation** sería la estrategia más beneficiosa frente al esquema tradicional, ya que optimiza el uso de los datos y brinda una evaluación más confiable de los modelos.
