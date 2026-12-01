# Guía de Estudio y Diseño Técnico: Parte II — Implementación Computacional y Sistema Óptico

**Documento de acompañamiento a:** [`docs/Desarrollo_Proyecto_QED_Optica.pptx`](Desarrollo_Proyecto_QED_Optica.pptx) (correspondiente a la Parte II de [`docs/Proyecto_QED_Campo_Fuerte v2.pptx`](Proyecto_QED_Campo_Fuerte%20v2.pptx)).  
**Artículo de referencia:** C. Olofsson y A. Gonoskov, *"Attaining a strong-field QED signal at laser-electron colliders with optimized focusing"*, *Phys. Rev. A* **106**, 063512 (2022).  
**Estado verificado:** `55/55` pruebas pasando (`pixi run test`).

---

## 1. Rol de esta sección dentro de la exposición global

La presentación completa se divide en tres partes:
1. **Parte I (Marco teórico y artículo):** motivación física, parámetro cuántico $\chi$, onda bidipolar óptima ($\kappa_{\max} \approx 5.25$) y variables de discriminación cinemática.
2. **Parte II (Nuestra sección — Desarrollo e Implementación, diapositivas 9–17, ~6 min 45 s):** cómo organizamos e implementamos el sistema computacional de extremo a extremo: esquema físico de referencia, parametrización de haces, conformación y apodización, reflexión parabólica vectorial, síntesis focal 3D por integral de Debye (en polarización lineal y circular), contabilidad de pérdidas en $\kappa_{\mathrm{eff}}$, acoplamiento al módulo relativista QED con sus referencias esperadas del artículo y verificación numérica.
3. **Parte III (Resultados físicos):** barridos completos de la Fig. 4, espacio de fases de la Fig. 2, mapas de $\sigma$ y $\eta$ de la Fig. 5, diagnóstico de brecha del láser UNAL y conclusiones finales.

*Nota práctica de diseño para exponer:* En el texto visible, tablas y encabezados de tarjeta de las diapositivas evitamos deliberadamente etiquetas opacas de estructura del artículo (`Sección III`, `Secciones III y IV`, `Sección V`, `Ec. (13)`, `Fig. 2`, `Fig. 3`, `Fig. 4`, `Fig. 5`), así como nombres de archivos o funciones de código. En pantalla describimos cada pieza en **términos físicos y funcionales** claros para la audiencia, mientras que **las notas del orador** y **esta guía de estudio** mapean explícitamente cada ecuación, diagrama y gráfica esperada a su ubicación exacta en Olofsson & Gonoskov (2022).

---

## 2. Esquema físico de referencia (Diapositiva 11 · Fig. 3 del artículo)

La **Diapositiva 11** integra en la parte superior el diagrama experimental completo de la **Fig. 3** de Olofsson & Gonoskov (2022) y lo conecta abajo con las seis etapas de nuestra simulación:

1. **Pulso láser incidente y distribución radial (*laser pulse · intensity distribution*):** haz colimado con perfil transversal que ingresa hacia un espejo plano inclinado a $45^\circ$ (con un pequeño orificio axial). En nuestra simulación corresponde a las etapas **1. Láser** (parametrización 1 PW / UNAL 13 kW) y **2. Apodizador** (suavizado super-gaussiano de borde con registro de transmisión $T$).
2. **Espejo parabólico (*parabolic mirror, $f\text{-number} = 0.25$*) y corte superior (*top view · central cut*):** el espejo plano dirige el frente colimado hacia el paraboloide de apertura hemisférica ($f = 0.25$, $\theta_{\max} = 90^\circ$), cuyos rayos reflejados convergen hacia el foco. En nuestra simulación corresponde a la etapa **3. Espejo** (mapeo tangente exacto, reflexión vectorial local y Jacobiano parabólico).
3. **Región focal bidipolar ($\vec{E}, \vec{B}$ en $t = 0$) y recuadro de polarización circular (*case of circular polarization*):** en el centro del espejo se forma la onda bidipolar con $\vec{E} \parallel +\hat{\mathbf{z}}$ y $\vec{B} \parallel -\hat{\mathbf{x}}$ en polarización lineal, o con vector rotatorio $\log(E_z^2 + B_x^2)$ en polarización circular. Esto se construye en la etapa **4. Debye 3D** y se encapsula en la etapa **5. Paquete focal** (bloque ámbar en unidades SI).
4. **Fuente y haz de electrones (*electron beam source / electron beam*) + detector de fotones (*high-energy photon detector*):** el haz ultrarrelativista entra por el orificio central a lo largo de $+\hat{\mathbf{y}}$ en colisión frontal contra el pulso enfocado. Los fotones de baja energía siguen cerca del eje, mientras que los fotones duros emitidos en la región de alto $\chi$ desvían hacia el detector. Todo esto ocurre en la etapa **6. Electrón + QED** (bloque turquesa: integrador de Vay, emisión LCFA y cortes cinemáticos).

---

## 3. Arquitectura desacoplada, ecuaciones base y convenciones físicas

### Organización en dos módulos independientes

Para resolver simultáneamente óptica extrema no paraxial y dinámica estocástica QED con rigor verificable, organizamos la simulación en **dos módulos independientes acoplados únicamente mediante un paquete comprimido de campos 3D**:

1. **Módulo óptico no paraxial (Secciones III y IV · Python / NumPy vectorizado):** toma parámetros físicos del láser, modela el perfil radial incidente y el apodizador, aplica reflexión local exacta sobre un espejo parabólico y evalúa la integral angular de Debye en 3D para generar las mallas complejas $(\mathbf{E}_c, \mathbf{B}_c)$, junto con sus metadatos y chequeos de conservación de flujo.
2. **Módulo de partículas y QED (Sección V · Numba JIT):** lee y valida el paquete de campos 3D, reescala linealmente los fasores cuando se barren distintas potencias láser, integra las ecuaciones relativistas de Lorentz con el algoritmo de Vay, muestrea emisiones sincrotrón cuánticas mediante tablas LCFA y aplica los cortes experimentales de detección a $3\sigma$.

### ¿Por qué un solver vectorial no paraxial en lugar de propagación escalar?

A aperturas numéricas pequeñas ($f \gg 1$), una aproximación escalar paraxial basta. Sin embargo, el enfoque bidipolar del artículo opera típicamente en **$f = 0.25$** (ángulo máximo polar $\theta_{\max} = 90^\circ$, todo el hemisferio frontal) y el estudio de la Fig. 4 barre hasta **$f = 0.02$** ($\theta_{\max} \approx 170.9^\circ$). En este régimen:
- La componente longitudinal del campo eléctrico a lo largo del eje de propagación es intensa y no puede ignorarse.
- La reflexión sobre un paraboloide curvo rota localmente la polarización del haz incidente en el espacio tridimensional.
- El campo magnético $\mathbf{B}_c$ deja de estar relacionado por un simple giro transversal escalado por $1/c$ de onda plana; debe satisfacer exactamente las ecuaciones de Maxwell en toda la región focal.

### Ecuación base de escalamiento y convenciones globales (Diapositiva 12)

La ecuación maestra implementada para comparar configuraciones de colisionador (Ec. (1) del artículo) es:
$$\chi_{\max} = \kappa \cdot \left(\frac{\varepsilon}{1\,\mathrm{GeV}}\right) \cdot \left(\frac{P}{1\,\mathrm{PW}}\right)^{1/2} \cdot \left(\frac{\lambda}{1\,\mu\mathrm{m}}\right)^{-1},$$
donde $\kappa$ (o $\kappa_{\mathrm{eff}}$ al incluir perfil realista y pérdidas) mide la eficiencia geométrica del enfoque.

| Convención | Regla unificada en toda la simulación | Implicación física |
| :--- | :--- | :--- |
| **Unidades** | **Sistema Internacional (SI)** estricto (`m`, `s`, `rad/s`, `V/m`, `T`, `W`) | $a_0 = \frac{eE}{m_e c \omega_0}$ y $\chi$ son cantidades derivadas de diagnóstico; los campos guardados no dependen de elecciones arbitrarias de normalización. |
| **Geometría de choque** | Láser converge hacia **$-\hat{\mathbf{y}}$**; electrones entran por **$+\hat{\mathbf{y}}$** | En polarización lineal ($z$-lineal), en el foco $\mathbf{E} \parallel +\hat{\mathbf{z}}$ y $\mathbf{B} \parallel -\hat{\mathbf{x}}$. Así $\mathbf{v} \times \mathbf{B} = (v\hat{\mathbf{y}})\times(-B\hat{\mathbf{x}}) = +vB\hat{\mathbf{z}}$ suma constructivamente con $\mathbf{E}$ (maximizando $\chi$) y garantiza flujo neto de Poynting $S_y < 0$. |
| **Convención fasorial** | $\mathbf{E}(\mathbf{r}, t) = g(t+\delta t)\sum_k \mathrm{Re}\!\left[\mathbf{E}_c^{(k)}(\mathbf{r})\,e^{+i\omega_k(t+\delta t)}\right]$ | **Signo respecto al artículo:** Olofsson y Gonoskov usan $e^{-i\omega t}$ (complejo conjugado). Con $e^{+i\omega t}$, la ley de Faraday $\nabla\times\mathbf{E} = -\partial_t\mathbf{B}$ fija $\mathbf{B}_c = +\frac{i}{\omega}\nabla\times\mathbf{E}_c$. |
| **Duración FWHM** | $\tau_{\mathrm{FWHM}}$ mide el ancho completo a media altura de la **intensidad** | La envolvente gaussiana del campo eléctrico es $g(t) = \exp\!\left(-t^2/(2\sigma_t^2)\right)$ con $\sigma_t = \tau_{\mathrm{FWHM}}/\sqrt{4\ln 2}$. Para 5 ciclos a $\lambda_0 = 0.8\,\mu\mathrm{m}$, $\tau_{\mathrm{FWHM}} \approx 13.34\,\mathrm{fs}$. |
| **$f$-number** | $f = \frac{L}{2R_{\max}}$, $\theta_{\max} = 2\arctan\!\left(\frac{1}{4f}\right)$ | Para $f = 0.25$ se obtiene $\theta_{\max} = 90^\circ$ (recolección hemisférica completa). Para $f < 0.25$, el espejo supera el plano $y = 0$. |

---

## 4. Diseño e implementación del sistema óptico (Diapositivas 14–15)

### 4.1 Parametrización del haz, apodización y decisión de incidencia colimada

El módulo óptico modela dos láseres de referencia mediante un único flujo parametrizable:
- **Láser clase petavatio del artículo:** $\lambda_0 = 0.8\,\mu\mathrm{m}$, potencia nominal $P = 1\,\mathrm{PW}$, pulso de $5$ ciclos ($\tau_{\mathrm{FWHM}} \approx 13.34\,\mathrm{fs}$).
- **Láser Ti:Sapphire de la UNAL:** $\lambda_0 = 0.8\,\mu\mathrm{m}$ (sintonizable en $390\text{–}1040\,\mathrm{nm}$), potencia pico $P = 13\,\mathrm{kW}$, duración $\tau_{\mathrm{FWHM}} = 170\,\mathrm{fs}$.

Antes del espejo parabólico, la amplitud incidente en función del radio normalizado $r = R/R_{\max} \in [0, 1]$ combina un haz gaussiano fuente con un **apodizador super-gaussiano de orden $m = 8$**:
$$E_{\mathrm{inc}}(r) = \exp\!\left(-\frac{r^2}{(w_0/R_{\max})^2}\right)\,\exp\!\left(-r^{2m}\right) = \exp\!\left[-(r/0.7)^2\right]\exp(-r^{16}), \qquad \frac{w_0}{R_{\max}} = 0.7, \quad m = 8.$$
El apodizador suaviza gradualmente los bordes en $r \to 1$ para suprimir anillos de difracción dura sin perder demasiada potencia.

**Decisión de modelado (incidencia colimada pre-espejo):**  
Modelamos deliberadamente el haz incidente al espejo como un frente plano colimado para no introducir aberraciones arbitrarias no medidas del tren óptico previo; toda la física difractiva de alta apertura numérica se resuelve exactamente en la reflexión parabólica y en la integral vectorial de Debye.

---

### 4.2 Comparación frente a la Ecuación (13): métricas ponderadas por área y transmisión óptica

En la **Sección IV** del artículo (**Ec. (13)**), la onda bidipolar perfecta requiere un perfil de intensidad incidente sobre el espejo parabólico dado por:
$$I^p_{\mathrm{ideal}}(R) \propto \left[\left(\frac{R}{2L}\right)^2 + 1\right]^{-4} = \left[\left(\frac{r}{4f}\right)^2 + 1\right]^{-4}.$$

Implementamos tres mejoras clave respecto a una comparación radial elemental:

1. **Métricas ponderadas por elemento de área circular ($2\pi R\,dR$):**  
   El espejo es un disco 2D, por lo que cada anillo radial aporta un peso proporcional a $2\pi R\,dR$. Promediar uniformemente en $R$ sobre-representaría el eje central ($r \approx 0$). Por ello definimos sobre la medida normalizada $2r\,dr$ en $r \in [0, 1]$:
   $$\mathrm{MSE} = \int_0^1 \left[I_{\mathrm{real}}(r) - I_{\mathrm{ideal}}(r)\right]^2 2r\,dr, \qquad \mathrm{RMSE} = \sqrt{\mathrm{MSE}},$$
   junto con la correlación de Pearson ponderada por área $r$.

2. **Aclaración esencial sobre normalización (pico vs. potencia unitaria):**  
   - Cuando ambas curvas se escalan a su pico central **$I^p(0) = 1$** (como se grafica en la Diapositiva 14), coinciden estrechamente con **`RMSE = 0.0586`** y correlación **`r = 0.99978`**.
   - Cuando ambos perfiles se normalizan a **potencia total unitaria** ($\int_0^1 I(r)\,r\,dr = 1$) para compararlos a igualdad de potencia incidente, el haz gaussiano apodizado —que cae más rápido hacia el borde— concentra más potencia cerca del eje (pico central `8.46` frente a `6.86` del perfil ideal). Por esa concentración central, el **`72%` del error cuadrático ponderado proviene de $r < 0.5$** y solo el `24%` de $r > 0.75$, arrojando **`MSE = 0.2972`**, **`RMSE = 0.5451`** (`27.26%` relativo).

3. **Transmisión óptica total integrada en $\kappa_{\mathrm{eff}}$:**  
   Un haz gaussiano real pierde potencia antes de llegar al foco por dos mecanismos:
   - **Truncamiento de apertura ($R > R_{\max}$):** $T_{\mathrm{apertura}} = 1 - \exp\!\left(-2/(w_0/R_{\max})^2\right) = 98.31\%$.
   - **Atenuación del apodizador super-gaussiano ($R \le R_{\max}$):** $T_{\mathrm{apod}} = \frac{\int_0^1 |E_{\mathrm{src}} A|^2 r\,dr}{\int_0^1 |E_{\mathrm{src}}|^2 r\,dr} = 98.20\%$.
   - **Transmisión neta:** $T_{\mathrm{total}} = T_{\mathrm{apertura}}\cdot T_{\mathrm{apod}} = 96.54\%$.  
   En consecuencia, una fuente de $1.00\,\mathrm{PW}$ entrega $9.654 \times 10^{14}\,\mathrm{W}$ efectivos al foco (y $13\,\mathrm{kW}$ entregan $12.55\,\mathrm{kW}$). Las amplitudes del campo focal y el factor de enfoque $\kappa_{\mathrm{eff}}$ escalan por $\sqrt{T_{\mathrm{total}}} = \sqrt{0.9654} = 0.9825$ (una caída de **$-1.75\%$** por transmisión). Sumada al desacople de perfil radial ($-1.5\%$, donde $\kappa$ pasa de $4.915$ a $4.839$), la reducción total respecto al ideal a $f = 0.25$ es **$-3.3\%$** ($\kappa_{\mathrm{eff,neto}} = 4.756$ en grilla $64^3$ / $4.754$ en cuadratura de barrido). Además, $w_0/R_{\max} = 0.7$ constituye el compromiso óptimo específicamente en **$f = 0.25$**.

---

### 4.3 Espejo parabólico exacto, integral de Debye, polarización y referencia Fig. 4

1. **Mapeo geométrico y reflexión local exacta:**  
   Cada radio incidente normalizado $r = R/R_{\max}$ corresponde al ángulo polar de convergencia $\theta$ según:
   $$r(\theta) = \frac{\tan(\theta / 2)}{\tan(\theta_{\max} / 2)}.$$
   En cada punto del paraboloide calculamos la normal unitaria $\mathbf{N} \propto \hat{\mathbf{y}} - \mathbf{n}$ (físicamente equivalente a $\mathbf{n} - \hat{\mathbf{y}}$), aplicamos la reflexión especular vectorial sin aproximación paraxial:
   $$\mathbf{E}^p = \mathbf{E}_{\mathrm{inc}} - 2(\mathbf{E}_{\mathrm{inc}}\cdot\mathbf{N})\mathbf{N}$$
   y multiplicamos por el **Jacobiano de amplitud del paraboloide** $2 / (1 + \cos\theta)$, derivado de la razón diferencial de áreas $\frac{R\,dR}{\sin\theta\,d\theta} = L^2\left(\frac{2}{1+\cos\theta}\right)^2$, válido incluso cuando $f < 0.25$ ($\theta > 90^\circ$).

2. **Cuadratura vectorial 3D de Debye para $\mathbf{E}_c$ y $\mathbf{B}_c$ simultáneos:**  
   Sobre la esfera unitaria de direcciones $\mathbf{n}$ integramos el espectro angular hacia el foco:
   $$\mathbf{E}_c(\mathbf{r}) \propto \iint \mathbf{E}_{\mathrm{ff}}(\mathbf{n})\,e^{-i k\,\mathbf{n}\cdot\mathbf{r}}\,d\Omega, \qquad \mathbf{B}_{\mathrm{ff}}(\mathbf{n}) = \frac{1}{c}\,\mathbf{n} \times \mathbf{E}_{\mathrm{ff}}(\mathbf{n}),$$
   evaluando la integral vectorizada por anillos polares y acumulando $\mathbf{B}_c$ en paralelo para evitar errores numéricos de diferenciación finita. Finalmente aplicamos una **alineación de fase global** en el punto de máxima intensidad de $\mathbf{E}_c$ (con preferencia por $E_z$ en caso de empate), de modo que el campo eléctrico real alcance su máximo positivo en $t = 0$.

3. **Soporte completo para polarización lineal (LP) y circular (CP):**  
   - **Polarización $z$-lineal (LP):** el campo oscila en $\pm\hat{\mathbf{z}}$ con pico $a_{\max} = 500.8$ ($\chi_{\max}/\mathrm{GeV} = 5.944$, $|E_0| = 2.01\times 10^{15}\,\mathrm{V/m}$) a $1\,\mathrm{PW}$ nominal con pérdidas (ideal $a_{\max} = 517.7$, $|E_0| = 2.08\times 10^{15}\,\mathrm{V/m}$), pasando por cero dos veces por ciclo.
   - **Polarización circular (CP):** se construye superponiendo dos soluciones ortogonales con desfase de $\pi/2$:
     $$\mathbf{E}_{\mathrm{ff}}^{\mathrm{CP}} = \frac{1}{\sqrt{2}}\left(\mathbf{E}_{\mathrm{ff}}^{(z)} + i\,\mathbf{E}_{\mathrm{ff}}^{(x)}\right),$$
     normalizadas a la potencia total. La amplitud instantánea rota manteniendo magnitud estacionaria $a_{\max} = 354.1 = 500.8/\sqrt{2}$ ($\chi_{\max}/\mathrm{GeV} = 4.203$). La preferencia de fase en $E_z$ mantiene exactamente el mismo origen temporal $t = 0$ entre LP y CP.

4. **Cómo la referencia de la Fig. 4 (Diapositiva 15) fija la expectativa para la Parte III:**  
   En la **Diapositiva 15** mostramos a la izquierda nuestros mapas $|E|^2$ sin pérdidas en $y = 0$ para $f = 0.25$ y a la derecha la curva teórica esperada de la **Fig. 4** de Olofsson & Gonoskov (2022) para $f \in [0.02, 2.0]$ ($\theta_{\max}$ entre $170.9^\circ$ y $14.3^\circ$).
   - El perfil ideal de la Ec. (13) crece monótonamente al cerrar el espejo hasta saturar en el límite bidipolar óptimo $\kappa_{\max} \approx 5.255$.
   - Esto fija exactamente la prueba que veremos en la **Parte III**: contrastar si un haz gaussiano realista de ancho relativo fijo ($w_0/R_{\max} = 0.7$) sigue creciendo por debajo de $f = 0.25$ o si alcanza un máximo práctico cerca de $f \approx 0.15\text{–}0.25$ y decae para $f < 0.15$ al desajustarse respecto al ancho $\sim 4f\,R_{\max}$ de la Ec. (13).

---

## 5. Acoplamiento QED, referencias esperadas y verificación numérica (Diapositivas 16–17)

### 5.1 Ecuaciones implementadas en el módulo QED (Sección V)

1. **Linealidad de Maxwell para mapas $(\varepsilon, P)$:** Un paquete focal validado en unidades SI para una potencia de referencia $P_0$ se reescala exactamente sin repetir la cuadratura 3D:
   $$\mathbf{E}_c(P) = \mathbf{E}_c(P_0)\sqrt{\frac{P}{P_0}}, \qquad \mathbf{B}_c(P) = \mathbf{B}_c(P_0)\sqrt{\frac{P}{P_0}}.$$
2. **Integrador relativista de Vay y muestreo del haz:** Propaga lotes de electrones muestreados uniformemente sobre el disco transversal ($p(b) \propto b$) y permite introducir un desfase temporal aleatorio $\delta t \sim \mathcal{N}(0, \sigma_{\delta t})$. A diferencia de otros esquemas explícitos, el integrador de Vay preserva exactamente la deriva $\mathbf{E}\times\mathbf{B}$ sin fuerza espuria cuando $\mathbf{E} + \mathbf{v}\times\mathbf{B} \approx \mathbf{0}$.
3. **Parámetro cuántico invariante $\chi$:** En cada paso se evalúa:
   $$\chi = \frac{\gamma}{E_{\mathrm{cr}}}\sqrt{\left(\mathbf{E} + \mathbf{v}\times\mathbf{B}\right)^2 - \left(\frac{\mathbf{E}\cdot\mathbf{v}}{c}\right)^2}, \qquad E_{\mathrm{cr}} = \frac{m_e^2 c^3}{e\hbar}.$$
4. **Emisión cuántica LCFA y mejoras de precisión:** Las tasas diferenciales precalculadas a partir de funciones de Bessel $K_{1/3}$ y $K_{2/3}$ se validaron y corrigieron tras una revisión física independiente:
   - Se eliminó un factor espurio `2/3` en la tasa diferencial LCFA (elevando la tasa en $1.5\times$ y corrigiendo el coeficiente asintótico a $5\pi/2$).
   - Se implementó el muestreo de fotones duros mediante una tabla inversa precalculada sobre una grilla logarítmica $t = -\ln(1 - q)$, con la función de supervivencia integrada desde el extremo de alta energía.
   - En modo ponderado se acumulan la media y la varianza de pérdidas pequeñas por paso sin descartarlas silenciosamente.
   - *Nota sobre el límite LCFA en UNAL:* A $13\,\mathrm{kW}$, $a_0 \approx 1.8\times 10^{-3} \ll 1$ cae en régimen perturbativo; aun así, el resultado nulo de fotones duros se sostiene cinemáticamente porque en dispersión Compton lineal a $10\,\mathrm{GeV}$ la fracción máxima es $\delta_{\max} \approx 0.19 < 0.5$.
5. **Cortes cinemáticos y observables de señal:** Se seleccionan fotones duros con fracción de energía $\delta = \hbar\omega/\varepsilon > 0.5$ y ángulo de desviación $\alpha$ superior al umbral dependiente de polarización:
   $$\alpha > \begin{cases} 0.6\,a_{\max}/\gamma & (\text{LP}) \\ 0.7\,a_{\max}^{\mathrm{CP}}/\gamma & (\text{CP}) \end{cases}, \qquad \sigma = \frac{N_{\mathrm{signal}}}{n_e\,\tau_l\,c}, \qquad \eta = \frac{N_{\mathrm{signal}}}{N_{\mathrm{total}}},$$
   de donde se deduce el número de disparos necesarios para una detección con significancia $3\sigma$.

### 5.2 Cómo los mapas esperados del artículo (Diapositiva 16 · Fig. 5) guían la Parte III

En el panel derecho de la **Diapositiva 16** presentamos la gráfica de referencia teórica de la **Sección V** del artículo (**Fig. 5**):
- **Mapas esperados de sección eficaz $\sigma$ y pureza $\eta$ en el plano $(\varepsilon, P)$:** establecen el paisaje de operación del colisionador desde $0.1\,\mathrm{GeV}$ hasta $1\,\mathrm{TeV}$ y de $< 1\,\mathrm{TW}$ hasta $> 1\,\mathrm{PW}$, comparando polarización lineal `(a)` y circular `(b)` (con referencias como *Gemini* y contornos de $\chi_{\max}/2 = 1, 10, 100, 1000$). En la Parte III compararemos directamente los mapas generados por nuestra simulación con haz gaussiano apodizado frente a esta referencia para ubicar la ventana óptima de $3\sigma$ y evaluar la brecha del láser UNAL ($13\,\mathrm{kW}$).

### 5.3 Pruebas de verificación del sistema (Diapositiva 17)

| Prueba física / numérica | Qué verifica | Resultado verificado |
| :--- | :--- | :--- |
| **Autoconsistencia analítica** | Al pasar el perfil ideal de la Ec. (13) por la reflexión parabólica se debe recuperar el campo lejano bidipolar teórico. | Solapamiento $> 99.99\%$ ($1.00000000$ en LP y CP) |
| **Conservación de potencia** | Flujo neto firmado de Poynting $\int S_y\,dx\,dz$ en $y=0$ medido a $f=0.25$ (y cuando $f < 0.25$, el flujo esperado pondera cada rayo por $\mathrm{sign}(n_y)$ para contabilizar haces con $n_y > 0$). | Error relativo $= 1.50\%$ en grilla $64^3$ (umbral $< 10\%$) |
| **Consistencia de Faraday** | El campo $\mathbf{B}_c$ acumulado en la cuadratura de Debye se contrasta contra $+\frac{i}{\omega}\nabla\times\mathbf{E}_c$. | Error $L_2$ relativo $\approx 8.7\%$ ($32^3, \Delta=\lambda/8$; dominado por diferencias finitas del rotacional, umbral $< 15\%$) |
| **Batería de pruebas** | Pruebas unitarias y de integración extremo a extremo (óptica + contrato de datos + Vay + LCFA). | `55/55` pruebas aprobadas (`pixi run test`) |

---

## 6. Guion sugerido por diapositiva (Diapositivas 9–17, ~6 min 45 s)

| Diapositiva | Tiempo | Puntos clave a comunicar (incluye referencias exactas al artículo para el orador) |
| :--- | :--- | :--- |
| **9. Portada Parte II** | `0:00 – 0:20` (20 s) | Introducir el paso del marco teórico del artículo a nuestra implementación computacional end-to-end (óptica + acoplamiento QED). |
| **10. Planteamiento y alcance** | `0:20 – 1:05` (45 s) | Explicar la arquitectura en dos módulos independientes: óptica no paraxial (**Secciones III–IV**, perfil ideal **Ec. (13)**) en Python/NumPy y transporte QED (**Sección V**) en Numba JIT, cubriendo $1\,\mathrm{PW}$ y $13\,\mathrm{kW}$ con parámetros UNAL (GOIC/GOA). |
| **11. Esquema físico y flujo** | `1:05 – 2:00` (55 s) | Recorrer la **Fig. 3** de arriba a abajo (pulso láser + espejo plano $45^\circ$ + parabólico $f=0.25$ + foco $\vec{E},\vec{B}$ / inserto CP + haz de electrones + detector + vista superior) y enlazar cada pieza con las 6 etapas abajo hasta el paquete focal (ámbar) y colisión simulada (turquesa). |
| **12. Objetivos, ecuación base y convenciones** | `2:00 – 2:45` (45 s) | Repasar las 5 metas técnicas a la izquierda y enfatizar a la derecha la ecuación de escalamiento **Ec. (1)** ($\chi_{\max} \propto \kappa \varepsilon P^{1/2}\lambda^{-1}$) y las convenciones del contrato (SI, choque constructivo, fasor $e^{+i\omega t}$ conjugado al artículo, $f=0.25 \Rightarrow 90^\circ$). |
| **13. Fases de desarrollo** | `2:45 – 3:20` (35 s) | Mostrar las 6 fases incrementales: parametrización, conformación frente a la **Ec. (13)**, síntesis Debye 3D, barrido en $f$ equivalente a **Fig. 4**, dinámica QED de **Sección V** y validación integral. |
| **14. Sistema óptico y perfil radial** | `3:20 – 4:15` (55 s) | Señalar la **Ec. (13)** en el banner y la gráfica radial: $w_0/R_{\max}=0.7$, $m=8$, $T_{\mathrm{total}}=96.54\%$; explicar ponderación $2\pi R\,dR$ (`RMSE=0.0586`, $r=0.99978$ en pico vs. `RMSE=0.5451`, `72%` en $r<0.5$ a potencia unitaria) y reflexión parabólica exacta con Jacobiano $2/(1+\cos\theta)$. |
| **15. Síntesis Debye 3D y referencia en $f$** | `4:15 – 5:05` (50 s) | Comparar nuestros mapas $|E|^2$ en $y=0$ ($f=0.25$) a la izquierda con la curva esperada de la **Fig. 4** a la derecha. Resumir Debye + $\mathbf{B}_{\mathrm{ff}}$, LP vs. CP ($1/\sqrt{2}$ rotatorio) y el desglose `-3.3%` (`-1.5%` perfil + `-1.75%` transmisión). |
| **16. Acoplamiento QED y referencia teórica** | `5:05 – 6:00` (55 s) | Recorrer las ecuaciones implementadas de la **Sección V** (reescalado Maxwell, Vay, $\chi$, tasas LCFA con asíntota $5\pi/2$, muestreo en cola $t=-\ln(1-q)$, cortes $\delta>0.5$ y $\alpha$, $\sigma$ y $\eta$) y señalar a la derecha los mapas esperados de la **Fig. 5** ($\sigma$ y $\eta$ en LP vs. CP) que validaremos en la Parte III. |
| **17. Verificación y límites** | `6:00 – 6:45` (45 s) | Cerrar con solapamiento $>99.99\%$ al pasar la **Ec. (13)** por el espejo parabólico, flujo `1.50%`, error rotacional `8.7%`, `55/55` pruebas y los 3 límites (incluyendo Compton lineal $\delta_{\max}\approx 0.19 < 0.5$ en UNAL); dar paso a la Parte III. |

---

## 7. Preguntas probables de defensa y respuestas modelo

1. **¿Por qué necesitaban programar una integral vectorial de Debye en 3D en lugar de usar propagación paraxial convencional?**  
   *Respuesta:* Porque la aproximación paraxial supone ángulos de convergencia pequeños ($\sin\theta \approx \theta$), mientras aquí enfocamos a $f = 0.25$ ($\theta_{\max} = 90^\circ$) y barremos hasta $f = 0.02$ ($\sim 171^\circ$). En ese régimen las componentes longitudinales del campo y la rotación vectorial sobre la superficie curva del paraboloide son esenciales y solo se capturan con reflexión vectorial local e integración angular de Debye.

2. **¿Por qué en la diapositiva 14 aparecen `RMSE = 0.0586` y también `RMSE = 0.5451`?**  
   *Respuesta:* Son dos normalizaciones distintas del mismo par de perfiles. La gráfica muestra las curvas normalizadas a su pico central $I^p(0)=1$, donde el RMSE ponderado por área vale `0.0586`. En cambio, para comparar perfiles a igual potencia incidente total ($\int I\,R\,dR = 1$), el haz gaussiano más estrecho alcanza un pico central mayor (`8.46` vs. `6.86`), concentrando allí el `72%` del error cuadrático ponderado y produciendo `RMSE = 0.5451` ($r = 0.99978$).

3. **¿Cómo garantizan que el cálculo de $\mathbf{E}_c$, $\mathbf{B}_c$ y la reflexión parabólica no tenga errores de signo o de escala?**  
   *Respuesta:* Con tres verificaciones independientes: (1) al inyectar el perfil ideal de la Ec. (13) en el modelo del espejo parabólico recuperamos la solución bidipolar analítica con solapamiento $>99.99\%$ (`1.00000000`); (2) el campo $\mathbf{B}_c$ calculado directamente en Debye coincide con $+\frac{i}{\omega}\nabla\times\mathbf{E}_c$ dentro del $\approx 8.7\%$ de error de diferencias finitas del rotacional ($32^3, \Delta=\lambda/8$); y (3) la integral del flujo neto de Poynting en el plano focal conserva la potencia inyectada con `1.50%` de error en grilla $64^3$.

4. **¿Por qué fue necesario ponderar el flujo esperado por $\mathrm{sign}(n_y)$ cuando $f < 0.25$?**  
   *Respuesta:* Porque al cerrar el espejo más allá de un hemisferio ($\theta_{\max} > 90^\circ$), los haces exteriores llegan al foco con componente $n_y > 0$ y cruzan el plano $y=0$ en sentido inverso ($+\hat{\mathbf{y}}$), restándose al flujo principal hacia $-\hat{\mathbf{y}}$. Como cada haz de rayos transporta su potencia completa al cruzar el plano, el flujo neto esperado debe ponderar su intensidad por $\mathrm{sign}(n_y)$.

5. **¿Por qué la polarización circular tiene un campo pico $1/\sqrt{2}$ menor que la lineal a igual potencia?**  
   *Respuesta:* A potencia total fija, en polarización lineal toda la energía oscila a lo largo de un eje ($\hat{\mathbf{z}}$), alcanzando picos instantáneos de $\pm E_0$ y pasando por cero dos veces por ciclo. En polarización circular la misma potencia media se reparte en dos componentes ortogonales desfasadas $\pi/2$, por lo que el vector eléctrico rota manteniendo una magnitud constante $E_0 / \sqrt{2}$ sin nodos en el tiempo.

6. **¿Por qué eligieron el integrador de Vay y qué corrige en el módulo QED?**  
   *Respuesta:* En haces ultrarrelativistas contrapropagantes con campos intensos, el integrador de Vay conserva exactamente la condición de equilibrio $\mathbf{E} + \mathbf{v}\times\mathbf{B} = \mathbf{0}$, evitando errores de deriva que introducen otros esquemas explícitos. En la parte cuántica LCFA, además, eliminamos un factor espurio `2/3` en la tasa diferencial e implementamos muestreo inverso en cola logarítmica $t = -\ln(1-q)$ con seguimiento ponderado de pérdidas pequeñas.

---

### Apéndice personal (solo referencia de estudio, no para las diapositivas)
- **Módulo óptico:** `src/optics/` (`constants.py`, `gaussian.py`, `focus.py`, `comparison.py`, `sweep.py`, `metadata.py`, `cli.py`).
- **Módulo de partículas:** `src/particles/` (`constants.py`, `fields.py`, `pusher.py`, `qed.py`, `chi.py`, `stats.py`).
- **Contrato:** paquetes comprimidos `.npz` validados contra `data/schema.json`; verificación completa con `pixi run test` (`55 passed`).
