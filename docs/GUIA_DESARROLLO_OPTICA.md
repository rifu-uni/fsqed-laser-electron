# Guía Rápida del Expositor — Parte II (6 a 8 minutos)

**Material:** [`docs/Desarrollo_Proyecto_QED_Optica.pptx`](Desarrollo_Proyecto_QED_Optica.pptx) (**Diapositivas 9–17**)  
**Contexto:** La **Parte I** ya explicó la motivación SFQED, el parámetro $\chi$ y por qué la onda bidipolar es óptima. **Tu rol** es explicar *cómo construimos la simulación*, *cómo modelamos un láser gaussiano real con espejo parabólico* y *cómo validamos el código* antes de mostrar los resultados en la Parte III.

> **Tu idea central en una frase:** *"Convertimos la teoría ideal en una simulación modular en unidades físicas reales (SI): primero resolvemos el enfoque vectorial exacto de un haz gaussiano realista en el espejo parabólico, y luego acoplamos ese campo focal a electrones relativistas y emisión cuántica."*

---

## 1. Tarjeta de números clave (para no memorizar)

- **Regímenes simulados ($f = 0.25 \Rightarrow \theta_{\max} = 90^\circ$):**
  - **Artículo (1 PW):** $\lambda_0 = 0.8\,\mu\mathrm{m}$, pulso de $5$ ciclos ($\tau_{\mathrm{FWHM}} \approx 13.34\,\mathrm{fs}$), electrones de $10\,\mathrm{GeV}$.
  - **UNAL (13 kW):** $\lambda_0 = 0.8\,\mu\mathrm{m}$ (sintonizable $390\text{–}1040\,\mathrm{nm}$), $\tau_{\mathrm{FWHM}} = 170\,\mathrm{fs}$.
- **Conformación gaussiana ($w_0/R_{\max} = 0.7$, apodizador orden $m = 8$):**
  - Transmisión neta: $T_{\mathrm{total}} = 96.54\%$ ($98.31\%$ apertura $\times$ $98.20\%$ apodizador).
  - Fidelidad ponderada por área ($2\pi R\,dR$): correlación $r = 0.99978$; `RMSE = 0.0586` (curvas escaladas a pico $1$) o `0.5451` (a igual potencia total, $72\%$ en $r<0.5$).
  - Impacto en $f=0.25$: $\kappa$ baja solo **$-3.3\%$** ($4.92 \to 4.756$: $-1.5\%$ perfil y $-1.75\%$ pérdidas).
- **Polarización lineal (LP) vs. circular (CP):** $a_{\max}^{\mathrm{CP}} = a_{\max}^{\mathrm{LP}}/\sqrt{2}$ ($354.1$ vs. $500.8$ a $1\,\mathrm{PW}$; $\chi/\mathrm{GeV} = 4.20$ vs. $5.94$).
- **Chequeos numéricos:** solapamiento ideal $>99.99\%$, flujo de Poynting `1.50%` ($64^3$, $<10\%$), rotacional `8.7%` ($<15\%$), **`55/55` pruebas**.

---

## 2. Guion por diapositiva (Diapositivas 9–17 · ~6 min 45 s)

| Diap. | Tiempo | Qué señalar en pantalla | Qué decir (en tus palabras) |
| :--- | :---: | :--- | :--- |
| **9** | `0:00–0:20` | Título Parte II | *"Ya vista la teoría, pasamos a cómo la implementamos computacionalmente de extremo a extremo: óptica no paraxial y dinámica cuántica de electrones."* |
| **10** | `0:20–1:05` | Dos cajas (Óptica / Partículas) + Parámetros UNAL | *"Separamos el sistema en dos módulos independientes conectados solo por un paquete 3D validado. El módulo óptico construye el campo focal vectorial exacto; el de partículas lo usa para propagar electrones y simular emisión gamma. Así podemos comparar tanto el caso de 1 PW como los 13 kW del láser UNAL."* |
| **11** | `1:05–2:00` | Diagrama del experimento arriba (Fig. 3) + flujo de 6 bloques abajo | **Recorre de izquierda a derecha:** *"Arriba vemos el experimento real y abajo cómo lo traducimos en 6 etapas: (1–2) el pulso entra al apodizador super-gaussiano, (3) refleja en el espejo parabólico $f=0.25$ pasando al frente curvo, (4) en el foco se superponen $\mathbf{E}$ y $\mathbf{B}$ —con opción lineal o circular— donde evaluamos la integral vectorial de Debye, (5) guardamos el paquete en unidades SI y (6) inyectamos los electrones por $+\hat{y}$ contra el láser en $-\hat{y}$ hasta detectar los fotones."* |
| **12** | `2:00–2:45` | Ecuación maestra ($\chi_{\max}$) + tabla de convenciones | *"Toda la comparación entre experimentos gira alrededor de esta ley de escalamiento de $\chi_{\max}$ ($\propto \kappa \varepsilon P^{1/2}\lambda^{-1}$). A la derecha fijamos las reglas del código para no tener errores de signo: todo en SI, choque frontal constructivo ($\mathbf{E}\parallel +\hat{z}$, $\mathbf{B}\parallel -\hat{x}$), convención $e^{+i\omega t}$ (conjugada al artículo, por eso Faraday lleva signo $+$) y duración FWHM en intensidad."* |
| **13** | `2:45–3:20` | Diagrama horizontal de 6 fases | **Paso rápido (35 s):** *"En desarrollo seguimos seis hitos: parametrización del láser, conformación radial del haz, síntesis 3D por Debye, barrido de apertura, módulo QED completo y validación física cruzada."* |
| **14** | `3:20–4:15` | Ecuación de intensidad ideal + gráfica radial + reflexión parabólica | *"El perfil ideal cae rápido hacia el borde, así que lo aproximamos con un haz gaussiano ($w_0/R_{\max}=0.7$) suavizado por un apodizador de orden 8, manteniendo $96.54\%$ de transmisión y correlación $0.9998$ (ponderado por área $2\pi R\,dR$). Luego cada rayo se refleja localmente sobre el paraboloide con el Jacobiano exacto $2/(1+\cos\theta)$, sin aproximación paraxial."* |
| **15** | `4:15–5:05` | Mapas $|E|^2$ a la izquierda + gráfica teórica $\kappa(f)$ a la derecha (Fig. 4) | *"Como el espejo recoge todo el hemisferio ($90^\circ$, e incluso más allá en el barrido), evaluamos la integral vectorial 3D de Debye para $\mathbf{E}_c$ y $\mathbf{B}_c$ exactos, tanto en polarización lineal como circular ($1/\sqrt{2}$ rotatorio). En la Parte III contrastaremos nuestra simulación gaussiana ($-3.3\%$ neto en $\kappa$) contra esta curva límite esperada (Fig. 4) para ver si sigue subiendo o cae por debajo de $f=0.25$."* |
| **16** | `5:05–6:00` | Bloque de ecuaciones QED a la izquierda + mapas esperados $(\sigma, \eta)$ a la derecha (Fig. 5) | *"Para los electrones aprovechamos linealidad de Maxwell ($\sqrt{P/P_0}$) para barrer energías y potencias sin recalcular el foco. Integramos con el algoritmo de Vay, muestreamos emisión gamma desde tablas LCFA precisas (incluyendo la cola rara $\delta>0.5$) y aplicamos los cortes en energía y ángulo. A la derecha están los mapas de referencia esperada ($\sigma$ y pureza $\eta$ para LP y CP, Fig. 5) que reproduciremos y compararemos contra UNAL en la Parte III."* |
| **17** | `6:00–6:45` | 4 métricas arriba + 3 limitaciones abajo | *"Antes de los resultados verificamos la física: solapamiento $>99.99\%$ al reflejar el perfil ideal, conservación de potencia en el foco con `1.50%` de error, consistencia de Faraday (`8.7%`) y `55/55` pruebas. Cerramos anotando tres alcances: el frente previo al espejo se asume colimado, el análisis completo se presenta a continuación y en 13 kW UNAL ($a_0\sim 10^{-3}$) incluso el Compton lineal se corta antes de $\delta=0.5$. Con esto doy paso a los resultados."* |

---

## 3. Ecuaciones mostradas: qué papel cumple cada una

| Ecuación en diapositiva | Papel práctico en la simulación | Ref. papel |
| :--- | :--- | :--- |
| $\chi_{\max} = \kappa (\varepsilon/\mathrm{GeV})(P/\mathrm{PW})^{1/2}(\lambda/\mu\mathrm{m})^{-1}$ | Compara de golpe Paper PW vs. UNAL 13 kW (Diap. 12). | Ec. (1) |
| $I^p_{\mathrm{ideal}}(R) \propto [(R/2L)^2 + 1]^{-4}$ vs. $E_{\mathrm{inc}} = e^{-(r/0.7)^2}e^{-r^{16}}$ | Meta ideal vs. haz gaussiano apodizado con $T_{\mathrm{total}}=96.54\%$ (Diap. 14). | Ec. (13) / Sec. IV |
| $\mathbf{E}^p = \mathbf{E}_{\mathrm{inc}} - 2(\mathbf{E}_{\mathrm{inc}}\cdot\mathbf{N})\mathbf{N}$, Jacobiano $\frac{2}{1+\cos\theta}$ | Rota la polarización localmente en el paraboloide (válido incluso $f<0.25$, Diap. 14). | Sec. IV |
| $\mathbf{E}_c \propto \iint \mathbf{E}_{\mathrm{ff}} e^{-ik\mathbf{n}\cdot\mathbf{r}} d\Omega$, $\mathbf{B}_{\mathrm{ff}} = \frac{1}{c}\mathbf{n}\times\mathbf{E}_{\mathrm{ff}}$ | Reconstruye el foco vectorial 3D no paraxial para LP y CP (Diap. 15). | Sec. III–IV |
| $\mathbf{E}_c(P) = \mathbf{E}_c(P_0)\sqrt{P/P_0}$ + integrador Vay + LCFA ($5\pi/2\chi$) + cortes | Barre $(\varepsilon, P)$, evita deriva numérica y filtra eventos de alto $\chi$ (Diap. 16). | Sec. V |

---

## 4. Respuestas rápidas por si te preguntan (Q&A)

1. **¿Por qué integral de Debye en 3D y no propagación paraxial normal?**  
   Porque a $f = 0.25$ recolectamos todo el hemisferio ($90^\circ$) y barremos hasta $\sim 171^\circ$: aparecen componentes longitudinales fuertes y rotación 3D de polarización en el espejo que la aproximación paraxial ($\sin\theta \approx \theta$) ignora por completo.

2. **¿Por qué hay dos valores de RMSE en la Diapositiva 14 (`0.0586` y `0.5451`)?**  
   Ambos usan peso por área de disco ($2\pi R\,dR$), pero escalan distinto: `0.0586` compara las formas escaladas al pico central igual a `1` (lo que ves en la gráfica), mientras `0.5451` normaliza a potencia total unitaria (`72%` de la diferencia proviene del pico central más concentrado del gaussiano en $r < 0.5$).

3. **¿Cómo saben que no hay un error de signo en $\mathbf{E}$, $\mathbf{B}$ o en las pérdidas del espejo?**  
   Tres pruebas independientes: (i) meter el perfil ideal al espejo devuelve la onda bidipolar analítica con `>99.99%` de solapamiento; (ii) $\mathbf{B}_c$ de Debye coincide con $+\frac{i}{\omega}\nabla\times\mathbf{E}_c$; y (iii) el flujo neto de Poynting en el foco ($y=0$) conserva la potencia con apenas `1.50%` de error (`64³`).

4. **¿Por qué en polarización circular el campo pico baja $1/\sqrt{2}$ respecto a la lineal?**  
   A igual potencia media, la lineal concentra toda la energía en un eje alcanzando $\pm E_0$ y pasando por cero dos veces por ciclo; la circular reparte esa potencia en dos ejes desfasados $90^\circ$ con magnitud rotatoria constante $E_0/\sqrt{2}$, mejorando la correlación ángulo–$\chi$ aunque reduzca el pico.

5. **¿Por qué usaron Vay y para qué sirvió reescalar por $\sqrt{P/P_0}$?**  
   Vay conserva exactamente el equilibrio $\mathbf{E}+\mathbf{v}\times\mathbf{B}=0$ para electrones ultrarrelativistas contrapropagantes; y como las ecuaciones de Maxwell en vacío son lineales, escalar un único campo base por $\sqrt{P/P_0}$ permite explorar decenas de potencias con exactitud vectorial en segundos.
