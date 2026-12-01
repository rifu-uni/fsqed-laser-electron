# Guía de Estudio y Diseño Técnico: Módulo Óptico y Pipeline Integrado SFQED

**Documento de acompañamiento a:** [`docs/Desarrollo_Proyecto_QED_Optica.pptx`](Desarrollo_Proyecto_QED_Optica.pptx)  
**Artículo de referencia:** C. Olofsson y A. Gonoskov, *"Attaining a strong-field QED signal at laser-electron colliders with optimized focusing"*, *Phys. Rev. A* **106**, 063512 (2022).  
**Rama / estado de referencia:** `dev` (`55/55` pruebas pasando con `pixi run test`).

---

## 1. Visión general y evolución arquitectónica

### ¿Por qué reemplazamos la propuesta original basada en LightPipes?

En el diseño preliminar del curso ([`docs/Proyecto_QED_Campo_Fuerte.pptx`](Proyecto_QED_Campo_Fuerte.pptx)) se proponía simular la propagación óptica con **LightPipes**. Al implementar y contrastar el modelo físico del artículo de Olofsson y Gonoskov surgieron tres incompatibilidades fundamentales:

1. **Carácter escalar y paraxial de LightPipes:** LightPipes propaga una única envolvente escalar usando aproximación paraxial (ángulos pequeños, $\sin\theta \approx \theta$). Sin embargo, la geometría bidipolar propuesta en el artículo opera típicamente a **$f = 0.25$** (ángulo máximo polar $\theta_{\max} = 90^\circ$, todo el hemisferio frontal) e incluso se barre hasta **$f = 0.02$** ($\theta_{\max} \approx 170.9^\circ$). A estas aperturas numéricas extremas:
   - Aparecen componentes longitudinales intensas ($E_y$ en nuestra geometría).
   - El campo magnético $\mathbf{B}$ deja de ser una simple rotación transversal escalada por $1/c$ en ondas planas paraxiales; debe satisfacer exactamente las ecuaciones vectoriales de Maxwell.
   - La curvatura del paraboloide transforma un campo linealmente polarizado incidente en una distribución vectorial 3D no trivial sobre la esfera de referencia.
2. **Necesidad de un campo electromagnético 3D completo $(\mathbf{E}, \mathbf{B})$:** El módulo de partículas necesita evaluar $\mathbf{E}(\mathbf{r}, t)$ y $\mathbf{B}(\mathbf{r}, t)$ en cada paso del integrador relativista para calcular tanto la fuerza de Lorentz como el parámetro cuántico no lineal $\chi$.
3. **Separación limpia de responsabilidades:** Reemplazamos LightPipes por un **solver vectorial no paraxial** basado en la integral angular de Debye (`src/optics`), desacoplado de la dinámica de partículas (`src/particles`) para validar independientemente la conservación de flujo electromagnético, comparar configuraciones ópticas (ideal vs. gaussiana realista, LP vs. CP, láser del paper vs. láser UNAL) y reutilizar paquetes focales ya sintetizados.

### Arquitectura en dos paquetes desacoplados

El repositorio está dividido en dos paquetes independientes en `src/`:

- **`src/optics`**: modulación del haz incidente, reflexión vectorial en el espejo parabólico, integración angular de Debye en 3D, verificación de conservación de energía y generación de paquetes focales `.npz`.
- **`src/particles`**: lectura y validación del paquete focal, propagación relativista de electrones (Pusher Vay/Boris), emisión estocástica de fotones QED en aproximación localmente constante (LCFA), cortes experimentales de selección y estadística de detección a $3\sigma$.

Ambos paquetes **no se importan entre sí**: su único canal de comunicación es el **contrato de datos** en archivos comprimidos `.npz` que cumplen estrictamente el esquema [`data/schema.json`](../data/schema.json).

---

## 2. Convenciones físicas globales (no negociables)

Para evitar errores de signos o factores de escala entre módulos, todo el repositorio obedece seis convenciones fijas:

| Convención | Regla adoptada en el código | Justificación / Consecuencia |
| :--- | :--- | :--- |
| **Unidades** | **SI estricto** (`m`, `s`, `rad/s`, `V/m`, `T`, `W`) | El parámetro relativista $a_0 = \frac{eE}{m_e c \omega_0}$ y $\chi$ se derivan solo para reporte o física de partículas; nunca se almacenan mallas en unidades normalizadas. |
| **Disposición de mallas** | `Ec` y `Bc` tienen forma `(Nf, 3, Nz, Ny, Nx)` (`complex128`) | Ejes espaciales lentos-a-rápidos `(z, y, x)` con paso uniforme `step = span / n` y origen centrado (`start = -(n // 2) * step`), componentes vectoriales `(x, y, z)` en el eje `1`. |
| **Geometría de colisión** | Láser viaja hacia **$-\hat{\mathbf{y}}$**; electrones entran por **$+\hat{\mathbf{y}}$** | En polarización lineal `"z-linear"`, en el foco $\mathbf{E} \parallel +\hat{\mathbf{z}}$ y $\mathbf{B} \parallel -\hat{\mathbf{x}}$. Así $\mathbf{v} \times \mathbf{B} = (v\hat{\mathbf{y}}) \times (-B\hat{\mathbf{x}}) = +vB\hat{\mathbf{z}}$ suma constructivamente con $\mathbf{E}$, maximizando la aceleración transversal y $\chi$ (y manteniendo el flujo de Poynting $S_y < 0$). |
| **Convención fasorial** | $\mathbf{E}(\mathbf{r}, t) = g(t+\delta t)\sum_k \mathrm{Re}\!\left[\mathbf{E}_c^{(k)}(\mathbf{r})\,e^{+i\omega_k(t+\delta t)}\right]$ | **Ojo al signo:** El artículo usa $e^{-i\omega t}$ (el complejo conjugado). Con $e^{+i\omega t}$, la ley de Faraday $\nabla\times\mathbf{E} = -\partial_t \mathbf{B}$ implica $\mathbf{B}_c = +\frac{i}{\omega}\nabla\times\mathbf{E}_c$. |
| **Duración del pulso** | $\tau_{\mathrm{FWHM}}$ es el ancho completo a media altura de la **intensidad** | La envolvente gaussiana del campo eléctrico es $g(t) = \exp\!\left(-t^2/(2\sigma_t^2)\right)$ con $\sigma_t = \tau_{\mathrm{FWHM}} / \sqrt{4\ln 2}$ (`FWHM_TO_FIELD_SIGMA` en `constants.py`). Para 5 ciclos a $\lambda_0 = 0.8\,\mu\mathrm{m}$, $\tau_{\mathrm{FWHM}} \approx 13.34\,\mathrm{fs}$. |
| **$f$-number** | $f = \frac{L}{2 R_{\max}}$, $\theta_{\max} = 2\arctan\!\left(\frac{1}{4f}\right)$ | Con $f = 0.25$ se obtiene $\theta_{\max} = \pi/2$ ($90^\circ$), es decir, el espejo recolecta todo el hemisferio anterior. Con $f < 0.25$ el espejo supera el plano $y=0$ y recolecta $\theta > 90^\circ$. |

---

## 3. Recorrido técnico módulo por módulo de `src/optics`

### 3.1 `constants.py`, `metadata.py` y `cli.py`

- **`src/optics/constants.py`**: centraliza constantes físicas CODATA exactas (`C_LIGHT`, `EPS0`, `MU0`, `E_CHARGE`, `M_ELECTRON`, `E_CRIT` / `E_SCHWINGER`, `HBAR`) y conversiones (`omega_from_lambda`, `e_field_to_a0`, `tau_fwhm_to_sigma_t`, `tau_fwhm_from_cycles`, `theoretical_chi_max`). Recordar la fórmula de escalamiento del parámetro cuántico en el límite bidipolar:
  $$\chi_{\max}(\mathrm{GeV}) \approx 5.25 \left(\frac{P}{\mathrm{PW}}\right)^{1/2} \left(\frac{\mu\mathrm{m}}{\lambda_0}\right) \left(\frac{\varepsilon}{\mathrm{GeV}}\right)$$
  Notar la dependencia clave a potencia fija: **$\chi_{\max} \propto 1/\lambda_0$** (disminuir $\lambda_0$ concentra más energía por unidad de longitud de onda y aumenta el campo pico).
- **`src/optics/metadata.py`**: construye el diccionario `metadata` y lo valida contra `data/schema.json` antes de escribir el `.npz`.
- **`src/optics/cli.py`**: expone la interfaz de línea de comandos con dos configuraciones predefinidas (`preset_parameters`):
  - `--preset paper`: $\lambda_0 = 0.8\,\mu\mathrm{m}$, $P = 1\,\mathrm{PW}$, $5$ ciclos ($\tau_{\mathrm{FWHM}} \approx 13.34\,\mathrm{fs}$), $f = 0.25$, $w_0/R_{\max} = 0.7$, apodizador orden $m = 8$.
  - `--preset unal`: $\lambda_0 = 0.8\,\mu\mathrm{m}$, $P = 13\,\mathrm{kW}$, $\tau_{\mathrm{FWHM}} = 170\,\mathrm{fs}$ (parámetros del Ti:Sapphire del campus UNAL, sintonizable entre $390\text{–}1040\,\mathrm{nm}$ mediante `--lambda0-m`).
  - **Contabilidad de pérdidas (`--account-for-losses`, activa por defecto):** En modo `gaussian`, `generate_field_pack` multiplica la potencia entregada al foco por $T_{\mathrm{total}} = 0.9654$. Así, `power_W` en el paquete `.npz` reporta la potencia real tras apertura y apodizador ($\approx 9.654 \times 10^{14}\,\mathrm{W}$ para $1\,\mathrm{PW}$ nominal, o $\approx 12.55\,\mathrm{kW}$ para UNAL). Se puede desactivar con `--no-account-for-losses`.

---

### 3.2 `gaussian.py`: perfil incidente y por qué asumimos incidencia colimada

El archivo `src/optics/gaussian.py` implementa el perfil transversal del haz en función del radio normalizado $r = R / R_{\max} \in [0, 1]$ antes de reflejarse en el paraboloide:

1. **Haz fuente gaussiano (`gaussian_source`):**
   $$E_{\mathrm{src}}(r) = \exp\!\left(-\frac{r^2}{(w_0/R_{\max})^2}\right)$$
2. **Apodizador super-gaussiano (`apodizer`):**
   $$A(r) = \exp\!\left(-r^{2m}\right), \quad m = 8$$
   El apodizador suaviza de forma continua la intensidad cerca del borde $r = 1$ para evitar un corte discontinuo que generaría difracción dura en el foco. El perfil realista completo (`gaussian_incident_amplitude`) es el producto $E_{\mathrm{src}}(r)\,A(r)$.
3. **Perfil ideal de referencia Ec. (13) (`ideal_incident_amplitude`):** En la Sección IV del artículo (Ec. 13), Olofsson y Gonoskov muestran que un haz incidente cuya intensidad radial sigue:
   $$I^p(r) \propto \left[\left(\frac{r}{4f}\right)^2 + 1\right]^{-4} \quad \Longleftrightarrow \quad \left[\left(\frac{R}{2L}\right)^2 + 1\right]^{-4}$$
   reproduce exactamente el campo bidipolar eléctrico al reflejarse en el espejo parabólico (puesto que $R / (2L) = r\,R_{\max}/(2L) = r/(4f)$).

**Decisión clave de diseño (sin propagación paraxial previa inventada):**  
Optamos deliberadamente por tratar el haz incidente al espejo como **colimado** (fase plana antes del paraboloide) y no añadir errores arbitrarios de propagación pre-espejo. Si en el futuro se quisiera incluir divergencia o aberraciones del tren óptico previo, bastaría propagar el campo con FFT 2D e inyectar una envolvente compleja como `incident_amplitude` en `mirror_reflection_far_field` sin tocar el resto del solver.

---

### 3.3 `focus.py`: espejo parabólico exacto, cuadratura Debye, `LP` vs. `CP` y flujo esperado

Este es el núcleo matemático de `src/optics`. Su lógica sigue cuatro pasos limpios:

#### Paso A — Mapeo geométrico y reflexión vectorial en el espejo parabólico (`mirror_reflection_far_field`)
Para un rayo paralelo al eje $+\hat{\mathbf{y}}$ a radio $R$ que se refleja hacia el origen bajo un ángulo polar $\theta$ respecto al eje de enfoque ($-\hat{\mathbf{y}}$):
$$r(\theta) = \frac{R}{R_{\max}} = \frac{\tan(\theta / 2)}{\tan(\theta_{\max} / 2)}$$
La normal unitaria local del paraboloide en `mirror_normal(n)` es $\mathbf{N} \propto \hat{\mathbf{y}} - \mathbf{n}$ normalizado (equivalente físicamente a $\mathbf{n} - \hat{\mathbf{y}}$ porque la reflexión es invariante ante $\mathbf{N} \to -\mathbf{N}$), y el campo eléctrico reflejado en campo lejano sigue la reflexión especular exacta:
$$\mathbf{E}_{\mathrm{refl}} = \mathbf{E}_{\mathrm{inc}} - 2(\mathbf{E}_{\mathrm{inc}} \cdot \mathbf{N})\mathbf{N}$$
junto con el **Jacobiano de amplitud del espejo parabólico**:
$$J(\theta) = \frac{2}{1 + \cos\theta}$$
Este factor proviene de conservar la potencia diferencial entre el anillo incidente $2\pi R\,dR$ y el ángulo sólido reflejado $2\pi\sin\theta\,d\theta$ en un paraboloide, ya que $\frac{R\,dR}{\sin\theta\,d\theta} = L^2 \left(\frac{2}{1+\cos\theta}\right)^2$. Funciona hasta $\theta < \pi$ (es decir, incluso para $f < 0.25$).

**Prueba de autoconsistencia (`ideal_far_field`):** Cuando alimentamos `ideal_incident_amplitude` (Ec. 13) a `mirror_reflection_far_field`, recuperamos exactamente la expresión analítica cerrada del campo lejano bidipolar `bi_dipole_far_field(n)` con un solapamiento normalizado $|\langle \mathbf{E}_{\mathrm{bi}} | \mathbf{E}_{\mathrm{ideal}}\rangle| = 1.00000000$ tanto en LP como en CP.

#### Paso B — Polarización lineal (`z-linear`) vs. polarización circular (`circular`) [Funcionalidad nueva]
Originalmente el solver solo soportaba polarización lineal (`"z-linear"`). Extendimos `bi_dipole_far_field`, `mirror_reflection_far_field`, `sweep.py` y `cli.py` para aceptar `pol="circular"`:
- En `"z-linear"`, el haz incidente está polarizado en $+\hat{\mathbf{z}}$.
- En `"circular"`, construimos la superposición coherente con desfase de $\pi/2$: $\mathbf{E}_{\mathrm{ff}}^{(z)}(\mathbf{n}) + i\,\mathbf{E}_{\mathrm{ff}}^{(x)}(\mathbf{n})$ (donde $\mathbf{E}_{\mathrm{ff}}^{(x)}$ es el campo lineal rotado $90^\circ$ alrededor del eje óptico $\hat{\mathbf{y}}$), y posteriormente `focal_field_angular_spectrum` normaliza todo el paquete focal a la potencia total $P$.
- **Consecuencia física:** En campo real instantáneo, el pico lineal oscila entre $+E_0$ y $-E_0$, mientras que a igual potencia total el vector eléctrico circular gira manteniendo una magnitud instantánea constante $E_0 / \sqrt{2}$. Por eso en nuestros paquetes `.npz` a $1\,\mathrm{PW}$ (con pérdidas), Gauss LP da $a_{\max} = 500.8$ ($\chi_{\max}/\mathrm{GeV} = 5.945$) y Gauss CP da $a_{\max} = 354.1 = 500.8/\sqrt{2}$ ($\chi_{\max}/\mathrm{GeV} = 4.204$). Al alinear la fase global (`align_global_phase`), el criterio prioriza la componente $E_z$ en empates para garantizar que LP y CP compartan exactamente la misma referencia temporal $t = 0$.

#### Paso C — Síntesis Debye 3D para $\mathbf{E}_c$ y $\mathbf{B}_c$ (`focal_field_angular_spectrum`)
Para capturar toda la física no paraxial, evaluamos numéricamente la integral vectorial de Debye sobre la esfera unitaria de direcciones de propagación $\mathbf{n} = (n_x, n_y, n_z)$:
$$\mathbf{E}_c(\mathbf{r}) \propto \iint_{\Omega(\theta \le \theta_{\max})} \mathbf{E}_{\mathrm{ff}}(\mathbf{n})\,e^{-i k\,\mathbf{n}\cdot\mathbf{r}}\,d\Omega$$
donde para una onda plana propagándose en dirección $\mathbf{n}$ hacia el foco, el campo magnético exacto es:
$$\mathbf{B}_{\mathrm{ff}}(\mathbf{n}) = \frac{1}{c}\,\mathbf{n} \times \mathbf{E}_{\mathrm{ff}}(\mathbf{n})$$
**Implementación vectorizada:** Para acelerar el cálculo 3D sobre grillas $(N_z, N_y, N_x)$, factorizamos las fases por anillos polares $\theta$ usando `np.einsum` en $(x, z)$ multiplicado por la fase en $y$ (`ph_y`), acumulando simultáneamente $\mathbf{E}_c$ y $\mathbf{B}_c$ en la misma cuadratura y verificando además la coherencia frente al rotacional numérico `magnetic_field_from_curl`.

#### Paso D — Flujo esperado con signo de Poynting para $f < 0.25$ (`compute_checks`, `expected_net_y_flux`) [Corrección de auditoría]
Para verificar la conservación de energía comparamos la potencia que cruza el plano focal $y = 0$:
$$P_{\mathrm{num}} = \iint \frac{1}{2\mu_0}\mathrm{Re}\!\left(\mathbf{E}_c \times \mathbf{B}_c^*\right)_y\,dx\,dz$$
La integral numérica de Poynting siempre tuvo signo. El bug detectado en la auditoría aparecía al usar $f < 0.25$ ($\theta_{\max} > \pi/2$): parte de los haces de rayos llegan al foco desde atrás con $n_y > 0$ (cruzando $y = 0$ hacia $+\hat{\mathbf{y}}$), cancelando parcialmente el flujo hacia $-\hat{\mathbf{y}}$, mientras `compute_checks` seguía comparando el flujo neto contra $-P$ completo. Al introducir `expected_net_y_flux` —que **pondera la intensidad de cada haz de rayos por $\mathrm{sign}(n_y)$**, pues cada haz aporta su potencia total con signo al cruzar el plano— el chequeo de conservación funciona en todo el rango de $f$-numbers. En la configuración estándar $64^3$ ($f = 0.25$, caja transversal $6.4\,\mu\mathrm{m} = 8\lambda_0$), el error relativo de potencia es **`1.50%`**, muy por debajo del umbral `10%` exigido por `src/particles`.

---

### 3.4 `comparison.py` y `sweep.py`: métricas ponderadas por área, pérdidas en $\kappa_{\mathrm{eff}}$ y Fig. 4

Aquí implementamos tres mejoras clave respecto a la versión inicial del repositorio:

1. **Métricas ponderadas por área de disco ($R\,dR$) y normalización en `comparison.py`:**  
   Un promedio 1D uniforme sobre los puntos radiales $R_i$ daba igual importancia al centro ($R \approx 0$) que al borde ($R \approx R_{\max}$), violando la geometría de un espejo circular cuyo elemento de área es $2\pi R\,dR$. Ahora `_area_mean` integra con peso $r\,dr$ normalizado por $\int_0^1 r\,dr = 1/2$.
   - **Aclaración importante sobre la normalización:** En la gráfica [`06_perfil_incidente_eq13.png`](../images/06_perfil_incidente_eq13.png), ambas curvas están normalizadas a su pico central $I^p(0) = 1$ (en esa escala el `RMSE` ponderado por área es `0.059`). Sin embargo, `compare_profiles` normaliza primero ambos perfiles a **potencia total unitaria** ($\int_0^1 I(r)\,r\,dr = 1$) para compararlos a igual potencia incidente: al ser más angosto, el haz gaussiano apodizado concentra un pico mayor en el eje (`8.46` frente a `6.86` del ideal), por lo que el **`72%` del error cuadrático ponderado ocurre en $r < 0.5$** y solo el `24%` en $r > 0.75$. Los valores verificados a potencia unitaria para $f=0.25, w_0/R_{\max}=0.7, m=8$ son:
     - **`MSE`:** `0.2972`
     - **`RMSE`:** `0.5451` (`relative_rmse = 27.26%`)
     - **Correlación de Pearson $r$:** `0.999785`

2. **Transmisión óptica integrada en $\kappa_{\mathrm{eff}}$ (`aperture_transmission`, `apodizer_transmission`, `total_transmission`):**  
   Un haz gaussiano colimado pierde potencia en dos etapas físicas:
   - **Truncamiento de apertura ($R > R_{\max}$):**
     $$T_{\mathrm{apertura}} = 1 - \exp\!\left(-\frac{2}{(w_0/R_{\max})^2}\right) = 98.31\% \quad (w_0/R_{\max} = 0.7)$$
   - **Absorción del apodizador super-gaussiano dentro de $R \le R_{\max}$:**
     $$T_{\mathrm{apod}} = \frac{\int_0^1 |E_{\mathrm{src}}(r)\,A(r)|^2\,r\,dr}{\int_0^1 |E_{\mathrm{src}}(r)|^2\,r\,dr} = 98.20\% \quad (m = 8)$$
   - **Transmisión neta:** $T_{\mathrm{total}} = T_{\mathrm{ap}} \cdot T_{\mathrm{apod}} = 96.54\%$.  
   En `sweep.py`, `kappa_eff_vs_f_number` escala los campos en el foco por $\sqrt{T_{\mathrm{total}}}$ cuando se pasan pérdidas (`power_transmission`), permitiendo distinguir $\kappa_{\mathrm{eff,focal}}$ (potencia ya dentro del foco) de $\kappa_{\mathrm{eff,neto}}$ (potencia real en fuente). Nótese una pequeña diferencia numérica de cuadratura: $\kappa_{\mathrm{neto}}(f=0.25) = 4.756$ en la grilla focal $64^3$ (`outs.json`) frente a $4.754$ en el barrido 1D (`sweep.py`).

3. **Barrido Fig. 4 alineado al PDF (`default_f_number_sweep`, $f \in [0.02, 2.0]$):**  
   Extendimos el barrido para cubrir exactamente el rango completo del artículo ($170.9^\circ$ hasta $14.3^\circ$). Esto reveló un fenómeno físico notable: mientras el perfil ideal Ec. (13) sube monótonamente hasta el límite bidipolar $\kappa = 5.255$ (con $\kappa = 4.915$ en $f = 0.25$), el perfil gaussiano con **$w_0/R_{\max}=0.7$ fijo** alcanza su óptimo específico en **$f \approx 0.15\text{–}0.25$** ($\kappa_{\mathrm{neto}} = 4.754$ en $f=0.25$) y luego cae abruptamente hasta $1.397$ en $f=0.02$.  
   *¿Por qué?* Porque la relación $w_0/R_{\max}=0.7$ es óptima en $f=0.25$, pero al reducir $f < 0.15$ la distribución ideal Ec. (13) se estrecha como $\sim 4f\,R_{\max}$. Al mantener fijo $w_0/R_{\max}=0.7$, el haz gaussiano sobre-ilumina el borde del paraboloide y envía energía hacia $\theta \to 180^\circ$, donde el campo lejano bidipolar tiende a cero.

---

## 4. Puente hacia `src/particles`, auditoría física y análisis de resultados

### Flujo en `src/particles` y correcciones de la auditoría integral

1. **`fields.py` (`load_field_pack`):** Carga el `.npz`, valida `schema.json`, verifica conservación de potencia y reconstruye los campos espacio-temporales $\mathbf{E}(\mathbf{r}, t), \mathbf{B}(\mathbf{r}, t)$ mediante interpolación trilineal y suma de frecuencias.
2. **`pusher.py` (`step_vay_numba`):** Integra las ecuaciones relativistas de Lorentz usando el **integrador de Vay**, que preserva exactamente la condición de fuerza neta nula $\mathbf{E} + \mathbf{v}\times\mathbf{B} = \mathbf{0}$ en régimen ultrarrelativista (evitando errores de deriva/fase que introduce Boris cuando los campos eléctrico y magnético se cancelan parcialmente).
3. **`qed.py` (`build_lcfa_table`, `simulate_qed_ensemble`, `apply_selection_cuts`):** Evalúa la tasa diferencial de emisión sincrotrón cuántica LCFA, muestrea la energía fraccional $\delta = \hbar\omega/\varepsilon$ del fotón emitido y aplica los cortes experimentales de detección de la Sección V (fotón duro $\delta > 0.5$ con desviación fuera del cono del electrón primario $\theta_{\mathrm{dev}} > \theta_{\mathrm{cut}}$).

Durante la auditoría física independiente sobre todo el pipeline, se corrigieron tres bugs críticos/medios en `src/particles`:
- **Eliminación de factor espurio `2/3` en la tasa LCFA:** Se removió un factor `2/3` incorrecto en la tasa diferencial, lo que incrementó la tasa en $1.5\times$ y corrigió el coeficiente asintótico de $5\pi/3$ a $5\pi/2$.
- **Muestreo inverso-CDF robusto en la cola fotónica:** La emisión de alta energía se muestrea mediante una tabla inversa precalculada sobre una grilla $t = -\ln(1 - q)$, con la función de supervivencia integrada numéricamente desde el extremo de alta energía.
- **Seguimiento de pérdidas pequeñas en modo ponderado:** Se acumularon la media y la varianza de pérdidas pequeñas por paso en lugar de descartar eventos de baja probabilidad.

### Resumen maestro de métricas verificadas

| Experimento / Escenario | Parámetros principales | Resultado verificado |
| :--- | :--- | :--- |
| **Perfil incidente Ec. (13)** | $f=0.25, w_0/R_{\max}=0.7, m=8$ | Potencia unitaria: `MSE = 0.2972`, `RMSE = 0.5451` (`27.26%`), $r = 0.999785$. En escala pico $I(0)=1$: `RMSE = 0.059`. $T_{\mathrm{ap}}=98.31\%$, $T_{\mathrm{apod}}=98.20\%$, $T_{\mathrm{total}} = 96.54\%$ |
| **Paper Ideal LP** (`bi_dipole_far_field`) | $1\,\mathrm{PW}, 0.8\,\mu\mathrm{m}, 13.34\,\mathrm{fs}, f=0.25$ | $a_{\max} = 517.7$, $\chi_{\max}/\mathrm{GeV} = 6.145$, $|E_0| = 2.08\times 10^{15}\,\mathrm{V/m}$ |
| **Paper Gaussiano LP** (post-$T$) | $P_{\mathrm{foco}} = 9.654\times 10^{14}\,\mathrm{W}, f=0.25$ | $a_{\max} = 500.8$, $\chi_{\max}/\mathrm{GeV} = 5.945$, $|E_0| = 2.01\times 10^{15}\,\mathrm{V/m}$, err. flujo `1.50%` |
| **Paper Gaussiano CP** (post-$T$) | $P_{\mathrm{foco}} = 9.654\times 10^{14}\,\mathrm{W}, f=0.25$ | $a_{\max} = 354.1$ ($1/\sqrt{2}$), $\chi_{\max}/\mathrm{GeV} = 4.204$ |
| **UNAL Campus Gaussiano LP** (post-$T$) | $13\,\mathrm{kW}$ ($12.55\,\mathrm{kW}$ neto), $0.8\,\mu\mathrm{m}, 170\,\mathrm{fs}$ | $a_{\max} = 0.0018$, $\chi_{\max}/\mathrm{GeV} = 2.143\times 10^{-5}$, $|E_0| = 7.25\times 10^9\,\mathrm{V/m}$ |
| **Fig. 4 barrido** ($1\,\mathrm{PW}, 1\,\mu\mathrm{m}, 1\,\mathrm{GeV}$) | $f=0.02 \;/\; 0.25 \;/\; 2.00$ | Ideal: `5.255 / 4.915 / 1.120` · Gauss neto (cuadratura barrido): `1.397 / 4.754 / 0.937` (`4.756` en grilla $64^3$) |
| **Fig. 5 QED** ($100\,\mathrm{TW}, 10\,\mathrm{GeV}$, 5 ciclos) | Ideal LP vs. Gauss LP ($N_e = 5000$/corrida) | $\sigma = 1.84\to 1.77\times 10^{-12}\,\mathrm{cm}^2$, $\eta = 16.9\%\to 13.1\%$, disp. $3\sigma$: `~430 → ~737` (razón `~1.7×` indicativa frente a dispersión MC) |
| **Fig. 5 QED** ($100\,\mathrm{TW}, 10\,\mathrm{GeV}$, 5 ciclos) | Ideal CP vs. Gauss CP | $\sigma = 1.72\to 1.51\times 10^{-11}\,\mathrm{cm}^2$, $\eta = 59.4\%\to 49.5\%$, disp. $3\sigma$: `~3.7 → ~6.1` |
| **Fig. 5 QED** ($1\,\mathrm{PW}, 10\,\mathrm{GeV}$, Gauss CP) | Alta intensidad | $\sigma = 2.36\times 10^{-13}\,\mathrm{cm}^2$, $\eta \approx 100\%$, `~95` disp. $3\sigma$ (sube frente a `6.1` porque a $1\,\mathrm{PW}$ el electrón pierde energía antes del pico focal) |
| **Factibilidad UNAL** ($13\,\mathrm{kW}, f=0.25, \kappa_{\mathrm{net}}=4.756$) | Meta $\chi_{\max}/2 = 1$ | Falta **$8.70\times 10^7\times$** potencia ($\approx 1.13\,\mathrm{TW}$) a $10\,\mathrm{GeV}$ o **$8.70\times 10^9\times$** a $1\,\mathrm{GeV}$; a $13\,\mathrm{kW}$ exige **$\varepsilon_{\mathrm{req}} = 93.3\,\mathrm{TeV}$** ($45.5\,\mathrm{TeV}$ a $390\,\mathrm{nm}$, ganancia $2.05\times$). A $13\,\mathrm{kW}$: $\sigma$ bajo piso numérico, $\eta$ no definida. |

---

## 5. Guion de exposición diapositiva por diapositiva (~7 min 45 s)

| Diapositiva | Tiempo | Mensaje central y qué señalar |
| :--- | :--- | :--- |
| **1. Portada** | `0:00 – 0:20` (20 s) | Presentar tu responsabilidad en el proyecto: el desarrollo del módulo óptico no paraxial y su integración con la simulación SFQED y el análisis del láser UNAL. |
| **2. Arquitectura** | `0:20 – 1:05` (45 s) | Enfatizar la **decisión técnica clave**: reemplazar LightPipes (paraxial) por un solver vectorial no paraxial propio (integral de Debye) en NumPy porque $f=0.25$ equivale a $\theta_{\max}=90^\circ$. Destacar el contrato `.npz` en SI y las 55 pruebas. |
| **3. Pipeline integrado** | `1:05 – 1:55` (50 s) | Seguir de izquierda a derecha las 6 cajas: fuente gaussiana $\to$ apodizador $m=8$ $\to$ espejo parabólico $\to$ Debye 3D $\to$ **`.npz` (caja ámbar, la frontera)** $\to$ **electrón + LCFA (caja turquesa)**. Al citar Fig. 4 abajo, comparar al mismo $f=0.25$ (`4.915` vs `4.756`, `−3.3%`). |
| **4. Física óptica** | `1:55 – 2:50` (55 s) | Explicar las 3 piezas a la izquierda (reflexión local $\mathbf{E}-2(\mathbf{E}\cdot\mathbf{N})\mathbf{N}$ + Jacobiano $2/(1+\cos\theta)$, CP con envolvente constante $E_0/\sqrt{2}$ y fase alineada en $E_z$, y pérdidas $T=96.54\%$ en $\kappa_{\mathrm{eff}}$) y las 2 validaciones a la derecha (`overlap = 1.00000000` y corrección del flujo esperado `sign(n_y)` para $f < 0.25$). |
| **5. Validación Ec. (13)** | `2:50 – 3:40` (50 s) | Aclarar las dos normalizaciones: la gráfica está escalada a $I(0)=1$ (`RMSE = 0.059`), mientras las métricas del recuadro normalizan a potencia total unitaria (`RMSE = 0.545`, $r = 0.9998$), concentrándose el 72% del error cuadrático en $r < 0.5$ porque el gaussiano es más angosto. Señalar que $w_0/R_{\max}=0.7$ es óptimo en $f=0.25$. |
| **6. Síntesis Debye 3D** | `3:40 – 4:25` (45 s) | Señalar los mapas $|E|^2$ en $y=0$: lóbulo focal sub-longitud de onda. Comparar abajo los 4 números clave: ideal $517.7$ vs. gaussiano LP $500.8$ ($-3.3\%$) vs. CP $354.1$ ($1/\sqrt{2}$, $|E|$ rotatorio constante), con `1.50%` de error en Poynting. |
| **7. Fig. 4: Paper vs. UNAL** | `4:25 – 5:20` (55 s) | Explicar la caída para $f < 0.15$ manteniendo $w_0/R_{\max}=0.7$ fijo: la Ec. (13) se estrecha como $\sim 4f\,R_{\max}$, de modo que el haz gaussiano sobre-ilumina el borde hacia $\theta \to 180^\circ$. Luego pasar a la gráfica derecha: misma física óptica en ambos láseres, pero separados por un factor $2.8\times 10^5$ ($\sim 5.4$ órdenes) en campo eléctrico. |
| **8. Extensión QED (Fig. 5)** | `5:20 – 6:15` (55 s) | Explicar que se removió el factor espurio $2/3$ en LCFA. Comparar `(a)` LP (arriba) vs. `(b)` CP (abajo): en `100 TW, 10 GeV`, CP alcanza $\eta = 49.5\%$ (~6.1 disparos) y a `1 PW` llega a $\eta \approx 100\%$ (~95 disparos por enfriamiento radiativo previo al pico). Mencionar que `~1.7×` en LP es indicativo frente a la dispersión MC ($N_e=5000$). |
| **9. Factibilidad UNAL** | `6:15 – 7:10` (55 s) | Señalar la línea negra $\chi_{\max}/2=1$ en el Panel A y los dos marcadores rojos de UNAL en la zona azul inferior (y notar que en el Panel B la estrella roja marca Paper $100\,\mathrm{TW}$). Dar las cifras: faltan **$8.7\times 10^7\times$** de potencia ($\approx 1.13\,\mathrm{TW}$) para el umbral a $10\,\mathrm{GeV}$ (y $\sim 100\,\mathrm{TW}\text{–}1\,\mathrm{PW}$ para detección $3\sigma$ limpia) o electrones de **$93.3\,\mathrm{TeV}$** a $f=0.25$; sintonizar a $390\,\mathrm{nm}$ ($\chi \propto 1/\lambda_0$, Panel C1) solo aporta $2.05\times$. |
| **10. Balance y cierre** | `7:10 – 7:55` (45 s) | Recorrer la tabla de logros vs. objetivos y cerrar con las tres limitaciones asumidas (incidencia colimada, régimen LCFA $a_0 \gg 1$ sin Breit–Wheeler, partículas independientes). |

---

## 6. Preguntas probables de defensa y respuestas modelo

1. **¿Por qué no usaron LightPipes si ya estaba en la propuesta original?**  
   *Respuesta:* Porque LightPipes utiliza propagación escalar paraxial, que asume ángulos de convergencia pequeños ($\sin\theta \approx \theta$). Aquí trabajamos en $f = 0.25$ ($\theta_{\max} = 90^\circ$) y barremos hasta $f = 0.02$ ($\sim 171^\circ$), donde las componentes longitudinales y la rotación vectorial del campo al reflejarse en el paraboloide dominan el pico focal. Nuestro solver evalúa directamente la integral vectorial de Debye.

2. **¿Cómo saben que su reflexión parabólica y cuadratura Debye no tienen un error de implementación o signo?**  
   *Respuesta:* Tenemos tres verificaciones independientes: (i) al pasar la distribución ideal Ec. (13) por `mirror_reflection_far_field`, recuperamos `bi_dipole_far_field` con solapamiento normalizado $1.00000000$; (ii) $\mathbf{B}_c$ acumulado en la cuadratura coincide con $+\frac{i}{\omega}\nabla\times\mathbf{E}_c$; y (iii) la integral del flujo de Poynting en el plano focal conserva la potencia inyectada con un error de solo `1.50%` en grilla $64^3$.

3. **¿Por qué aparece un signo más en $\mathbf{B}_c = +\frac{i}{\omega}\nabla\times\mathbf{E}_c$ si en muchos libros lleva signo menos?**  
   *Respuesta:* Es exclusivamente por la convención temporal del fasor. En el código usamos $\mathrm{Re}[\mathbf{E}_c e^{+i\omega t}]$, de modo que $\partial_t \to +i\omega$ y Faraday $\nabla\times\mathbf{E} = -\partial_t \mathbf{B}$ da $\mathbf{B}_c = +\frac{i}{\omega}\nabla\times\mathbf{E}_c$. En el artículo de Olofsson y Gonoskov usan $e^{-i\omega t}$ (conjugado complejo), que produce el signo opuesto pero exactamente los mismos campos reales físicos $\mathbf{E}(\mathbf{r}, t)$ y $\mathbf{B}(\mathbf{r}, t)$.

4. **¿Por qué cae la curva gaussiana realista en la Fig. 4 cuando $f < 0.15$ si un $f$-number menor recolecta mayor ángulo sólido?**  
   *Respuesta:* Porque mantuvimos constante la relación $w_0/R_{\max} = 0.7$ (que es óptima en $f = 0.25$). Al reducir $f$ por debajo de $0.15$, el perfil ideal de la Ec. (13) se estrecha radialmente como $\sim 4f\,R_{\max}$; un haz gaussiano con ancho relativo fijo $0.7$ sobre-ilumina los anillos externos del paraboloide y dirige energía hacia $\theta \to 180^\circ$, donde el campo lejano bidipolar se anula.

5. **¿Por qué el RMSE ponderado por área vale `0.545` si en la gráfica las dos curvas parecen casi pegadas?**  
   *Respuesta:* Por dos razones: primero, la gráfica escala ambos perfiles a su pico $I(0)=1$ (`RMSE = 0.059`), mientras `compare_profiles` normaliza cada perfil a potencia total unitaria ($\int I\,R\,dR = 1$). Bajo potencia unitaria, el haz gaussiano es más angosto y eleva su pico central a `8.46` frente a `6.86` del ideal; al integrar con la medida circular $2\pi R\,dR$, el `72%` del error cuadrático ponderado proviene precisamente de esa sobre-concentración en $r < 0.5$.

6. **¿Por qué la polarización circular (CP) mejora la pureza $\eta$ frente a la lineal (LP) aunque su campo máximo $a_{\max}$ sea $1/\sqrt{2}$ menor?**  
   *Respuesta:* En polarización lineal, el campo eléctrico pasa por cero dos veces por ciclo óptico; además, en la cola ascendente del pulso el electrón emite fotones suaves de bajo $\chi$ que contaminan la estadística fuera del corte o desvían el electrón antes del pico. En CP, la magnitud $|\mathbf{E}|$ es rotatoria y constante en cada ciclo, concentrando más limpiamente la emisión dura: a $100\,\mathrm{TW}, 10\,\mathrm{GeV}$ pasa de $\eta = 13.1\%$ (LP) a $\eta = 49.5\%$ (CP), y a $1\,\mathrm{PW}$ alcanza $\eta \approx 100\%$.

7. **¿Qué cambió exactamente en el flujo de Poynting cuando $f < 0.25$?**  
   *Respuesta:* La integral numérica $\int S_y\,dx\,dz$ en $y = 0$ siempre fue con signo. El ajuste consistió en corregir el valor esperado objetivo (`expected_net_y_flux`): para $f < 0.25$ ($\theta_{\max} > 90^\circ$), los haces con $n_y > 0$ atraviesan el plano focal en dirección $+\hat{\mathbf{y}}$, por lo que la potencia neta esperada pondera la intensidad de cada haz por $\mathrm{sign}(n_y)$.

8. **¿Qué haría falta en el laboratorio de la UNAL para entrar en régimen SFQED detectable?**  
   *Respuesta:* Nuestro análisis muestra que optimizar el espejo o sintonizar la longitud de onda hasta $390\,\mathrm{nm}$ (apenas un factor $2.05\times$ gracias a $\chi \propto 1/\lambda_0$) es insuficiente por casi ocho órdenes de magnitud. Con electrones de $10\,\mathrm{GeV}$, cruzar simplemente el umbral $\chi_{\max}/2 = 1$ exige subir la potencia pico de $13\,\mathrm{kW}$ a $\approx 1.13\,\mathrm{TW}$ ($8.70\times 10^7\times$), y lograr una detección $3\sigma$ limpia con alta pureza en decenas de disparos requiere escalar hasta el régimen $\sim 100\,\mathrm{TW}\text{–}1\,\mathrm{PW}$.
