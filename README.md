# IA de Go con GPU (Atari Go y Go Estándar)

Implementación en Python, NumPy y PyTorch de un agente de Aprendizaje por Refuerzo estilo **AlphaZero** (autojuego paralelo + búsqueda MCTS/PUCT + red neuronal convolucional residual de doble cabeza) acelerado por GPU[cite: 2]. El sistema soporta **Atari Go** y **Go Estándar**, incluye transferencia de aprendizaje entre variantes y tamaños de tablero, y cuenta con herramientas de diagnóstico y recuperación frente a la saturación de la cabeza de valor[cite: 2].

---

## Características Principales

* **Motor de reglas completo (`Reglas/go_env.py`):** Implementación autocontenida para tableros desde $2\times 2$ hasta $19\times 19$ con soporte para `atari` (victoria por primera captura) y `standard` (capturas continuas, acción `pass`, regla de *ko* simple, prohibición de suicidio y conteo determinista de área con *komi*)[cite: 2]. Expone además una interfaz ligera compatible con Gym/Gymnasium (`reset`, `step`, `action_mask`)[cite: 2].
* **Arquitectura independiente del tamaño del tablero (`Trains/az_atari.py`):** Red residual totalmente convolucional (`PolicyValueNet`) con pooling adaptativo en sus cabezas de política y valor[cite: 2]. Esto permite entrenar en tableros pequeños (ej. $5\times 5$) y transferir los pesos directamente a tableros mayores (ej. $9\times 9$) o de Atari Go a Go Estándar (`--init-from-atari`)[cite: 2].
* **Autojuego paralelo con inferencia por lotes en GPU (`Trains/parallel_selfplay.py`):** Arquitectura multi-proceso (`spawn`) donde múltiples *workers* de CPU ejecutan simulaciones MCTS en paralelo mientras el proceso principal agrupa sus consultas de evaluación en lotes dinámicos (`--inference-batch-size`, `--batch-wait-ms`) para maximizar el uso de la GPU[cite: 2].
* **Estabilidad de entrenamiento y recuperación (`recovery.py`):**
  * Pérdida de valor formulada mediante *Binary Cross-Entropy* sobre *logits* (`2 * raw_value`) con suavizado de etiquetas ($0.01 / 0.99$) para evitar el desvanecimiento de gradientes cuando `tanh` se satura[cite: 2].
  * Aumento de datos mediante las 8 simetrías diedrales del tablero e intercambio aleatorio de colores absolutos en Atari Go[cite: 2].
  * Currículo de aperturas mixtas (`--initial-position mixed`) y guardia táctica en la raíz de MCTS para capturas y defensas forzadas en Atari Go[cite: 2].
  * Reinicio selectivo de la cabeza de valor y su estado en AdamW (`--reset-value`, `--clear-replay`) conservando la política aprendida[cite: 2].
* **Evaluación, diagnóstico y visualización (`Evaluates/`, `Watch/`, `Reglas/play.py`):** Enfrentamientos con colores alternados y tableros emparejados (intervalo de confianza Wilson al 95%), sondas tácticas independientes de los pesos (`diagnose_atari.py`), modo espectador bot vs. bot y consola interactiva para jugar contra la IA[cite: 2].

---

## Estructura del Repositorio

```text
IA-de-GO-con-GPU/
├── Reglas/                      # Motor del entorno y partida interactiva
│   ├── go_env.py                # Reglas de Go / Atari Go, conteo de área y RandomAgent
│   └── play.py                  # Interfaz de consola para jugar contra la IA o bot aleatorio
├── Trains/                      # Red neuronal, MCTS y bucle de entrenamiento
│   ├── az_atari.py              # PolicyValueNet, búsqueda PUCT/MCTS, self-play y train_steps
│   ├── parallel_selfplay.py     # Pool de workers CPU con batching de inferencia en GPU
│   ├── train_atari.py           # CLI principal de entrenamiento, checkpoints y transferencia
│   ├── train_go.py              # Punto de entrada para Go Estándar
│   └── training_profile.py      # Perfilado de rendimiento (cProfile / pstats)
├── Evaluates/                   # Evaluación estadística y diagnóstico táctico
│   ├── evaluate_atari.py        # Evaluación comparativa y métricas tácticas (--tactics-only)
│   ├── evaluate_go.py           # Punto de entrada de evaluación para Go Estándar
│   └── diagnose_atari.py        # Sondas aleatorias reproducibles sin guardia táctica
├── Watch/                       # Visualización de partidas entre agentes
│   ├── watch_atari.py           # Espectador en consola para Atari Go y Go Estándar
│   └── watch_go.py              # Punto de entrada de visualización para Go Estándar
├── Tests/                       # Suite de pruebas unitarias y de integración
├── recovery.py                  # Generación de posiciones tácticas y reinicio de cabeza de valor
├── GO_ESTANDAR.md               # Guía detallada de entrenamiento y métricas en Go Estándar
├── RECUPERACION.md              # Guía de recuperación de checkpoints saturados y diagnóstico
├── requirements.txt             # Dependencias base (NumPy)
└── requirements-train.txt       # Dependencias de entrenamiento e inferencia (PyTorch)
```

---

## Instalación y Configuración

Requiere **Python 3.10 o superior**[cite: 2]. Se recomienda trabajar dentro de un entorno virtual[cite: 2]:

### 1. Crear entorno e instalar dependencias (PowerShell)

* **Solo entorno y reglas (CPU):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
  ```

* **Entrenamiento e inferencia en CPU:**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\python.exe -m pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
  .\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
  ```

* **Entrenamiento e inferencia en GPU (NVIDIA CUDA / RTX 3070):**
  Instala la versión de PyTorch con soporte CUDA desde [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) y luego las dependencias del proyecto[cite: 2]:
  ```powershell
  python -m venv .venv
  # Ejemplo para CUDA (ajustar según versión de drivers):
  .\.venv\Scripts\python.exe -m pip install torch --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)
  .\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
  .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
  ```

### 2. Configurar `PYTHONPATH` y ejecutar pruebas

Dado que los módulos están organizados por carpetas (`Reglas`, `Trains`, `Evaluates`, `Watch`), añade las subcarpetas a `PYTHONPATH` antes de ejecutar los scripts o las pruebas[cite: 2]:

```powershell
$env:PYTHONPATH = ".;Reglas;Trains;Evaluates;Watch"
.\.venv\Scripts\python.exe -m unittest discover -s Tests -v
```

*(En Linux/macOS: `export PYTHONPATH=".:Reglas:Trains:Evaluates:Watch"`)*

---

## Guía de Uso

### 1. Entrenamiento de Atari Go

* **Prueba rápida de circuito (CPU):**
  ```powershell
  python Trains/train_atari.py --device cpu --channels 8 --blocks 1 --simulations 2 --games-per-iteration 2 --train-steps 2 --batch-size 8 --eval-every 1 --eval-games 2 --iterations 2 --output runs/smoke
  ```

* **Entrenamiento paralelo en GPU (ej. 18 workers CPU + RTX 3070):**
  ```powershell
  python Trains/train_atari.py --device cuda --workers 18 --threads 2 --games-per-iteration 72 --inference-batch-size 32 --batch-wait-ms 2 --size 9 --initial-position mixed --iterations 10000 --hours 2 --output runs/atari9_gpu
  ```
  *Por defecto, Atari Go inicia con 4 piedras centrales (en $9\times 9$: blancas en `E6`/`F5` y negras en `F6`/`E5`)[cite: 2]. Puede cambiarse con `--initial-position empty` o `mixed`[cite: 2].*

### 2. Recuperación de un Checkpoint Saturado

Si un modelo presenta saturación de valor (`value_saturation > 0.9`) o sesgo por color, puede recuperarse conservando el tronco convolucional y la política mientras se reinicia la cabeza de valor en un directorio nuevo (ver [`RECUPERACION.md`](RECUPERACION.md))[cite: 2]:

```powershell
python Trains/train_atari.py --resume runs/atari9_central3/latest.pt --output runs/atari9_recovery --reset-value --clear-replay --initial-position mixed --learning-rate 0.0001 --simulations 64 --device cuda --workers 40 --threads 20 --games-per-iteration 80 --inference-batch-size 40 --batch-wait-ms 1 --additional-iterations 200 --hours 0.5
```

### 3. Go Estándar y Transferencia desde Atari Go

* **Transferir conocimiento desde un modelo Atari Go a Go Estándar ($9\times 9$):**
  Copia los 6 planos de entrada comunes, los bloques residuales y la política de tablero; inicializa en cero los 3 planos nuevos y crea una cabeza de salida para `pass`[cite: 2]:
  ```powershell
  python Trains/train_go.py --init-from-atari runs/atari9_recovery/latest.pt --size 9 --komi 7.5 --device cuda --workers 40 --threads 20 --games-per-iteration 80 --simulations 64 --inference-batch-size 40 --batch-wait-ms 1 --learning-rate 0.0001 --additional-iterations 200 --hours 0.5 --output runs/go9_desde_atari
  ```

* **Entrenar Go Estándar desde cero:**
  ```powershell
  python Trains/train_go.py --size 9 --komi 7.5 --device cuda --workers 40 --threads 20 --games-per-iteration 80 --simulations 64 --output runs/go9
  ```
  *(Más detalles sobre métricas de pases, límite de jugadas y perfilado `--profile` en [`GO_ESTANDAR.md`](GO_ESTANDAR.md))[cite: 2].*

### 4. Reanudar Entrenamientos

Todos los entrenamientos guardan `latest.pt` de forma atómica cada `--checkpoint-every` iteraciones y al finalizar[cite: 2]. Ante una interrupción con `Ctrl+C`, se conserva el último checkpoint íntegro[cite: 2]:

```powershell
python Trains/train_atari.py --resume runs/atari9_gpu/latest.pt --device cuda --workers 18 --additional-iterations 500 --hours 2
```

### 5. Evaluación y Diagnóstico

* **Evaluar contra agente aleatorio o contra otro checkpoint (colores alternados):**
  ```powershell
  python Evaluates/evaluate_atari.py runs/atari9_recovery/latest.pt --device cuda --games 100 --simulations 64
  python Evaluates/evaluate_atari.py runs/atari9_recovery/latest.pt --opponent runs/atari9_central3/latest.pt --initial-position mixed --device cuda --games 40 --simulations 128
  python Evaluates/evaluate_go.py runs/go9_desde_atari/latest.pt --device cuda --games 40 --simulations 128
  ```

* **Controles tácticos fijos y sondas independientes sin guardia en raíz:**
  ```powershell
  python Evaluates/evaluate_atari.py runs/atari9_recovery/latest.pt --device cuda --simulations 128 --tactics-only
  python Evaluates/diagnose_atari.py runs/atari9_recovery/latest.pt --device cuda --output diagnostico.json
  ```

### 6. Jugar como Humano y Observar Partidas

* **Jugar por consola contra un modelo entrenado (o sin `--checkpoint` contra azar):**
  ```powershell
  python Reglas/play.py --checkpoint runs/atari9_recovery/latest.pt --human-color black --simulations 64 --device cuda
  ```
  *Formato de coordenadas soportado: notación estándar de Go (`D4`, omitiendo la columna `I`), coordenadas numéricas 1-based (`3,4`), `pass` (en Go estándar) o `quit` para salir[cite: 2].*

* **Observar partidas bot vs. bot en consola:**
  ```powershell
  python Watch/watch_atari.py runs/atari9_recovery/latest.pt --simulations 64 --delay 0.5
  python Watch/watch_go.py runs/go9_desde_atari/latest.pt --opponent runs/go9_desde_atari/model_00010.pt --games 2 --simulations 128
  ```

---

## Arquitectura Técnica y Alcance

### Representación del Estado (`encode`)

La entrada a la red es un tensor `(C, N, N)` relativo al jugador al turno (`player`)[cite: 2]:

| Planos | Variante | Descripción |
| :--- | :--- | :--- |
| `0 – 2` | Ambas | Piedras propias, piedras del rival e intersecciones vacías (`0`/`1`)[cite: 2]. |
| `3 – 4` | Ambas | Piedras propias y del rival en el tablero inmediatamente anterior (estado para *ko*)[cite: 2]. |
| `5` | Ambas | Color al turno (`1.0` si juega Negro, `0.0` si juega Blanco)[cite: 2]. |
| `6 – 8` | Go Estándar | Pases consecutivos, *komi* relativo normalizado ($\pm\text{komi}/N^2$) y fracción de jugadas restantes hasta `--max-moves`[cite: 2]. |

### Alcance de las Reglas

* **Ko simple y suicidio:** Validados en cada colocación mediante búsqueda en profundidad de grupos y libertades (`go_env.py`)[cite: 2]. No se implementa *superko* posicional ni situacional[cite: 2].
* **Cierre de partidas:** En Atari Go gana el primer jugador que capture al menos una piedra (o deje al rival sin jugadas legales)[cite: 2]. En Go Estándar la partida finaliza tras dos pases consecutivos o al alcanzar `--max-moves` ($4N^2$ por defecto), adjudicándose por conteo de área (piedras en tablero + territorio rodeado + *komi*) sin fase manual de retiro de piedras muertas[cite: 2].


## Extensión hacia un agente de aprendizaje

Para DQN, una CNN puede producir `action_size` Q-values; antes de elegir la acción se asigna `-inf` a acciones donde `action_mask()` sea falsa. DQN es posible, pero Go es adversarial, tiene recompensas escasas y un espacio combinatorio grande.

Para un AlphaZero simplificado, la red tendría dos cabezas: una política de `action_size` logits y un valor escalar en `[-1, 1]`. Cada nodo de MCTS usa `env.copy()` para simular acciones. Durante autojuego se guardan `(estado, política_MCTS, jugador_al_turno)` y, al terminar, se convierte `env.winner` en un objetivo de valor desde la perspectiva del jugador guardado.

## Decisiones y límites

- Los grupos y libertades se calculan por búsqueda en profundidad sobre vecinos ortogonales. Es deliberadamente simple y verificable; no está optimizado con cadenas incrementales o Zobrist hashing.
- El ko implementado es ko simple, exactamente una repetición inmediata. No hay superko.
- El conteo usa área determinista: piedras más regiones vacías rodeadas por un solo color, con komi configurable. No existe una fase humana para marcar piedras muertas; en autojuego deben capturarse antes de los dos pases.
- La generación legal simula cada intersección. Es suficiente como referencia en 9x9 y funcional en 19x19, aunque MCTS intensivo requerirá cachés, hashing y actualizaciones incrementales.

## Detalle técnico
Cuidado con el uso de archivos. Inicialmente se trabajó con todos los archivos en la raíz, por lo que para este caso se usa indispensablemente PYTHONPATH. Si en algún momento se desea no depender de PYTHONPATH, debe reorganizar la distribución de archivos y carpetas.

Este README está pensado para esta distribución en específico.
