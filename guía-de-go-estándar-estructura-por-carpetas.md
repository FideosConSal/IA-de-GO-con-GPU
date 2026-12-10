# Guía de Entrenamiento y Diagnóstico en Go Estándar

Esta guía cubre el entrenamiento, la transferencia de conocimiento desde Atari Go, el perfilado de rendimiento y la evaluación de modelos en **Go Estándar**, siguiendo la distribución modular del repositorio (`Trains/`, `Evaluates/`, `Watch/`, `Reglas/`).

---

## 0. Preparación del Entorno (`PYTHONPATH`)

Antes de ejecutar cualquiera de los comandos de esta guía desde la raíz del proyecto, incluye las subcarpetas en `PYTHONPATH` para que los módulos puedan importarse correctamente:

* **PowerShell (Windows):**

  ```powershell
  $env:PYTHONPATH = ".;Reglas;Trains;Evaluates;Watch"
  ```
* **Bash / Zsh (Linux/macOS):**

  ```bash
  export PYTHONPATH=".:Reglas:Trains:Evaluates:Watch"
  ```

---

## 1. Transferencia de Aprendizaje desde Atari Go

La arquitectura de `PolicyValueNet` (`Trains/az_atari.py`) es totalmente convolucional y soporta transferir pesos de un modelo entrenado en **Atari Go** a **Go Estándar** mediante `--init-from-atari`.

### Qué se transfiere y qué se inicializa

* **Se conserva:** Los 6 primeros planos de entrada (piedras propias, piedras rivales, vacías, historial de *ko* y color al turno), todo el tronco residual y la cabeza de política sobre el tablero ($N \times N$).
* **Se inicializa desde cero:** Los 3 planos adicionales de Go Estándar (pases consecutivos, *komi* relativo normalizado y fracción de jugadas restantes) se inicializan en cero para no perturbar las activaciones iniciales, junto con la salida logística correspondiente a la acción `pass` y la cabeza de valor.

```powershell
python Trains/train_go.py --init-from-atari runs/atari9_recovery/latest.pt --size 9 --komi 7.5 --device cuda --workers 40 --threads 20 --games-per-iteration 80 --simulations 64 --inference-batch-size 40 --batch-wait-ms 1 --learning-rate 0.0001 --additional-iterations 200 --hours 0.5 --output runs/go9_desde_atari
```

> **Consejo:** Usa una tasa de aprendizaje moderada (`--learning-rate 0.0001`) en las primeras iteraciones tras transferir desde Atari Go para que la red aprenda el valor de los pases y el cierre de territorio sin destruir la lectura táctica de capturas y *atari* ya adquirida.

---

## 2. Entrenamiento desde Cero y Reanudación

### Entrenar Go Estándar desde cero

```powershell
python Trains/train_go.py --size 9 --komi 7.5 --device cuda --workers 40 --threads 20 --games-per-iteration 80 --simulations 64 --inference-batch-size 40 --batch-wait-ms 1 --iterations 1000 --hours 2 --output runs/go9
```

### Reanudar un entrenamiento previo

Los checkpoints se guardan de forma atómica en `latest.pt` cada `--checkpoint-every` iteraciones y al detener con `Ctrl+C`:

```powershell
python Trains/train_go.py --resume runs/go9_desde_atari/latest.pt --device cuda --workers 40 --threads 20 --additional-iterations 200 --hours 1
```

---

## 3. Métricas Clave en Go Estándar

A diferencia de Atari Go (donde las partidas terminan en la primera captura), en Go Estándar una partida concluye tras **dos pases consecutivos** o al alcanzar `--max-moves` (por defecto $4N^2$, es decir, $324$ jugadas en $9\times 9$). Al revisar los registros de entrenamiento, presta atención a:

| Métrica | Qué indica | Comportamiento saludable |
| :--- | :--- | :--- |
| **`pass_end_rate` / Cierre por doble pase** | Proporción de partidas de autojuego que terminan de forma natural por acuerdo de ambos jugadores al pasar. | Debe subir progresivamente. Si es cercana a `0%`, el agente está rellenando su propio territorio hasta agotar `--max-moves`. |
| **`max_moves_rate` / Límite de jugadas** | Partidas cortadas forzosamente al llegar a `--max-moves` y adjudicadas por conteo de área. | Alto al inicio del entrenamiento, pero debe descender conforme el modelo aprende cuándo ya no hay puntos que ganar. |
| **`avg_game_length`** | Duración media en jugadas por partida. | En $9\times 9$, suele estabilizarse entre $80$ y $160$ jugadas cuando el agente aprende a cerrar fronteras y pasar. |
| **`value_saturation`** | Fracción de predicciones de valor extremas (\$ | v |
| **`black_win_rate` / `white_win_rate`** | Balance de victorias considerando el *komi* ($7.5$). | Debe oscilar alrededor de $45\% - 55\%$ para cada color. Desbalances marcados indican sesgo en la cabeza de valor. |

---

## 4. Evaluación y Observación de Partidas

### Evaluación estadística (colores alternados)

* **Contra agente aleatorio:**

  ```powershell
  python Evaluates/evaluate_go.py runs/go9_desde_atari/latest.pt --device cuda --games 40 --simulations 128
  ```
* **Contra un checkpoint anterior o rival:**

  ```powershell
  python Evaluates/evaluate_go.py runs/go9_desde_atari/latest.pt --opponent runs/go9_desde_atari/model_00050.pt --device cuda --games 40 --simulations 128
  ```

### Observar partidas bot vs. bot en consola

Permite inspeccionar visualmente si el agente sabe cerrar territorio, evitar rellenar sus propios ojos y ejecutar el doble pase al final:

```powershell
python Watch/watch_go.py runs/go9_desde_atari/latest.pt --games 2 --simulations 128 --delay 0.4
```

### Jugar contra el modelo como humano

```powershell
python Reglas/play.py --variant standard --size 9 --komi 7.5 --checkpoint runs/go9_desde_atari/latest.pt --human-color black --simulations 128 --device cuda
```

*(Escribe `pass` en tu turno cuando consideres que la partida ha terminado, o `quit` para salir).*

---

## 5. Perfilado de Rendimiento (`--profile`)

Dado que Go Estándar tiene partidas más largas que Atari Go y evalúa un espacio de acciones de $N^2 + 1$ (incluyendo `pass`), el equilibrio entre *workers* de CPU y el tamaño de lote de inferencia en GPU (`--inference-batch-size`) es crítico.

Para medir exactamente dónde se invierte el tiempo (simulación MCTS en CPU, serialización entre procesos o inferencia en GPU), ejecuta una iteración corta con `--profile`:

```powershell
python Trains/train_go.py --resume runs/go9_desde_atari/latest.pt --device cuda --workers 40 --threads 20 --games-per-iteration 80 --inference-batch-size 40 --batch-wait-ms 1 --additional-iterations 2 --profile
```

* Si los *workers* de CPU pasan mucho tiempo esperando respuesta de la GPU, reduce `--batch-wait-ms` (ej. `0.5` o `1`) o ajusta `--inference-batch-size` a un submúltiplo del número de *workers*.
* Si la GPU tiene baja utilización entre lotes, incrementa `--workers` o `--games-per-iteration` para saturar la cola de inferencia.