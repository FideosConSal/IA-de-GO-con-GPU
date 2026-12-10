# Guía de Diagnóstico y Recuperación de Checkpoints Saturados

Esta guía explica cómo identificar, diagnosticar y recuperar un modelo de **Atari Go** (o **Go Estándar**) cuando su cabeza de valor se satura o desarrolla un sesgo marcado por color, utilizando la estructura modular del repositorio (`Trains/`, `Evaluates/`, `Watch/`, `Reglas/`).

---

## 0. Preparación del Entorno (`PYTHONPATH`)

Antes de ejecutar los comandos desde la raíz del proyecto, incluye las subcarpetas en `PYTHONPATH` para que todos los módulos y `recovery.py` se importen correctamente:

* **PowerShell (Windows):**

  ```powershell
  $env:PYTHONPATH = ".;Reglas;Trains;Evaluates;Watch"
  ```
* **Bash / Zsh (Linux/macOS):**

  ```bash
  export PYTHONPATH=".:Reglas:Trains:Evaluates:Watch"
  ```

---

## 1. Síntomas de Saturación y Sesgo en la Cabeza de Valor

Durante el autojuego, la red puede caer en un mínimo local donde predice valores cercanos a $+1$ o $-1$ casi sin importar la posición real en el tablero. Los indicadores principales son:

1. **`value_saturation > 0.90`:** Más del 90 % de las evaluaciones de valor tienen magnitud extrema ($|v| > 0.9$).
2. **Desbalance extremo por color:** Un color gana sistemáticamente casi todas las partidas en evaluación o autojuego (por ejemplo, $> 85\%$ de victorias para Negro o Blanco) debido a que la cabeza de valor sobrevalora el plano de color al turno.
3. **Ceguera táctica pese a buena política previa:** En partidas observadas (`Watch/watch_atari.py`), el agente juega aperturas razonables pero ignora amenazas directas o entra en *atari* sin responder porque las simulaciones MCTS reciben evaluaciones saturadas de las hojas.

---

## 2. Diagnóstico sin Sesgo (`diagnose_atari.py` y `--tactics-only`)

Antes de modificar el checkpoint, mide su estado real con dos herramientas complementarias en `Evaluates/`:

### A. Sondas tácticas independientes sin guardia en la raíz

Evalúa si la red neuronal (sin la ayuda de la guardia táctica en la raíz de MCTS) reconoce capturas inmediatas, defensas de *atari* y posiciones equilibradas:

```powershell
python Evaluates/diagnose_atari.py runs/atari9_central3/latest.pt --device cuda --output diagnostico_antes.json
```

### B. Controles tácticos fijos con MCTS completo

```powershell
python Evaluates/evaluate_atari.py runs/atari9_central3/latest.pt --device cuda --simulations 128 --tactics-only
```

---

## 3. Procedimiento de Recuperación (`--reset-value` + `--clear-replay`)

Cuando el tronco convolucional y la cabeza de política ya han aprendido patrones útiles del tablero, no es necesario entrenar desde cero. El flujo de recuperación (`recovery.py` + `Trains/train_atari.py`) conserva el extractor de características y la política, pero reinicia por completo la cabeza de valor:

* **`--reset-value`:** Reinicia los pesos de las capas de la cabeza de valor y limpia su estado acumulado en el optimizador `AdamW`.
* **`--clear-replay`:** Descarta el *replay buffer* antiguo para evitar que la nueva cabeza de valor vuelva a entrenarse con etiquetas o distribuciones sesgadas.
* **`--initial-position mixed`:** Alterna entre tablero vacío, apertura central de 4 piedras y posiciones tácticas generadas (`recovery.py`) para exponer la red a estados variados desde la primera iteración.
* **`--output <nuevo_directorio>`:** Guarda la recuperación en una carpeta nueva para no sobrescribir el checkpoint original.

### Comando de recuperación recomendado

```powershell
python Trains/train_atari.py --resume runs/atari9_central3/latest.pt --output runs/atari9_recovery --reset-value --clear-replay --initial-position mixed --learning-rate 0.0001 --simulations 64 --device cuda --workers 40 --threads 20 --games-per-iteration 80 --inference-batch-size 40 --batch-wait-ms 1 --additional-iterations 200 --hours 0.5
```

> **Nota:** Usar una tasa de aprendizaje conservadora (`--learning-rate 0.0001`) evita degradar la política ya aprendida mientras la cabeza de valor se recalibra.

---

## 4. Verificación Posterior a la Recuperación

Una vez completadas las iteraciones de recuperación, verifica que el modelo haya mejorado frente al checkpoint original y que la saturación haya bajado:

### 1. Repetir diagnóstico sin guardia táctica

```powershell
python Evaluates/diagnose_atari.py runs/atari9_recovery/latest.pt --device cuda --output diagnostico_despues.json
```

Comprueba que `value_saturation` haya descendido por debajo de `0.75` y que la precisión en capturas y defensas haya subido.

### 2. Enfrentamiento directo contra el checkpoint anterior (colores alternados)

```powershell
python Evaluates/evaluate_atari.py runs/atari9_recovery/latest.pt --opponent runs/atari9_central3/latest.pt --initial-position mixed --device cuda --games 40 --simulations 128
```

### 3. Inspección visual de partidas

```powershell
python Watch/watch_atari.py runs/atari9_recovery/latest.pt --opponent runs/atari9_central3/latest.pt --games 2 --simulations 64 --delay 0.4
```

---

## 5. Prevención en Entrenamientos Futuros

* **Pérdida de valor en espacio logit:** El entrenamiento utiliza *Binary Cross-Entropy* sobre `2 * raw_value` con suavizado de etiquetas ($0.01 / 0.99$) en `Trains/az_atari.py` para mantener gradientes activos incluso en posiciones muy favorables.
* **Currículo mixto desde el inicio:** Entrenar con `--initial-position mixed` e intercambio aleatorio de colores absolutos en Atari Go reduce drásticamente la probabilidad de que la red asocie la victoria a un color fijo.
* **Checkpoints periódicos:** Revisa periódicamente los archivos `model_XXXXX.pt` en tu carpeta de salida; si notas que la saturación sube en iteraciones tardías, puedes retroceder al último checkpoint sano antes de aplicar `--reset-value`.