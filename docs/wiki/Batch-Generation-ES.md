# Generación por lotes

[English](Batch-Generation.md) · [日本語](Batch-Generation-JA.md) · [中文](Batch-Generation-CN.md) · Español

Cómo renderiza la app muchas líneas a la vez y cómo ajustarlo.

Si generas guiones para varios libros a la vez con el **Modo por lotes** de la pestaña **Guion**, ten en cuenta que un lote acepta archivos `.txt`, `.md` y `.epub` y no admite `.docx` (sube los archivos `.docx` de uno en uno).

## Qué ruta toma tu renderizado

| Modo TTS (Configuración) | qué hacen **Renderizar pendientes** / **Regenerar todo** |
|---|---|
| **Modelo local (integrado)** (`local`) | renderizado **por lotes**: muchas líneas por llamada a Qwen3-TTS, agrupadas por tipo de voz |
| **Servidor externo** (`external`) | una llamada por línea, enviadas en paralelo al servidor Gradio o al pool de servidores |
| **Apple MLX (en pruebas, Apple Silicon)** (`mlx`) | motor MLX local en Apple Silicon (`mlx_env`); admite voces personalizadas, clonadas, diseñadas y LoRA (los conjuntos necesitan modo local) |

El renderizado por lotes es la ruta rápida. En [nuestra prueba](#ajuste) con una RX 9070 XT alcanzó 2.2× el
tiempo real con 4 líneas por lote y 3.9× con 16. Usa una semilla por llamada nativa al modelo.
Con **Semilla del lote** vacío o `-1`, cada llamada respeta la semilla de voz efectiva guardada/seleccionada por la versión; una semilla de voz negativa deja esa llamada sin semilla. Una
**Semilla del lote** no negativa anula todas las semillas de voz guardadas y vuelve a sembrar cada sublote
existente, como antes. La ruta por línea también usa las semillas de voz guardadas y funciona con todos los
tipos de voz, pero es más lenta.

Las llamadas nativas de custom/clone/LoRA no pueden tomar una semilla distinta por fila. Después de ordenar por
longitud y aplicar los topes de elementos/memoria, los lotes se dividen más cuando cambian las semillas
efectivas. Las semillas homogéneas mantienen el procesamiento por lotes nativo; las semillas distintas intercaladas pueden requerir
una llamada por línea, reduciendo el rendimiento. Es deliberado en lugar de ignorar en silencio las
semillas guardadas. Una anulación de lote compartida no negativa mantiene las particiones de lote originales pero
cambia qué semilla se usa. Poner semilla a una llamada de varias filas no promete la misma forma de onda
que renderizar cada línea individualmente, ni una identidad de voz audible a lo largo de un libro.

## El orden en que se renderizan los tipos de voz

1. **Voces personalizadas** — por lotes de forma nativa (lo más rápido).
2. **Voces clonadas** — por lotes por hablante.
3. **Voces LoRA** — por lotes por adaptador.
4. **Diseño de voz** — una línea a la vez, porque cada línea puede tener una descripción distinta.

Los tipos con más líneas suelen ir primero, así que la mayor parte del libro termina pronto.

## Cómo se agrupa cada tipo

- **Voz personalizada** — se recogen todas las líneas personalizadas, se ordenan por longitud y se dividen
  en sublotes. Cada sublote es una llamada con una lista de textos.
- **Voz clonada** — las líneas se agrupan por **hablante**, ya que cada hablante tiene su propio audio de referencia.
  El prompt de voz se construye una vez por hablante y se guarda en caché.
- **LoRA** — las líneas se agrupan por **adaptador**, ya que cada adaptador tiene sus propios pesos. La instrucción
  y el estilo de personaje de cada línea viajan con ella.
- **Diseño de voz** — se renderiza una a una después de que terminen todos los tipos por lotes.

## Sublotes

El modelo de voz sigue generando hasta que termina el texto más largo de un lote, así que los textos más cortos
del mismo lote desperdician tiempo de GPU en relleno. El subloteo agrupa textos de longitud similar para
reducir ese desperdicio.

Cómo funciona:

1. Ordena las líneas por longitud de texto, de la más corta a la más larga.
2. Recórrelas, recogiendo un grupo.
3. Empieza un grupo nuevo cuando el texto más largo sea más de *ratio* × el más corto **y** el
   grupo ya tenga al menos *min size* líneas.
4. Refina cada grupo en los cambios de semilla efectiva; cada grupo resultante se convierte en su propia llamada.

Desactivar la división por ratio de longitud sigue respetando los topes de memoria/manuales de elementos y los límites de semilla.

| ajuste (Configuración) | por defecto | significado |
|---|---|---|
| Subdivisión de lotes | activado | divide los lotes por longitud |
| Tamaño mínimo del sublote | 4 | mínimo antes de una división por ratio de longitud; los topes y las semillas pueden dividir grupos más pequeños |
| Relación de longitud | 5 | el ratio máximo permitido entre el más largo y el más corto |

**Ejemplo:** con ratio 5, textos de 10, 15, 20, 50, 55 y 200 caracteres se dividen en [10, 15,
20], [50, 55] y [200], porque 200 es más de 5 × 10.

## Ajuste

**Haz clic primero en Configuración automática.** Lee la memoria de tu GPU y fija los ajustes de lote a partir de
`app/tts_vram_benchmark.py` en una RX 9070 XT (16 GB, ROCm, fragmentos de longitud mixta de 40-500 caracteres,
códec sin compilar, medido con `torch.cuda.max_memory_allocated()`). Cargado en `bfloat16`, el modelo ocupa
unos 4.2-4.3 GB (medido en una NVIDIA L4: 4.18 GB asignados por PyTorch, 4.31 GB reservados por PyTorch y un aumento de 4,277 MiB en `nvidia-smi`),
y los lotes de 4, 8 y 16 líneas alcanzan picos de unos **7.3, 9.6 y 11.8 GB** asignados. Las muestras más cortas
usan menos (la [prueba de CustomVoice con 48 líneas](Batch-Generation.md#tuning) midió 5.9, 5.7 y 6.8 GB asignados
con 4, 8 y 16 trabajadores, y 4 líneas en una NVIDIA L4 llegaron a 5.08 GB), mientras que la memoria reservada
por PyTorch y el total del controlador (`nvidia-smi` o `rocm-smi`) son más altos.

| ajuste | qué hace |
|---|---|
| Modo de TTS | `local` es necesario para el renderizado por lotes |
| Trabajadores en paralelo | el tamaño de lote para el renderizado local; Configuración automática fija 1-4 según la memoria de la GPU. Más es más rápido mientras quepa: en la RX 9070 XT, 1 / 4 / 16 workers renderizaron a 1.2 / 2.2 / 3.9× el tiempo real (2026-09-28) |
| Máx. de elementos por lote | un tope de líneas por lote |
| Compilar el códec | no tiene efecto con la biblioteca TTS instalada; déjalo desactivado (ver [Compilación del códec](#compilación-del-códec)) |
| Subdivisión de lotes | activado: reduce el desperdicio por relleno |

Alexandria upstream midió recuentos de workers mayores (20-60) en una RX 7900 XTX de 24 GB. Esos
números no se volvieron a medir en este fork; empieza por Configuración automática y sube el valor solo
si la memoria lo permite.

### Benchmarks de upstream (RX 7900 XTX, 24 GB, ROCm 6.3)

**Compilar el códec** [no tiene efecto en esta versión](#compilación-del-códec). Los resultados de upstream
con compilación de códec no se aplican aquí.

| configuración | velocidad |
|---|---|
| una línea a la vez | unas 1× el tiempo real |
| por lotes, sin compilación de códec | unas 2× el tiempo real |
| por lotes con compilación de códec | 3-6× el tiempo real |
| LoRA, una línea a la vez | unas 0.5× el tiempo real |
| LoRA, por lotes | **unas 5.5× el tiempo real** |

Upstream renderizó un audiolibro de 273 líneas (unos 54 minutos de audio) en unos 16 minutos con lotes y
compilación de códec.

## Memoria de GPU

- Entre sublotes la app ejecuta `gc.collect()` y `torch.cuda.empty_cache()` para evitar
  la fragmentación de memoria.
- Antes de que empiece un lote, una comprobación de margen de memoria rechaza un lote que no cabría.
- Los tipos de voz se renderizan por separado, así que la memoria máxima es la del grupo más grande,
  no la suma.
- Si te quedas sin memoria, baja **Trabajadores en paralelo** y **Máx. de elementos por lote**.
- Un modelo de lenguaje en la misma tarjeta quita memoria al TTS. Si el tuyo está alojado en otro sitio,
  en **1. Configuración**, abre **Opciones de solicitud del proveedor** y pon **¿Se ejecuta en la GPU de esta máquina?** en **No**.

## Compilación del códec

**Compilar el códec** actualmente no tiene efecto. La biblioteca TTS instalada decodifica fuera del código
compilado, así que la velocidad de renderizado no cambia (medido, [#1113](https://github.com/on22s/alexandria-audiobook2/issues/1113)).
Déjalo desactivado.

## Notas sobre AMD (ROCm)

La app aplica las correcciones específicas de ROCm automáticamente; no necesitas configurar nada:

- **Modo fast-find de MIOpen**: evita fallos de asignación de espacio de trabajo.
- **Flash attention AMD de Triton**: habilita flash attention para el codificador de Whisper.
- **Un shim de compatibilidad `triton_key`**: corrige `torch.compile` en pytorch-triton-rocm.
- **APUs** (clase 660M/680M/780M) ejecutan el TTS en fp32, porque bf16 está roto ahí.
