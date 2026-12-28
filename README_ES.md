<p align="center">
  <img src="icon.png" alt="Alexandria 2 logo" width="200">
</p>

# Alexandria Audiobook2

[![Tests](https://github.com/on22s/alexandria-audiobook2/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/on22s/alexandria-audiobook2/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/github/license/on22s/alexandria-audiobook2?style=flat-square)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue?style=flat-square&logo=python&logoColor=white)](#requisitos)
[![Hugging Face Adapters](https://img.shields.io/badge/Hugging%20Face-Adapters-yellow?style=flat-square&logo=huggingface)](https://huggingface.co/Om22s/alexandria-qwen3-attribution)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/on22s/alexandria-audiobook2/blob/main/alexandria_colab.ipynb)

[English](README.md) | [中文](README_CN.md) | [日本語](README_JA.md) | Español · [**Escucha una muestra (MP3)**](https://github.com/user-attachments/files/25276110/sample.mp3)

Alexandria Audiobook2 convierte un libro en un audiolibro con una voz distinta para
cada personaje. Le das un archivo `.txt`, `.md`, `.epub` o un `.docx` compatible.
Un modelo de lenguaje determina quién dice cada línea y cómo debería sonar, un modelo
de texto a voz la lee, y obtienes un MP3 o un M4B con capítulos.

- Anotación y revisión del guion con LLM en tres pasadas, con puntos de control, pausa y reanudación.
- Qwen3-TTS local para voces CustomVoice, Clone, Voice Design y LoRA, además de grupos externos de Gradio para CustomVoice y Clone.
- Herramientas de Voice Lab para alineación, creación de conjuntos de datos, entrenamiento LoRA, perfilado, nombrado y evaluación a ciegas.
- Exportación a MP3 combinado, archivos por capítulo, M4B con capítulos, paquetes de Audacity y EPUB con lectura sincronizada.
- Ediciones del README y localización de la interfaz en inglés, chino, japonés y español, con 10 idiomas de TTS.

https://github.com/user-attachments/assets/6869e3bf-a9fb-49a4-a1ff-18cfd069c492

| Generación de guion | Voces de personajes y reparto de serie |
| :---: | :---: |
| <img width="100%" src="docs/screenshots/script.png" alt="Pestaña Script con vista previa del texto original, fusión de alias y opciones de revisión"> | <img width="100%" src="docs/screenshots/voices.png" alt="Pestaña Voices con una voz y un estilo para cada hablante"> |

## Dónde empezar

| Quiero… | Empieza aquí |
|---|---|
| **Hacer un audiolibro** | [Instala](#instalación) y luego sigue [tu primer audiolibro](#tu-primer-audiolibro). |
| **Elegir un modelo para mi tarjeta gráfica** | [Qué modelo para tu tarjeta](#qué-modelo-para-tu-tarjeta) y luego la [guía completa](docs/wiki/Which-Model-For-Your-Card-ES.md). |
| **Entender los resultados de la investigación** | [Resultados de un vistazo](#resultados-de-un-vistazo) y luego [RECIPES.md](RECIPES.md) y la [comparación de quants de Muse](docs/results/muse-quant-baselines.md). |
| **Encontrar una ejecución concreta o sus datos en bruto** | Busca en el [índice de resultados](RESULTS_INDEX.md); cada entrada enlaza al artefacto versionado. |
| **Explorar toda la documentación** | El [mapa de documentación](docs/README.md) lista guías de usuario, notas de operaciones, resultados e historial. |
| **Colaborar** | La [wiki del proyecto](https://github.com/on22s/alexandria-audiobook2/wiki) y luego [Colaborar](#colaborar) y [GOALS.md](GOALS.md). |

No necesitas leer ninguna de las secciones de investigación para instalar o usar la app.

## Investigación y desarrollo

Es un fork de investigación de [Alexandria](https://github.com/Finrandojin/alexandria-audiobook).
Lo que lo hace distinto es que **cada decisión se mide**:

- qué modelo y qué prompt eligen al hablante correcto, puntuados contra libros en los que
  se ha etiquetado cada línea;
- cuánto se acerca una voz generada a una lectura humana real;
- si detalles como el acento tonal del japonés sobreviven a la síntesis.

Los ajustes que ganaron son los valores por defecto, y toda alternativa sigue siendo seleccionable
en la pestaña Setup. Por ejemplo, el prompt de atribución `michel2_full` se convirtió en el
valor por defecto el 2026-09-19, una vez que la última familia de modelos confirmó que era el mejor. Los
números, los fallos y las recetas están todos en este repositorio.

**Documentos clave**

- **[GOALS.md](GOALS.md)** — qué significa "bueno" para cada objetivo, con la medición actual
- **[RECIPES.md](RECIPES.md)** — los ajustes de entrenamiento y servicio que funcionaron, cada uno con el ajuste parecido que falló
- **[RESULTS_INDEX.md](RESULTS_INDEX.md)** — todos los artefactos de experimentos
- **[Adaptadores en Hugging Face](https://huggingface.co/Om22s/alexandria-qwen3-attribution)**, y **[HF_MODEL_GUIDE.md](HF_MODEL_GUIDE.md)** para cómo se publican

---

## Requisitos

- **[Pinokio](https://pinokio.computer/)**, o Docker / Google Colab (ver [Instalación](#instalación)).
- **Un servidor de modelo de lenguaje (LLM)** al que la app pueda llegar mediante una API compatible con OpenAI.
  La app no incluye uno. Cualquiera de estos sirve:
  - [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server`: todos los números de
    este README se midieron con él. Admiten `--lora` para los adaptadores de atribución
    y `--reasoning-budget` para modelos de razonamiento.
  - [LM Studio](https://lmstudio.ai/) u [Ollama](https://ollama.ai/).
  - Una API alojada. Se midió DeepSeek v4-pro; cualquier endpoint de estilo OpenAI funciona.

  [Modelos de LLM recomendados](#modelos-de-llm-recomendados) lista lo que aporta cada tamaño de modelo.
- **Una GPU para la generación de voz**: 8 GB de VRAM como mínimo, 16 GB recomendados.
  - Cada modelo Qwen3-TTS ocupa unos 4.2-4.3 GB de VRAM en `bfloat16` al cargarse (medido en una NVIDIA L4: 4.18 GB asignados por PyTorch, 4.31 GB reservados por PyTorch y un aumento de 4,277 MiB en `nvidia-smi`; `#1133` midió 4.17-4.20 GB de pesos). El resto de la memoria decide el tamaño de lote.
  - El LLM necesita su propia memoria. Una tarjeta de 16 GB puede alojar un modelo de lenguaje de 9-13 GB
    *o* renderizar audio. El bloqueo de GPU de la app impide que los dos choquen, salvo que
    le digas que el LLM se ejecuta en otro sitio.
- **RAM**: 16 GB recomendados.
- **Disco**: unos 20 GB para el entorno y los pesos TTS, más tus archivos de LLM y audio.

### Compatibilidad de GPU

| GPU | SO | Voz (TTS) | Notas |
|-----|----|--------------|-------|
| **NVIDIA** | Windows / Linux | completa | compilación CUDA mediante `torch.js`; whisper.cpp compilado con CUDA para el Preparer |
| **AMD dedicada** | Linux | completa | ROCm; probada a diario en una RX 9070 XT (RDNA4, ROCm 7.2). llama-cpp-python y whisper.cpp se compilan con HIP para tu objetivo `gfx` durante la instalación |
| **APU AMD / integrada** | Linux | completa, más lenta | el TTS corre en fp32 (bf16 está roto en la clase 660M/680M/780M); todo lo demás es igual |
| **AMD** | Windows | solo CPU | ROCm no está disponible en Windows; usa Linux para GPU |
| **Apple Silicon** | macOS | CPU o MLX en pruebas | El dispositivo TTS local `auto` usa CPU. MPS se puede seleccionar en `config.json`, pero en un M4 fue más lento y menos preciso (#1650). También está disponible **Apple MLX (en pruebas, Apple Silicon)** en **Modo de TTS** (admite voces personalizadas, clonadas, diseñadas y LoRA; los conjuntos necesitan modo local). whisper.cpp se compila con Metal |
| **Intel** | macOS | solo CPU | |

Desarrollamos y probamos la app en Linux con una tarjeta gráfica AMD, y también corregimos
problemas en Windows con una tarjeta NVIDIA. Para cualquier otro sistema necesitamos la ayuda de
alguien que lo tenga, porque no podemos pagar un ordenador para cada uno. Si la app no te
funciona, [abre un issue](https://github.com/on22s/alexandria-audiobook2/issues/new/choose) con tu sistema, tu tarjeta gráfica, los pasos que seguiste
y el mensaje de error completo. Antes, quita de él los datos privados, el texto de libros y las rutas de
archivos. La [página de estado](https://github.com/on22s/alexandria-audiobook2/issues/3775) (en inglés) explica cómo puedes
ayudarnos a depurar.

> **Más documentación:** la documentación del proyecto explica los [tipos de voz](docs/wiki/Voice-Types-ES.md),
> el [entrenamiento LoRA](docs/wiki/Training-Guide-ES.md) y la [generación por lotes](docs/wiki/Batch-Generation-ES.md).
> Donde este fork se comporta de forma distinta al proyecto upstream, este README y `RECIPES.md` son los correctos.

## Instalación

### Opción A: Pinokio (recomendada)

1. Instala [Pinokio](https://pinokio.computer/).
2. En Pinokio, haz clic en **Download** y pega `https://github.com/on22s/alexandria-audiobook2`.
3. Haz clic en **Install**. Esto:
   - crea `app/env`;
   - instala la versión correcta de torch para tu máquina (`torch.js`) y la fija,
     para que ningún paso posterior pueda cambiarla por una compilación solo de CPU;
   - compila llama-cpp-python y whisper.cpp para tu GPU.
4. Haz clic en **Start** y luego en **Open Web UI**.

Las instalaciones de Pinokio usan Python 3.14, o 3.12 en un Mac con chip Intel. Python 3.10 y 3.11 ya no se prueban ni reciben soporte. La app todavía arranca con ellos y muestra un aviso. La versión que tienes ahora seguirá arrancando. Solo una versión publicada después del 28 de febrero de 2027 podría necesitar Python 3.12 o más reciente. Si tu instalación tiene un Python más antiguo, el próximo **Update** la pasa al nuevo:

- El instalador crea un entorno nuevo junto al antiguo, lo comprueba y después intercambia los dos. La comprobación inicia la app y hace un cálculo en tu GPU. Si la actualización se detiene o la comprobación falla, la app conserva el entorno antiguo. Inicia la app como siempre o ejecuta **Update** otra vez.
- Linux con una tarjeta AMD tiene un segundo entorno, `preparer_env`, para el Preparer. La actualización lo cambia de la misma manera, después de la app. Si esta parte falla, la app funciona y el Preparer conserva su entorno antiguo. El antiguo queda en `.preparer_env-previous` hasta la próxima actualización. Antes de instalar una versión anterior de la app, vuelve también a este entorno: borra `preparer_env` y cambia el nombre de `.preparer_env-previous` a `preparer_env`.
- El cambio descarga hasta 5 GB, o hasta 8 GB en Linux con una tarjeta AMD. Necesita un 20 % más de espacio libre en disco que el que ocupan juntos `app/env` y `preparer_env`. Sin ese espacio, la actualización conserva tu Python actual e indica cuánto espacio necesita.
- Tus libros, voces y ajustes no forman parte del entorno, así que el cambio no los toca.
- El entorno antiguo queda en `app/.env-previous` hasta la próxima actualización. Para volver a él, detén la app, borra `app/env` y cambia el nombre de `app/.env-previous` a `app/env`. Vuelve a él antes de instalar una versión anterior de la app, porque las versiones anteriores no se pueden instalar con Python 3.14. El próximo **Update** pasará la app al Python nuevo otra vez. Para seguir 30 días con el Python antiguo, crea antes un archivo vacío llamado `app/.env-wait`.
- Si el entorno nuevo no puede usar tu GPU o `llama_cpp` y el antiguo sí, la app conserva el antiguo. Las actualizaciones esperan entonces 30 días antes de volver a intentarlo. Si el antiguo tiene Python 3.10 o 3.11, la misma actualización lo intenta antes una vez más, con Python 3.12 y un PyTorch más antiguo. Esto puede descargar PyTorch otra vez.
- Los paquetes que instalaste tú en `app/env` no están en el entorno nuevo. Instálalos otra vez después del cambio.
- El Python nuevo está en la carpeta `.python` de la app. No borres esa carpeta.

Si la comprobación falla en una instalación nueva, el instalador lo intenta una vez más, con Python 3.12 y un PyTorch más antiguo. En un Mac con chip Intel, el segundo intento usa las mismas versiones que el primero.

Si instalaste la app en Windows sin Pinokio, consulta [los comandos para pasar a Python 3.14](README.md#windows-without-pinokio-move-to-python-314) (en inglés). Después de `git pull`, la app todavía arranca con Python 3.10 y 3.11, pero ya no se prueban ni reciben soporte. Una versión publicada después del 28 de febrero de 2027 podría necesitar Python 3.12 o más reciente.

Después de cada `git pull` posterior, detén la app y ejecuta [los comandos de actualización del final de esa sección](README.md#windows-without-pinokio-move-to-python-314) (en inglés).

### Opción B: Google Colab (sin instalación)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/on22s/alexandria-audiobook2/blob/main/alexandria_colab.ipynb)

Ejecuta la app en una GPU T4 gratuita. Necesitas una cuenta gratuita de [ngrok](https://dashboard.ngrok.com/signup)
para el túnel; el notebook te guía paso a paso.

Consulta la [guía de Colab](docs/guides/COLAB_ES.md) para errores de instalación y logs,
almacenamiento temporal y el traspaso de GPU de Ollama al TTS.

### Opción C: Docker (NVIDIA)

```bash
git clone https://github.com/on22s/alexandria-audiobook2.git
cd alexandria-audiobook2
docker compose up --build
```

- Necesita [Docker](https://docs.docker.com/get-docker/) con el
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).
- Para una tarjeta GTX 900 o GTX 10, escribe `ALEXANDRIA_PYTORCH=2.14.1-cuda12.6` en un archivo llamado `.env`, junto a `docker-compose.yml`, antes de construir la imagen. No lo hagas con una RTX 50: esa imagen no funciona con ella.
- La interfaz está en `http://localhost:4200`.
- Los pesos TTS se descargan en un volumen la primera vez que renderizas.
- Las subidas, los ajustes de voz, los adaptadores y el audio se guardan en disco mediante un bind mount.
- Al arrancar, el contenedor usa la cuenta root para asignar a `alexandria` la propiedad de las carpetas montadas en `./data/` y de la caché de modelos.
  La aplicación se ejecuta después como `alexandria`, con UID y GID 1000. Si las carpetas son grandes, el primer arranque tras una actualización puede tardar más.
  En Linux, si tu UID en el equipo anfitrión es distinto de 1000, puede que necesites `sudo` para editar esos archivos.

> **Seguridad:** Compose publica el puerto solo en `127.0.0.1`. El contenedor en sí
> enlaza `0.0.0.0`, porque Docker lo necesita para el reenvío. Si publicas el puerto del host
> en `0.0.0.0`, define también `ALEXANDRIA_AUTH_PASSWORD`; ver
> [Autenticación](#autenticación-opcional).

## Primer arranque: qué esperar

### 1. Inicia primero un servidor de LLM

Alexandria no incluye un modelo de lenguaje. Antes de generar un guion, uno de estos
debe estar en ejecución y accesible desde la **Base URL** de la pestaña Setup.

- **llama.cpp** (recomendado; los números de aquí se midieron con él):

  ```bash
  llama-server -m Qwen3-14B-Q4_K_M.gguf --host 127.0.0.1 --port 8090 \
    -ngl 99 -c 8192 --parallel 1 --flash-attn on \
    --reasoning on --reasoning-format deepseek --reasoning-budget 1024
  ```

  En Setup, usa la Base URL `http://127.0.0.1:8090/v1`, la clave de API `local` y, como nombre de modelo,
  lo que diga `--alias` (o el nombre del archivo).

- **LM Studio**: carga un modelo, inicia su servidor y usa `http://localhost:1234/v1`.
  **Optimizar los ajustes de LM Studio** aplica los ajustes de carga protegidos y específicos del modelo de la app;
  su respaldo local es de 8,192 tokens y una ranura, no un ajuste universal de 32k.

- **Ollama**: usa `http://localhost:11434/v1` y el nombre de modelo que muestre `ollama list`.

- **Una API alojada**: pon **Ubicación del LLM** en **Remoto (Thunder / red)**, pega la URL y la clave (o
  `env:DEEPSEEK_API_KEY` para leer la clave de una variable de entorno) y abre
  **Opciones de solicitud del proveedor**. Pon **¿Se ejecuta en la GPU de esta máquina?** en **No** para que el audio se renderice mientras trabaja el modelo alojado.

El comando es una configuración inicial para una primera ejecución pequeña, no una garantía de que cada
solicitud quepa. Usa la ruta real de tu modelo descargado. El contexto debe contener el prompt completo
(incluidos el reparto y el texto circundante) más la respuesta y cualquier token de razonamiento. Los lotes
más grandes, las ventanas de revisión o los prompts personalizados pueden necesitar más; ver
[elegir un tamaño de contexto](docs/wiki/Setup-and-Serving-ES.md#elegir-un-tamaño-de-contexto).
Los adaptadores de atribución son opcionales y deben coincidir con su prompt de entrenamiento; déjalos fuera de
la primera ejecución y luego sigue [Adaptadores](#adaptadores).

**Los modelos de razonamiento ("thinking") funcionan bien; de hecho, mejor.** Pon **Esfuerzo de razonamiento**
en *low* y deja que el servidor limite el presupuesto. No añadas `<think>` a los tokens prohibidos.
Haz clic en **Probar conexión** en Configuración para confirmar la conexión y ver qué responde el modelo.

### 2. La primera generación de voz descarga unos 4.5 GB

Los pesos de Qwen3-TTS (unos 4.5 GB en disco, o unos 4.2-4.3 GB de VRAM cargados en
`bfloat16` por variante: CustomVoice, Base para voces de clonación y LoRA, y VoiceDesign)
se descargan la primera vez que renderizas. Vigila el log del Editor. Una descarga atascada
en 0% es un problema de red, no una app congelada.

### 3. El primer lote es más lento

El modelo tiene que cargarse y, si **Compilar el códec** está activado, `torch.compile` tarda otros
30-60 segundos. La línea de actividad del Editor te dice cuál de las dos cosas está pasando.

### 4. La memoria de GPU decide qué puede ejecutarse a la vez

La voz necesita unos 4.2-4.3 GB de VRAM tras cargarse (`bfloat16`) más espacio para los
lotes, y un LLM en la misma tarjeta necesita su
propio espacio. Por eso el bloqueo de GPU se niega a iniciar audio mientras la generación de guion está usando
la tarjeta, *salvo* que el perfil LLM activo esté marcado como no presente en esta GPU (una API alojada o
una segunda máquina). Entonces la anotación y el renderizado pueden ejecutarse juntos.

### 5. Dónde mirar cuando algo va mal

- La **línea de actividad** bajo el botón Generate de la pestaña Script: qué espera la ejecución,
  en qué intento va y cuánto tiempo queda.
- `logs/api/<task>-latest.log`: el log completo de cada tarea en segundo plano.
- `logs/llm_responses.log` y `logs/review_responses.log`: cada respuesta del LLM durante la generación
  y revisión de guiones, con el motivo de finalización, los recuentos de tokens y el tiempo empleado. El
  `*.requests.log` junto a cada uno guarda la solicitud exacta detrás de cada respuesta (emparejada por su
  id `request=`), así que una respuesta mala se puede reproducir.
- `GET /api/status/eta` y `GET /api/status/<task>` para cualquier cosa que esté en ejecución.
- La pestaña **Informes**: historial de ejecuciones con artefactos y puntos de control de revisión.

Para un informe de error, abre **1. Configuración**, luego **Motor de voz**, luego **Tiempos de TTS, modelos cargados e informe de soporte** y haz clic en **Descargar registro de fallos**. La misma descarga está disponible en `GET /api/logs/diagnostics?download=true`. Incluye los registros de fallos acotados más recientes y un archivo anterior rotado (`logs/api/diagnostics-latest.log` y `.previous`), no todos los fallos históricos. Los registros incluyen tarea y etapa, tipo de excepción, ubicaciones de marcos del traceback, códigos de estado o salida cuando están disponibles e identificadores de recursos con hash. Omiten mensajes de excepción, líneas de código fuente, cuerpos de solicitud, credenciales, texto del libro y rutas completas de usuario. Un registro en blanco significa que no se conservó evidencia, no que la app esté libre de errores; un disco lleno o de solo lectura puede impedir guardarlo (revisa la advertencia en la consola del servidor).

Adjunta el **informe de soporte** existente con la información de entorno, sistema operativo y GPU cuando esté disponible, e indica tu versión o commit de AA2, en qué hiciste clic y cuándo. Revisa cada archivo adjunto antes de compartirlo: los registros anteriores de tareas y las solicitudes y respuestas del LLM pueden contener texto privado del libro o datos del proveedor. Las descargas se quedan en tu equipo; la app no envía automáticamente informes de error ni sube estos archivos.

## Tu primer audiolibro

Sigue **Setup → Script → Voices → Editor → Result**. Las capturas muestran la interfaz
existente; las etiquetas pueden variar según la compilación. El primer éxito significa descargar un MP3 y escuchar
en busca de líneas faltantes y hablantes incorrectos.

### Antes de empezar

- Empieza con unos párrafos como `.txt`, `.md` o `.epub`, en lugar de un libro entero.
  Guarda [esta muestra original de dos personajes](docs/examples/first-book.txt) como archivo `.txt`
  para probar el flujo completo sin buscar antes un libro.
- Un servidor LLM en ejecución (ver [la sección anterior](#1-inicia-primero-un-servidor-de-llm)).
  Un modelo Qwen3-14B de 9 GB en una tarjeta de 16 GB basta para un buen guion;
  [Modelos de LLM recomendados](#modelos-de-llm-recomendados) dice lo que aporta cada tamaño.
- Tiempo para la primera descarga de modelo y el calentamiento. El tiempo de ejecución depende de la longitud del texto, el modelo,
  el hardware y los ajustes; la pestaña Script estima el tiempo restante una vez que ha avanzado.

### Paso 1 — Setup

La barra lateral de **Configuración (Setup)** tiene un selector **Idioma de la interfaz** encima
del buscador de ajustes. Toda la interfaz está traducida al chino simplificado (`zh-CN`),
al japonés (`ja`) y al español de Latinoamérica (`es-419`); el inglés sigue siendo el idioma predeterminado
y el texto original. Todos los catálogos son borradores automáticos, así que el selector los marca como
**(draft)** hasta que un revisor nativo apruebe ese idioma, y un mensaje de seguridad
traducido conserva el inglés original debajo. **Los registros de tareas y la salida de los subprocesos
permanecen en inglés en todos los idiomas**: son un registro de depuración que debe seguir siendo fácil de
buscar con grep (`logs/api/*.log`). El modo opcional **Pseudo-English** expande cada mensaje para probar el
diseño y no es una traducción. La preferencia es local del navegador, se sincroniza entre pestañas del mismo
origen cuando hay almacenamiento disponible, y nunca cambia el idioma del libro, del TTS ni de la transcripción,
ni los valores de configuración ni los identificadores técnicos enviados. Las configuraciones regionales no admitidas,
incluidos los códigos de idioma RTL, recurren al inglés sin cambiar la dirección del diseño.

Para la solución de problemas, **1. Configuración > Motor de voz > Actualizar informe** muestra el JSON exacto
del informe de soporte local antes de la descarga. Nada se sube automáticamente. Consulta
[el contenido del informe de soporte y los límites de privacidad](docs/support-report.md) antes de compartirlo.

![Pantalla de Setup: conexión del LLM y ajustes del TTS](docs/screenshots/setup.png)

1. Elige **Ubicación del LLM** (Local o Remoto).
2. Rellena **URL base**, **Clave de API** y **Nombre del modelo**. El botón de refrescar lista los
   modelos que ofrece el servidor.
3. Para un modelo de razonamiento, pon **Esfuerzo de razonamiento** en *low*.
4. Haz clic en **Probar conexión**.
5. Abre **Motor de voz** y deja el modo en **Modelo local (integrado)** y el dispositivo en **Automático (el mejor disponible)**. **Configuración automática** rellena los ajustes de lote del TTS
   para tu tarjeta.
6. El prompt de atribución ya es `michel2_full`, el valor por defecto medido
   del proyecto; las excepciones específicas por modelo están en los resultados de abajo. Para verlo o cambiarlo, activa **Ajustes expertos** en la barra lateral de Configuración y abre **Estudio de prompts**.
7. Haz clic en **Previsualizar cambios** si quieres revisar lo que va a cambiar y luego haz clic en **Guardar configuración**.

### Paso 2 — Guion

![Pantalla de Script: subir texto y generar un guion anotado](docs/screenshots/script.png)

1. Elige el libro, o reutiliza uno que hayas subido antes.
2. Si la novela está narrada en primera persona, escribe el nombre exacto de ese personaje.
3. Haz clic en **Probar este libro con el LLM** para muestrear primero el libro. Que pase no garantiza
   que todos los fragmentos posteriores funcionen. Luego haz clic en **Generar guion anotado**. La línea de actividad muestra los tres pasos mientras
   se ejecutan: *Step 1 (split) · unit 3 of 41 — asking the model*, luego *Step 2 (speakers)*,
   y luego *Step 3 (delivery)*, con los reintentos y, una vez que conoce su velocidad, el tiempo restante.
   - Puedes **Pausar**, **Guardar una instantánea** (conservar la parte terminada como guion),
     **Empezar de nuevo**, o más tarde **Reanudar la ejecución fallida**.
4. Cuando termine, puedes opcionalmente:
   - ejecutar **Revisar el guion (opcional)** o revisión con contexto (`+/- N`);
   - ejecutar **Buscar apodos** y **Editar alias**, para que "Betty" y "BEATRICE" compartan una voz;
   - hacer clic en **Guardar el actual** para guardar el guion en tu biblioteca.

### Paso 3 — Voces

![Pantalla de Voices: asignar una voz a cada hablante](docs/screenshots/voices.png)

Cada hablante recibe una tarjeta, incluido el narrador. Para la primera ejecución, asigna un
preset de **CustomVoice** a cada tarjeta y previsualízalo. Así evitas necesitar una grabación de referencia
o un adaptador entrenado. Cuando eso funcione, prueba las otras opciones de abajo.

Para cada personaje, puedes:

- elegir tú mismo un tipo de voz: **Voz personalizada** (la más rápida), **Voz LoRA integrada**, **Voz clonada**, **Voz LoRA**, **Diseño de voz** o **Conjunto de personajes**; o
- hacer clic en **Generar personas**: el modelo describe cada personaje, renderiza una voz de
  referencia y la asigna como voz de clonación.
  - Por defecto solo se ejecuta para personajes *sin voz todavía*.
  - «Guardar primero las voces actuales en la biblioteca» conserva lo que ya tienes.

Otras herramientas de esta pestaña:

- **Sugerir voces LoRA** empareja voces entrenadas con personajes.
- La línea de tiempo de estilo de una tarjeta permite que una voz cambie a partir de una línea dada ("mayor tras
  el salto temporal"), mientras el ancla de identidad la mantiene reconociblemente la misma persona.
- **Guardar en reparto** y **Aplicar reparto** llevan un reparto de voces de una serie a otra.

### Paso 4 — Editor

![Pantalla de Editor: escuchar, corregir y renderizar fragmentos](docs/screenshots/editor.png)

1. **Renderizar pendientes** renderiza cada fragmento por lotes.
2. Escucha, edita el texto o la instrucción de interpretación en línea y regenera cualquier
   fragmento individual.
3. En **Cola de revisión de tomas**, haz clic en **Comprobar voces** para ejecutar la comprobación de deriva y luego marca **Mostrar solo deriva en la tabla** para ver los fragmentos
   cuyo audio se desvió de la voz de su hablante.
4. Abre **Lote y herramientas** y haz clic en **Combinar en MP3**.

### Paso 5 — Resultado

- Reproduce el audiolibro y descarga el MP3, o haz clic en **Descargar todo (zip)** para MP3 y M4B juntos.
- **Exportación capítulo por capítulo** (**Exportar capítulos**) con una plantilla de nombres de archivo.
- **Exportar a Audacity** para una pista por hablante.
- **Exportar M4B** con título, autor, narrador, portada y marcadores de capítulo.

### Si algo va mal

La línea de actividad nombra qué espera la ejecución. Comprueba `logs/api/<task>-latest.log`
y luego consulta [Solución de problemas](#solución-de-problemas).

## Interfaz web

<details>
<summary>Despliega la guía pantalla por pantalla de Setup, Script, Voices, Editor y las herramientas</summary>

La interfaz tiene un resumen en **Espacio de trabajo**, un **pipeline de cinco pasos** (las pestañas numeradas) y herramientas en **Avanzado**: Diseñador,
Selección de voces, Preparador, Conjunto de datos, Entrenamiento, Laboratorio de voz e Informes. El encabezado muestra el commit de la
compilación en ejecución, la memoria de GPU en uso y un botón de tema que recorre ocho temas (Claro, Noche, Noche profunda, Ciberpunk, Pan, Puerro, PC-98 claro y PC-98 oscuro). Cada ajuste de las pestañas numeradas
tiene ayuda en su control o etiqueta: pasa el cursor o enfócalo medio segundo para ver qué hace el ajuste
y, donde hay una medición, qué recomendamos y por qué. Escape cierra la ayuda.

### 1 · Setup

La barra lateral de Configuración muestra **Conexión** y **Motor de voz** por defecto. Activa **Ajustes expertos** en la barra lateral para mostrar **Límites y reintentos**, **Audio y tiempos**, **Generación**, **Estrategia de guion** y **Estudio de prompts**. Usa **Buscar un ajuste** para buscar etiquetas y ayuda, y haz clic en **Previsualizar cambios** junto a **Guardar configuración** antes de guardar. Al final de Configuración, **Activar notificaciones de tareas** activa notificaciones de escritorio del navegador cuando terminan las tareas en segundo plano.

**Conexión** (dos perfiles, *Local* y *Remote*, cada uno recordado por separado; los tiempos de espera, reintentos, retroceso y límites de tokens están en **Límites y reintentos** al activar **Ajustes expertos**):

- **URL base**, **Clave de API** (o `env:NAME`), **Nombre del modelo** (refrescar lista los modelos
  del servidor). **Probar conexión** muestra la respuesta del modelo.
- **Tiempo de espera de la solicitud**, **Tiempo de espera de conexión (segundos)** e **Intervalo mínimo (segundos)** entre solicitudes.
- **Reintentos de API** y **Cuando se agotan los reintentos** (fallar el fragmento o pausar la ejecución), más
  **Retardo inicial (s)**, **Multiplicador del retardo**, **Retardo máximo (s)** y **Variación del retardo (0–1)**.
- **Cabeceras personalizadas (objeto JSON)** y **Cuerpo de solicitud personalizado (objeto JSON)** para proveedores que los necesitan.
- **Cómo se envían las solicitudes**: `http`, o `manual`. En modo manual la app escribe cada
  solicitud en `manual_llm/pending.json`, y la pestaña **2. Guion** muestra un panel donde copias
  el prompt y pegas la respuesta: tú actúas como el modelo.
- **¿Se ejecuta en la GPU de esta máquina?**: selecciona **No** en **Opciones de solicitud del proveedor**; entonces la generación de guion y el renderizado de audio pueden
  ejecutarse a la vez.
- **Esfuerzo de razonamiento**: none / low / medium / high, se envía a cada llamada al LLM en el formato
  que cada proveedor espera.
- **Conmutar al otro perfil cuando este se rinde**.
- **Alias de host SSH remoto**: para un LM Studio remoto que la app puede inspeccionar y
  optimizar por SSH.

**Motor de voz** (las pausas y la recuperación de síntesis están en **Audio y tiempos** al activar **Ajustes expertos**):

- **Modo de TTS** (**Modelo local (integrado)** / **Servidor externo** / **Apple MLX (en pruebas, Apple Silicon)**), **URL del servidor TTS** y **Grupo de servidores (una URL por línea, opcional)** (un cliente bloqueado por cada trabajador configurado), **Tiempo de espera de llamada externa (s)**.
- **Dispositivo** (**Automático (el mejor disponible)** / **CUDA GPU 0 (primera)** / **CUDA GPU 1 (segunda)** / **CPU**; `mps` se puede configurar en `config.json`), **Idioma del TTS**.
- **Trabajadores en paralelo**, **Semilla del lote**.

**Audio y tiempos** (activa **Ajustes expertos** en la barra lateral):

- **Pausa al cambiar de hablante (ms)** y **Pausa del mismo hablante (ms)**.
- En **Renderizado y lotes locales avanzados**: **Compilar el códec**, **Optimizar el orden de los lotes**,
  **Subdivisión de lotes** con **Tamaño mínimo del sublote** y **Relación de longitud**, **Máx. de elementos por lote** y
  **Máx. de tokens nuevos**.

**Generación, Estrategia de guion y Estudio de prompts** (activa **Ajustes expertos** en la barra lateral):

- **Generación**: **Tokens de respuesta de referencia**, **Temperatura**, **Valor Top P**, **Valor Top K**,
  **Mín. P**, **Penalización de presencia**, **Tokens prohibidos**, **Combinar líneas de narrador consecutivas**.
- Tres pasadas:
  - **Paso 1: texto por solicitud** (3,000 caracteres por defecto);
  - **Paso 1: detección de diálogo** (**Comillas primero, modelo para el resto** / **Solo comillas** / **Consciente de comillas** / **Solo modelo**);
  - **Proporción de salida de segmentación**;
  - **Paso 2: líneas por solicitud** (25 por defecto);
  - **Paso 2: texto adicional alrededor de cada solicitud** (2,000 por defecto: el bloque circundante de `michel2_full`;
    0 reproduce las puntuaciones anteriores al 2026-09-19);
  - temperaturas por pasada, **Ventanas de rescate de contexto (caracteres, separados por comas)** y **Reintentos de rescate por ventana**;
  - **Párrafos entre corchetes** (en **Estrategia de guion**): elige si los párrafos formados solo por texto entre `[...]`, `<...>`, `《...》` o `【...】` se leen como narración, diálogo o con la voz del sistema para el libro actual, además de una opción para que el modelo del paso 1 marque cualquier línea como `SYSTEM`.
- Desplegable **Preajuste de prompt del paso 2 (atribución de hablantes)** (cada opción empieza por el nombre de variante usado en
  RECIPES), con **Prompt de sistema**, **Instrucción del usuario** (el pipeline rellena
  `{roster}` y `{batch}`) y **Ejemplo práctico** como texto editable.
  - **Guardar preajuste y configuración** y **Eliminar preajuste y guardar configuración**.
  - **Lo que verá el modelo** muestra los mensajes exactos que enviaría la pasada 2.
  - **Restablecer los valores predeterminados** recarga los archivos `default_prompts_*.txt` sin reiniciar.
- **Prompt de sistema de revisión** y **Plantilla de prompt de usuario de revisión**.
- **Optimizar los ajustes de LM Studio**: fija la longitud de contexto y las ranuras paralelas.

### 2 · Guion

- Catálogo **Calibre OPDS** (opcional): navega explícitamente por un catálogo configurado,
  previsualiza los metadatos del proveedor de un EPUB compatible, captúralos y luego confirma la importación.
  Elige el archivo importado entre las subidas existentes para seleccionarlo. Las credenciales del catálogo
  se guardan en el almacén de credenciales del SO local; los destinos de origen cruzado necesitan una revisión
  exacta. Ver [Importación de Calibre OPDS](docs/calibre-opds.md) para límites y recuperación.
- Vista previa de **DOCX**: las importaciones de un solo libro con la política DOCX v2 requieren una vista previa exacta del texto
  y una aceptación explícita. El archivo original, el TXT derivado y el recibo de vinculación
  se conservan por separado. Las estructuras de Word no admitidas se rechazan; los metadatos
  ordinarios y la herencia de estilos comprobada son compatibles dentro del perfil acotado.
  La salida real de productores Word/LibreOffice sigue sin cualificar. Inspecciona los archivos
  DOCX conservados para ver nombres, bytes, grupos parciales, ubicación de almacenamiento y guía de
  copia/eliminación sin conexión; la inspección es solo de metadatos, sin API de borrado.
  Ver [Alcance de la importación DOCX](docs/docx-preview-design.md).
- **Seleccionar libro o novela (texto, Markdown, EPUB o DOCX)** (el EPUB se convierte al subirlo), o reutiliza una
  subida existente.
- **Instantánea de la importación de EPUB** (opcional): inspecciona los hashes de origen/texto, el orden del spine y
  las decisiones de extracción sin cambiar el texto importado. Ver la
  [guía del informe de extracción de EPUB](docs/epub-extraction-report.md).
- **Narrador en primera persona (opcional)**.
- **Modo por lotes** para varios archivos `.txt`, `.md` o `.epub` (los lotes no admiten `.docx`): ordena A→Z / Z→A / 1→10 / 10→1 / inverso, y elige
  qué pasa en **Cuando ya existe un guion guardado**.
- **Generar guion anotado**, **Empezar de nuevo**, **Pausar**, **Guardar una instantánea**, **Cancelar**,
  **Reanudar la ejecución fallida**.
  - Opciones: combinar nombres de personaje duplicados; quitar los preliminares conocidos del traductor.
- La línea de actividad muestra `Step N (name): unit i of N — asking the model`, los reintentos por
  intento, una línea **Plan:** con las llamadas al modelo previstas y
  `ETA: about X left (Step k of 3, d of t model calls done)`.
- **Revisar el guion (opcional)**, revisión con contexto (`+/- N`) con una **Ventana de contexto**,
  **Buscar apodos** y **Editar alias**.
  - La revisión por lotes ofrece **Descubrir primero los apodos** y doble pasada (hacia delante y hacia atrás), y luego **Iniciar la revisión por lotes**.
- **Guiones guardados**: **Guardar el actual**, **Auditar**, **Cargar** y
  borrar.
- Revisión de etiquetas de hablante: previsualiza desacuerdos de referencias guardadas sin llamadas al modelo;
  revisa explícitamente las sugerencias acotadas y guarda a mano los alias protegidos.
  Ver [revisión de etiquetas de hablante](docs/speaker-label-review.md) para sus limitaciones.
- El panel de transporte manual: **Copiar prompt**, pega la respuesta, **Enviar respuesta**.

### 3 · Voces

- Una tarjeta por hablante, con el tipo de voz, una vista previa y el desplegable **Alias de**.
  **Ocultar listas** oculta los personajes que ya tienen voz.
- **Generar personas**, con:
  - el selector de alcance (solo personajes sin voz, o todos los personajes);
  - **Guardar primero las voces actuales en la biblioteca**;
  - un tamaño de lote en **Avanzado**;
  - con **Avanzado** activado, **Ejecutar una parte a la vez**: **1. Personas de los personajes**,
    **2. Descripciones de voz**, **3. Voces**. Detente después de la parte 1 para elegir las voces
    por tu cuenta, o edita las descripciones guardadas antes de la parte 3.
- **Sugerir voces LoRA**; los candidatos se pueden aceptar con **Aplicar todo** o rechazar
  con **Descartar**.
- **Validar y guardar** / **Validar y reanudar** para una ejecución de personas en pausa.
- Línea de tiempo de estilo por hablante: puntos de cambio a partir de una línea dada, cada uno con un nuevo
  estilo de personaje, sobre el ancla de identidad constante.
- **Usar una sola voz para todo el libro** (en **Avanzado: narrador, personalidades, sugerencias y voz para todo el libro**): elige un hablante cuya voz ya configuraste, revisa la vista previa y aplícala a todo el libro.
- Limpieza del audio de referencia de un clon (en el diálogo de importación de clonación): ajusta **Ganancia de limpieza (1.0 = sin cambios)** o marca **Eliminar el desplazamiento de CC**, haz clic en **Preparar candidato limpio**, escucha **Audio original** y **Candidato** y haz clic en **Aceptar el candidato limpio** para importarlo.
- **Reparto de la serie**: **Nuevo**, **Guardar en reparto**, **Aplicar reparto**, **Aplicar a varios libros**.

### 4 · Editor

- Barra de herramientas: **Renderizar pendientes**, **Reproducir secuencia**, **Cancelar** (visible al renderizar), **Lote y herramientas** (**Regenerar todo**, **Combinar en MP3**), **Herramientas del editor** y **Atajos de teclado del editor** (`Espacio` reproducir/pausar, `↑`/`↓` navegar, `R` volver a generar, `E` editar texto; haz clic en la insignia para abrir el diálogo de atajos).
- Cada fragmento: reproducir; editar el hablante, el texto o la interpretación; regenerar; insertar; borrar.
- **Cola de revisión de tomas** combina los hallazgos guardados y la evidencia de voz faltante, e incluye **Comprobar voces** (comprobación de deriva) y **Mostrar solo deriva en la tabla**. Usa
  **Revisar tomas conservadas** para comparar candidatos etiquetados y luego
  **Comprobar y restaurar** explícitamente una instantánea elegible. Navegar no genera ni guarda ediciones.
  Ver [cola de revisión de tomas](docs/take-review-queue.md) para la evidencia y los límites de restauración.
- **Herramientas del editor** abre paneles plegables junto al editor, incluidos **Pronunciación** (con **Fechas escritas como 1/2/1900 en este libro** para elegir entre Automático, EE. UU. mes/día/año o Reino Unido día/mes/año en fechas ambiguas del libro cargado), **Generar por capítulo** (renderiza solo los capítulos elegidos con mapa de progreso) y **Reparar audio por capítulo y hablante** (elige capítulo y hablantes, previsualiza las líneas exactas y vuelve a generar solo esas líneas).
- Inspecciona una línea y abre **Vista previa de la preparación de la línea guardada (no es prueba histórica)** para
  previsualizar sus palabras guardadas, las transformaciones de normalización y las decisiones de pronunciación
  sin cargar un modelo ni cambiar una toma. Guarda o descarta primero las ediciones pendientes.
  Esta instantánea puede estar desactualizada: refréscala después de cambios en la línea, la regla, la voz o los ajustes. La entrada de la toma
  registrada sigue etiquetada por separado en **Entrada de voz y evidencia guardada**;
  la entrada histórica faltante o los rastros de transformación no se reconstruyen.
  El [inspector de entrada registrada](docs/recorded-speech-input.md) distingue la prueba faltante,
  inválida y obsoleta y muestra las decisiones de aparición guardadas con su vinculación a la toma.
- En **Pronunciación**, carga las reglas de aparición de una línea y elige **Descubrir homógrafos en inglés**
  para encontrar apariciones exactas de lead/read/wind usando una lista acotada de palabras en inglés.
  Los botones de significado/ejemplo no infieren el sentido ni la pronunciación pretendidos: introduce un
  reemplazo hablado junto a la aparición y luego elige un significado para crear un borrador no aprobado.
  Revisa, aprueba, previsualiza y guarda explícitamente mediante el editor de apariciones existente.
  El descubrimiento nunca genera audio ni cambia el texto/las tomas guardados. El idioma TTS resuelto
  debe ser inglés (incluido el valor por defecto); esto no es detección del idioma de la prosa.
  Un idioma automático/no admitido no se informa como un escaneo completado. La coincidencia usa los
  límites de palabra de ortografía exacta existentes, no análisis lingüístico exhaustivo;
  los resultados truncados omiten apariciones posteriores.
- Despliega los controles de pausa de una línea y elige **Sugerir pausa** para previsualizar y confirmar una
  pausa determinista. Esta acción opcional reconoce la etiqueta de hablante `NARRATOR`
  exacta y las etiquetas de hablante con nombre adjuntas dentro de un capítulo de exportación detectado; no reemplaza las pausas explícitas
  (incluido cero o un null guardado). Solo cambia la pausa guardada, no las palabras,
  las instrucciones, las voces ni las tomas en bruto. Vuelve a combinar/exportar el audio existente después;
  no hace falta regenerar voz. Ninguna sugerencia es una afirmación de mejor interpretación.
- Modos de renderizado:
  - **Renderizar pendientes** renderiza solo lo que falta, en sublotes;
  - **Regenerar todo** vuelve a renderizar todo.
  - Ambos respetan el bloqueo de GPU.

### 5 · Resultado

- Tu audiolibro, con reproducción, descarga de MP3 y **Descargar todo (zip)** (MP3 y M4B en un solo zip).
- **Enviar a Audiobookshelf (manual)**: guarda la URL del servidor y la clave API en el almacén de credenciales del SO, elige biblioteca y carpeta, previsualiza el destino, envía un MP3 o M4B terminado y verifica la entrega.
- **Exportar a Audacity**.
- **Opciones de exportación M4B** y **Exportar M4B**: **Metadatos de origen y sugerencias de portada** (revisa título, autor y portada capturados del EPUB antes de aplicarlos), además de **Título**, **Autor**, **Narrador**, **Año**, **Descripción**,
  **Imagen de portada**, **Capítulos por fragmento**.
- **Exportación capítulo por capítulo** (**Exportar capítulos**): **Plantilla de nombre de archivo**, **Relleno de números**, **Formato**, **Nombre del libro**, nombre de serie, **Volumen**, capítulos (opcional), **Por fragmento**,
  **Solo cambiados**, **Exigir preparación**, **Previsualizar nombres** y preajustes.
- **Cancelar combinación**.

### Diseñador

**Descripción de la voz**, **Texto de muestra**, **Generar vista previa**, **Nombre de la voz**, **Guardar voz**. Las voces guardadas aparecen como referencias de clonación en la pestaña Voces y se pueden editar
in situ.

### Preparador

Convierte un audiolibro en pares (audio, texto) alineados para entrenar una voz.

- **Selecciona el archivo de audio (WAV/MP3)**, o **Modo por lotes** para varios. Para un audiolibro, usa un archivo WAV.
- Texto fuente (EPUB/TXT), **Umbral del texto fuente**, **Conservar los fragmentos sin alinear**,
  **Palabra inicial del texto fuente**, **Desactivar el anclaje automático**.
- **Tamaño de fragmento (s)**, **Duración mínima del fragmento (s)**, **Continuar desde dataset_temp/**.
- **Enriquecimiento con LLM**: atribución de hablante, estilo de narración y tono emocional, usando una
  **Ruta del modelo LLM de enriquecimiento**.
- **Idioma**, **Confianza mínima por palabra (0–1)**, SNR mínimo, **Diarización de hablantes** (necesita un **Token de Hugging Face**).

Ver [PREPARER_GUIDE_ES.md](docs/guides/PREPARER_GUIDE_ES.md).

### Conjunto de datos

**Nuevo conjunto**, **Añadir fila**, **Generar pendientes** / **Regenerar todo** (renderiza cada fila con
la **Descripción de voz raíz**, **Semilla global** y una muestra de referencia), importar y exportar JSON, **Guardar como conjunto de entrenamiento**.

### Entrenamiento

- **Subir ZIP** o **Crear un conjunto nuevo**.
- **Nombre del adaptador**, **Conjunto de datos**, **Épocas**, **Tasa de aprendizaje**, **Tamaño de lote**, **Rango de LoRA**, **Alpha de LoRA**, **Pasos de acumulación de gradiente**, **Idioma**; y luego **Empezar el entrenamiento**.
- Los adaptadores entrenados se listan con una prueba **Generar** (**Adaptador**, texto, **Instrucción**), vistas de comparación y revisión a ciegas, y promoción con un recibo de reversión.

### Laboratorio de voz

El pipeline de biblioteca completa:

- Carpeta de entrada (una subcarpeta por narrador) y **Carpetas de búsqueda de EPUB (opcional)**.
- Etapas:
  - **Calidad**: una auditoría solo de advertencias sobre la salud de los clips y los duplicados;
  - **Entrenamiento**: un LoRA por voz deduplicada, con **Pérdida objetivo**, **Épocas máximas**
    y **Rango de LoRA**;
  - **Perfil**: descripciones de voz acústicas y por LLM, con un **Modelo de perfilado**;
  - **Nombre**: un slug descriptivo, con una vista previa en seco antes de renombrar.
- **Inspeccionar**, **Ejecutar el pipeline**, **Pausar**, **Cancelar**, y copia/descarga de diagnósticos.

Ver [lora_ES.md](docs/guides/lora_ES.md) y [BATCH_PROCESSOR_GUIDE_ES.md](docs/guides/BATCH_PROCESSOR_GUIDE_ES.md).

### Informes

- **Ejecuciones**: historial con artefactos.
- **Puntos de control de revisión**.
- **Informes**: vistas renderizadas, con **Explicar este informe** para pedir al LLM configurado una explicación sencilla del informe seleccionado.
- **Comparativa de rendimiento**: **Comprobación previa** / **Iniciar** / **Cancelar** de un manifiesto (`stage`, `targets`,
  `fixtures`, `settings`) para los benchmarks de entorno, LLM, TTS y entrenamiento.

</details>

## Capturas de pantalla

| | |
|---|---|
| <img width="100%" src="docs/screenshots/setup.png" alt="Setup tab"> | <img width="100%" src="docs/screenshots/script.png" alt="Script tab"> |
| <img width="100%" src="docs/screenshots/voices.png" alt="Voices tab"> | <img width="100%" src="docs/screenshots/editor.png" alt="Editor tab"> |

---

## Funciones

### Entender el libro (inteligencia del guion)

- **Cualquier LLM compatible con OpenAI**: llama.cpp (la configuración medida), LM Studio, Ollama o
  APIs de estilo DeepSeek/OpenAI, con dos perfiles guardados y conmutación por error automática entre ellos.
- **Tres pasadas sobre el texto**:
  1. dividir el texto en narración y líneas habladas (por comillas o por el modelo);
  2. dar a cada línea hablada un hablante de la lista de reparto del libro, usando el texto circundante;
  3. escribir una instrucción de interpretación para cada línea.

  Cada pasada tiene su propia temperatura y tamaño de solicitud.
- **Variantes de prompt medidas**: elige el prompt de atribución en Setup. El desplegable usa
  los mismos nombres que RECIPES, y el texto es editable. `michel2_full` es el valor por defecto. El
  más reciente `michel2_spoken` pregunta al modelo solo por las líneas habladas; en Qwen3-14B sin
  adaptador puntuó 6.5 puntos más con unas 3× menos tiempo en el paso 2
  ([detalles](docs/features/spoken-only-attribution.md)). Otros modelos aún no se han medido,
  y un adaptador de atribución debería conservar el prompt con el que se entrenó.
- **Pasada de revisión**: una segunda pasada del LLM que:
  - mueve las etiquetas de atribución ("she said") fuera del diálogo a entradas separadas de NARRATOR sin perder palabras;
  - separa la narración que se asignó por error a un personaje;
  - combina las líneas de narrador que se dividieron demasiado finamente;
  - comprueba las instrucciones de interpretación.

  Puede mirar ±N líneas vecinas, y puede ejecutarse sobre una serie completa con descubrimiento de
  apodos y una opción de dos pasadas (primero hacia delante, luego hacia atrás). Un modo opcional **labels-only**
  devuelve solo los hablantes y las notas de interpretación y nunca reescribe el texto, así que una coma cambiada
  no puede tirar las correcciones de hablante de un lote; no puede dividir ni combinar líneas
  ([detalles](docs/features/labels-only-review.md)).
- **Personajes consistentes**: combina nombres de personaje duplicados, recuerda cada alias con el que
  se ha llamado a un personaje, maneja narradores en primera persona, quita los preliminares de los traductores
  y repara codificaciones de texto corruptas.
- **Recuperación**: un punto de control tras cada pasada, reanudación tras un corte de luz, pausa en lugar de
  fallar cuando se agotan los reintentos de la API, guardado de la parte terminada como instantánea y reinicio
  sin perder tus ajustes.

### Voces

- **Qwen3-TTS integrado**: no hace falta un servidor aparte; también se admite un pool de servidores Gradio
  externos para CustomVoice y Clone. Voice Design y LoRA requieren el modo TTS
  local; el modo externo informa de un error de voz no admitida antes de cargar el modelo.
- **Seis tipos de voz en Voces** (respaldados por los modelos CustomVoice, Base y VoiceDesign):
  - **Voz personalizada**: 9 presets que siguen instrucciones de interpretación;
  - **Voz LoRA integrada**: adaptadores de voz entrenados incluidos;
  - **Voz clonada**: a partir de una referencia de 3-30 segundos (7-15 segundos recomendados para estabilidad), con sus derechos registrados al importar;
  - **Voz LoRA**: tus adaptadores de voz entrenados;
  - **Diseño de voz**: a partir de una descripción de texto;
  - **Conjunto de personajes**: combina las voces de varios miembros para un grupo que habla a la vez.
- **Ancla de identidad y línea de tiempo de estilo**: una descripción fija por hablante que las instrucciones
  de interpretación no pueden anular, más puntos de cambio donde un personaje debería sonar
  distinto a partir de una línea dada.
- **Generación de personas**: el LLM describe cada personaje, Voice Design renderiza una
  referencia y se asigna una voz de clonación. Por defecto solo rellena las voces que faltan.
- **Renderizado por lotes**: sublotes agrupados por longitud, planificación que respeta la memoria
  de GPU y `torch.compile` opcional para el códec. 3-6× más rápido que el tiempo real en una
  tarjeta de gama media.
- **Comprobación de deriva**: los fragmentos renderizados se comparan con la referencia de su hablante y
  se marcan si se han desviado.
- **Diez idiomas**: English, Chinese, French, German, Italian, Japanese, Korean,
  Portuguese, Russian, Spanish o detección automática.

### Edición y exportación

- **Editor de fragmentos** con regeneración selectiva, un filtro para fragmentos desviados y
  reproducción en secuencia.
- **Pausas naturales** entre hablantes y dentro de ellos, y **recorte del silencio muerto** cuando se
  unen los fragmentos.
- **MP3 combinado (128 kbps)**, archivos de voz por línea, **exportación de capítulos** con plantillas
  de nombre de archivo, un paquete **Audacity** multipista y **M4B** con capítulos.

### Laboratorio de voz y herramientas

- **Preparador**: un audiolibro más su EPUB/TXT se convierten en pares (audio, texto) alineados, con
  enriquecimiento opcional por LLM (hablante, estilo de narración, tono emocional).
- Pestañas **Conjunto de datos** y **Entrenamiento de LoRA** para una voz; entrenamiento por lotes,
  deduplicación, perfilado y nombrado para una biblioteca completa.
- **Evaluación a ciegas** de adaptadores de voz: compara, promociona y revierte con un recibo.
- **Informes**: historial de ejecuciones, puntos de control de revisión y manifiestos de benchmark.

### Qué añade este fork a Alexandria upstream

En el orden en que los encuentras en la app:

- **Generación de guion en tres pasadas** (dividir, atribuir, instruir). El texto por solicitud,
  las líneas por solicitud y el contexto circundante de cada pasada se ajustan en Setup; cada
  pasada tiene puntos de control, se puede reanudar y se puede pausar.
- **Variantes del prompt de atribución** en Setup (`default`, `michel`, `michel2`,
  `michel2_full`, `michel2_shot`). Cada una se midió en los mismos libros etiquetados, y el
  texto del prompt que ves es exactamente lo que se envía; puedes editarlo y guardarlo como preset.
- **Modelos de razonamiento de primera clase**:
  - un ajuste de esfuerzo de razonamiento llega a cada llamada al LLM;
  - cada solicitud lleva un esquema JSON;
  - los tokens de razonamiento se cuentan desde la traza cuando el servidor no los informa;
  - el límite de reintentos sigue el presupuesto de tokens configurado.

  Ya no necesitas prohibir `<think>`.
- **Perfiles de LLM**: un perfil local y otro remoto, cada uno con su propia URL, clave (o
  `env:NAME`), modelo, tiempos de espera, política de reintentos/backoff, cabeceras personalizadas y cuerpo de solicitud.
  - Conmutación por error al otro perfil cuando uno se rinde.
  - Un flag para indicar si el LLM usa la GPU de esta máquina, para que el audio se renderice mientras
    un modelo alojado anota.
  - Un **transporte manual** donde tú eres el modelo: la app escribe cada solicitud en un
    archivo y espera tu respuesta.
- **Detección de diálogo de la pasada 1**: Comillas primero, modelo para el resto / Solo comillas / Consciente de comillas / Solo modelo.
- **Progreso de la pestaña Script**: una línea de actividad que dice qué espera la ejecución, los reintentos por
  intento y una estimación del tiempo restante del propio pipeline; además de **Empezar de nuevo**, **Guardar una
  instantánea** y un botón **Pausar** que se muestra en gris en Windows en lugar de fallar en cada
  clic.
- **Voces**:
  - genera personas o sugiere voces LoRA para *solo los personajes sin voz
    todavía*, guardando primero las voces actuales en la biblioteca;
  - un **ancla de identidad** por hablante para que las instrucciones de interpretación no puedan cambiar el
    carácter de la voz, con **puntos de cambio** ("a partir de esta línea, este personaje suena mayor");
  - repartos de series y una biblioteca de voces;
  - descubrimiento de apodos;
  - importaciones de referencias de clonación con su transcripción, origen y base de derechos registrados.
- **Editor**: los fragmentos se marcan cuando su audio se desvía de la voz del hablante;
  el silencio muerto se recorta al unir los fragmentos.
- **Exportación**: MP3 de 128 kbps, exportación capítulo a capítulo con plantillas de nombre de archivo, un
  paquete Audacity y M4B con capítulos.
- **Voice Lab**: entra un audiolibro, sale una voz LoRA con nombre: Preparer (alineación más
  enriquecimiento opcional por LLM) → dedup → entrenamiento LoRA por lotes → perfilado → nombrado, cada
  etapa dentro del entorno propio de la app.
- **Pestaña Reports**: historial de ejecuciones, puntos de control de revisión y el banco de pruebas de benchmarks
  (entorno · LLM · TTS · entrenamiento) con un manifiesto.
- **Adaptadores de atribución** servidos mediante `llama-server --lora`, entrenados con datos
  de derechos limpios y publicados en Hugging Face con fichas que dicen qué se midió y qué no.
- **Disciplina de medición**: `GOALS.md`, `RECIPES.md`, un índice de resultados que se reconstruye
  en lugar de combinarse, procedencia en cada artefacto, un verificador de release y un
  [inventario de pruebas unitarias](app/tests/unit_test_inventory.json) que `ready.sh` actualiza.

## Cómo funciona

<img src="docs/architecture.png" alt="Arquitectura de Alexandria Audiobook2: cliente de navegador, app FastAPI, pipeline de inteligencia del guion, capa de proveedores LLM, runtime central, sistema de reparto y voces, generación de voz, herramientas de Voice Lab, masterización y entrega, directorio de datos del runtime" width="100%" />

La franja de la parte superior es el recorrido que hace un libro:

1. subir y reparar la fuente;
2. comprobaciones de preflight y normalización;
3. **pasada 1: dividir** en narración y diálogo;
4. **pasada 2: atribuir** cada línea a un hablante;
5. **pasada 3: añadir instrucciones de interpretación**;
6. puertas de calidad y recuperación;
7. revisión y mantenimiento estable de la identidad de cada personaje;
8. asignar un reparto y candidatos de voz;
9. generación de voz por lotes y validación;
10. editar, combinar y exportar.

Los recuadros bajo la franja son el código que hace cada paso. La fuente editable es
[`docs/architecture.drawio.svg`](docs/architecture.drawio.svg).

---

## Resultados de un vistazo

Cada número de aquí viene de un conjunto de prueba fijo con un control emparejado, y nombra ese conjunto
de prueba. Son resultados de benchmark, no garantías sobre tu libro. El historial completo de las
tablas anteriores está en [docs/results/attribution-history.md](docs/results/attribution-history.md).

Los dos conjuntos de prueba más usados:

- **Fixture de cuatro libros**: 768 líneas de diálogo de cuatro novelas ligeras japonesas traducidas,
  cada una etiquetada con su hablante, puntuadas a través del pipeline de tres pasadas de la propia app a
  temperatura 0 con un esquema JSON.
- **Panel de nueve novelas de PDNC**: 2,655 líneas de nueve novelas inglesas de dominio público del
  Project Dialogism Novel Corpus, 40 ventanas por novela.

### Quién dice cada línea: precisión de atribución

La forma del prompt es la mayor mejora única que encontró este proyecto. La
variante `michel2_full` (según Michel et al.; añade un bloque de unos 2,000 caracteres de
texto circundante a cada solicitud) gana en todos los modelos medidos. Modelos base, sin adaptador,
razonamiento bajo, fixture de cuatro libros (RECIPES §"Prompt variants × bases", 2026-09-18):

| modelo | archivo | prompt `default` | `michel2_full` | notas |
|---|---:|---:|---:|---|
| DeepSeek v4-pro (API, thinking off) | — | 91.1 | **94.9** | thinking low (8k): **95.4** — el techo en la nube; unos $0.50-0.75 por ejecución del fixture |
| Qwen3.8-27B UD-Q4_K_M | 16.5 GB | 82.9 | 89.8 | `michel2` **90.9**: el mejor resultado local |
| Qwen3.6-35B-A3B UD-Q4_K_XL | 22.4 GB | — | **89.6** | IQ3_XXS (13.2 GB) e IQ2_XXS (10.8 GB) puntúan 91.6 / 90.5 en las nueve novelas |
| Muse-Glimmer-30B UD-Q3_K_XL | 13.4 GB | 81.5 | **90.5** | la base publicada; `michel2` 86.6; sin razonamiento 72.1 |
| Qwen3-14B Q4_K_M | 9.0 GB | 66.1 | **82.0** | +16 solo por el prompt, la mayor ganancia de cualquier modelo |
| Qwen3.5-9B / Qwen3-8B Q4_K_M | 5-6 GB | 62.6 / 60.8 | **74.9 / 77.0** | prompt posterior al #616; ambos se hunden en el libro más difícil |

Otros puntos de referencia:

- **Comparación de quants de Muse** (nueve novelas, solo base): **93.33%** en Q3 y **94.61%** en
  Q4: [comparación completa](docs/results/muse-quant-baselines.md).
- **DeepSeek v4-pro** en las nueve novelas: **98.0%** (96.7% antes de la repuntuación del 2026-09-28), respondiendo a todas las líneas.
- **Nemotron 3 Ultra** (OpenRouter de pago, solo base, por libro): 96.7% *Mansfield Park*,
  97.6% *Northanger Abbey*, 97.1% *Persuasion*, 85.3% *The Sign of the Four*, 87.3%
  *The Sun Also Rises*. Son líneas base de API de un solo libro, no una puntuación agrupada; la
  salvedad sobre el enrutamiento del proveedor está en
  [RECIPES.md](RECIPES.md#september-22-follow-up-low-quant-adapter-and-nemotron-api-baselines).

**Local frente a nube** (objetivo 4.2: el mejor modelo local como porcentaje de la puntuación de DeepSeek):

- Fixture de cuatro libros: **97.3% / 97.5% / 94.5% / 92.9%** por libro. Dos libros están fuera
  de la banda del 5% que pide el objetivo.
- Las 28 novelas de PDNC: el mejor modelo local, Qwen3.8-27B UD-Q3_K_XL, está dentro del 5% en
  **20 de 28** libros. Los fallos se están volviendo a medir con 40 ventanas por libro.

### Qué modelo para tu tarjeta

Nueve novelas, 2,655 líneas, `michel2_full`, razonamiento bajo. La escalera completa y el
razonamiento detrás de ella: [Qué modelo para tu tarjeta](docs/wiki/Which-Model-For-Your-Card-ES.md).

| tu tarjeta | tarjetas típicas | ejecuta esto | archivo | precisión base | ¿cargar el adaptador? |
|---|---|---|---:|---:|---|
| 32 / 24 / 16 GB | RTX 5090, 4090, 3090, 5080, 5070 Ti, RX 9070 XT | Qwen3.8-27B UD-Q3_K_XL | 12.5 GB | **95.2%** | **sí**: +1.0 en las novelas con las que nunca se entrenó (p=0.004) |
| 12 GB | RTX 5070, Arc B580 | Qwen3.8-27B Q2_K_XL | 9.4 GB | **93.7%** | no: sin ganancia en este quant |
| 8 GB | RX 9060 XT 8 GB, RTX 5060 | Qwen3.8-27B UD-IQ2_XXS | 6.9 GB | 88.7% | **sí**: +1.3 (p=0.045) |
| 6 GB | GTX 1660, RTX 2060, laptops | Qwen3-8B Q4_K_M | 4.7 GB | **77.0%** *(cuatro libros)* | **sí**: +5.3 en cuatro libros, +6.2 en las nueve novelas |
| sin GPU utilizable | — | un modelo alojado, o el transporte manual | — | **94.9-95.4%** *(cuatro libros)* | n/a |

Lo que dicen las mediciones sobre elegir:

- **16 GB es el punto óptimo; más memoria no ayuda.** Una 5090 ejecuta el mismo archivo de 12.5 GB
  con el mismo 95.2%.
- **Q3_K_XL supera a Q4_K_M en Qwen3.8** (95.2 frente a 94.9) por 3 GB menos, así que no pagues por Q4.
- **Un quant pequeño de un modelo grande supera a un quant grande de un modelo pequeño.** Qwen3.8-27B en
  IQ2_XXS (6.9 GB) puntúa 88.7%; Qwen3-14B en Q4_K_M (9.0 GB) puntúa 84.3%.
- **La longitud de contexto, no el tamaño del archivo, decide si un modelo cabe.** El mismo modelo de 5.4 GB
  se informó con 5.1 GB con `-c 4096` y 11.3 GB con `-c 32768`. Son
  mediciones específicas del modelo, no una regla de dimensionamiento. Ver la
  [guía de tamaño de contexto](docs/wiki/Setup-and-Serving-ES.md#elegir-un-tamaño-de-contexto) para los límites de carga de trabajo
  y presupuesto de respuesta; 8k no basta para cada solicitud.
- **Si la velocidad importa más que los últimos puntos**, Qwen3.6-35B-A3B corre aproximadamente tan rápido
  como un modelo 8B (unos 20 s por ventana) mientras puntúa unos 11 puntos más; ver la
  [tabla de velocidades](docs/wiki/Which-Model-For-Your-Card-ES.md).

### Adaptadores

Adaptadores LoRA para la tarea de atribución, entrenados solo con datos de derechos limpios: novelas
de PDNC de dominio público, RiQuA y guiones de obras de teatro de dominio público (CC0) renderizados como prosa. No hay
texto de novelas ligeras en ellos. Son públicos en el Hub:
[Om22s/alexandria-qwen3-attribution](https://huggingface.co/Om22s/alexandria-qwen3-attribution).
Cómo cargar uno: [ATTRIBUTION_ADAPTER_SETUP_ES.md](docs/guides/ATTRIBUTION_ADAPTER_SETUP_ES.md).

**Un adaptador ayuda más cuando el modelo base está sufriendo.** Medido en cuatro familias de modelos:

- Por debajo de ~35% de precisión base, un adaptador vale **+57 a +62 puntos**: recupera
  la capacidad del modelo de responder, directamente (Muse IQ2_XXS, en GPU de dos proveedores).
- Entre 85% y 90%, vale **+1 a +4**, a menudo no significativo.
- **Por encima de ~90%, se mueve un punto o dos en cualquier dirección: mídelo con su propio prompt.**
  El adaptador A3B window25 cuesta 2.1 en Q4_K_XL; el adaptador Muse window25b gana 1.1 en Q4_K_M
  con su prompt de entrenamiento (el −1.1 que se citó una vez venía de servirlo con texto de prompt anterior).

Así que carga uno donde el base falla visiblemente (respuestas en blanco, JSON malformado, número equivocado
de entradas), no para perseguir unos puntos en un modelo que ya funciona.

Veredictos actuales, nueve novelas retenidas salvo que se indique (tras la repuntuación del 2026-09-28:
RECIPES §"Rescored 2026-09-28"):

| adaptador | dónde cargarlo | ganancia medida |
|---|---|---|
| Qwen3-8B window25 (`michel2v2`) | Q4_K_M y Q3_K_XL | **+6.2** (Q4_K_M), **+9.0** (Q3_K_XL) |
| Qwen3.8-27B (`michel2v1`) | Q4_K_M, Q3_K_XL, IQ2_XXS; no Q2_K_XL | **+1.0 a +1.3** en las ocho novelas con las que no se entrenó |
| Qwen3.6-35B-A3B window25 (`michel2v2`) | **solo IQ1_M** | +1.5 en IQ1_M; plano en IQ2_XXS/IQ3_XXS; **−2.1 en Q4_K_XL** |
| Muse-Glimmer-30B window25 | IQ2_XXS, donde el base no mantiene el formato JSON | **+61.9** (cuatro libros); plano en IQ3; −1.0 en Q4_K_M |
| Qwen3-14B rights-clean (`attrv1`) | solo con el prompt `default` | +8.6 en cuatro libros con `default`; sin ganancia con `michel2_full` |

- Un adaptador pertenece al prompt con el que se entrenó: sirve los adaptadores `attrv1` con
  `default`, y los adaptadores `michel2` con `michel2_full`.
- Cita siempre el conjunto de prueba: el +4.3 del adaptador Muse window25 en las celdas IQ3 de cuatro libros
  **no** se replica en las nueve novelas (+0.3, p=0.489).

### Voces: medidas contra una lectura humana

| objetivo | medida | resultado |
|---|---|---|
| 2.1 similitud de hablante | coseno ECAPA entre la voz generada y la lectura humana, como % de la propia consistencia del mismo narrador | clon en inglés 93% (LJSpeech) / 86% (una segunda lectora); japonés 98%; chino bloqueado hasta que se vuelva a medir la reparación del ancla del objetivo 2.2. Objetivo 95%. |
| 2.8 una voz sigue siendo la misma voz | deriva en semitonos de un narrador CustomVoice en 120 líneas, frente a un ancla de sus primeras líneas | instrucciones tal como están escritas **3.49 st**; con un ancla de identidad por hablante **2.53 st** (ECAPA 0.737 → 0.771). Hay una ejecución de libro completo en cola. |
| 2.9 significado transportado por el tono | caída alto→bajo del núcleo acentual japonés realizada, moras alineadas con CTC | lectores humanos 72.6%, clon 74.4%, LoRA 71.2%: la síntesis iguala la tasa humana |
| silencio muerto | silencio inicial en líneas de voz LoRA | mediana 310-340 ms, 4-5% de un libro; recortado al unir fragmentos (−45 dBFS, 40/80 ms conservados) |
| detección de diálogo de la pasada 1 | divisor por comillas en las 28 novelas de PDNC | 99.84% de recall de tramo, 94.89% de precisión: no hace falta llamada al modelo para dividir inglés entrecomillado |

Objetivos cumplidos y mantenidos por una prueba (GOALS Parte II): la brecha de selección está cerrada, cada
archivo generado es audio real, un personaje tiene una voz, la salida es reproducible,
la generación es más rápida que el tiempo real, nada impronunciable llega al TTS, las palabras extranjeras
se dicen como palabras extranjeras y las reglas de integridad de la medición 6.1-6.4 se cumplen.

---

## Modelos de LLM recomendados

Cada fila está medida en el fixture de cuatro libros (768 líneas) con el pipeline de la app a
temperatura 0 y un esquema JSON, y con razonamiento bajo (presupuesto de 1,024 tokens) donde el
modelo razona (RECIPES §"Prompt variants × bases", 2026-09-18). "Best variant" es el
prompt de atribución que hay que elegir en Setup.

| modelo | tamaño | tarjeta en la que cabe (archivo + contexto) | mejor variante | puntuación | bueno para |
|---|---|---:|---|---:|---|
| DeepSeek v4-pro (API alojada) | — | ninguna | `michel2_full`, razonamiento bajo 8k | **95.4** | el techo; unos $0.50-0.75 por un libro de tamaño fixture |
| Qwen3.8-27B UD-Q4_K_M | 16.5 GB | 24 GB | `michel2` | **90.9** | el mejor modelo local; el ejemplo resuelto (`michel2_shot`) da la mejor puntuación en el libro más difícil (94.4) |
| Qwen3.6-35B-A3B UD-Q4_K_XL / IQ3_XXS / IQ2_XXS | 22.4 / 13.2 / 10.8 GB | 24 / 16 / 16 GB | `michel2_full` | 89.6 en cuatro libros; 91.6 / 90.5 en nueve novelas con IQ3 / IQ2 | velocidad: cabe en una tarjeta de 16 GB con IQ3 o IQ2 (con `--n-cpu-moe` descargando algunos expertos) y se queda a un punto de Q4 |
| Muse-Glimmer-30B UD-Q3_K_XL | 13.4 GB | 16 GB | `michel2_full` | **90.5** | fuerte, pero sírvelo con razonamiento activado y el formato de razonamiento deepseek, y nunca con `--skip-chat-parsing` |
| Qwen3-14B Q4_K_M | 9.0 GB | 12 GB | `michel2_full` | 82.0 | +16 por el prompt; el adaptador rights-clean añade +8.6 encima con el prompt `default` |
| Qwen3.5-9B / Qwen3-8B Q4_K_M | 5-6 GB | 8 GB | `michel2_full` | ~72 | la opción de 8 GB; ambos se hunden en el libro más difícil (47 / 62) |

Reglas que se cumplieron en todos los modelos:

- `michel2_full` ≥ `michel2` ≥ `michel` ≥ `default`. La única excepción es Qwen3.8, donde
  `michel2` supera a `michel2_full` por un punto. El bloque de texto circundante es el mayor
  paso único.
- El ejemplo resuelto (`michel2_shot`) nunca ayuda, excepto en Qwen3.8.
- **Un adaptador entrenado con un prompt pierde con otro.** Sirve el adaptador rights-clean de
  Qwen3-14B con `default`, y los adaptadores `michel2` con `michel2_full`.
- El razonamiento bajo con un presupuesto del lado del servidor supera al razonamiento desactivado en todos los modelos que
  razonan. Los presupuestos medio y alto no fueron mejores (+8.1 / +8.6 / +8.8 con 512 / 1024 /
  2048 tokens para la celda del adaptador). No prohíbas `<think>`.
- La temperatura 0 es determinista en una GPU inactiva: una ejecución repetida da la misma respuesta en
  cada línea. Cualquier "ruido" que veas viene de otro trabajo que comparte la tarjeta.

## Rendimiento

Medido un trabajo a la vez bajo el bloqueo de GPU, en una RX 9070 XT (16 GB, ROCm), salvo que
se indique otra cosa:

| trabajo | tasa |
|---|---|
| renderizado de voz por lotes, CustomVoice | 3-6× tiempo real |
| reentrenamiento de voz LoRA, un adaptador (200 clips) | unos 5.4 min |
| puerta de identidad, un adaptador | 2.0-2.7 min |
| atribución de tres pasadas de un corte de novela de 40 ventanas, A3B local IQ2/IQ3 con razonamiento bajo | unos 30-50 min por novela |
| Qwen3-14B Q4_K_M en llama.cpp, totalmente en la tarjeta | unos 32 tokens/s |
| suite completa de pruebas unitarias (CPU, más de 23,000 pruebas) | se ejecuta en 6 fragmentos de CI |

**Ajustes de lote:** sube **Trabajadores en paralelo** tanto como permita la memoria, con **Subdivisión de lotes** y
**Compilar el códec** activados para libros largos (calentamiento de 30-60 s, luego decodificación 3-4× más rápida). Medido en la
RX 9070 XT (48 líneas, CustomVoice, ruta de lote de producción, códec sin compilar), la velocidad seguía
subiendo con 16:

| Trabajadores en paralelo | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| × tiempo real | 1.20 | 1.56 | 2.24 | 2.78 | 3.93 |
| Máximo asignado (`torch`, muestra de 48 líneas) | 4.6 GB | 5.1 GB | 5.9 GB | 5.7 GB | 6.8 GB |

Esos picos son `torch.cuda.max_memory_allocated()` en esa muestra de 48 líneas (4 líneas en
una NVIDIA L4 llegaron a 5.08 GB). Las líneas largas rellenan las cortas del mismo lote,
así que **Configuración automática** calcula a partir de `app/tts_vram_benchmark.py` con
fragmentos de longitud mixta de 40-500 caracteres en la RX 9070 XT (códec sin compilar),
donde el modelo ocupa unos 4.2-4.3 GB en `bfloat16` y los lotes de 4, 8 y 16 líneas alcanzan
picos de unos **7.3, 9.6 y 11.8 GB** asignados. La memoria reservada por PyTorch y el total
del controlador (`nvidia-smi` o `rocm-smi`) son más altos.

**Notas sobre ROCm:**

- La app aplica por sí misma ajustes específicos de RDNA (`device_utils.enable_rocm_optimizations`).
- Las APU AMD ejecutan la voz en fp32.
- Para el LLM, ROCm es aproximadamente un 11% más rápido que Vulkan en RDNA4, y la cuantización de la caché KV
  es lo que permite que un modelo 27B quepa junto al TTS en 16 GB.
- **Nunca instales el wheel de PyPI `llama-cpp-python` encima de la compilación HIP que hace el instalador.**
  Es solo de CPU y reemplaza en silencio la compilación de GPU.

## Formato del guion

Un guion anotado es un array JSON. Cada entrada es una línea que el TTS dirá:

```json
[
  {"speaker": "NARRATOR", "text": "The rain had not stopped for three days.", "instruct": "Low, steady, unhurried."},
  {"speaker": "MARA", "text": "We should turn back.", "instruct": "Tense, quiet, near a whisper."},
  {"speaker": "TOMAS", "text": "Not yet.", "instruct": "Flat, resolved."}
]
```

- **`speaker`** es `NARRATOR` o un nombre de personaje en mayúsculas de la lista de reparto.
  `UNKNOWN` significa que el modelo no pudo saberlo; la pasada de revisión y los alias lo limpian.
- **`text`** es exactamente lo que se dice.
  - Las etiquetas de atribución ("she said") son narración, no diálogo.
  - Las comillas se eliminan: el campo speaker registra que una línea es habla, no la
    puntuación.
- **`instruct`** es la dirección de interpretación escrita por la pasada 3. El ancla de identidad de la
  pestaña Voices se añade en el momento del renderizado, así que una instrucción no puede cambiar quién es la voz.

### Sonidos no verbales

La pasada 3 escribe los sonidos como texto pronunciable ("Ahh!", "Mmm…", "Haha!") con una instrucción
correspondiente, y el TTS los dice. Nada impronunciable (etiquetas desnudas, kana pictográfico)
llega al motor de voz (objetivo 5.1).

## Archivos de salida

La raíz de datos mutable es la **raíz del repositorio**, no `app/`: `DATA_DIR =
get_runtime_data_dir(ROOT_DIR)` en `app/core.py`. Con `ALEXANDRIA_DATA_DIR` sin definir, los
guiones, exportaciones, estados de renderizado y registros operativos de abajo se escriben
junto al checkout. Si defines `ALEXANDRIA_DATA_DIR`, todos pasan a estar bajo ese directorio.
Dos rutas conservan su ubicación histórica en `app/` solo mientras la raíz de datos sea la del
repositorio — `app/config.json` y `app/uploads/` — y también se trasladan cuando se configura
una raíz de datos (`app/utils.py:get_app_storage_path`).

Las rutas de abajo son relativas a la raíz de datos salvo indicación contraria:

| ruta | contenido |
|---|---|
| `uploads/` (`app/uploads/` por defecto) | los libros que subiste (reutilizables) |
| `config.json` (`app/config.json` por defecto) | ajustes guardados; ubicación heredada en `app/` solo cuando no se configura una raíz de datos |
| `annotated_script.json`, `voice_config.json`, `character_aliases.json` | el libro activo, sus voces y sus alias |
| `scripts/<name>.json` + `<name>.voice_config.json` | la biblioteca de guiones guardados |
| `voice_library.json` | repartos |
| `chunks.json` | el estado de renderizado del libro activo |
| `voicelines/` | un WAV/MP3 por fragmento |
| `cloned_audiobook.mp3` | el audiolibro combinado (128 kbps) |
| `audiobook.m4b` | el M4B con capítulos |
| `chapter_exports/` | archivos de capítulo del exportador de plantillas, más un zip |
| `manual_llm/pending.json` / `response.json` | el buzón del transporte manual |
| `lora_models/`, `lora_datasets/`, `designed_voices/`, `clone_voices/`, `builtin_lora/` | recursos de modelos (los adaptadores integrados vienen de solo lectura en el repo) |
| `logs/api/`, `logs/review_responses.log`, `reports/` | registros operativos; el historial de ejecuciones lo sirve `/api/runs` |
| `ab_test_runtime/experiments/` (raíz del repositorio, no la raíz de datos) | todos los artefactos de medición, indexados en `RESULTS_INDEX.md` |

Con la raíz de datos por defecto, `scripts/`, `cloned_audiobook.mp3`, `audiobook.m4b`,
`chapter_exports/` y `voicelines/` quedan en la raíz del repositorio.

## Personalización de prompts

Cada una de las tres pasadas lee un archivo de prompt en `app/`, mientras que la pasada de revisión lee `review_prompts.txt` en la raíz del repositorio:

- `app/default_prompts_segment.txt`, `app/default_prompts_attribute.txt`,
  `app/default_prompts_instruct.txt`: cada uno es un mensaje de sistema, luego `---SEPARATOR---`
  y luego un mensaje de usuario con los marcadores `{roster}` y `{batch}`.
- `review_prompts.txt` (raíz del repositorio): usado por la pasada de revisión.

Cómo cambiarlos:

- **Variantes**: `app/attribution_prompt_variants.py` define cómo reforma la solicitud cada variante
  de atribución (el bloque circundante de `michel2_full`, el ejemplo resuelto de `michel2_shot`,
  etc.). El desplegable de Setup selecciona una, y el texto mostrado es lo que se
  enviará.
- **Preajustes**: edita el texto en **1. Configuración** y guárdalo como preajuste. Los preajustes se guardan en
  `config.json` y sobreviven a los reinicios. **Restablecer los valores predeterminados** recarga los archivos sin
  reiniciar.
- **Lo que verá el modelo**: muestra los mensajes exactos de sistema y usuario que la pasada 2 enviaría
  con los ajustes actuales (`POST /api/prompts/attribution_preview`).
- **Cambiar el prompt cambia la medición.** Una puntuación en RECIPES pertenece a su
  variante, y un adaptador pertenece al prompt con el que se entrenó.

## Solución de problemas

### Pinokio informa de una instalación de Whisper incompleta

Abre **Repair bundled Whisper installation** e inspecciona el log de instalación si el
reintento falla. Si Pinokio sigue mostrando el instalador en ejecución tras un error, detén
ese instalador antes de reintentar. El lanzador mantiene marcado un intento incompleto hasta que se verifiquen la fuente
y el modelo fijados y el `whisper-cli` compilado pase una comprobación de arranque.
Conserva el entorno de app y los datos de libros existentes. Si el log informa de
una suma de comprobación de modelo no coincidente o de un árbol de fuentes `whisper.cpp` modificado o no fijado,
conserva esos archivos y aparta el modelo o el directorio de fuentes afectado antes de
reintentar; el instalador no los sobrescribe en silencio. La comprobación ligera de archivos del menú
no verifica por sí misma la suma de comprobación de una instalación heredada.

### Pinokio no llega a "Open Web UI"

`start.js` espera a que Alexandria imprima su dirección web. Los errores de importación, los conflictos de puerto,
los tracebacks de Python y los fallos de arranque de FastAPI ahora detienen el lanzador de forma visible, en lugar de
dejar la barra lateral atascada en **Starting**.

1. Abre **Terminal** junto a la entrada Start en ejecución o fallida y lee el primer
   traceback o error de arranque. La etiqueta de compilación de la barra de navegación muestra qué revisión se está
   ejecutando realmente; pasa el cursor sobre ella para ver las versiones de Python y de los paquetes.
2. Abre la página **Logs** de Pinokio y selecciona la última sesión de Alexandria. Su informe **Get Help**
   agrupa los logs del lanzador y los detalles del sistema relacionados, con el
   ocultamiento habitual de secretos y rutas de Pinokio, listo para compartir.
3. Para leer los archivos directamente:
   - el log actual del lanzador es `logs/api/start.js/latest`, con las ejecuciones con marca de tiempo al lado;
   - `logs/sessions/` agrupa las ejecuciones relacionadas de instalación, arranque y ayudantes;
   - los logs de tareas de la app (generación de guion, revisión, audio) están en `logs/api/*-latest.log`.
4. Corrige el primer error de arranque, luego detén y arranca la entrada `start.js` existente. No
   lances una segunda copia para sortear un error de "address already in use".
   - `env_doctor.py` informa de las dos causas más habituales: falta `app/env`, o un torch
     que una instalación posterior reemplazó por una compilación solo de CPU.

El lanzador elige un puerto libre mediante Pinokio y enlaza Alexandria a `127.0.0.1`; no
necesitas configurar un puerto.

### La generación de guion dice "Idle" durante mucho tiempo

Lee la línea de actividad bajo Generate. Nombra el paso, la unidad, el intento y qué
está esperando (el modelo, un backoff por límite de tasa, un reintento).

- Si no dice nada desde hace minutos, el servidor LLM ha dejado de responder: pruébalo
  desde **Configuración**.
- Una ejecución pausada por **Cuando se agotan los reintentos** → **Pausar y esperar** espera a que hagas clic en **Reanudar**.

### Pausar está en gris

En Windows la app no puede suspender el proceso worker, así que **Pausar** se desactiva en lugar de
fallar en cada clic. **Cancelar** y **Reanudar la ejecución fallida** siguen funcionando.

### La generación de guion falla

- **El modelo respondió fuera del formato JSON.** Elige un modelo de la
  [tabla recomendada](#modelos-de-llm-recomendados), mantén el esquema activo y pon el razonamiento en
  low. `logs/review_responses.log` muestra la respuesta exacta.
- **Longitud de contexto.** Comprueba el error del servidor y los recuentos de tokens de prompt/salida. Si la solicitud
  completa excede el contexto cargado, reduce el tamaño de la solicitud o elige un contexto mayor que
  quepa en tu modelo y tu VRAM. 8k no está intrínsecamente roto, y 32k no siempre es seguro; ver
  [dimensionamiento de contexto](docs/wiki/Setup-and-Serving-ES.md#elegir-un-tamaño-de-contexto).
- **Ninguna API.** Pon **Cómo se envían las solicitudes** en `manual` y responde tú mismo a los prompts
  desde el panel de la pestaña **2. Guion**.

### La descarga del modelo falla o es lenta

Los pesos TTS vienen de Hugging Face en el primer renderizado. Un proxy o una descarga
a medias se muestra como un atasco en 0%. Borra el archivo parcial de la caché de Hugging Face y
prueba de nuevo; `download_model.py` obtiene los pesos fuera de la app.

### La generación de voz falla

- Comprueba `logs/api/audio-latest.log`: el primer traceback es el real.
- APU AMD: la app usa fp32 automáticamente; si forzaste `bf16`, quítalo.
- Un adaptador de voz combinado que "deja de hablar" (objetivo 2.3) es un defecto de la voz entrenada.
  La puerta de identidad lo detecta antes de la promoción; usa mientras tanto un preset publicado para ese personaje.

### La generación por lotes es lenta

- Activa **Compilar el códec** y **Subdivisión de lotes**, y sube **Trabajadores en paralelo** tanto como permita la memoria
  de tu GPU. El primer lote incluye la carga del modelo y el calentamiento de compilación.
- Un LLM en la misma tarjeta reduce a la mitad lo que el TTS puede usar. Si usas un LLM alojado, márcalo como
  no presente en esta GPU.

### Sin memoria

Baja **Trabajadores en paralelo** y **Máx. de elementos por lote**. La comprobación de memoria se niega a iniciar un lote que
no cabe, así que un error de falta de memoria a mitad de una ejecución normalmente significa que otro
proceso tomó la tarjeta después de la comprobación.

### Archivos MP3 rotos o diminutos (428 bytes)

Falta ffmpeg o no está en el PATH. El instalador lo compila en el entorno, así que un
archivo de 428 bytes significa que la app se está ejecutando fuera de `app/env`. Cada archivo generado se comprueba
(objetivo 3.2), y el Editor marca el fragmento.

### Calidad del audio

- Las referencias de clonación de menos de unos 7 segundos producen una voz inestable (un hallazgo del
  objetivo 2.2); la comprobación de importación ahora las normaliza y mide.
- Las instrucciones que describen la voz en sí ("deep", "raspy") luchan contra la voz elegida.
  El ancla de identidad elimina esas palabras; una auditoría las encontró en el 1-4% de las instrucciones.

### Caracteres corruptos o faltantes en el texto

La reparación de la fuente al subir corrige problemas de codificación habituales. Para un libro que sigue mostrando `â€™`,
corrige la línea en **4. Editor de líneas**. El kana pictográfico y otros caracteres
impronunciables se eliminan deliberadamente antes del TTS (objetivo 5.1).

### Un libro guardado no se abre después de un fallo

Cargar o guardar un libro reemplaza varios archivos a la vez. La app mantiene un diario de cada
cambio, así que si uno se interrumpe (un fallo, un corte de luz, un disco lleno), la app lo termina o
lo deshace la próxima vez que el libro se abre. Normalmente nunca lo notas.

Si los archivos del libro ya no coinciden con el diario, por ejemplo porque otro programa editó
uno a mitad del cambio, la app no adivinará qué versión es la correcta. Se niega a abrir el libro,
y **Espacio de trabajo** muestra qué comandos probar. Ejecútalos desde la carpeta de Alexandria con el
Python de la app:

```bash
python app/book_state_recovery.py inspect --hash
python app/book_state_recovery.py finish
python app/book_state_recovery.py quarantine --accept-current-files
```

- `inspect` solo mira. Muestra qué estaba haciendo el cambio, qué archivos difieren de lo que
  esperaba, cualquier carpeta separada y cualquier resto que dejó un fallo.
- `finish` ejecuta ahora mismo la misma recuperación que haría la app.
- `quarantine --accept-current-files` es el último recurso. Conserva los archivos del libro exactamente como
  están ahora y aparta el diario y la carpeta de trabajo a una
  carpeta `.book-switch-quarantine-*`. No se borra nada.
- Si la app dice que el diario es de una versión anterior, usa
  `migrate-legacy --trust-journal-hashes`.

[Guardados y cambios de libro interrumpidos](docs/guides/BOOK_SWITCH_RECOVERY_ES.md) cubre todos los estados
de fallo y los códigos de salida.

## Referencia de la API

<details>
<summary>Avanzado: ejemplos HTTP, autenticación y la referencia de la API</summary>

Cada acción de la interfaz es una llamada HTTP. La lista completa y generada está en la
[referencia de la API](README.md#api-reference) del README en inglés, construida a partir de
`app/api_contract/routes.json` y las docstrings de `app/routers/`.

### Autenticación (opcional)

Por defecto la app **no tiene autenticación** y enlaza `127.0.0.1`. Si la expones
más allá de tu propia máquina (Docker enlaza `0.0.0.0`, o usas un túnel o un proxy inverso),
activa HTTP Basic Auth:

```bash
export ALEXANDRIA_AUTH_PASSWORD=your-secret       # turns the password check on
export ALEXANDRIA_AUTH_USERNAME=alexandria        # optional
```

Cada solicitud debe llevar entonces las credenciales:

```bash
curl -u alexandria:your-secret http://localhost:4200/api/config
```

```python
import requests
requests.get("http://localhost:4200/api/config", auth=("alexandria", "your-secret"))
```

```javascript
fetch("http://localhost:4200/api/config", {headers: {Authorization: "Basic " + btoa("alexandria:your-secret")}})
```

`GET /api/config` nunca devuelve claves de API; se ocultan.

### Solicitudes desde otros sitios

Tanto si la autenticación está activada como si no, la app rechaza dos tipos de solicitud que una página web que visites
podría hacerle:

- **Una solicitud que cambia algo (POST, PUT, PATCH, DELETE) desde otro sitio** recibe `403`. Se permiten las solicitudes
  desde la propia página de la app, desde `localhost` / `*.localhost` (el proxy de Pinokio) y desde
  IPs de loopback o de red privada. También los clientes que no envían ningún `Origin` ni
  `Referer`, como curl y los scripts.
- **Una solicitud cuyo `Host` es un nombre de dominio desconocido** (DNS rebinding) recibe `400`. Se permiten las
  direcciones IP, `localhost`, `*.localhost` y los nombres sin punto (`mybox`).

Si llegas a la app de alguna otra forma, decláralo:

```bash
export ALEXANDRIA_ALLOWED_HOSTS=audiobooks.example.com          # a hostname you browse to
export ALEXANDRIA_ALLOWED_ORIGINS=https://audiobooks.example.com # a page that calls the API
```

Los orígenes de `CORS_ORIGINS` también se permiten.

### El flujo principal, a mano

```bash
BASE=http://localhost:4200
# 1. upload a book (it becomes the active book) and start the three passes
curl -s -X POST $BASE/api/upload -F "file=@book.txt"
curl -s -X POST $BASE/api/generate_script -H 'Content-Type: application/json' -d '{}'
# 2. follow its progress
curl -s $BASE/api/status/eta            # {"task": "script", "elapsed_seconds": ..., "eta_seconds": ..., "fraction": ...}
curl -s $BASE/api/status/script | python -m json.tool | tail -20
# 3. voices
curl -s $BASE/api/voices
curl -s -X POST $BASE/api/generate_personas -H 'Content-Type: application/json' -d '{"new_only": true}'
# 4. render and merge
curl -s -X POST $BASE/api/generate_batch
curl -s -X POST $BASE/api/merge
# 5. download the result
curl -s -o audiobook.mp3 $BASE/api/audiobook
```

```python
import requests, time
B = "http://localhost:4200"
requests.post(f"{B}/api/upload", files={"file": open("book.txt", "rb")})
requests.post(f"{B}/api/generate_script", json={})
while requests.get(f"{B}/api/status/script").json().get("running"):
    print(requests.get(f"{B}/api/status/eta").json().get("eta_seconds")); time.sleep(30)
requests.post(f"{B}/api/generate_personas", json={"new_only": True})
requests.post(f"{B}/api/generate_batch")
```

```javascript
const B = "http://localhost:4200";
await fetch(`${B}/api/generate_script`, {method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"});
const eta = await (await fetch(`${B}/api/status/eta`)).json();
```

`generate_script` trabaja siempre sobre el libro activo: el último subido, o uno elegido con
`POST /api/uploads/select`; no toma nombre de archivo.

Busca los modelos de solicitud en el módulo que los define. `GenerateScriptRequest`
está en `app/routers/ruijerd_script_generation.py`, `GeneratePersonasRequest` en
`app/rudeus_voice_schemas.py` y `LibrarySaveRequest` en `app/routers/voice_library.py`.
Consulta el esquema en `GET /openapi.json` o la documentación interactiva en `/docs`.

### Rutas

La lista completa de rutas HTTP se genera automáticamente a partir de `app/api_contract/routes.json` y los docstrings de `app/routers/` mediante `app/update_readme_api_reference.py`, y se mantiene actualizada en la sección [Routes](README.md#routes) del README en inglés. Para probar las rutas en vivo, consulta `/docs` o `/openapi.json` en una instancia en ejecución.

</details>

## Estructura del proyecto

<details>
<summary>Despliega el mapa del repositorio (para colaboradores y desarrolladores)</summary>

El [mapa de módulos](codebase-analysis-docs/CODEBASE_KNOWLEDGE.md#split-modules) relaciona cada punto de entrada con los archivos que implementan sus funciones. El asterisco agrupa los archivos que comparten un prefijo.

```
alexandria-audiobook2/
├── app/
│   ├── app.py                       # FastAPI app: routers, auth, static mount
│   ├── routers/                     # FastAPI
│   │   ├── script.py, ruijerd_script_*.py
│   │   ├── editor.py, ariel_*.py
│   │   └── system.py, voices.py, lora.py, …
│   ├── ruijerd_*.py, ariel_*.py, julie_*.py, rudeus_*.py, pursena_*.py
│   ├── core.py, perugius_*.py       # process_state, GPU lock, ETA
│   ├── three_pass_generate.py, sylphiette_*.py
│   ├── pass_quality.py, roxy_*.py, dialogue_spans.py, aisha_*.py
│   ├── script_preflight.py, zenith_*.py, cast_list.py, paul_*.py
│   ├── book_state_transaction.py, ghislaine_*.py
│   ├── attribution_prompt_variants.py, default_prompts*.txt
│   ├── generate_script.py, badigadi_*.py, review_script.py, cliff_*.py
│   ├── review_startup.py, atofe_*.py, generate_personas.py, elinalise_*.py
│   ├── find_nicknames.py, speaker_identity.py, luke_*.py
│   ├── llm_provider.py              # profiles, retries, reasoning shape, manual transport
│   ├── lmstudio_settings.py, llm_bench.py
│   ├── tts.py                       # TTSEngine: PyTorch, MLX, Gradio
│   ├── project.py, orsted_*.py, project_scope_exports.py, geese_*.py
│   ├── readalong_export.py, talhand_*.py, epub_readaloud.py, norn_*.py
│   ├── qwen_align.py, linia_*.py
│   ├── train_lora.py, voice_reference.py
│   ├── verify_release.py            # release verifier
│   ├── experiments/                 # measurement scripts (lora_serving_eval, voice_drift,
│   │                                #   aligned_japanese_accent, quote_segmenter, …)
│   ├── tests/                       # unit tests; inventory in unit_test_inventory.json
│   ├── static/index.html            # the single-page app (no build step)
│   ├── static/js/app-core.js, static/js/app-eris-*.js
│   ├── static/js/app-kishirika-*.js, static/js/app-workbench.js
│   └── requirements.txt, constraints-fastapi.txt
├── review_prompts.txt               # prompt template for the review pass
├── ab_test_runtime/experiments/     # every artifact cited in GOALS/RECIPES (indexed)
├── builtin_lora/                    # shipped voice adapters
├── docs/                            # architecture diagram, screenshots, audits, results, history
├── alexandria_preparer_rocm_compatible.py, zanoba_*.py
├── alexandria_alignment.py, nanahoshi_*.py
├── alexandria_batch_processor.py, alexandria_compare.py
├── tools/voice_lab/                 # Voice Lab stage scripts and dataset audit
├── gpu_job.sh, gpu_pause.sh         # the local experiment queue (one job per card)
├── ready.sh, resolve_generated.sh
├── GOALS.md, RECIPES.md, RESULTS_INDEX.md, HF_MODEL_GUIDE.md
├── install.js, start.js, update.js, reset.js, pinokio.js, pinokio.json
└── Dockerfile, docker-compose.yml, alexandria_colab.ipynb
```

</details>

## Colaborar

- **Ejecuta `./ready.sh` antes de hacer commit.** Regenera los archivos derivados (instantáneas del
  contrato de la API, el inventario de pruebas unitarias, el índice de resultados, las auditorías) y luego ejecuta el
  verificador de release. La CI ejecuta las mismas comprobaciones.
- Las pruebas de superposición de menús requieren Chrome, Edge o Chromium instalado.
  Si la detección automática falla, define `AA2_TEST_BROWSER` con la ruta al ejecutable.
  Sin navegador, la prueba falla explícitamente; no cuenta como cobertura omitida.
- **Los archivos derivados nunca se combinan a mano.** `.gitattributes` los marca `merge=ours`,
  y el hook `post-merge` los reconstruye. `./ready.sh` instala los hooks en un checkout
  nuevo.
- **Los números y las afirmaciones se mantienen separados.** Un número en GOALS o RECIPES nombra el artefacto
  del que viene; lo que significa el número es una frase aparte. Lee las reglas 19-26 de
  `CLAUDE.md` antes de editar cualquiera de los dos archivos.
- Las pull requests van a `main` de `on22s/alexandria-audiobook2`.
- Los agentes de IA también pueden enviar pull requests. Sigue las [indicaciones para agentes de IA (en inglés)](.github/CONTRIBUTING.md#directions-for-ai-agents).

## Agradecimientos

- [Finrandojin](https://github.com/Finrandojin/alexandria-audiobook): el Alexandria
  original, sobre el que se construye este fork y con el que todavía comparte la mayor parte de su código.
- [Ayush Naphade](https://github.com/aayushnaphade): generación de personas, resolución de alias de hablante
  y revisión contextual en upstream, y las correcciones de interfaz revisadas desde su
  fork.
- El fork [buddies](https://github.com/buddies/alexandria-audiobook) (Xiao Zhang): el
  léxico de instrucciones por línea portado a `instruct_lexicon.py` (MIT; aviso en
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
- El fork [Darkkingwill](https://github.com/Darkkingwill/alexandria-audiobook): las
  correcciones de combinación cancelable y de la pestaña Result, reconstruidas en el #534.
- El fork [cjdell](https://github.com/cjdell/alexandria-audiobook): la corrección fp32 de
  APU AMD, portada en el #573.
- El fork [XinchaoGou](https://github.com/XinchaoGou/alexandria-audiobook): el formato de solicitud de modelos de
  razonamiento de OpenAI y las claves de API `env:NAME`, portados en el #574, y la idea de
  un pool de servidores TTS externos (#532).
- [Pixel Grove](https://github.com/goemon-labs/pixel-grove), de goemon-labs: los dibujos de pixel art
  de la página (CC0 1.0). Nosotros hicimos las hojas de sprites a partir de esos dibujos.
- **Modelos:** Qwen3-TTS, Qwen3 y Muse-Glimmer.
- **Texto anotado** en el que se apoya cada número de atribución: el Project Dialogism Novel Corpus
  (Vishnubhotla, Hammond, Hirst), RiQuA (Papay & Padó) y DraCor. Las anotaciones de PDNC
  no llevan licencia declarada, y se ha solicitado permiso.
- **Lecturas humanas** de las que vienen los techos de voz: Kokoro, LJSpeech, Hi-Fi TTS y
  AISHELL-3.

Cada licencia, y lo que se tomó bajo ella, está listado en
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Licencia

MIT (ver [LICENSE](LICENSE)). Los adaptadores de atribución en Hugging Face son Apache-2.0;
ver [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) para los derechos de los datos con los que se
entrenaron.

### Licencias de terceros

- [Qwen3-TTS](https://github.com/Qwen/Qwen3-TTS): Apache License 2.0, Alibaba Qwen Team
- [Qwen3](https://huggingface.co/Qwen) y [Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B): Apache License 2.0
- [llama.cpp](https://github.com/ggml-org/llama.cpp), [whisper.cpp](https://github.com/ggml-org/whisper.cpp): MIT
