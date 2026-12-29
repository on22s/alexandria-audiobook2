<p align="center">
  <img src="icon.png" alt="Logotipo de Alexandria 2" width="200">
</p>

# Alexandria Audiobook2

[![Tests](https://github.com/on22s/alexandria-audiobook2/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/on22s/alexandria-audiobook2/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/github/license/on22s/alexandria-audiobook2?style=flat-square)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue?style=flat-square&logo=python&logoColor=white)](#requisitos)
[![Hugging Face Adapters](https://img.shields.io/badge/Hugging%20Face-Adapters-yellow?style=flat-square&logo=huggingface)](https://huggingface.co/Om22s/alexandria-qwen3-attribution)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/on22s/alexandria-audiobook2/blob/main/alexandria_colab.ipynb)

[English](README.md) | [中文](README_CN.md) | [日本語](README_JA.md) | Español · [**Escucha una muestra (MP3)**](https://github.com/user-attachments/files/25276110/sample.mp3)

Alexandria Audiobook2 convierte en audiolibros archivos de texto, Markdown y
EPUB, además de documentos DOCX compatibles. Un modelo de lenguaje identifica
quién dice cada línea y sugiere cómo leerla. Tú eliges las voces del narrador
y de los personajes. Puedes escuchar y volver a generar cada línea antes de
exportar un MP3 o un M4B con capítulos.

[Instala Alexandria](#instalación) · [Crea tu primer audiolibro](#tu-primer-audiolibro) · [Consulta las guías](#guías-y-referencias) · [Mira la demostración](https://github.com/user-attachments/assets/6869e3bf-a9fb-49a4-a1ff-18cfd069c492)

| Elige una voz para cada personaje | Escucha y corrige cada línea |
|---|---|
| ![Pestaña Voces con una voz para el narrador y otra para cada uno de los dos personajes](docs/screenshots/voices.png) | ![Editor de líneas con controles para el hablante, el texto, la interpretación y la reproducción](docs/screenshots/editor.png) |

## Requisitos

- **Modelo de lenguaje.** Usa un servidor local o un servicio con una API
  compatible con OpenAI. Alexandria no incluye los pesos del modelo.
  Si usas un servicio externo, el proveedor recibirá el texto y podría
  cobrarte por las solicitudes.
- **Síntesis de voz.** Para usar Qwen3-TTS en tu equipo, calcula al menos
  8 GB de memoria de video (VRAM). Recomendamos 16 GB. Si el modelo de
  lenguaje usa la misma tarjeta, necesitarás más memoria. También puedes
  usar un servidor de voz externo.
- **Memoria y almacenamiento.** Recomendamos 16 GB de RAM y unos 20 GB de
  espacio en disco para la aplicación y los modelos de voz. Reserva espacio
  adicional para el modelo de lenguaje, los libros y el audio.
- **Python.** La aplicación admite Python 3.12 y versiones posteriores.
  Pinokio instala Python por ti. Las instalaciones anteriores con Python
  3.10 o 3.11 pueden seguir arrancando hasta el 28 de febrero de 2027.

### Compatibilidad de GPU

| Sistema | Síntesis de voz local |
|---|---|
| NVIDIA en Windows o Linux | CUDA |
| AMD en Linux | ROCm. Los gráficos integrados usan precisión completa y tardan más. |
| AMD en Windows, o Mac con procesador Intel | Solo CPU |
| Mac con chip de Apple | CPU de forma predeterminada. Para usar la GPU, prueba la opción experimental Apple MLX. |

<a name="modelos-de-llm-recomendados"></a>

Consulta [qué modelo de lenguaje conviene para tu tarjeta](docs/wiki/Which-Model-For-Your-Card-ES.md).
Si no tienes una GPU adecuada, puedes usar [Google Colab](#google-colab).

## Instalación

### Pinokio

1. Instala [Pinokio](https://pinokio.computer/).
2. Haz clic en **Download** y pega `https://github.com/on22s/alexandria-audiobook2`.
3. Haz clic en **Install**. Pinokio crea `app/env`, instala la versión de
   PyTorch para tu equipo y prepara las herramientas de voz.
4. Haz clic en **Start** y luego en **Open Web UI**. Pinokio elige un puerto libre.
5. Sigue los pasos del [primer arranque](#primer-arranque).

<details>
<summary>Actualizar una instalación de Pinokio</summary>

- **Update** crea y prueba el nuevo entorno antes de sustituir el anterior.
  Tus libros, voces y ajustes se conservan. Pinokio suele instalar Python 3.14,
  o 3.12 en una Mac con procesador Intel.
- La descarga ocupa hasta 5 GB (8 GB en Linux con GPU AMD). Si existe `preparer_env`,
  suma su tamaño al de `app/env`. También necesitas un 20% más de espacio
  libre que ese total.
- Si la prueba falla, el instalador puede conservar el entorno anterior.
  Antes de volver a una versión anterior, consulta
  [cómo actualizar o restaurar el entorno](docs/wiki/Troubleshooting.md#pinokio-updates)
  (en inglés).

</details>

### Google Colab

Abre el [cuaderno en Colab](https://colab.research.google.com/github/on22s/alexandria-audiobook2/blob/main/alexandria_colab.ipynb).
Elige una GPU T4 si está disponible. Necesitarás una [cuenta de ngrok](https://dashboard.ngrok.com/signup)
para abrir el túnel público. El cuaderno inicia la aplicación sin contraseña.
Si configuras una contraseña, falla la comprobación de inicio. No compartas la
dirección del túnel. Guarda tu trabajo antes de que termine la sesión.

La [guía de Colab](docs/guides/COLAB_ES.md) explica cómo ejecutar las celdas,
consultar los registros y liberar memoria de la GPU después de usar Ollama.

### Docker con NVIDIA

Instala [Docker](https://docs.docker.com/get-docker/) y
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).

```bash
git clone https://github.com/on22s/alexandria-audiobook2.git
cd alexandria-audiobook2
```

Si tienes una tarjeta de la serie GTX 900 o GTX 10, escribe `ALEXANDRIA_PYTORCH=2.14.1-cuda12.6`
en un archivo `.env` junto a `docker-compose.yml` antes de crear la imagen.
Para una RTX 50, usa la imagen predeterminada.

```bash
docker compose up --build
```

Abre `http://localhost:4200`. Compose publica el puerto solo en `127.0.0.1`.
Dentro del contenedor, el servidor escucha en `0.0.0.0` para que Docker
pueda reenviar las conexiones. Docker guarda la caché de modelos en un
volumen y tu trabajo en `./data/`. Consulta [la propiedad de los archivos](docs/guides/PROJECT_STRUCTURE.md#docker-storage)
(en inglés).

### Autenticación opcional

Alexandria se inicia sin contraseña. Cualquiera que tenga la
[dirección pública del túnel de Colab](#google-colab) puede usar esa sesión.

Si administras tu propio servidor, configura `ALEXANDRIA_AUTH_PASSWORD`
en su entorno antes de exponer un puerto fuera de tu equipo o abrir un túnel.
El usuario de la autenticación básica HTTP es `alexandria`, a menos que
definas `ALEXANDRIA_AUTH_USERNAME`.

Si usas un proxy inverso o llamas a la aplicación desde otro sitio, consulta
los [ejemplos de autenticación](docs/wiki/API-Reference.md#authentication)
y los [hosts y orígenes permitidos](docs/wiki/API-Reference.md#requests-from-other-sites)
(en inglés).

### Pasar a Python 3.14 en Windows sin Pinokio

Si creaste tu entorno con `python -m venv`, puedes seguir estos pasos.
Las versiones que se publiquen después del 28 de febrero de 2027 podrían
requerir Python 3.12 o posterior. El comando `git pull` no actualiza Python.
También puedes consultar las [instrucciones en inglés](README.md#windows-without-pinokio-move-to-python-314).

<details>
<summary>Migrar una instalación con NVIDIA, deshacer el cambio o actualizar paquetes</summary>

1. Instala [Python 3.14](https://www.python.org/downloads/windows/).
   Evita la versión 3.14.1 porque torchvision no la admite.
2. Detén Alexandria y abre el símbolo del sistema en la carpeta `app`.
   Conserva el entorno anterior hasta que pruebes el nuevo.
3. Para tarjetas desde la GTX 900 hasta la RTX 40, usa `cu126`.
   Para una RTX 50, cambia `cu126` por `cu130` antes de ejecutar los comandos.

   ```bat
   ren env .env-previous
   py -3.14 -m venv env
   env\Scripts\python -m pip install torch==2.14.1 torchvision==0.29.1 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
   env\Scripts\python -m pip install -r requirements.txt
   env\Scripts\python -m pip install --no-deps qwen-tts==0.1.1
   env\Scripts\python ..\tools\prepare_librosa_cache.py
   ```

4. Comprueba que el siguiente comando muestre el nombre de la GPU y `8.0`.

   ```bat
   env\Scripts\python -c "import torch; print(torch.cuda.get_device_name(0), torch.ones(8, device='cuda').sum().item())"
   ```

5. Ejecuta `env\Scripts\python app.py`. Conserva `.env-previous` por si
   necesitas volver al entorno anterior.

Para deshacer el cambio, detén la aplicación. Antes de borrar el entorno
nuevo, comprueba que `.env-previous` contenga el anterior. Ejecuta estos
comandos en `app`.

```bat
rmdir /s /q env
ren .env-previous env
```

En las siguientes actualizaciones, ejecuta `git pull`, detén la aplicación
y actualiza los paquetes en `app`. Instala primero los requisitos.
La opción `--no-deps` impide que `qwen-tts` instale Gradio y una versión
anterior de Pillow. Puedes ignorar el aviso de que `qwen-tts` necesita Gradio.

```bat
env\Scripts\python -m pip uninstall -y gradio orjson
env\Scripts\python -m pip install -r requirements.txt
env\Scripts\python -m pip install --no-deps qwen-tts==0.1.1
```

En Linux o macOS, respeta el mismo orden al instalar los paquetes en un
entorno nuevo. Revisa las [versiones de PyTorch para tu sistema](python_environment.js).

</details>

<a name="primer-arranque-qué-esperar"></a>

## Primer arranque

### Conectar un modelo de lenguaje

Para usar la interfaz en español, abre **Setup** y selecciona
**Español (Latinoamérica)** en **Interface language**.

Inicia el servidor y carga el modelo. En **Configuración**, elige la
**Ubicación del LLM**. Completa **URL base**, **Clave de API** y
**Nombre del modelo**. Actualiza la lista de modelos para ver los nombres
que acepta el servidor.

| Servidor | URL base en tu equipo | Nombre del modelo |
|---|---|---|
| [LM Studio](https://lmstudio.ai/) | `http://localhost:1234/v1` | El modelo que cargaste |
| [Ollama](https://ollama.ai/) | `http://localhost:11434/v1` | El nombre que aparece en `ollama list` |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | `http://127.0.0.1:8090/v1` | El alias o el nombre del archivo del ejemplo |

Este ejemplo inicia `llama-server` para atender una sola solicitud a la vez.
Sustituye `Qwen3-14B-Q4_K_M.gguf` por la ruta de tu modelo y usa `local` como
clave de API.

```bash
llama-server -m Qwen3-14B-Q4_K_M.gguf --host 127.0.0.1 --port 8090 \
  -ngl 99 -c 8192 --parallel 1 --flash-attn on \
  --reasoning on --reasoning-format deepseek --reasoning-budget 1024
```

Si ejecutas Alexandria en Docker, `localhost` se refiere al propio contenedor.
Usa una dirección a la que el contenedor pueda conectarse.

Para usar un servicio externo, elige **Remoto** e ingresa la URL y la
clave del proveedor. Con `env:DEEPSEEK_API_KEY` puedes leer la clave de una
variable de entorno. En **Opciones de solicitud del proveedor**, elige
**No** en **¿Se ejecuta en la GPU de esta máquina?** solo si el modelo
no usa la GPU de este equipo.

Si usas un modelo de razonamiento, empieza con `low` en **Esfuerzo de razonamiento**.
Haz clic en **Probar conexión** y revisa la respuesta. Si una solicitud
es demasiado larga, [revisa el tamaño de contexto](docs/wiki/Setup-and-Serving-ES.md#elegir-un-tamaño-de-contexto).

### Configurar la voz

Abre **Motor de voz**. Empieza con **Modelo local (integrado)** y
**Automático (el mejor disponible)**. Selecciona el idioma del libro en
**Idioma del TTS**. Haz clic en **Configuración automática** y luego en
**Guardar configuración**.

Reserva unos 4.5 GB por modelo de voz. En una Mac con chip de Apple, Pinokio
descarga los modelos durante la instalación. En los demás sistemas puedes
seguir la primera descarga de cada modelo en el registro del **Editor de líneas**.
Si los dos modelos comparten la GPU, termina de generar el guion antes de
generar el audio. Para liberar memoria, quita el modelo de lenguaje de la GPU.

## Tu primer audiolibro

Guarda [The Lantern](docs/examples/first-book.txt) como archivo de texto.
La muestra está en inglés. Elige **Inglés** en **Idioma del TTS**.
Hay dos personajes, Mira y Theo, además del narrador.

1. **Prepara el guion.** Sube el archivo en **Guion**.
   Haz clic en **Probar este libro con el LLM** y luego en **Generar guion anotado**.
   Espera a que la aplicación divida el texto, identifique a los hablantes
   y añada las indicaciones de lectura.
2. **Elige las voces.** En **Voces**, selecciona **Voz personalizada**
   y elige un preajuste distinto para cada hablante. Escucha una muestra
   y marca cada tarjeta como **Lista**.
3. **Escucha y corrige.** En **Editor de líneas**, haz clic en
   **Renderizar pendientes** y luego en **Reproducir secuencia**.
   Comprueba que Mira pregunte si hay suficiente luz y que Theo responda.
   Si una línea suena mal, corrige el hablante, el texto o la interpretación
   y vuelve a generar esa línea.
4. **Exporta el libro.** Abre **Lote y herramientas** y selecciona
   **Combinar en MP3**. Revisa las diferencias con el original. En
   **Resultado**, descarga el MP3, escúchalo y comprueba que no falten líneas
   ni cambien las voces.

## Solución de problemas

Si no aparece **Open Web UI**, abre **Terminal** junto a la entrada de
inicio de Pinokio. Lee el primer error de `logs/api/start.js/latest`.
Consulta `logs/sessions/` o usa **Get Help** en la página **Logs** de
Pinokio. Una vez corregido el error, reinicia la misma entrada.

Si falla una tarea, revisa `logs/api/<task>-latest.log`. Pasa el cursor
sobre la versión de la barra de navegación para ver la versión en uso y los
detalles de los paquetes. Al [informar de un problema](https://github.com/on22s/alexandria-audiobook2/issues/new/choose),
indica qué sistema y GPU usas, qué pasos seguiste y qué error apareció. Quita el texto privado,
las claves y las rutas de archivos antes de compartir registros.

## Guías y referencias

| Tarea | Dónde consultar |
|---|---|
| <a name="interfaz-web"></a>Encontrar un control | [Interfaz web](docs/guides/WEB_INTERFACE.md) (en inglés) · [Wiki en español](docs/wiki/Home-ES.md) · [Todas las guías](docs/README.md) (en inglés) |
| Importar o revisar un libro | [Formato del guion](docs/wiki/Script-Generation-ES.md#formato-del-guion) · [Personalizar prompts](docs/wiki/Script-Generation-ES.md#prompts) |
| Reutilizar o entrenar una voz | [Tipos de voz](docs/wiki/Voice-Types-ES.md) · [Referencias de voz](docs/guides/VOICE_REFERENCE_ES.md) · [Entrenamiento](docs/wiki/Training-Guide-ES.md) |
| Exportar capítulos, M4B o pistas de Audacity | [Edición y exportación](docs/wiki/Editor-&-Export-ES.md) · [Historial de tomas](docs/guides/TAKE_HISTORY_ES.md) |
| Encontrar archivos guardados | [Archivos de salida](docs/guides/PROJECT_STRUCTURE.md#output-files) (en inglés) · [Recuperar un libro](docs/guides/BOOK_SWITCH_RECOVERY_ES.md) |
| Resolver un error | [Solución de problemas](docs/wiki/Troubleshooting-ES.md) · [Informe de soporte](docs/support-report.md) (en inglés) |
| <a name="referencia-de-la-api"></a>Automatizar tareas | [Referencia de la API](docs/wiki/API-Reference-ES.md) · [Todas las rutas](docs/wiki/API-Reference.md#routes) (en inglés) |
| Comparar modelos | [Modelos recomendados](docs/wiki/Which-Model-For-Your-Card-ES.md#las-recomendaciones) · [Resultados](docs/wiki/Results-ES.md) · [Rendimiento por lotes](docs/wiki/Batch-Generation-ES.md#ajuste) |
| Probar un prompt o un adaptador | [Comparaciones de prompts](docs/wiki/Prompts-and-Adapters-ES.md) · [Instalar un adaptador](docs/guides/ATTRIBUTION_ADAPTER_SETUP_ES.md) |
| <a name="colaborar"></a>Colaborar | [Cómo contribuir](.github/CONTRIBUTING.md) (en inglés) · [Estructura del proyecto](docs/guides/PROJECT_STRUCTURE.md) (en inglés) · [Objetivos de investigación](GOALS.md) (en inglés) |
| Consultar los derechos de uso | [Licencia MIT](LICENSE) (en inglés) · [Avisos de terceros](THIRD_PARTY_NOTICES.md) (en inglés) · [Agradecimientos](#agradecimientos) |

## Agradecimientos

Alexandria Audiobook2 es una bifurcación (fork) de [Alexandria, de Finrandojin](https://github.com/Finrandojin/alexandria-audiobook),
orientada a la investigación. [Ayush Naphade](https://github.com/aayushnaphade)
aportó la generación de perfiles de personajes, los alias de hablantes,
la revisión contextual y correcciones de la interfaz al proyecto original.

- [Xiao Zhang](https://github.com/buddies/alexandria-audiobook) aportó el léxico de instrucciones.
- [Darkkingwill](https://github.com/Darkkingwill/alexandria-audiobook) añadió la opción de cancelar la combinación de archivos y corrigió errores en la pestaña **Resultado**.
- [cjdell](https://github.com/cjdell/alexandria-audiobook) corrigió el problema de los gráficos integrados de AMD.
- [XinchaoGou](https://github.com/XinchaoGou/alexandria-audiobook) aportó los formatos de solicitud para modelos de razonamiento, las claves en variables de entorno y la idea de agrupar servidores.
- Las hojas de sprites usan ilustraciones de [Pixel Grove](https://github.com/goemon-labs/pixel-grove), de goemon-labs, bajo CC0 1.0.

Los [adaptadores de atribución](HF_MODEL_GUIDE.md) (en inglés) usan la licencia Apache-2.0.
Consulta los [créditos de investigación](docs/guides/PROJECT_STRUCTURE.md#models-and-data)
(en inglés) para conocer las licencias de los modelos, los textos anotados y las grabaciones.
