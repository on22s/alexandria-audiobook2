[English](LLM_REQUEST_BUDGETS.md) | [中文](LLM_REQUEST_BUDGETS_CN.md) | [日本語](LLM_REQUEST_BUDGETS_JA.md) | [Español](LLM_REQUEST_BUDGETS_ES.md)

# Presupuestos de solicitudes al LLM

Activa **Ajustes expertos** en la barra lateral de Configuración y luego abre **Límites y reintentos**. Cada perfil Local o Remote tiene tres límites de tokens opcionales:

| Ajuste | Comportamiento si está vacío | Efecto |
| --- | --- | --- |
| Presupuesto total de contexto (tokens) | Usa el contexto cargado que se detecte, cuando esté disponible | Limita la suma del prompt, la salida y la reserva de seguridad. Una declaración no puede elevar un contexto detectado que sea menor. |
| Techo de entrada (tokens) | Hereda **Techo global de entrada (tokens)** de **Generación** | Limita el prompt completo estimado, incluidas las instrucciones, el reparto y el texto circundante. |
| Techo de salida (tokens) | Sin tope por perfil: cada tarea conserva su propio tope de reintentos | Cuando se define, limita las asignaciones de finalización y la escalada de reintentos, incluido el razonamiento cuando el proveedor lo cuenta como salida. |

Los valores deben ser números enteros positivos. No existe un tope superior universal ni un ajuste de ilimitado/omisión. Los techos de entrada y salida son restricciones separadas, no es prueba de que su suma quepa en el contexto cargado. Por ejemplo, un techo de entrada y un techo de salida de 4.096 cada uno no pueden consumirse ambos en un contexto de 4.096 tokens.

Si el contexto cargado es 8.192 y tu declaración es 4.096, Alexandria usa 4.096. Si el contexto cargado es 4.096 y tu declaración es 8.192, Alexandria sigue usando 4.096. Cuando el endpoint no puede exponer su contexto, la declaración aporta el presupuesto que falta. Declara el contexto que realmente admite tu modelo cargado, no su máximo anunciado.

Los objetivos más grandes de tres pasadas para fuente/contexto requieren un contexto detectado o declarado. Sin él, la solicitud de inicio explica qué campo de Setup hay que definir antes de reservar un trabajo en segundo plano. Un modelo de LM Studio gestionado que aún no está cargado cuenta como conocido, porque la ejecución lo carga primero con el contexto previsto. La planificación y las solicitudes HTTP/manuales reales usan el mismo resolvedor de límites. Los prompts sobredimensionados se rechazan; los presupuestos de salida pueden reducirse para ajustarse al contexto restante. Las comprobaciones existentes de fidelidad de la fuente, los reintentos acotados y la admisión de GPU siguen activos.

Los recuentos de tokens usan la estimación conservadora por caracteres que ya existía, no un tokenizador específico del proveedor. La aplicación del contexto en el servidor sigue siendo necesaria. Declarar un presupuesto menor restringe las solicitudes; no libera la VRAM ya asignada por el servidor ni recarga el modelo.

## Configuraciones existentes

Nada cambia para una configuración existente hasta que se define un límite de perfil. **Tokens de respuesta de referencia** sigue siendo un presupuesto inicial, no un tope: los reintentos por truncamiento aún escalan por encima de él hasta el techo propio de cada tarea (16384, o el valor base si es mayor, para tres pasadas; 32768 para review), de modo que un modelo de razonamiento no se corta en el valor base. Define un **Techo de salida** de perfil para limitar un modelo; la comprobación de contexto combinado sigue aplicándose.

No se impone ningún techo global de entrada nuevo a las configuraciones existentes: su valor ausente/vacío conserva la comprobación basada en el contexto. Un techo de entrada de perfil vacío hereda el global en tiempo de ejecución sin cambiar los ajustes guardados del perfil. El transporte manual aplica los mismos límites declarados antes de presentar una solicitud para copiarla. La conmutación por error usa los límites del perfil secundario en lugar de ampliarlos al presupuesto del modelo primario.

## Evidencia de truncamiento

Cuando un servidor recorta un prompt para que quepa en un contexto real menor, responde a partir del resto e informa el recuento menor en `usage.prompt_tokens`. Alexandria compara ese informe con una estimación de caracteres empaquetados e imprime una advertencia; las rutas de llamada que guardan la procedencia de intentos o del reparto registran el hecho. La advertencia es informativa: nunca reintenta, rechaza ni cambia un presupuesto.

Un informe dispara una advertencia por debajo de la mitad de la estimación empaquetada. Cuando el empaquetado no cambia el recuento de caracteres, el corte es de alrededor de un token por cada seis caracteres enviados. Un prompt en alfabeto latino puede perder cerca de una cuarta parte de su texto sin advertencia. A 2.3 caracteres por token el corte es de alrededor del 38% conservado antes del empaquetado. Para escrituras densas de 0.95-2.1 caracteres por token, es de alrededor del 16-36%. Los cortes reales dependen del recuento empaquetado y del tokenizador del proveedor. Por ejemplo, la regla alternada sintética de 12,000 caracteres y la ventana de reparto de 30,000 caracteres advierten por debajo de aproximadamente el 18% y el 9% de sus informes completos respectivos. Un informe fiel también puede advertir cuando el texto tiene más de unos seis caracteres empaquetados por token informado.

La comprobación necesita `prompt_tokens`. Un proveedor o pasarela que informa solo `input_tokens` de Anthropic, u omite el uso, no aporta evidencia. Los tokens en caché se vuelven a sumar solo desde el campo separado `cache_read_input_tokens` de Anthropic; una pasarela que ya incluya ese campo dentro de `prompt_tokens` lo contaría dos veces, lo que solo puede ocultar un truncamiento.
