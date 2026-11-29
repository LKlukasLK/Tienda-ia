# 🖥️ Byte & Filamento: asistente con IA para una tienda de informática

Demo de inteligencia artificial para una tienda de informática que vende y repara **móviles, ordenadores
e impresoras 3D**, hecha con modelos abiertos de [Hugging Face](https://huggingface.co) e interfaz en
[Gradio](https://www.gradio.app). Práctica II del módulo Modelos de Inteligencia Artificial.

El nombre de la tienda es inventado y se cambia en la constante `NOMBRE_TIENDA` de `app.py`.

## Qué necesita la tienda y cómo ayuda la IA

| Necesidad | Servicio de la app | Pipeline de modelos |
|---|---|---|
| Que el cliente encuentre el producto adecuado explicando con sus palabras lo que necesita, aunque no sepa el nombre técnico | 🔎 **Buscador de productos** | Voz → **ASR** → texto (mín. 10 palabras) → **Zero-shot** (categoría) + **Similitud de frases** con el catálogo → 10 recomendaciones |
| Tener las fichas de producto en varios idiomas para clientes extranjeros y la tienda online, y en audio para personas con poca vista | 🏷️ **Fichas de producto** | Descripción → **Traducción** → **Texto a voz** |
| Convertir la descripción de una pieza que pide el cliente en un modelo 3D que se pueda ver y mandar a la impresora | 🖨️ **Taller 3D** | Descripción en castellano → **Traducción** al inglés → **Texto a 3D** → vista previa + STL |
| Elegir con criterio qué modelo usar | 🧪 **Laboratorio de modelos** | Dos modelos para la misma tarea, con tiempos, exportable a CSV |

## Tareas y modelos elegidos

| Tarea (HF task) | Modelo | Por qué este |
|---|---|---|
| Automatic Speech Recognition | `openai/whisper-small` (y `openai/whisper-tiny`) | Whisper es multilingüe y transcribe bien el castellano sin ajuste. *small* es un buen equilibrio entre precisión y velocidad en CPU; *tiny* se ofrece para PCs lentos. |
| Zero-Shot Classification | `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` | Clasifica en categorías que **no necesita haber visto al entrenar**: las categorías salen del propio catálogo, así que si la tienda añade una nueva no hay que reentrenar nada. Es multilingüe (XNLI) y con la plantilla «Este mensaje trata sobre {}.» funciona en castellano. |
| Sentence Similarity | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Convierte la búsqueda y cada producto en vectores y los compara por significado, no por palabras exactas («algo para que el PC arranque antes» encuentra el SSD). Es multilingüe, pequeño (~470 MB) y rápido en CPU; los vectores del catálogo se calculan una sola vez. |
| Sentence Similarity (2.º modelo) | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | Mismo enfoque pero con un modelo base más grande (XLM-RoBERTa); suele entender mejor el significado a cambio de ser más lento. Se elige en los ajustes del buscador y se compara en el Laboratorio. |
| Translation | `Helsinki-NLP/opus-mt-es-{en,fr,de}` | Modelos pequeños (~300 MB), uno por par de idiomas, muy rápidos en CPU. |
| Translation (2.º modelo) | `facebook/nllb-200-distilled-600M` | Un solo modelo para 200 idiomas; más pesado pero suele traducir con más naturalidad. |
| Text-to-Speech | `facebook/mms-tts-spa` (y `-eng`, `-fra`, `-deu`) | Hay voz en castellano (muchos TTS solo traen inglés), son ligeros y funcionan con la pipeline `text-to-audio` de transformers. |
| Text-to-3D | `openai/shap-e` | Genera una malla 3D directamente desde texto y está integrado en `diffusers`, sin instalar repositorios aparte. La malla se exporta a GLB (vista previa con colores en `gr.Model3D`) y a STL escalado en mm para el laminador. |

**Comparativa (dos modelos para la misma tarea):** búsqueda de productos por similitud (MiniLM vs MPNet)
y traducción (Opus-MT vs NLLB-200). El ASR también tiene dos modelos (Whisper small vs tiny).

## Personalización

- Buscador: contador de palabras en directo (mínimo 10), número de recomendaciones (slider, 10 por defecto),
  **presupuesto máximo**, **filtro por marca**, prioridad opcional a la categoría detectada, modelos de ASR y de
  similitud elegibles y tarjetas de
  producto en HTML con precio y barra de similitud.
- Fichas de producto: idiomas de destino (casillas), modelo de traducción, **slider de longitud máxima** de la
  traducción e idioma de la locución.
- Taller 3D: pasos de generación y fidelidad al texto (sliders), semilla, **altura de la pieza en mm** (el STL
  sale escalado y apoyado en la cama), vista previa giratoria y prompt editable para regenerar.
- Interfaz: cabecera y estilos propios con HTML/CSS, tema `Soft`.

## Instalación y uso

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Abre <http://127.0.0.1:7860>. Cada modelo se descarga la **primera vez que se usa** (en total, varios GB), así que la primera llamada de cada uno tarda bastante más.

## Medición de tiempos

Cada función de `modelos.py` mide con `time.perf_counter()` justo antes y después de la llamada al modelo,
**sin contar la descarga ni la carga** del modelo en memoria. La app muestra el tiempo de cada paso.
En el *Laboratorio*, cada comparación se añade a la tabla (Input, Tarea, Modelo, Resultado, Tiempo,
Bien/Mal, Comentario); las dos últimas columnas se rellenan a mano y la tabla se descarga en CSV.

## Problemas encontrados

- **Versiones:** Gradio 6 necesita `huggingface-hub` ≥ 1.16, que solo es compatible con
  `transformers` 5. En transformers 5 ha desaparecido la pipeline `translation`, así que la
  traducción se hace directamente con `AutoModelForSeq2SeqLM.generate()`. El alias `text-to-speech`
  también ha desaparecido y se usa `text-to-audio`.
- **Protobuf:** con el `protobuf` 5.x que trae Anaconda, `sentencepiece` no puede leer el tokenizador de
  los modelos basados en XLM-RoBERTa y mDeBERTa (*mismatched Protobuf Gencode/Runtime*). Se soluciona con `protobuf>=6`.
- **Salidas distintas en cada tarea:** el ASR devuelve `{"text"}`, el modelo de embeddings un tensor por token
  que hay que promediar (*mean pooling*) y normalizar, el zero-shot `{"labels", "scores"}`, el TTS `{"audio", "sampling_rate"}`
  (con forma `(1, n)` que hay que aplanar para Gradio) y diffusers un objeto con `.images`.
- **Audio del micrófono:** Gradio lo da como `int16` y a veces en estéreo; Whisper espera `float32`
  mono, así que se convierte antes.
- **Texto a 3D:** Shap-E es lento en CPU (con 16-32 pasos es aceptable para una demo) y da mallas de poco detalle.
  Su malla tiene Z hacia arriba, como los laminadores, pero los visores web usan Y, así que el GLB de la vista
  previa se rota y el STL no. Las mallas no siempre salen cerradas; la app lo indica para repararlas en el laminador.

## Estructura

```
app.py           Interfaz Gradio (4 pestañas) y lógica de cada servicio
catalogo.csv     Catálogo de 117 productos reales de marcas conocidas (nombre, marca, categoría, precio orientativo,
                 descripción) más 3 PCs montados por la tienda; se puede ampliar sin tocar el código
modelos.py       Carga perezosa de modelos + funciones cronometradas
requirements.txt Dependencias
```
