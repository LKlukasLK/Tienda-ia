"""Carga y uso de los modelos de Hugging Face.

Cada modelo se carga la primera vez que se usa y se guarda en memoria.
Todas las funciones devuelven (resultado, segundos) para poder medir el
tiempo de inferencia (sin contar el tiempo de descarga/carga del modelo).
"""
import tempfile
import time
from functools import lru_cache

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

DEVICE = 0 if torch.cuda.is_available() else -1
TORCH_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------- catálogo
MODELOS_ASR = {
    "Whisper small (más preciso)": "openai/whisper-small",
    "Whisper tiny (más rápido)": "openai/whisper-tiny",
}
MODELO_ZERO_SHOT = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
MODELOS_TRADUCCION = {
    "Opus-MT (Helsinki-NLP)": "opus",
    "NLLB-200 600M (Meta)": "facebook/nllb-200-distilled-600M",
}
IDIOMAS = {  # nombre: (sufijo opus-mt, código NLLB, código MMS-TTS)
    "Inglés": ("en", "eng_Latn", "eng"),
    "Francés": ("fr", "fra_Latn", "fra"),
    "Alemán": ("de", "deu_Latn", "deu"),
}
MODELO_3D = "openai/shap-e"
MODELOS_EMBEDDINGS = {
    "MiniLM multilingüe (rápido)": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "MPNet multilingüe (más preciso)": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
}


def _cronometrar(funcion, *args, **kwargs):
    inicio = time.perf_counter()
    resultado = funcion(*args, **kwargs)
    return resultado, time.perf_counter() - inicio


# ---------------------------------------------------------------- 1. ASR
@lru_cache(maxsize=None)
def _asr(modelo):
    return pipeline("automatic-speech-recognition", model=modelo, device=DEVICE)


def transcribir(audio, nombre_modelo):
    """audio: tupla (sampling_rate, array) tal como la da gr.Audio(type='numpy')."""
    sr, datos = audio
    datos = datos.astype(np.float32)
    if datos.ndim > 1:  # estéreo -> mono
        datos = datos.mean(axis=1)
    if np.abs(datos).max() > 1:  # int16 -> [-1, 1]
        datos = datos / 32768.0
    asr = _asr(MODELOS_ASR[nombre_modelo])
    salida, t = _cronometrar(
        asr,
        {"raw": datos, "sampling_rate": sr},
        chunk_length_s=30,
        generate_kwargs={"language": "spanish", "task": "transcribe"},
    )
    return salida["text"].strip(), t


# ---------------------------------------------------------------- 2. Clasificación zero-shot
@lru_cache(maxsize=None)
def _zero_shot():
    return pipeline("zero-shot-classification", model=MODELO_ZERO_SHOT, device=DEVICE)


def clasificar_departamento(texto, departamentos):
    salida, t = _cronometrar(
        _zero_shot(),
        texto,
        candidate_labels=departamentos,
        hypothesis_template="Este mensaje trata sobre {}.",
    )
    return dict(zip(salida["labels"], salida["scores"])), t


# ---------------------------------------------------------------- 3. Traducción
@lru_cache(maxsize=None)
def _traductor(repo):
    tokenizer = AutoTokenizer.from_pretrained(repo, src_lang="spa_Latn") if "nllb" in repo else AutoTokenizer.from_pretrained(repo)
    modelo = AutoModelForSeq2SeqLM.from_pretrained(repo).to(TORCH_DEVICE)
    return tokenizer, modelo


def traducir(texto, idioma, nombre_modelo, max_tokens=256):
    opus, nllb, _ = IDIOMAS[idioma]
    clave = MODELOS_TRADUCCION[nombre_modelo]
    repo = f"Helsinki-NLP/opus-mt-es-{opus}" if clave == "opus" else clave
    tokenizer, modelo = _traductor(repo)
    extra = {"forced_bos_token_id": tokenizer.convert_tokens_to_ids(nllb)} if "nllb" in repo else {}

    def _generar():
        entrada = tokenizer(texto, return_tensors="pt", truncation=True).to(TORCH_DEVICE)
        with torch.no_grad():
            ids = modelo.generate(**entrada, max_new_tokens=int(max_tokens), num_beams=4, **extra)
        return tokenizer.decode(ids[0], skip_special_tokens=True)

    return _cronometrar(_generar)


# ---------------------------------------------------------------- 4. Texto a voz
@lru_cache(maxsize=None)
def _tts(codigo):
    return pipeline("text-to-audio", model=f"facebook/mms-tts-{codigo}", device=DEVICE)


def leer_en_voz_alta(texto, idioma="Español"):
    codigo = "spa" if idioma == "Español" else IDIOMAS[idioma][2]
    salida, t = _cronometrar(_tts(codigo), texto)
    return (salida["sampling_rate"], np.squeeze(salida["audio"])), t


# ---------------------------------------------------------------- 5. Texto a 3D
@lru_cache(maxsize=None)
def _modelo_3d():
    from diffusers import ShapEPipeline

    dtype = torch.float16 if TORCH_DEVICE == "cuda" else torch.float32
    return ShapEPipeline.from_pretrained(MODELO_3D, torch_dtype=dtype).to(TORCH_DEVICE)


def generar_modelo_3d(prompt_ingles, pasos=32, guia=15.0, semilla=0, altura_mm=60):
    """Genera una malla con Shap-E y la guarda dos veces:
    - .glb con colores y el eje Y hacia arriba, para la vista previa de Gradio.
    - .stl con el eje Z hacia arriba, escalado a `altura_mm` y apoyado en la cama, para el laminador.
    Devuelve (ruta_glb, ruta_stl, datos, segundos)."""
    import trimesh

    generador = torch.Generator(TORCH_DEVICE).manual_seed(int(semilla))
    salida, t = _cronometrar(
        _modelo_3d(),
        prompt_ingles,
        num_inference_steps=int(pasos),
        guidance_scale=float(guia),
        generator=generador,
        output_type="mesh",
    )
    malla = salida.images[0]
    vertices = malla.verts.detach().float().cpu().numpy()
    caras = malla.faces.cpu().numpy()
    colores = np.stack([malla.vertex_channels[c].detach().float().cpu().numpy() for c in "RGB"], axis=1)
    colores = (colores * 255).clip(0, 255).astype(np.uint8)
    pieza = trimesh.Trimesh(vertices=vertices, faces=caras, vertex_colors=colores, process=False)

    # STL para imprimir: Shap-E ya genera con Z hacia arriba, como esperan los laminadores
    stl = pieza.copy()
    stl.apply_scale(float(altura_mm) / stl.extents[2])
    minimo, maximo = stl.bounds
    stl.apply_translation([-(minimo[0] + maximo[0]) / 2, -(minimo[1] + maximo[1]) / 2, -minimo[2]])
    ruta_stl = tempfile.NamedTemporaryFile(prefix="pieza_", suffix=".stl", delete=False).name
    stl.export(ruta_stl)

    # GLB para la vista previa: los visores web usan Y hacia arriba
    glb = pieza.copy()
    glb.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    ruta_glb = tempfile.NamedTemporaryFile(prefix="pieza_", suffix=".glb", delete=False).name
    glb.export(ruta_glb)

    x, y, z = stl.extents
    datos = {"triangulos": len(caras), "medidas_mm": (round(x, 1), round(y, 1), round(z, 1)), "estanca": bool(stl.is_watertight)}
    return ruta_glb, ruta_stl, datos, t


# ---------------------------------------------------------------- 6. Similitud de frases (buscador)
@lru_cache(maxsize=None)
def _embedder(repo):
    tokenizer = AutoTokenizer.from_pretrained(repo)
    modelo = AutoModel.from_pretrained(repo).to(TORCH_DEVICE).eval()
    return tokenizer, modelo


def _embeber(textos, repo):
    """Vectores normalizados (media de los tokens, como hace sentence-transformers)."""
    tokenizer, modelo = _embedder(repo)
    entrada = tokenizer(list(textos), padding=True, truncation=True, max_length=256, return_tensors="pt").to(TORCH_DEVICE)
    with torch.no_grad():
        estados = modelo(**entrada).last_hidden_state
    mascara = entrada["attention_mask"].unsqueeze(-1).float()
    vectores = (estados * mascara).sum(1) / mascara.sum(1).clamp(min=1e-9)
    return torch.nn.functional.normalize(vectores, dim=1).cpu().numpy()


@lru_cache(maxsize=8)
def _vectores_catalogo(textos, repo):
    return _embeber(textos, repo)  # se calcula una sola vez por catálogo y modelo


def similitud_con_catalogo(consulta, textos_catalogo, nombre_modelo):
    """Similitud coseno entre la consulta y cada producto. Devuelve (array, segundos).
    El tiempo es el de la consulta; los vectores del catálogo se calculan antes y se reutilizan."""
    repo = MODELOS_EMBEDDINGS[nombre_modelo]
    catalogo = _vectores_catalogo(tuple(textos_catalogo), repo)
    inicio = time.perf_counter()
    similitudes = catalogo @ _embeber([consulta], repo)[0]
    return similitudes, time.perf_counter() - inicio
