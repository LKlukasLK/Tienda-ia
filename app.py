"""Byte & Filamento: demo de IA para una tienda de informática (móviles, PC e impresión 3D)
hecha con modelos de Hugging Face y Gradio.

Ejecutar:  python app.py   y abrir http://127.0.0.1:7860
"""
import html
import tempfile
from pathlib import Path

import gradio as gr
import pandas as pd

import modelos as m

NOMBRE_TIENDA = "Byte & Filamento"
CATALOGO = pd.read_csv(Path(__file__).with_name("catalogo.csv"))
CATEGORIAS = sorted(CATALOGO["categoria"].unique())
MARCAS = sorted(CATALOGO["marca"].unique(), key=str.lower)
TEXTOS_CATALOGO = tuple(CATALOGO["marca"] + " " + CATALOGO["nombre"] + ". " + CATALOGO["categoria"] + ". " + CATALOGO["descripcion"])
MIN_PALABRAS = 10
COLUMNAS_COMPARATIVA = ["Input", "Tarea", "Modelo", "Resultado", "Tiempo (s)", "Bien/Mal", "Comentario"]


def _seg(t):
    return f"{t:.2f} s"


# ====================================================================== 1. Buscador de productos
def contar_palabras(texto):
    n = len(texto.split())
    if n >= MIN_PALABRAS:
        return f"✅ {n} palabras"
    return f"✏️ {n}/{MIN_PALABRAS} palabras: cuéntanos un poco más qué buscas y para qué lo quieres"


def paso_transcribir(audio, modelo_asr, texto_actual):
    if audio is None:  # el cliente ha escrito en lugar de hablar
        if not texto_actual.strip():
            raise gr.Error("Graba un mensaje o escribe qué estás buscando.")
        return texto_actual, "Sin audio: se usa el texto escrito."
    texto, t = m.transcribir(audio, modelo_asr)
    return texto, f"🎙️ Transcrito con {modelo_asr} en {_seg(t)}"


def _tarjeta(posicion, fila):
    afinidad = max(0.0, min(1.0, float(fila.similitud)))
    return f"""
    <div class="producto">
      <div class="producto-num">#{posicion}</div>
      <div class="producto-cat">{html.escape(fila.categoria)}</div>
      <div class="producto-marca">{html.escape(fila.marca)}</div>
      <div class="producto-nombre">{html.escape(fila.nombre)}</div>
      <div class="producto-desc">{html.escape(fila.descripcion)}</div>
      <div class="producto-pie"><span class="precio">{fila.precio:,.0f} €</span>
        <span class="afinidad" title="Similitud con tu búsqueda">{afinidad:.0%}</span></div>
      <div class="barra"><div style="width:{afinidad * 100:.0f}%"></div></div>
    </div>"""


def paso_buscar(texto, n_recomendaciones, presupuesto, marcas, usar_categoria, modelo_emb, info_previa):
    n = len(texto.split())
    if n < MIN_PALABRAS:
        raise gr.Error(f"Describe lo que buscas con al menos {MIN_PALABRAS} palabras (llevas {n}).")

    categorias, t_cat = m.clasificar_departamento(texto, CATEGORIAS)
    similitudes, t_sim = m.similitud_con_catalogo(texto, TEXTOS_CATALOGO, modelo_emb)

    resultados = CATALOGO.assign(similitud=similitudes)
    # la categoría detectada suma puntos a sus productos, en proporción a la seguridad del modelo
    extra = resultados["categoria"].map(categorias) * 0.15 if usar_categoria else 0
    resultados = resultados.assign(puntuacion=resultados["similitud"] + extra)
    filtro = resultados["precio"] <= presupuesto
    if marcas:  # sin marcas elegidas = todas
        filtro &= resultados["marca"].isin(marcas)
    resultados = resultados[filtro].nlargest(int(n_recomendaciones), "puntuacion")

    if resultados.empty:
        tarjetas = '<p class="aviso">No hay productos con ese presupuesto y esas marcas.</p>'
    else:
        tarjetas = '<div class="rejilla">' + "".join(_tarjeta(i, f) for i, f in enumerate(resultados.itertuples(), 1)) + "</div>"
        if len(resultados) < n_recomendaciones:
            tarjetas = f'<p class="aviso">Solo hay {len(resultados)} productos con ese presupuesto y esas marcas.</p>' + tarjetas
    info = f"{info_previa}\n🗂️ Categoría detectada en {_seg(t_cat)} · 🔎 Búsqueda por similitud en {_seg(t_sim)}"
    return categorias, tarjetas, info


# ====================================================================== 2. Fichas de producto
def paso_traducir_ficha(texto, idiomas, modelo_trad, max_tokens):
    if not texto.strip():
        raise gr.Error("Escribe la descripción del producto en castellano.")
    if not idiomas:
        raise gr.Error("Elige al menos un idioma.")
    salidas, tiempos = {}, []
    for idioma in m.IDIOMAS:
        if idioma in idiomas:
            traduccion, t = m.traducir(texto, idioma, modelo_trad, max_tokens)
            salidas[idioma] = traduccion
            tiempos.append(f"{idioma} {_seg(t)}")
        else:
            salidas[idioma] = ""
    info = f"🌍 Traducido con {modelo_trad}: " + " · ".join(tiempos)
    return salidas["Inglés"], salidas["Francés"], salidas["Alemán"], info


def paso_locutar(idioma, original, en, fr, de, info_previa):
    texto = {"Español": original, "Inglés": en, "Francés": fr, "Alemán": de}[idioma]
    if not texto.strip():
        raise gr.Error(f"No hay texto en {idioma.lower()} para leer. Tradúcelo primero.")
    audio, t = m.leer_en_voz_alta(texto, idioma)
    return audio, f"{info_previa}\n🔊 Audio en {idioma.lower()} generado en {_seg(t)}"


# ====================================================================== 3. Taller 3D
def paso_prompt_3d(descripcion):
    if not descripcion.strip():
        raise gr.Error("Describe la pieza que quieres imprimir.")
    ingles, t = m.traducir(descripcion, "Inglés", "Opus-MT (Helsinki-NLP)")
    return ingles, f"🌍 Prompt traducido en {_seg(t)}"


def paso_modelo_3d(prompt, pasos, guia, semilla, altura, info_previa):
    if not prompt.strip():
        raise gr.Error("El prompt está vacío.")
    glb, stl, datos, t = m.generar_modelo_3d(prompt, pasos, guia, semilla, altura)
    x, y, z = datos["medidas_mm"]
    resumen = (
        f"{info_previa}\n🧊 Modelo 3D generado en {_seg(t)} · {datos['triangulos']:,} triángulos · "
        f"{x} × {y} × {z} mm · {'malla cerrada, lista para laminar' if datos['estanca'] else 'malla abierta: conviene repararla en el laminador'}"
    )
    return glb, stl, resumen


# ====================================================================== 4. Laboratorio
def comparar(tarea, texto, tabla):
    if not texto.strip():
        raise gr.Error("Escribe un texto de prueba.")
    filas, tarjetas = [], []
    if tarea == "Búsqueda de productos":
        for nombre, repo in m.MODELOS_EMBEDDINGS.items():
            similitudes, t = m.similitud_con_catalogo(texto, TEXTOS_CATALOGO, nombre)
            top = CATALOGO.assign(s=similitudes).nlargest(3, "s")
            resultado = " | ".join(f"{i}. {f.marca} {f.nombre} ({f.s:.0%})" for i, f in enumerate(top.itertuples(), 1))
            filas.append([texto, tarea, repo, resultado, round(t, 3), "", ""])
            tarjetas.append(f"**{nombre}**\n\n" + "\n\n".join(resultado.split(" | ")) + f"\n\n⏱️ {_seg(t)}")
    else:
        for nombre in m.MODELOS_TRADUCCION:
            traduccion, t = m.traducir(texto, "Inglés", nombre)
            repo = "Helsinki-NLP/opus-mt-es-en" if m.MODELOS_TRADUCCION[nombre] == "opus" else m.MODELOS_TRADUCCION[nombre]
            filas.append([texto, tarea, repo, traduccion, round(t, 3), "", ""])
            tarjetas.append(f"**{nombre}**\n\n{traduccion}\n\n⏱️ {_seg(t)}")
    tabla = pd.concat([pd.DataFrame(tabla, columns=COLUMNAS_COMPARATIVA), pd.DataFrame(filas, columns=COLUMNAS_COMPARATIVA)], ignore_index=True)
    return tarjetas[0], tarjetas[1], tabla


def exportar(tabla):
    ruta = tempfile.NamedTemporaryFile(prefix="comparativa_", suffix=".csv", delete=False).name
    pd.DataFrame(tabla, columns=COLUMNAS_COMPARATIVA).to_csv(ruta, index=False, encoding="utf-8-sig")
    return ruta


# ====================================================================== Interfaz
CSS = """
.cabecera {background: linear-gradient(120deg, #111827, #4f46e5 60%, #06b6d4); color: white; padding: 22px 28px;
           border-radius: 14px; display: flex; align-items: center; gap: 18px;}
.cabecera h1 {margin: 0; font-size: 1.9em; color: white;}
.cabecera p {margin: 4px 0 0; opacity: .9; color: white;}
.logo {font-size: 3em;}
.rejilla {display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 14px; margin-top: 8px;}
.producto {border: 1px solid rgba(79,70,229,.35); border-radius: 12px; padding: 12px 14px; position: relative;
           background: rgba(79,70,229,.04); display: flex; flex-direction: column; gap: 6px;}
.producto-num {position: absolute; top: 10px; right: 12px; font-weight: bold; color: #4f46e5; opacity: .7;}
.producto-cat {font-size: .75em; text-transform: uppercase; letter-spacing: .05em; color: #0891b2; font-weight: bold;}
.producto-marca {font-size: .8em; opacity: .7;}
.producto-nombre {font-weight: bold; padding-right: 28px; margin-top: -4px;}
.producto-desc {font-size: .85em; opacity: .85; flex-grow: 1;}
.producto-pie {display: flex; justify-content: space-between; align-items: baseline;}
.precio {font-size: 1.25em; font-weight: bold;}
.afinidad {font-size: .85em; color: #4f46e5;}
.barra {height: 5px; background: rgba(79,70,229,.15); border-radius: 3px; overflow: hidden;}
.barra div {height: 100%; background: linear-gradient(90deg, #4f46e5, #06b6d4);}
.aviso {padding: 8px 12px; border-radius: 8px; background: rgba(230,126,34,.12);}
.pie {text-align: center; font-size: .85em; opacity: .7; margin-top: 10px;}
"""

CABECERA = f"""
<div class="cabecera">
  <div class="logo">🖥️📱🖨️</div>
  <div>
    <h1>{NOMBRE_TIENDA}</h1>
    <p>Tienda de informática · Móviles, ordenadores e impresión 3D · Asistente con inteligencia artificial</p>
  </div>
</div>"""

with gr.Blocks(title=NOMBRE_TIENDA) as demo:
    gr.HTML(CABECERA)

    # ------------------------------------------------------------------ Pestaña 1
    with gr.Tab("🔎 Buscador de productos"):
        gr.Markdown(
            "El cliente explica **con sus palabras** (hablando o escribiendo, mínimo 10 palabras) qué necesita. "
            "La IA transcribe la voz (*Whisper*), detecta la categoría (*clasificación zero-shot*) y busca en el catálogo "
            "los productos con un significado más parecido (*similitud de frases*), aunque no compartan palabras."
        )
        with gr.Row():
            with gr.Column(scale=2):
                audio_cliente = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Búsqueda por voz")
                texto_cliente = gr.Textbox(label="¿Qué estás buscando?", lines=3, placeholder="Ej.: quiero un portátil ligero para llevar a clase que tenga mucha batería y no sea muy caro")
                contador = gr.Markdown(contar_palabras(""))
                with gr.Accordion("⚙️ Ajustes", open=False):
                    modelo_asr = gr.Dropdown(list(m.MODELOS_ASR), value=list(m.MODELOS_ASR)[0], label="Modelo de transcripción")
                    n_recomendaciones = gr.Slider(5, 20, value=10, step=1, label="Número de recomendaciones")
                    usar_categoria = gr.Checkbox(True, label="Dar prioridad a la categoría detectada")
                    modelo_emb = gr.Dropdown(list(m.MODELOS_EMBEDDINGS), value=list(m.MODELOS_EMBEDDINGS)[0], label="Modelo de similitud")
                presupuesto = gr.Slider(10, 2000, value=2000, step=10, label="Presupuesto máximo (€)")
                marcas = gr.Dropdown(MARCAS, multiselect=True, label="Marcas (vacío = todas)")
                btn_buscar = gr.Button("🔎 Buscar productos", variant="primary")
                gr.Examples(
                    [
                        ["Busco un móvil barato para mi abuela con botones grandes y que se oiga bien"],
                        ["Quiero un portátil para jugar a juegos actuales y que también me sirva para estudiar"],
                        ["Necesito algo para imprimir figuras pequeñas con mucho detalle para pintarlas después"],
                        ["Mi ordenador tarda mucho en arrancar y quiero que vaya más rápido sin cambiarlo entero"],
                        ["Quiero imprimir piezas en 3D que aguanten golpes y calor para arreglar cosas de casa"],
                    ],
                    inputs=[texto_cliente],
                    label="Búsquedas de ejemplo",
                )
            with gr.Column(scale=1):
                salida_cat = gr.Label(label="Categoría detectada", num_top_classes=3)
                info_busqueda = gr.Textbox(label="Tiempos de la IA", lines=3, interactive=False)
        recomendaciones = gr.HTML()
        gr.Markdown(f"<small>Catálogo de {len(CATALOGO)} productos de {len(MARCAS)} marcas, incluidos los PCs montados en la tienda. Precios orientativos.</small>")

        texto_cliente.change(contar_palabras, texto_cliente, contador)
        btn_buscar.click(paso_transcribir, [audio_cliente, modelo_asr, texto_cliente], [texto_cliente, info_busqueda]).then(
            paso_buscar,
            [texto_cliente, n_recomendaciones, presupuesto, marcas, usar_categoria, modelo_emb, info_busqueda],
            [salida_cat, recomendaciones, info_busqueda],
        )

    # ------------------------------------------------------------------ Pestaña 2
    with gr.Tab("🏷️ Fichas de producto"):
        gr.Markdown(
            "La descripción del producto se **traduce** para los clientes extranjeros y la tienda online, "
            "y se **lee en voz alta** (texto a voz) como audio-descripción accesible."
        )
        with gr.Row():
            with gr.Column():
                descripcion_prod = gr.Textbox(
                    label="Descripción en castellano",
                    lines=5,
                    value="Impresora 3D con cambio automático de cuatro colores, cama caliente y nivelación automática. Ideal para imprimir piezas en PLA y PETG.",
                )
                idiomas = gr.CheckboxGroup(list(m.IDIOMAS), value=["Inglés"], label="Traducir a")
                with gr.Accordion("⚙️ Ajustes", open=False):
                    modelo_trad = gr.Radio(list(m.MODELOS_TRADUCCION), value=list(m.MODELOS_TRADUCCION)[0], label="Modelo de traducción")
                    max_tokens = gr.Slider(32, 512, value=256, step=32, label="Longitud máxima de la traducción (tokens)")
                idioma_voz = gr.Radio(["Español"] + list(m.IDIOMAS), value="Español", label="Leer en voz alta en")
                with gr.Row():
                    btn_traducir = gr.Button("🌍 Traducir")
                    btn_ficha = gr.Button("🔊 Traducir y locutar", variant="primary")
            with gr.Column():
                trad_en = gr.Textbox(label="🇬🇧 Inglés", lines=3)
                trad_fr = gr.Textbox(label="🇫🇷 Francés", lines=3)
                trad_de = gr.Textbox(label="🇩🇪 Alemán", lines=3)
                audio_ficha = gr.Audio(label="Audio-descripción", type="numpy", interactive=False)
                info_ficha = gr.Textbox(label="Tiempos de la IA", lines=2, interactive=False)

        entradas_trad = [descripcion_prod, idiomas, modelo_trad, max_tokens]
        salidas_trad = [trad_en, trad_fr, trad_de, info_ficha]
        btn_traducir.click(paso_traducir_ficha, entradas_trad, salidas_trad)
        btn_ficha.click(paso_traducir_ficha, entradas_trad, salidas_trad).then(
            paso_locutar, [idioma_voz, descripcion_prod, trad_en, trad_fr, trad_de, info_ficha], [audio_ficha, info_ficha]
        )

    # ------------------------------------------------------------------ Pestaña 3
    with gr.Tab("🖨️ Taller 3D"):
        gr.Markdown(
            "El cliente describe **en castellano** la pieza que quiere encargar. La descripción se traduce al inglés "
            "(el modelo lo entiende mejor) y *Shap-E* genera un **modelo 3D** que se puede girar y ampliar en la vista "
            "previa. El STL se descarga ya escalado a la altura elegida para abrirlo en el laminador. "
            "Funciona mejor con objetos sencillos y descripciones cortas."
        )
        with gr.Row():
            with gr.Column():
                descripcion_3d = gr.Textbox(label="¿Qué quieres imprimir?", lines=2, value="Un jarrón con forma de espiral")
                with gr.Accordion("⚙️ Ajustes", open=False):
                    pasos = gr.Slider(16, 64, value=32, step=8, label="Pasos de generación (más = más detalle, más lento)")
                    guia = gr.Slider(5, 20, value=15, step=1, label="Fidelidad al texto (guidance scale)")
                    semilla = gr.Number(42, precision=0, label="Semilla (cámbiala para otra variante)")
                altura = gr.Slider(20, 200, value=60, step=5, label="Altura de la pieza impresa (mm)")
                btn_3d = gr.Button("🧊 Generar modelo 3D", variant="primary")
                prompt_en = gr.Textbox(label="Prompt enviado al modelo (editable)", lines=2)
                btn_regenerar = gr.Button("🔁 Regenerar con este prompt")
                gr.Examples(
                    [["Un jarrón con forma de espiral"], ["Una taza con asa"], ["Un pequeño barco de vela"], ["Una silla de madera"]],
                    inputs=[descripcion_3d],
                    label="Ideas",
                )
            with gr.Column():
                vista_3d = gr.Model3D(label="Vista previa (arrastra para girar)", clear_color=(0.95, 0.95, 0.97, 1.0), height=420)
                fichero_stl = gr.File(label="STL para imprimir")
                info_3d = gr.Textbox(label="Tiempos y datos de la pieza", lines=3, interactive=False)

        btn_3d.click(paso_prompt_3d, descripcion_3d, [prompt_en, info_3d]).then(
            paso_modelo_3d, [prompt_en, pasos, guia, semilla, altura, info_3d], [vista_3d, fichero_stl, info_3d]
        )
        btn_regenerar.click(paso_modelo_3d, [prompt_en, pasos, guia, semilla, altura, gr.State("")], [vista_3d, fichero_stl, info_3d])

    # ------------------------------------------------------------------ Pestaña 4
    with gr.Tab("🧪 Laboratorio de modelos"):
        gr.Markdown(
            "Compara **dos modelos para la misma tarea** con el mismo texto (en la búsqueda se muestran los 3 primeros productos de cada modelo). Cada prueba se añade a la tabla; "
            "rellena las columnas *Bien/Mal* y *Comentario* y descárgala en CSV para el informe."
        )
        with gr.Row():
            tarea = gr.Radio(["Búsqueda de productos", "Traducción ES→EN"], value="Búsqueda de productos", label="Tarea")
            texto_prueba = gr.Textbox(label="Texto de prueba", lines=2, scale=3)
        gr.Examples(
            [
                ["Búsqueda de productos", "Busco un móvil sencillo para mi abuela que tenga botones grandes y se oiga bien"],
                ["Búsqueda de productos", "Mi ordenador tarda mucho en arrancar y quiero que vaya más rápido sin cambiarlo entero"],
                ["Búsqueda de productos", "Quiero imprimir piezas que aguanten golpes y calor para arreglar cosas del coche"],
                ["Búsqueda de productos", "Necesito algo para que no me duela la muñeca después de trabajar muchas horas con el ordenador"],
                ["Traducción ES→EN", "La impresora incluye una bobina de filamento PLA de regalo"],
                ["Traducción ES→EN", "Cambiamos la batería de tu móvil mientras esperas"],
                ["Traducción ES→EN", "Este portátil va como un tiro para jugar"],
                ["Traducción ES→EN", "La garantía no cubre daños por caídas o líquidos"],
            ],
            inputs=[tarea, texto_prueba],
        )
        btn_comparar = gr.Button("⚖️ Comparar modelos", variant="primary")
        with gr.Row():
            resultado_a = gr.Markdown(container=True)
            resultado_b = gr.Markdown(container=True)
        tabla = gr.Dataframe(pd.DataFrame(columns=COLUMNAS_COMPARATIVA), label="Tabla comparativa", interactive=True, wrap=True)
        with gr.Row():
            btn_csv = gr.Button("💾 Descargar CSV")
            btn_vaciar = gr.Button("🗑️ Vaciar tabla")
        fichero_csv = gr.File(label="CSV")

        btn_comparar.click(comparar, [tarea, texto_prueba, tabla], [resultado_a, resultado_b, tabla])
        btn_csv.click(exportar, tabla, fichero_csv)
        btn_vaciar.click(lambda: pd.DataFrame(columns=COLUMNAS_COMPARATIVA), None, tabla)

    gr.HTML(f'<div class="pie">{NOMBRE_TIENDA} · Demo con modelos abiertos de Hugging Face · Práctica II</div>')


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="cyan"), css=CSS)
