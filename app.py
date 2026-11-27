import re
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st
from wordcloud import WordCloud

st.set_page_config(
    page_title="ML Tech Analytics - Grupo 2", page_icon="🤖", layout="wide"
)

# Leer API Key de forma segura desde Streamlit Secrets (en la nube) o entrada manual
try:
  api_key_secret = st.secrets["YOUTUBE_API_KEY"]
except Exception:
  api_key_secret = ""

st.title("🤖 Modelo Predictivo de Engagement y Análisis de Sentimientos")
st.markdown(
    "**Sector Tecnología** | Proyecto de Cátedra - Grupo 2 | Entrenado con"
    " datos reales de YouTube"
)

# Cargar modelos y datos reales
modelo_eng = joblib.load("models/modelo_engagement.pkl")
modelo_sent = joblib.load("models/modelo_sentimiento.pkl")
rec_hashtags = joblib.load("models/recomendador_hashtags.pkl")
df_videos_real = pd.read_csv("data/videos_youtube_real.csv")

with st.sidebar:
  st.header("⚙️ Configuración API")
  api_key = st.text_input(
      "YouTube Data API v3 Key", value=api_key_secret, type="password"
  )
  st.info(
      f"📊 Dataset entrenado con **{len(df_videos_real)} videos reales** de"
      " tecnología."
  )

STOPWORDS_ES = {
    "de",
    "la",
    "que",
    "el",
    "en",
    "y",
    "a",
    "los",
    "del",
    "se",
    "las",
    "por",
    "un",
    "para",
    "con",
    "no",
    "una",
    "su",
    "al",
    "lo",
    "como",
    "más",
    "mas",
    "pero",
    "sus",
    "le",
    "ya",
    "o",
    "este",
    "sí",
    "si",
    "porque",
    "esta",
    "entre",
    "cuando",
    "muy",
    "sin",
    "sobre",
    "también",
    "tambien",
    "me",
    "hasta",
    "hay",
    "donde",
    "quien",
    "desde",
    "todo",
    "nos",
    "durante",
    "todos",
    "uno",
    "les",
    "ni",
    "contra",
    "otros",
    "ese",
    "eso",
    "ante",
    "ellos",
    "e",
    "esto",
    "mí",
    "mi",
    "antes",
    "algunos",
    "qué",
    "unos",
    "yo",
    "otro",
    "otras",
    "otra",
    "él",
    "tanto",
    "esa",
    "estos",
    "mucho",
    "quienes",
    "nada",
    "muchos",
    "cual",
    "poco",
    "ella",
    "estar",
    "estas",
    "algunas",
    "algo",
    "nosotros",
    "tu",
    "tú",
    "te",
    "ti",
    "es",
    "son",
    "fue",
    "era",
    "ser",
    "tiene",
    "tengo",
    "tienen",
    "hacer",
    "hace",
    "ver",
    "vez",
    "solo",
    "sólo",
    "bien",
    "bueno",
    "asi",
    "así",
    "q",
    "xq",
    "pq",
    "video",
    "vídeo",
}


def sugerir_hashtags(titulo_usuario, top_n=8):
  if not titulo_usuario.strip():
    return []
  vec_usuario = rec_hashtags["vectorizador"].transform([titulo_usuario])
  similitudes = cosine_similarity(vec_usuario, rec_hashtags["matriz"]).flatten()
  indices_top = similitudes.argsort()[::-1][:5]

  hashtags = []
  for idx in indices_top:
    if similitudes[idx] > 0:
      tags_video = rec_hashtags["tags"][idx].split(",")
      for t in tags_video:
        t_clean = "#" + re.sub(r"\s+", "", t.strip())
        if len(t_clean) > 2 and t_clean.lower() not in [
            h.lower() for h in hashtags
        ]:
          hashtags.append(t_clean)
        if len(hashtags) >= top_n:
          return hashtags

  palabras = [p for p in re.findall(r"\w+", titulo_usuario) if len(p) > 3]
  for p in palabras:
    ht = f"#{p.capitalize()}"
    if ht not in hashtags:
      hashtags.append(ht)
  return hashtags[:top_n]


def extraer_video_id(url):
  match = re.search(
      r"(?:v=|\/shorts\/|youtu\.be\/|\/embed\/)([a-zA-Z0-9_-]{11})", url
  )
  return match.group(1) if match else None


def obtener_comentarios_youtube(video_id, max_comentarios, key):
  comentarios = []
  next_page = None
  url = "https://www.googleapis.com/youtube/v3/commentThreads"

  while len(comentarios) < max_comentarios:
    lote = min(100, max_comentarios - len(comentarios))
    params = {
        "part": "snippet",
        "videoId": video_id,
        "maxResults": lote,
        "textFormat": "plainText",
        "key": key,
    }
    if next_page:
      params["pageToken"] = next_page

    resp = requests.get(url, params=params).json()
    if "error" in resp:
      return None, resp["error"]["message"]

    for item in resp.get("items", []):
      txt = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
      txt_limpio = re.sub(r"http\S+|\n|\r", " ", txt).strip()
      if txt_limpio:
        comentarios.append(txt_limpio)

    next_page = resp.get("nextPageToken")
    if not next_page:
      break
  return comentarios, None


tab1, tab2 = st.tabs([
    "📈 Predicción de Engagement & Hashtags",
    "💬 Análisis de Sentimientos en Vivo (YouTube Link)",
])

# ==========================================
# PESTAÑA 1: PREDICCIÓN DE ENGAGEMENT
# ==========================================
with tab1:
  st.header("Simulador de Rendimiento y Recomendador de Hashtags")
  col1, col2 = st.columns([1.2, 1])

  with col1:
    titulo_video = st.text_input(
        "Título propuesto para tu video:",
        "Review iPhone 16 Pro Max en Español ¿Vale la pena comprarlo?",
    )

    hashtags_sugeridos = sugerir_hashtags(titulo_video)
    if hashtags_sugeridos:
      st.markdown("**🏷️ Hashtags recomendados según títulos reales similares:**")
      st.code(" ".join(hashtags_sugeridos), language="text")

    c1, c2 = st.columns(2)
    with c1:
      calidad_opcion = st.selectbox(
          "Calidad de resolución del video",
          ["SD (480p)", "Full HD (1080p)", "4K UHD"],
          index=2,
      )
      mapa_calidad = {"SD (480p)": 0, "Full HD (1080p)": 1, "4K UHD": 2}
      calidad_val = mapa_calidad[calidad_opcion]

      duracion = st.slider("Duración del video (segundos)", 30, 3600, 720)
    with c2:
      dias = [
          "Lunes",
          "Martes",
          "Miércoles",
          "Jueves",
          "Viernes",
          "Sábado",
          "Domingo",
      ]
      dia_sel = st.selectbox("Día de publicación", dias, index=4)
      dia_val = dias.index(dia_sel)

      hora = st.slider("Hora de publicación (formato 24h)", 0, 23, 19)

    etiquetas = st.number_input(
        "Cantidad de etiquetas (tags) a incluir",
        1,
        50,
        max(len(hashtags_sugeridos), 12),
    )

    if st.button("🚀 Predecir Engagement", use_container_width=True):
      palabras_gancho = [
          "review",
          "vale la pena",
          "mejor",
          "top",
          "unboxing",
          "vs",
          "nuevo",
          "barato",
          "calidad precio",
          "no compres",
          "probamos",
          "análisis",
      ]
      t_low = titulo_video.lower()
      hook_val = (
          1
          if (
              "?" in titulo_video
              or "!" in titulo_video
              or any(p in t_low for p in palabras_gancho)
          )
          else 0
      )

      entrada = pd.DataFrame(
          [[
              duracion,
              hora,
              dia_val,
              calidad_val,
              len(titulo_video),
              hook_val,
              etiquetas,
          ]],
          columns=[
              "duracion_segundos",
              "hora_publicacion",
              "dia_semana",
              "calidad_video",
              "longitud_titulo",
              "tiene_hook",
              "cantidad_etiquetas",
          ],
      )
      prediccion = modelo_eng.predict(entrada)[0]
      st.success(f"Nivel de Engagement estimado: **{prediccion:.2f}%**")
      if hook_val == 1:
        st.caption(
            "✅ Tu título incluye elementos gancho (hook/pregunta) que"
            " favorecen la interacción."
        )
      else:
        st.caption(
            "💡 Tip: Agregar signos de pregunta o palabras como 'Review' o"
            " '¿Vale la pena?' puede mejorar el hook."
        )

  with col2:
    st.subheader("Tendencias Reales del Dataset")
    fig, ax = plt.subplots(figsize=(6, 4))
    prom_calidad = df_videos_real.groupby("calidad_video")[
        "engagement_score"
    ].mean()
    etiquetas_cal = {0: "SD (480p)", 1: "Full HD (1080p)", 2: "4K UHD"}
    nombres = [etiquetas_cal.get(k, str(k)) for k in prom_calidad.index]
    ax.bar(
        nombres,
        prom_calidad.values,
        color=["#95a5a6", "#3498db", "#2ecc71"][: len(nombres)],
    )
    ax.set_ylabel("Engagement Promedio (%)")
    ax.set_title("Impacto de la Calidad de Video (Datos Reales)")
    st.pyplot(fig)

# ==========================================
# PESTAÑA 2: ANÁLISIS AUTOMÁTICO POR LINK
# ==========================================
with tab2:
  st.header("Análisis Automático de Sentimientos desde Enlace de YouTube")
  st.write(
      "Pega el enlace de cualquier video público de YouTube para extraer y"
      " clasificar automáticamente los comentarios."
  )

  col_url, col_cant = st.columns([2.5, 1])
  with col_url:
    url_video = st.text_input(
        "Enlace del video de YouTube:",
        placeholder="https://www.youtube.com/watch?v=...",
    )
  with col_cant:
    max_com = st.slider(
        "Comentarios a analizar (máx. 150)",
        min_value=10,
        max_value=150,
        value=50,
        step=10,
    )

  if st.button("🔍 Extraer y Analizar Comentarios", use_container_width=True):
    vid_id = extraer_video_id(url_video)
    if not vid_id:
      st.error("Por favor ingresa un enlace válido de YouTube.")
    elif not api_key:
      st.warning(
          "Por favor ingresa tu YouTube API Key en el menú lateral izquierdo."
      )
    else:
      with st.spinner(
          f"Extrayendo hasta {max_com} comentarios reales desde YouTube..."
      ):
        lista_comentarios, error_api = obtener_comentarios_youtube(
            vid_id, max_com, api_key
        )

      if error_api:
        st.error(f"Error de la API de YouTube: {error_api}")
      elif not lista_comentarios:
        st.warning("No se encontraron comentarios públicos en este video.")
      else:
        predicciones = modelo_sent.predict(lista_comentarios)
        df_resultados = pd.DataFrame(
            {"Comentario": lista_comentarios, "Sentimiento": predicciones}
        )

        total = len(df_resultados)
        pos = (df_resultados["Sentimiento"] == "Positivo").sum()
        neg = (df_resultados["Sentimiento"] == "Negativo").sum()
        neu = (df_resultados["Sentimiento"] == "Neutral").sum()

        st.subheader(f"Resultados del Análisis ({total} comentarios reales)")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Analizados", total)
        m2.metric("👍 Positivos", f"{pos} ({pos/total*100:.1f}%)")
        m3.metric("👎 Negativos", f"{neg} ({neg/total*100:.1f}%)")
        m4.metric("😐 Neutrales", f"{neu} ({neu/total*100:.1f}%)")

        # Gráfica de Barras y Gráfica de Nube de Palabras lado a lado
        g_barras, g_nube = st.columns(2)

        with g_barras:
          st.markdown("**📊 Distribución de Sentimientos (Barras)**")
          fig_bar, ax_bar = plt.subplots(figsize=(5, 4))
          categorias = ["Positivo", "Negativo", "Neutral"]
          valores = [pos, neg, neu]
          colores = ["#2ecc71", "#e74c3c", "#95a5a6"]
          barras = ax_bar.bar(categorias, valores, color=colores)
          ax_bar.set_ylabel("Cantidad de Comentarios")
          ax_bar.set_title("Conteo por Categoría de Sentimiento")
          for barra in barras:
            h = barra.get_height()
            ax_bar.annotate(
                f"{h}",
                xy=(barra.get_x() + barra.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
            )
          st.pyplot(fig_bar)

        with g_nube:
          st.markdown("**☁️ Nube de Palabras Más Frecuentes**")
          texto_completo = " ".join(lista_comentarios)
          try:
            wc = WordCloud(
                width=600,
                height=420,
                background_color="white",
                stopwords=STOPWORDS_ES,
                colormap="viridis",
                max_words=60,
            ).generate(texto_completo)
            fig_wc, ax_wc = plt.subplots(figsize=(5, 4))
            ax_wc.imshow(wc, interpolation="bilinear")
            ax_wc.axis("off")
            ax_wc.set_title("Términos Clave en los Comentarios")
            st.pyplot(fig_wc)
          except ValueError:
            st.info(
                "No hay suficientes palabras clave para generar la nube en"
                " esta muestra."
            )

        st.markdown("**📋 Detalle de Comentarios Clasificados**")
        st.dataframe(df_resultados, use_container_width=True, height=280)