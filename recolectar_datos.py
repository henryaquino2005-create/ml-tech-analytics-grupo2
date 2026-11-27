import os
import re
import pandas as pd
import requests

# PEGA AQUÍ TU CLAVE DE YOUTUBE DATA API v3
API_KEY = "Tu Api key aqui"

os.makedirs("data", exist_ok=True)


def parsear_duracion(duracion_iso):
  match = re.match(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", duracion_iso)
  if not match:
    return 0
  horas = int(match.group(1) or 0)
  minutos = int(match.group(2) or 0)
  segundos = int(match.group(3) or 0)
  return horas * 3600 + minutos * 60 + segundos


def detectar_hook(titulo):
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
  t_lower = titulo.lower()
  tiene_signo = 1 if ("?" in titulo or "!" in titulo) else 0
  tiene_palabra = 1 if any(p in t_lower for p in palabras_gancho) else 0
  return 1 if (tiene_signo or tiene_palabra) else 0


busquedas = [
    "review smartphone español",
    "unboxing laptop tecnologia",
    "mejor celular calidad precio",
    "review iphone samsung xiaomi",
    "gadgets tecnologia español",
    "armar pc gamer presupuesto",
]

video_ids = []
print("1. Buscando videos reales de tecnología en YouTube...")
for query in busquedas:
  url_search = "https://www.googleapis.com/youtube/v3/search"
  params = {
      "part": "id",
      "q": query,
      "type": "video",
      "relevanceLanguage": "es",
      "maxResults": 50,
      "key": API_KEY,
  }
  resp = requests.get(url_search, params=params).json()
  for item in resp.get("items", []):
    vid = item["id"].get("videoId")
    if vid and vid not in video_ids:
      video_ids.append(vid)

print(f"   Se encontraron {len(video_ids)} videos únicos.")

datos_videos = []
print("2. Extrayendo métricas, calidad, títulos y tags...")
for i in range(0, len(video_ids), 50):
  lote = ",".join(video_ids[i : i + 50])
  url_videos = "https://www.googleapis.com/youtube/v3/videos"
  params = {
      "part": "snippet,contentDetails,statistics",
      "id": lote,
      "key": API_KEY,
  }
  resp = requests.get(url_videos, params=params).json()
  for item in resp.get("items", []):
    snippet = item["snippet"]
    details = item["contentDetails"]
    stats = item["statistics"]

    vistas = int(stats.get("viewCount", 0))
    if vistas < 500:
      continue

    likes = int(stats.get("likeCount", 0))
    comentarios_cnt = int(stats.get("commentCount", 0))
    engagement = ((likes + comentarios_cnt) / vistas) * 100
    if engagement > 25:
      continue

    titulo = snippet.get("title", "")
    tags = snippet.get("tags", [])
    fecha = pd.to_datetime(snippet.get("publishedAt"))
    duracion = parsear_duracion(details.get("duration", "PT0S"))
    if duracion == 0:
      continue

    # Calidad de video: 0 = SD (480p), 1 = Full HD (1080p), 2 = 4K UHD
    definicion = details.get("definition", "hd")
    texto_busqueda = (titulo + " " + " ".join(tags)).lower()
    if "4k" in texto_busqueda or "uhd" in texto_busqueda:
      calidad_video = 2
    elif definicion == "hd":
      calidad_video = 1
    else:
      calidad_video = 0

    datos_videos.append({
        "video_id": item["id"],
        "titulo": titulo,
        "longitud_titulo": len(titulo),
        "tiene_hook": detectar_hook(titulo),
        "calidad_video": calidad_video,
        "duracion_segundos": duracion,
        "hora_publicacion": fecha.hour,
        "dia_semana": fecha.dayofweek,
        "cantidad_etiquetas": len(tags),
        "tags_texto": ",".join(tags),
        "vistas": vistas,
        "likes": likes,
        "comentarios": comentarios_cnt,
        "engagement_score": round(engagement, 4),
    })

df_videos = pd.DataFrame(datos_videos)
df_videos.to_csv(
    "data/videos_youtube_real.csv", index=False, encoding="utf-8-sig"
)
print(
    f"✅ Guardados {len(df_videos)} videos reales en"
    " data/videos_youtube_real.csv"
)

print("3. Descargando comentarios reales de muestra...")
comentarios_reales = []
for vid in df_videos["video_id"].head(25):
  url_comm = "https://www.googleapis.com/youtube/v3/commentThreads"
  params = {
      "part": "snippet",
      "videoId": vid,
      "maxResults": 30,
      "textFormat": "plainText",
      "key": API_KEY,
  }
  resp = requests.get(url_comm, params=params).json()
  for item in resp.get("items", []):
    texto = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
    texto_limpio = re.sub(r"http\S+|\n|\r", " ", texto).strip()
    if len(texto_limpio) > 5:
      comentarios_reales.append(texto_limpio)

df_comm = pd.DataFrame({"comentario": comentarios_reales})
df_comm.to_csv(
    "data/comentarios_youtube_real.csv", index=False, encoding="utf-8-sig"
)
print(
    f"✅ Guardados {len(df_comm)} comentarios reales en"
    " data/comentarios_youtube_real.csv"
)