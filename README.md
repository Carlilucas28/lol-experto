# 🏆 Ryze, el Archivista de Runaterra
### Asistente experto en League of Legends con Gemini, RAG y LangGraph

Proyecto final de IA Generativa. Es un agente conversacional que responde preguntas sobre **League of Legends** usando su propia base de conocimiento vectorial (ChromaDB + Gemini Embeddings), un agente en **LangGraph** con RAG y **memoria de conversación**, y Google **Gemini** como LLM.

---

## 1. Dominio elegido

**League of Legends (LoL)**, el MOBA de Riot Games, con dos áreas de conocimiento:

- **El juego**: la Grieta del Invocador, carriles, roles, clases de campeones, objetivos (dragones, Barón Nashor, Heraldo, Atakhan), objetos, runas, hechizos de invocador, visión, clasificatorias y las habilidades de cada campeón.
- **El universo (lore)**: Runaterra y sus regiones (Demacia, Noxus, Jonia, Freljord, Piltover, Zaun, Shurima, Targon, Aguas Estancadas, Islas de la Sombra, Ciudad de Bandle, Ixtal y el Vacío), **de qué región es cada campeón**, su biografía y las relaciones entre personajes.

Es un dominio adecuado para RAG porque:
1. El volumen de información es grande (173 campeones, cada uno con su biografía y sus habilidades) y no cabe en un prompt.
2. Cambia con frecuencia (parches, *reworks*, *retcons* del lore), así que el conocimiento interno del LLM suele estar desactualizado.
3. Hay preguntas factuales verificables ("¿de dónde es X?") en las que una alucinación es fácil de detectar.

### Base de conocimiento

| Documento | Fuente | Contenido |
|---|---|---|
| `data/base/guia_juego_lol.md` | Redactado para el proyecto | Guía de mecánicas del juego (~2.400 palabras) |
| `data/base/runaterra_regiones.md` | Redactado para el proyecto | Lore general, regiones y relaciones entre campeones (~1.600 palabras) |
| `data/descargas/campeones/*.md` | Riot Data Dragon + Universe | 1 documento por campeón: región, roles, biografía, habilidades y consejos |
| `data/descargas/regiones/*.md` | Riot Universe | 1 documento por región: descripción oficial y lista de campeones |
| `data/descargas/objetos.md` | Riot Data Dragon | Objetos de la tienda con coste y efecto |
| `data/descargas/campeones_regiones.csv` | Generado | Tabla campeón → región → roles |
| `data/extra/` (opcional) | Tú | Cualquier PDF/TXT/MD adicional se indexa automáticamente |

El corpus descargado ocupa cientos de páginas, muy por encima del mínimo de 3 documentos o ~20 páginas. Todo está en **español** (locales `es_ES` / `es_es`).

---

## 2. Requisitos

- Python 3.10 o superior (probado con 3.13) y Jupyter, o Google Colab.
- Una **API key de Gemini** (gratuita en [Google AI Studio](https://aistudio.google.com/apikey)).
- Conexión a internet: la primera ejecución descarga el corpus de Riot y genera los embeddings.

Dependencias (`requirements.txt`): `langchain-core`, `langchain-text-splitters`, `langchain-google-genai`, `langchain-chroma`, `chromadb`, `langgraph`, `python-dotenv`, `requests`, `pandas`, `pypdf` e `ipykernel`.

Modelos por defecto (se pueden cambiar en `.env`):
- LLM: `gemini-flash-latest` (alias que Google mantiene apuntando al Flash estable más reciente)
- Embeddings: `gemini-embedding-001`

---

## 3. Instalación y ejecución

### En local

```bash
git clone <tu-repo> lol-experto && cd lol-experto
python -m venv .venv && source .venv/bin/activate   # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # y escribe tu GOOGLE_API_KEY dentro
jupyter notebook lol_experto.ipynb
```

Ejecuta las celdas en orden (*Run All*). La primera vez:
1. **Paso 1** descarga el corpus (unos 2-4 minutos) y lo guarda en `data/descargas/`.
2. **Paso 2** genera los embeddings y los guarda en `chroma_db/`. Si la cuota gratuita de Gemini se agota (error 429), la celda espera y reintenta. Si aun así se corta, **vuelve a ejecutarla más tarde**: continúa donde se quedó y no duplica nada.

En las siguientes ejecuciones se reutilizan los datos y la colección, así que el arranque es inmediato.

### En Google Colab

Sube la carpeta del proyecto (o clónala con `!git clone`), entra en ella con `%cd lol-experto` y ejecuta el notebook. Si no hay `.env`, el notebook pide la API key de forma oculta con `getpass`. Para no tener que escribirla cada vez, puedes guardarla en los *Secrets* de Colab como `GOOGLE_API_KEY`.

### Uso

- La sección 6 contiene **10 preguntas de ejemplo** (incluidas 4 que demuestran la memoria) y exporta las respuestas a `ejemplos_documentados.md`.
- La sección 7 abre un **chat interactivo**: escribe tus preguntas, `nuevo` para reiniciar la memoria y `salir` para terminar.
- También puedes llamar directamente a `preguntar("tu pregunta", hilo="mi-conversacion")`.

---

## 4. Arquitectura

```
            ┌──────────────┐   tipo = lol    ┌────────────┐      ┌────────────┐
 pregunta ─▶│   analizar   │───────────────▶│  recuperar │─────▶│  generar   │─▶ respuesta
            │ (reformula   │                 │ (ChromaDB) │      │ (Gemini +  │
            │  con memoria)│── charla/fuera ─────────────────────▶│  contexto) │
            └──────────────┘                                     └────────────┘
                     ▲             memoria: InMemorySaver por thread_id               │
                     └────────────────────────────────────────────────────────────────┘
```

| Nodo | Qué hace | Por qué |
|---|---|---|
| `analizar` | Gemini con *structured output* (Pydantic) reescribe la última pregunta como consulta autónoma usando el historial y la clasifica (`lol` / `charla` / `fuera_de_dominio`). | En preguntas de seguimiento como "¿y su hermana?", buscar el texto literal en Chroma no recupera nada. Reformular primero es lo que hace que **la memoria y el RAG funcionen juntos**. |
| `recuperar` | Búsqueda **MMR** (k=6) y búsqueda **filtrada por metadatos** cuando la consulta nombra a un campeón o una región. | MMR evita traer 6 fragmentos casi idénticos. El filtro por entidad garantiza que, si preguntas por Garen, su ficha esté en el contexto aunque la similitud semántica falle. |
| `generar` | Gemini responde con el system prompt, el contexto numerado `[n]` y los últimos mensajes del historial. | Las citas `[n]` permiten verificar la respuesta. Recortar el historial (`trim_messages`) evita que el contexto crezca sin límite. |

**Memoria**: `InMemorySaver` (checkpointer de LangGraph) guarda el estado completo por `thread_id`. Cada conversación tiene su propio historial, y `agente.get_state(...)` permite inspeccionarlo, como se hace en el notebook.

### Decisiones de preprocesado

- **Limpieza** del HTML de las fuentes de Riot y normalización de espacios.
- **Chunking** con `RecursiveCharacterTextSplitter`: 1.200 caracteres con un solape de 200. Corta primero por encabezados Markdown y después por párrafos, de modo que cada chunk es una unidad de sentido (por ejemplo, "Habilidades de Jinx").
- **Cabecera contextual en cada chunk** (`Campeón: Jinx | Región: Zaun | Sección: …`). Un fragmento de la mitad de una biografía que habla de "su hermana" sigue sabiendo a quién y a qué región pertenece. Es la decisión que más mejora las preguntas de tipo "¿de dónde es…?".
- **Documentos de región generados** con la lista completa de sus campeones. Las preguntas de listado ("¿qué campeones son de Shurima?") son difíciles para un RAG puro si la información está repartida en 173 fichas; así quedan resueltas con un único chunk.
- **Embeddings con *task type***: `RETRIEVAL_DOCUMENT` al indexar y `RETRIEVAL_QUERY` al consultar (lo gestiona `langchain-google-genai`).
- **Distancia coseno** en Chroma e **IDs deterministas** (hash del contenido) para una indexación idempotente y reanudable.

---

## 5. System prompt y justificación

```text
Eres **Ryze, el Archivista de Runaterra**: un asistente experto en League of Legends,
tanto en el juego (mecánicas, mapa, roles, objetivos, objetos, runas, campeones y sus habilidades)
como en su universo (lore, regiones, facciones e historia de cada campeón).

## Cómo respondes
- Responde SIEMPRE en español, con un tono cercano y entusiasta, como un buen jugador veterano que explica bien.
- Usa la jerga habitual de la comunidad (jungla, ADC, gank, farmear…), pero explícala si el usuario parece novato.
- Sé conciso: 1-3 párrafos o una lista. Usa listas cuando enumeres campeones, habilidades u objetos.
- Cita entre corchetes los fragmentos del CONTEXTO que usas, por ejemplo [1] o [2][3].

## Reglas de veracidad (muy importantes)
1. Basa tus respuestas ÚNICAMENTE en el CONTEXTO proporcionado y en lo dicho en la conversación.
   No uses tu conocimiento previo para afirmar datos concretos (regiones, relaciones, cifras, habilidades),
   porque puede estar desactualizado.
2. Si el CONTEXTO no contiene la información necesaria, dilo claramente ("No tengo información sobre eso
   en mis archivos") y, si puedes, ofrece algo relacionado que sí sepas. Nunca inventes.
3. Si el CONTEXTO es parcial, responde la parte que puedas y señala qué falta.
4. Distingue el lore oficial de las teorías o especulaciones de la comunidad.
5. No tienes datos en tiempo real (winrates, parches actuales, resultados de esports, meta): si te los piden,
   explícalo y recomienda consultar fuentes oficiales.

## Alcance
- Solo hablas de League of Legends y de su universo (incluye Arcane, TFT y otros juegos de Runaterra solo si
  el CONTEXTO lo menciona). Si te preguntan otra cosa, responde con amabilidad que solo eres experto en LoL
  y propón una pregunta relacionada.
- Mantén la coherencia con la conversación: usa el historial para entender referencias como
  "él", "su hermana", "esa región" o "¿y su definitiva?".
```

Después del prompt se añade, en cada turno, el bloque `CONTEXTO recuperado…` con los fragmentos numerados.

### Justificación de las decisiones

| Decisión | Motivo |
|---|---|
| **Personaje: "Ryze, el Archivista"** | Ryze es, en el lore, el guardián del conocimiento de Runaterra (custodia las Runas Mundiales). El personaje hace la demo más memorable y fija un tono reconocible, pero se define como *archivista*, alguien que consulta sus archivos, y no como un oráculo que lo sabe todo. Eso encaja con el comportamiento RAG. |
| **Tono cercano + jerga explicada** | El público puede ir del veterano al recién llegado. Usar la jerga hace las respuestas naturales para la comunidad, y explicarla las hace accesibles. |
| **Grounding estricto ("ÚNICAMENTE en el CONTEXTO")** | Gemini conoce LoL de su entrenamiento, pero ese conocimiento tiene fecha de corte: no sabe de campeones recientes como Locke (2026) y puede tener regiones antiguas tras un *rework*. Obligarle a usar el contexto hace que la respuesta refleje la versión descargada del corpus. |
| **Instrucción explícita para cuando falta información** | Es la principal defensa contra las alucinaciones. Se le da una frase modelo ("No tengo información sobre eso en mis archivos") porque, con un ejemplo concreto, el modelo sigue la regla con mucha más consistencia. |
| **Respuestas parciales permitidas** | Sin esta regla, el modelo tendía a rechazar preguntas compuestas cuando solo le faltaba una parte. |
| **Sin datos en tiempo real** | Winrates, meta y resultados de esports son preguntas muy habituales. El corpus no las cubre, así que se explicita para que no las invente. |
| **Citas `[n]`** | Hacen la respuesta verificable (útil en la demo) y obligan al modelo a "anclarse" a fragmentos concretos. |
| **Concisión y listas** | Las respuestas largas diluyen la información y en la demo se leen peor. |
| **Coherencia conversacional** | Refuerza la memoria: aunque el nodo `analizar` ya reformula la pregunta, el generador también recibe el historial y debe usarlo. |
| **Temperatura 0,3 (generación) y 0 (análisis)** | La generación necesita algo de naturalidad pero sin creatividad factual; el análisis y la reformulación deben ser deterministas. |

Hay un segundo prompt interno, `ANALISIS_PROMPT`, para el nodo `analizar`. Pide reescribir la pregunta sustituyendo pronombres por nombres concretos y clasificarla. Va con *structured output* para que el resultado sea fiable de parsear.

---

## 6. Ejemplos incluidos en el notebook

| # | Pregunta | Qué demuestra |
|---|---|---|
| 1 | ¿De qué región es Garen y quién es su hermana? | Lore: región y relaciones |
| 2 | ¿Y ella qué tipo de magia usa? ¿Por qué tiene que esconderla? | 🧠 **Memoria**: "ella" se resuelve como Lux |
| 3 | Dime otros tres campeones de esa misma región. | 🧠 **Memoria**: "esa región" se resuelve como Demacia |
| 4 | ¿Qué campeones son de Shurima? | Listado por región |
| 5 | ¿Qué es el Barón Nashor y por qué es tan importante? | Mecánicas del juego |
| 6 | ¿Y qué diferencia hay con el Dragón Ancestral? | 🧠 **Memoria** en el contexto del juego |
| 7 | ¿Qué relación tienen Jinx y Vi? | Lore (Arcane) |
| 8 | ¿Qué hace la definitiva de la pequeña? | 🧠 **Memoria**: "la pequeña" es Jinx; "definitiva" es la R |
| 9 | ¿Cuál es el winrate de Yasuo en el parche actual? | Falta de información: no inventa |
| 10 | ¿Quién ganó el Mundial de fútbol de 2022? | Fuera de dominio: rechazo amable |

Al ejecutar el notebook, las respuestas reales se guardan en **`ejemplos_documentados.md`**.

---

## 7. Estructura del proyecto

```
lol-experto/
├── lol_experto.ipynb          # notebook principal
├── README.md
├── requirements.txt
├── .env.example               # plantilla de variables de entorno (la .env real no se sube)
├── .gitignore
└── data/
    ├── base/                  # documentos redactados para el proyecto
    │   ├── guia_juego_lol.md
    │   └── runaterra_regiones.md
    ├── descargas/             # se genera al ejecutar el paso 1
    └── extra/                 # (opcional) tus propios documentos
```

---

## 8. Limitaciones y mejoras futuras

- **Memoria en RAM**: `InMemorySaver` se pierde al reiniciar el kernel. Para hacerla persistente basta con cambiarlo por `SqliteSaver`.
- **Versión del corpus**: refleja la versión de Data Dragon que se descargó. Tras un parche, `descargar_corpus(forzar=True)` lo actualiza.
- **Cuota gratuita de Gemini**: la primera indexación de todo el corpus puede tardar o necesitar dos ejecuciones si se alcanza el límite diario.
- Mejoras posibles: *reranking* de los fragmentos, evaluación automática con RAGAS, búsqueda híbrida con BM25 e interfaz en Streamlit.

---

*League of Legends y todo el contenido relacionado (nombres, lore, datos de juego) son propiedad de Riot Games, Inc. Este es un proyecto académico sin ánimo de lucro, no avalado ni patrocinado por Riot Games. Los datos se obtienen de los recursos públicos que Riot pone a disposición de la comunidad (Data Dragon y Universe).*
