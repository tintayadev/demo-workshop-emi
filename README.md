# Building LLM Apps with Your Own Data

Guía del taller (instructor y estudiantes)

## 0. Preparación: Jupyter Lab

**Qué es**: entorno interactivo para ejecutar Python por celdas.

**Instalar y abrir Jupyter Lab** (hacerlo antes de empezar a codificar):

```bash
pip install jupyterlab
jupyter lab
```

Crea un **notebook Python** nuevo en la carpeta del taller.

---

## 1. Motivación y teoría (para presentar antes de codificar)

* Problema real: en un hackathon (KARU) el LLM no “recordaba” datos 
* Pregunta: ¿cómo pueden las apps con LLM **retener** y **consultar** información propia?
* Idea: **RAG (Retrieval-Augmented Generation)**

  * Convertir textos a **embeddings** (vectores).
  * Guardarlos en una **Vector DB** (Chroma).
  * Para cada pregunta: **recuperar** los pasajes relevantes y dárselos al LLM.
* Ventajas: respuestas con base en tus datos; menos alucinaciones; control de fuentes.

---

## 2. Primer contacto con ChromaDB (dentro del notebook)

### 2.1 Instalar ChromaDB

**Qué es**: Vector DB embebida, simple y local.

```python
!pip install chromadb
```

### 2.2 Crear un cliente y colección mínima

**Funciones y parámetros**

* `chromadb.Client()` crea un cliente **en memoria** (no persiste en disco).
* `client.create_collection(name)` crea una colección (como una tabla).
* `collection.add(documents, ids)` añade documentos.
* `collection.query(query_texts, n_results)` busca por similitud semántica; Chroma **embebe** el texto de consulta internamente si la colección tiene `embedding_function`.

```python
import chromadb
from pprint import pprint

# Cliente efímero (memoria). Útil para una primera prueba rápida.
client = chromadb.Client()

# Crear colección
col = client.create_collection(name="demo")

# Añadir documentos (listas alineadas: ids[i] corresponde a documents[i])
col.add(
    ids=["1", "2"],
    documents=[
        "This is a document about pineapples",
        "This is a document about oranges"
    ]
)

# Consulta semántica: n_results=2 devuelve los dos más similares
res = col.query(query_texts=["tropical fruit"], n_results=2)
pprint(res)
```

---

## 3. Cargar el dataset de Kaggle con Polars

### 3.1 Instalar Polars

**Qué es**: librería rápida para manejo de datos tabulares (CSV).

```python
!pip install polars
```

### 3.2 Leer el CSV con codificación específica

**Por qué `encoding='ISO-8859-1'`**: ese dataset puede incluir caracteres latinos no-UTF8.

```python
import polars as pl

# Ajusta la ruta según dónde hayas guardado el CSV
articles = pl.read_csv('./archive/Articles.csv', encoding='ISO-8859-1')
articles.head()
```

### 3.3 Trabajar con una muestra rápida

**Por qué**: agiliza la demo en máquinas modestas.

```python
N = 50
articles = articles[:N]
articles.shape
```

> Si los nombres de columnas difieren (p. ej., `Article`, `Title`, `Category`), ajusta abajo.

---

## 4. Preparar el texto y metadatos

### 4.1 Unificar título y contenido en una sola columna de texto

**Qué es**: concatenamos campos para tener un **documento** autosoportado.

```python
# Detecta columnas por nombre (ajusta si tu CSV usa otros nombres)
cols = [c.lower() for c in articles.columns]
print("Columnas detectadas:", articles.columns)

# Vamos a suponer columnas comunes: 'Title', 'Article' o 'Content', 'Category'
# Crea 'doc_text' uniendo título + contenido
def pick(colnames):
    for k in colnames:
        if k in articles.columns:
            return k
    return None

TITLE_COL   = pick(["Title","title","Headline","headline"])
CONTENT_COL = pick(["Article","article","Content","content","Text","text","Body","body"])
CAT_COL     = pick(["Category","category","Section","section","Topic","topic"])

articles = articles.with_columns([
    (
        pl.concat_str([
            pl.lit("Title: "),  pl.col(TITLE_COL).fill_null(""),
            pl.lit("\n\nContent: "), pl.col(CONTENT_COL).fill_null("")
        ])
    ).alias("doc_text"),
    (pl.col(CAT_COL).fill_null("").alias("category") if CAT_COL else pl.lit("").alias("category"))
])

articles.select([TITLE_COL, "category", "doc_text"]).head(3)
```

### 4.2 Chunking (troceo) de documentos

**Por qué**: recuperar fragmentos cortos suele ser más preciso que buscar en textos muy largos.
**Parámetros**:

* `size`: longitud del chunk (caracteres).
* `overlap`: solapamiento entre chunks para no cortar ideas a la mitad.

```python
def chunk_text(text: str, size=900, overlap=150):
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        chunks.append(text[start:end])
        start += (size - overlap)
    return chunks
```

Construimos listas de chunks y metadatos:

```python
doc_texts = articles["doc_text"].to_list()
titles = articles[TITLE_COL].fill_null("").to_list() if TITLE_COL else ["" for _ in doc_texts]
cats   = articles["category"].to_list()               # ya existe por la celda anterior

chunk_docs, chunk_metas = [], []
for t, c, txt in zip(titles, cats, doc_texts):
    for ch in chunk_text(str(txt)):
        chunk_docs.append(ch)
        chunk_metas.append({"title": str(t), "category": str(c)})

len(chunk_docs), chunk_metas[0]
```

---

## 5. Indexar en Chroma con embeddings locales (recomendado)

### 5.1 Instalar `sentence-transformers` sólo cuando lo necesites

**Por qué**: Chroma puede usar un embedding ONNX ligero por defecto.
**Nota**: no necesitas API keys ni internet (salvo primera descarga del modelo ONNX).

```python
!pip install sentence-transformers
```

### 5.2 Crear cliente persistente y colección con `DefaultEmbeddingFunction`

**Funciones y parámetros**

* `chromadb.PersistentClient(path=...)`: guarda datos en disco.
* `embedding_functions.DefaultEmbeddingFunction()`: usa `all-MiniLM-L6-v2` en ONNX.
* `client.get_or_create_collection(name, embedding_function=...)`: crea o recupera una colección **asociada** a una función de embeddings; así no tienes que pasar embeddings manualmente en cada `add`.

```python
import uuid
from chromadb.utils import embedding_functions

client = chromadb.PersistentClient(path="./chroma_store")
ef = embedding_functions.DefaultEmbeddingFunction()  # ONNX MiniLM
col = client.get_or_create_collection(name="articles", embedding_function=ef)

ids = [str(uuid.uuid4()) for _ in range(len(chunk_docs))]
col.add(documents=chunk_docs, metadatas=chunk_metas, ids=ids)

print("Total de chunks indexados:", col.count())
```

> Alternativa avanzada: generar embeddings por tu cuenta (p. ej., con Ollama `nomic-embed-text`) y pasarlos en `add(embeddings=...)`. Para el taller, usa la opción anterior.

---

## 6. Consultas y filtros en Chroma

### 6.1 `query_texts`

**Qué hace**: Chroma embebe internamente la consulta con la `embedding_function` de la colección.

**Parámetros clave**:

* `query_texts`: lista de preguntas o frases.
* `n_results`: cuántos vecinos más cercanos devolver.
* `include`: qué campos incluir en la respuesta (`documents`, `metadatas`, `distances`).
* `where`: filtro por metadatos (expresión tipo Mongo).
* `where_documents`: filtro por substring literal en el documento.

```python
from pprint import pprint

q = "Noticias sobre educación en La Paz"
res = col.query(
    query_texts=[q],
    n_results=4,
    include=["documents","metadatas","distances"]
)
pprint(res)
```

### 6.2 Filtros por metadatos y por substring

```python
# Filtrar por categoría exacta (si existe)
res_cat = col.query(
    query_texts=["protestas en Bolivia"],
    n_results=3,
    where={"category": {"$eq": "Politics"}},     # ajusta al valor real de tu CSV
    include=["documents","metadatas","distances"]
)

# Filtrar documentos que contengan cierto substring
res_sub = col.query(
    query_texts=["incendios forestales"],
    n_results=3,
    where_documents={"$contains": "incendio"}
)
```

### 6.3 `query_embeddings` (modo manual, para entender el API)

**Qué es**: pasas tú mismo el embedding de la consulta (útil si quieres comparar distintos modelos de embeddings).
**Uso**: `ef(["texto"])` devuelve una lista de vectores; se pasa a `query_embeddings`.

```python
# Embedding manual del query
q = "public transport fares"
q_vec = ef([q])  # lista con 1 vector

res_manual = col.query(
    query_embeddings=q_vec,
    n_results=1,
    include=["documents","metadatas","distances"]
)
pprint(res_manual)
```

---

## 7. Métrica rápida de recuperación (opcional)

**Qué es**: medir si el pedazo “correcto” aparece en top-k (Recall@k).

```python
def recall_at_k(queries, gold_substrings, k=3):
    hits = 0
    for q, gold in zip(queries, gold_substrings):
        r = col.query(query_texts=[q], n_results=k, include=["documents"])
        docs = r["documents"][0] if r["documents"] else []
        joined = "\n".join(docs).lower()
        if gold.lower() in joined:
            hits += 1
    return hits / len(queries) if queries else 0.0

print("Recall@3 de ejemplo:", recall_at_k(
    ["¿Cuál es la nota mínima para aprobar?"], ["51"], k=3
))
```

---

## 8. Construir RAG-lite (sin LLM)

**Qué es**: preparar el prompt con los chunks recuperados. Esto funciona en todas las máquinas aunque no tengan modelo descargado.

```python
def build_prompt(question, docs):
    ctx = "\n\n---\n\n".join(docs)
    return f"""Answer ONLY using the context below. If not found, say you don't have enough information.

Question: {question}

Context:
{ctx}

Keep it under 8 lines and end with "Sources:"."""

def rag_lite(question, k=4, where=None):
    r = col.query(query_texts=[question], n_results=k, include=["documents","metadatas"], where=where)
    docs = r["documents"][0] if r["documents"] else []
    metas = r["metadatas"][0] if r["metadatas"] else []
    prompt = build_prompt(question, docs)
    # fuentes únicas manteniendo orden
    seen, sources = set(), []
    for m in metas:
        t = m.get("title","")
        if t and t not in seen:
            sources.append(t); seen.add(t)
    return {"prompt": prompt, "sources": sources}

demo = rag_lite("¿Dónde están las sedes de la EMI?")
print(demo["prompt"])
demo["sources"][:5]
```

---

## 9. Conectar un LLM local con Ollama

### 9.1 Instalar y verificar Ollama

Descarga el binario desde su web e instálalo. Luego:

```bash
ollama --version
```

### 9.2 Descargar un modelo ligero

Estudiantes:

```bash
ollama pull tinyllama
```

Instructor:

```bash
ollama pull phi3:mini
```

### 9.3 Llamar a Ollama desde Python

**Qué es**: la API local expone `POST http://localhost:11434/api/generate`.
**Parámetros**:

* `model`: nombre del modelo instalado (p. ej., `tinyllama`).
* `prompt`: texto a generar.
* `stream`: `False` para respuesta completa en una sola llamada.

```python
!pip install httpx
```

```python
import httpx

OLLAMA_URL = "http://localhost:11434/api/generate"

def ask_with_ollama(question: str, k: int = 4, model: str = "tinyllama", where=None):
    pack = rag_lite(question, k=k, where=where)
    prompt = pack["prompt"]
    with httpx.Client(timeout=120) as http:
        r = http.post(OLLAMA_URL, json={"model": model, "prompt": prompt, "stream": False})
        r.raise_for_status()
        text = r.json().get("response","")
        return {"answer": text, "sources": pack["sources"]}

ask_with_ollama("¿Dónde están las sedes de la EMI?")
```

---

## 10. (Opcional) Embeddings vía Ollama

Si deseas que **también** los embeddings vengan de Ollama, puedes usar el wrapper de Chroma.
Requiere tener un modelo de embeddings en Ollama (p. ej., `nomic-embed-text`) y no se recomienda para el taller si el tiempo es justo.

```python
# En terminal, previo:
# ollama pull nomic-embed-text

from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction

ollama_ef = OllamaEmbeddingFunction(
    url="http://localhost:11434",
    model_name="nomic-embed-text"
)

client2 = chromadb.PersistentClient(path="./chroma_store_ollama")
col2 = client2.get_or_create_collection("articles_ollama", embedding_function=ollama_ef)
# col2.add(...), col2.query(...), igual que antes
```

---

## 11. Exponer como API con FastAPI

### 11.1 Instalar FastAPI y Uvicorn cuando lo necesites

```python
!pip install fastapi uvicorn
```

### 11.2 Crear `app.py`

**Qué es**: servicio HTTP con un endpoint `/ask`.
**Parámetros de entrada**: `question` (string).
**Salida**: respuesta del LLM y fuentes.

```python
# app.py
from fastapi import FastAPI
from pydantic import BaseModel
import httpx, chromadb
from chromadb.utils import embedding_functions

app = FastAPI(title="RAG API")

# Chroma persistente para la API
client = chromadb.PersistentClient(path="./chroma_store")
ef = embedding_functions.DefaultEmbeddingFunction()
col = client.get_or_create_collection("articles", embedding_function=ef)

class AskReq(BaseModel):
    question: str
    use_llm: bool = True
    model: str | None = "tinyllama"

def build_prompt(q, docs):
    ctx = "\n\n---\n\n".join(docs)
    return f"""Answer ONLY using the context below. If not found, say you don't know.

Question: {q}

Context:
{ctx}

Keep it under 8 lines and end with "Sources:"."""

@app.post("/ask")
async def ask(req: AskReq):
    r = col.query(query_texts=[req.question], n_results=4, include=["documents","metadatas"])
    docs = r["documents"][0] if r["documents"] else []
    metas = r["metadatas"][0] if r["metadatas"] else []
    prompt = build_prompt(req.question, docs)
    sources = []
    for m in metas:
        t = m.get("title","")
        if t and t not in sources:
            sources.append(t)

    if not req.use_llm:
        return {"mode":"RAG-lite","prompt":prompt,"sources":sources}

    async with httpx.AsyncClient(timeout=120) as http:
        resp = await http.post("http://localhost:11434/api/generate",
                               json={"model": req.model or "tinyllama", "prompt": prompt, "stream": False})
        resp.raise_for_status()
        return {"mode":"RAG+LLM","answer": resp.json().get("response",""), "sources": sources}
```

### 11.3 Ejecutar el servidor

```bash
uvicorn app:app --reload
```

Abrir Swagger UI: `http://127.0.0.1:8000/docs`
Probar `POST /ask` con:

```json
{
  "question": "¿Dónde están las sedes de la EMI?",
  "use_llm": true,
  "model": "tinyllama"
}
```

---

## 12. Enlaces de referencia

* ChromaDB: [https://docs.trychroma.com/](https://docs.trychroma.com/)
* Chroma ejemplos: [https://docs.trychroma.com/examples](https://docs.trychroma.com/examples)
* Ollama: [https://ollama.com/docs](https://ollama.com/docs)
* FastAPI: [https://fastapi.tiangolo.com/](https://fastapi.tiangolo.com/)
* Polars: [https://pola-rs.github.io/polars/py-polars/html/reference/](https://pola-rs.github.io/polars/py-polars/html/reference/)
* Dataset Kaggle News Articles: [https://www.kaggle.com/datasets/asad1m9a9h6mood/news-articles](https://www.kaggle.com/datasets/asad1m9a9h6mood/news-articles)

