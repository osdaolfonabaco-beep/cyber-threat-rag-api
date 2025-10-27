from fastapi import FastAPI
from pydantic import BaseModel
from core import get_rag_response  # ¡Importamos nuestro "cerebro"!

# 1. Crear la aplicación FastAPI
app = FastAPI(
    title="Threat Intel RAG API",
    description="Una API para chatear con inteligencia de amenazas usando RAG y Anthropic Haiku.",
    version="1.0.0"
)

# 2. Definir el "schema" de la pregunta
# Pydantic se asegura de que los datos que llegan a la API
# tengan el formato correcto. Esperamos un JSON como: {"question": "..."}
class QueryRequest(BaseModel):
    question: str

# 3. Definir el "endpoint" de la API
# @app.post("/ask"): Crea una URL en nuestro servidor que acepta
# peticiones POST en /ask
@app.post("/ask")
async def ask_rag_assistant(request: QueryRequest):
    """
    Recibe una pregunta del usuario, la pasa al cerebro RAG
    y devuelve la respuesta.
    """
    # 4. ¡Llamar a nuestro "cerebro"!
    # Esta es la conexión mágica. Pasamos la pregunta de la API
    # a nuestra función get_rag_response() de core.py.
    response_text = get_rag_response(request.question)
    
    # 5. Devolver la respuesta
    # FastAPI la convertirá automáticamente en un JSON
    # como: {"answer": "..."}
    return {"answer": response_text}

# --- Punto de entrada para probar la API (Opcional) ---
# Usaremos 'uvicorn' para correr esto, pero es bueno tenerlo.
if __name__ == "__main":
    import uvicorn
    # --reload hace que el servidor se reinicie automáticamente
    # cada vez que guardas un cambio en el código.
    uvicorn.run(app, host="0.0.0.0", port=8000)