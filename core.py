from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from config import ANTHROPIC_API_KEY # ¡Ahora sí usamos nuestra clave!
from ingest import CHROMA_DB_PATH, EMBEDDING_MODEL_NAME # Reutilizamos nuestras constantes

# --- 1. Inicializar el "Cerebro" (LLM) ---
# Aquí nos conectamos a Anthropic.
# - model='claude-3-haiku-20240307': Especifica el modelo exacto. Haiku es rápido y barato.
# - temperature=0: Le pedimos al modelo que sea lo más fáctico y
#   determinista posible, sin "alucinar".
print("Inicializando el Cerebro (Anthropic Haiku 3)...")
llm = ChatAnthropic(
    model='claude-3-haiku-20240307',
    temperature=0,
    api_key=ANTHROPIC_API_KEY
)

# --- 2. Inicializar el "Traductor" (Embeddings) ---
# Debemos usar el MISMO modelo que usamos para la ingesta.
print("Inicializando el Traductor de Embeddings local...")
embeddings_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL_NAME
)

# --- 3. Cargar la "Memoria" (Vector Store) ---
# Nos conectamos a la carpeta chroma_db que ya existe en el disco.
print("Cargando la Memoria (ChromaDB)...")
vector_store = Chroma(
    persist_directory=CHROMA_DB_PATH,
    embedding_function=embeddings_model
)

# Convertimos la base de datos en un "Retriever".
# Un retriever es un objeto que sabe cómo "buscar" documentos.
# k=3: Le pedimos que nos devuelva los 3 "chunks" más relevantes.
retriever = vector_store.as_retriever(search_kwargs={"k": 3})
print("¡Sistema de recuperación listo!")


# --- 4. Crear el "Prompt" (La Instrucción) ---
# Este es el cerebro de nuestro cerebro. Le decimos a la IA
# exactamente cómo debe comportarse.
RAG_PROMPT_TEMPLATE = """
Eres un asistente experto en inteligencia de ciberamenazas.
Tu trabajo es responder a la pregunta del analista basándote ÚNICAMENTE en el
contexto de inteligencia proporcionado.
Si el contexto no contiene la respuesta, di 'No tengo información sobre eso'.

CONTEXTO:
{context}

PREGUNTA:
{question}

RESPUESTA:
"""
rag_prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)


# --- 5. Crear la "Cadena" (RAG Chain) ---
# Aquí es donde LangChain brilla. Definimos el flujo de datos
# usando el operador "pipe" (|).
print("Creando la cadena RAG...")

# Esta es la definición de la cadena RAG:
# 1. RunnablePassthrough(): Toma la pregunta del usuario y la pasa.
# 2. retriever: Busca en ChromaDB los 3 chunks relevantes.
# 3. rag_prompt: Inserta la pregunta y los chunks en nuestra plantilla de prompt.
# 4. llm: Envía el prompt completado a Haiku 3.
# 5. StrOutputParser(): Extrae solo el texto de la respuesta de la IA.
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | StrOutputParser()
)

print("¡Cadena RAG creada exitosamente!")

def get_rag_response(question: str) -> str:
    """
    Función principal: toma una pregunta y devuelve una respuesta.
    """
    print(f"\nRecibida nueva pregunta: {question}")
    print("Invocando cadena RAG...")
    response = rag_chain.invoke(question)
    return response

# --- Punto de entrada para probar este archivo ---
if __name__ == "__main__":
    print("\n--- Probando el 'core' del sistema RAG ---")
    
    # Hacemos una pregunta sobre el artículo que ingerimos
    test_question = "¿Qué es Cryptomus y por qué fue multado?"
    
    respuesta = get_rag_response(test_question)
    
    print("\n--- Respuesta del Asistente ---")
    print(respuesta)
