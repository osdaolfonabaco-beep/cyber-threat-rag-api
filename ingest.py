import requests
from bs4 import BeautifulSoup

# --- Imports para el procesamiento de IA (MODIFICADO) ---
from langchain_community.vectorstores import Chroma
# MODIFICADO: Usamos el wrapper de LangChain para 'sentence-transformers'
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
# MODIFICADO: Ya no necesitamos la clave de API para *esta* parte
# from config import ANTHROPIC_API_KEY 

# --- Constantes del Proyecto ---
HOMEPAGE_URL = "https://krebsonsecurity.com/"
CHROMA_DB_PATH = "./chroma_db"
# MODIFICADO: Definimos el nombre del modelo de embeddings local
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

def fetch_latest_article_text() -> str:
    """
    Esta función está 100% correcta. No hay cambios aquí.
    (La dejamos tal cual)
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.114 Safari/537.36"
    }
    
    try:
        print(f"Buscando el último artículo en: {HOMEPAGE_URL}")
        response_home = requests.get(HOMEPAGE_URL, headers=headers, timeout=10)
        response_home.raise_for_status()
        soup_home = BeautifulSoup(response_home.content, 'html.parser')
        
        first_article_header = soup_home.find('h2', class_='entry-title')
        if not first_article_header:
            print("Error: No se pudo encontrar el 'h2.entry-title' en la página principal.")
            return ""
        
        article_link_tag = first_article_header.find('a')
        if not article_link_tag or 'href' not in article_link_tag.attrs:
            print("Error: No se pudo encontrar el tag <a> con 'href' en el header.")
            return ""
            
        article_url = article_link_tag['href']
        print(f"Último artículo encontrado: {article_url}")

        print(f"Iniciando ingesta desde: {article_url}")
        response_article = requests.get(article_url, headers=headers, timeout=10)
        response_article.raise_for_status()
        soup_article = BeautifulSoup(response_article.content, 'html.parser')
        
        entry_div = soup_article.find('div', class_='entry-content')
        if entry_div:
            paragraphs = entry_div.find_all('p')
            article_text = "\n".join([p.get_text() for p in paragraphs])
            return article_text
        else:
            print("Error: No se pudo encontrar el div 'entry-content' del artículo.")
            return ""

    except requests.RequestException as e:
        print(f"Error durante la solicitud web: {e}")
        return ""

# --- Función para procesar y almacenar (MODIFICADA) ---
def process_and_store_text(text: str):
    """
    Toma el texto crudo, lo divide en trozos (chunks),
    crea embeddings y los almacena en ChromaDB.
    """
    if not text:
        print("No hay texto para procesar.")
        return

    print("\n--- Iniciando procesamiento de texto ---")
    
    # 1. Dividir (Chunking) - (Sin cambios, esto estaba perfecto)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    documents = text_splitter.create_documents([text])
    print(f"Texto dividido en {len(documents)} documentos (chunks).")

    # 2. Vectorizar (Embedding) - (MODIFICADO)
    # Inicializamos el "traductor" local.
    # Usará 'sentence-transformers' por debajo.
    print(f"Inicializando modelo de embeddings local: {EMBEDDING_MODEL_NAME}...")
    # La primera vez que ejecutes esto, descargará el modelo (solo una vez).
    embeddings_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME
    )
    print("Modelo de embeddings cargado en memoria.")

    # 3. Almacenar (Store) - (Sin cambios, esto estaba perfecto)
    print(f"Creando/actualizando base de datos vectorial en: {CHROMA_DB_PATH}")
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings_model,
        persist_directory=CHROMA_DB_PATH
    )
    
    print("¡Texto procesado y almacenado exitosamente en ChromaDB!")


# --- Punto de entrada (Sin cambios, esto estaba perfecto) ---
if __name__ == "__main__":
    article_text = fetch_latest_article_text()
    
    if article_text:
        print("\n--- Texto Extraído Exitosamente ---")
        print(article_text[:500] + "...")
        print(f"\nTotal de caracteres: {len(article_text)}")
        
        process_and_store_text(article_text)
    else:
        print("No se pudo extraer texto. No se procesará nada.")