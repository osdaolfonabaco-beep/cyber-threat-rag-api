import requests
from bs4 import BeautifulSoup

# 1. Apuntamos a la PÁGINA PRINCIPAL, que es estable.
HOMEPAGE_URL = "https://krebsonsecurity.com/"

def fetch_latest_article_text() -> str:
    """
    Navega a la página principal, encuentra el último artículo
    y luego extrae el texto de ese artículo.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.114 Safari/537.36"
    }
    
    try:
        # --- PASO A: Visitar la página principal ---
        print(f"Buscando el último artículo en: {HOMEPAGE_URL}")
        response_home = requests.get(HOMEPAGE_URL, headers=headers, timeout=10)
        response_home.raise_for_status()
        soup_home = BeautifulSoup(response_home.content, 'html.parser')
        
        # --- PASO B: Encontrar el link al último artículo ---
        # Funciona gracias a nuestra investigación: <h2 class="entry-title">
        first_article_header = soup_home.find('h2', class_='entry-title')
        
        if not first_article_header:
            print("Error: No se pudo encontrar el 'h2.entry-title' en la página principal.")
            return ""
        
        article_link_tag = first_article_header.find('a')
        
        if not article_link_tag or 'href' not in article_link_tag.attrs:
            print("Error: No se pudo encontrar el tag <a> con 'href' en el header.")
            return ""
            
        # Obtenemos la URL del artículo
        article_url = article_link_tag['href']
        print(f"Último artículo encontrado: {article_url}")

        # --- PASO C: Visitar la página del artículo ---
        print(f"Iniciando ingesta desde: {article_url}")
        response_article = requests.get(article_url, headers=headers, timeout=10)
        response_article.raise_for_status()
        soup_article = BeautifulSoup(response_article.content, 'html.parser')
        
        # --- PASO D: Extraer el texto (¡CORREGIDO!) ---
        # Ahora buscamos <div class="entry-content">
        entry_div = soup_article.find('div', class_='entry-content')
        
        if entry_div:
            # Extraemos todos los párrafos (<p>)
            paragraphs = entry_div.find_all('p')
            article_text = "\n".join([p.get_text() for p in paragraphs])
            return article_text
        else:
            # Mensaje de error actualizado
            print("Error: No se pudo encontrar el div 'entry-content' del artículo.")
            return ""

    except requests.RequestException as e:
        print(f"Error durante la solicitud web: {e}")
        return ""

# --- Punto de entrada para probar ---
if __name__ == "__main__":
    text = fetch_latest_article_text()
    
    if text:
        print("\n--- Texto Extraído Exitosamente ---")
        # Imprimimos los primeros 500 caracteres
        print(text[:500] + "...")
        print(f"\nTotal de caracteres: {len(text)}")
    else:
        print("No se pudo extraer texto.")