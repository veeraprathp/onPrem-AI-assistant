import os
import urllib.request
import json
import subprocess
import sys

def install_gtts():
    try:
        import gtts
    except ImportError:
        print("Installing gTTS...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "gTTS"])
        import gtts

def download_wikipedia():
    print("Downloading Wikipedia article...")
    url = "https://de.wikipedia.org/w/api.php?action=query&prop=extracts&exintro=false&explaintext=true&titles=Datenschutz-Grundverordnung&format=json"
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req) as response:
        data = json.loads(response.read().decode())
        pages = data['query']['pages']
        page_id = list(pages.keys())[0]
        text = pages[page_id]['extract']
        
    os.makedirs('data', exist_ok=True)
    with open('data/dsgvo_wikipedia.txt', 'w', encoding='utf-8') as f:
        f.write(text)
    print("Saved data/dsgvo_wikipedia.txt")

def generate_audio():
    print("Generating audio file...")
    install_gtts()
    from gtts import gTTS
    
    # This text contains PII targets (Maria Schneider, Mustermann GmbH, Frankfurt) 
    # and a relevant domain query (Was ist die Datenschutz-Grundverordnung?).
    text = "Hallo, ich bin Maria Schneider von der Mustermann GmbH in Frankfurt. Was genau ist die Datenschutz-Grundverordnung?"
    tts = gTTS(text, lang='de')
    os.makedirs('data', exist_ok=True)
    tts.save('data/test_query.mp3')
    print("Saved data/test_query.mp3")

if __name__ == "__main__":
    download_wikipedia()
    generate_audio()
