import cv2
import pyautogui
from PIL import Image
import numpy as np
import sys
import base64
import io
from openai import OpenAI
from dotenv import load_dotenv
import os
from time import sleep

load_dotenv()
openai_key = os.getenv('OPEN_AI_TOKEN')

# Inicializa o cliente da OpenAI
client = OpenAI(api_key=openai_key)

def verificar_conexao_openai():
    print("Verificando conexão com a OpenAI...")
    try:
        _ = client.models.list()
        print("Conexão com a OpenAI bem-sucedida.\n")
        print('captura de tela em 3,2,1...')
        sleep(3)
    except Exception as e:
        print("Erro ao conectar com a OpenAI:")
        print(e)
        sys.exit(1)

def capturar_tela():
    screenshot = pyautogui.screenshot()
    screenshot_cv = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
    return screenshot_cv

def selecionar_area(imagem_cv, largura_tela=800, altura_tela=600):
    # Redimensiona imagem para exibir janela menor
    img_resized = cv2.resize(imagem_cv, (largura_tela, altura_tela))

    print(f"Selecione a área na janela {largura_tela}x{altura_tela} e pressione ENTER.")

    roi = cv2.selectROI("Selecionar", img_resized, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()

    x, y, w, h = roi

    if w == 0 or h == 0:
        print("Nenhuma área foi selecionada.")
        sys.exit(1)

    # Ajusta ROI para a escala original da imagem
    scale_x = imagem_cv.shape[1] / largura_tela
    scale_y = imagem_cv.shape[0] / altura_tela

    x_original = int(x * scale_x)
    y_original = int(y * scale_y)
    w_original = int(w * scale_x)
    h_original = int(h * scale_y)

    return (x_original, y_original, w_original, h_original)

def recortar_imagem(imagem_cv, roi):
    x, y, w, h = roi
    recorte = imagem_cv[y:y+h, x:x+w]
    recorte_rgb = cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB)
    imagem = Image.fromarray(recorte_rgb)
    return imagem

def converter_para_base64(imagem):
    buffer = io.BytesIO()
    imagem.save(buffer, format="PNG")
    imagem_bytes = buffer.getvalue()
    base64_str = base64.b64encode(imagem_bytes).decode("utf-8")
    return f"data:image/png;base64,{base64_str}"

def enviar_imagem_para_openai(image_base64, pergunta):
    print("Enviando imagem e pergunta para a OpenAI...")

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "Você é um assistente que interpreta imagens e responde perguntas com base no conteúdo visual."},
                {"role": "user", "content": [
                    {"type": "text", "text": pergunta},
                    {"type": "image_url", "image_url": {"url": image_base64}}
                ]}
            ],
            max_tokens=700
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print("Erro ao enviar imagem para a OpenAI:")
        print(e)
        sys.exit(1)

def main():
    verificar_conexao_openai()

    imagem_cv = capturar_tela()
    roi = selecionar_area(imagem_cv, largura_tela=900, altura_tela=600)
    imagem = recortar_imagem(imagem_cv, roi)

    pergunta = 'Qual a alternativa correta? e o por que da sua escolha'
    if not pergunta:
        print("Pergunta não pode estar vazia.")
        sys.exit(1)

    imagem_base64 = converter_para_base64(imagem)
    resposta = enviar_imagem_para_openai(imagem_base64, pergunta)

    print("\nResposta da IA:")
    print("-" * 40)
    print(resposta)
    print("-" * 40)

if __name__ == "__main__":
    main()
