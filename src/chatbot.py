from google import genai
from PIL import Image

from config import GEMINI_API_KEY

client = genai.Client(api_key=GEMINI_API_KEY)


def ask_ai(prompt, image_path=None):

    try:
        if image_path is None:

            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )

        else:

            image = Image.open(image_path).convert("RGB")

            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[prompt, image]
            )

        return response.text if response.text else "No response generated."

    except Exception as e:
        return f"❌ Error: {e}"