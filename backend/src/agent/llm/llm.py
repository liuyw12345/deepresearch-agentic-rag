from openai import OpenAI
import os
from loguru import logger

class OpenAICompatibleLLM:

    def __init__(self, model_id=""):
        self.model_id = model_id

    def generate_response(self, query):
        client = OpenAI(
            api_key=os.getenv('APP_TOKEN'),
            base_url=os.getenv("LLM_BASE_URL"),
        )
        logger.debug(f"本次访问LLM模型为：{self.model_id}")
        response = client.chat.completions.create(
            model=self.model_id,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {
                    "role": "user",
                    "content": query
                }
            ],
            extra_body={"enable_thinking": False},
        )
        return response.choices[0].message.content