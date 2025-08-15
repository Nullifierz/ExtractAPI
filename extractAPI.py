from google import genai
from google.genai.types import GenerateContentConfig, Part
from pydantic import BaseModel
from typing import List, Union

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import uvicorn

class PredictionRequest(BaseModel):
    gsuris: List[str]

app = FastAPI(
    title="Extraction API",
    description="API untuk mengekstrak metadata dari gambar",
    version="1.0.0"
)

response_schema = {
    "type": "ARRAY",
    "items": {
        "type": "ARRAY",
        "items": {
            "type": "OBJECT",
            "properties": {
                "name": {"type": "STRING"},
                "provider": {"type": "STRING"},
                "price": {"type": "INTEGER"},
                "giga_byte_size": {"type": "INTEGER"},
                "days_validity": {"type": "STRING"},
            },
            "required": ["name", "provider", "price", "giga_byte_size", "days_validity"]
        },
    },
}

prompt = "Generated a list of object from the images. If any field is missing, it should be marked as 'N/A'."

# Multiple images prediction
@app.post("/v1/predict")
def predict_multiple_extraction(request: PredictionRequest):
    PROJECT_ID = "lv-playground-genai"
    LOCATION = "us-central1"
    MODEL_ID = "gemini-2.5-flash"

    client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)
    
    results = []
    
    for gsuri in request.gsuris:
        response = client.models.generate_content(
                model=MODEL_ID,
                contents=[
                    Part.from_uri(
                        file_uri=gsuri,
                        mime_type="image/jpeg",
                    ),
                    prompt,
                ],
                config=GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=response_schema,
                ),
            )
        
        results.append(response.parsed)
    
    return results

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)